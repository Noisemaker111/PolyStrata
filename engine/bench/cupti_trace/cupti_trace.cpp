// cupti_trace.dll - a CUDA injection library (CUDA_INJECTION64_PATH) that records every kernel, copy, memset and
// (with CUPTI_TRACE_RUNTIME=1) runtime API call of a process to CUPTI_TRACE_OUT (a binary file of fixed rows) with
// the names beside it (CUPTI_TRACE_OUT.names), so a run of the unmodified engine can be cut into decode steps and
// summed by kernel afterwards (cupti_report.py).  Kernels inside CUDA Graph replays are recorded too.
//
// Row: kind u32 | name u32 | start u64 | end u64 | bytes u64 | stream u32 | graph u32   (40 bytes, ns timestamps)
// kind: 1 kernel, 2 memcpy (name = copy kind), 3 memset, 4 runtime API (name = callback id + 1000000).
// The first row (kind 0) maps clocks: start = CUPTI timestamp, end = QueryPerformanceCounter, bytes = QPC frequency.
#include <cupti.h>

#include <windows.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

namespace {

struct Row {
    uint32_t kind, name;
    uint64_t start, end, bytes;
    uint32_t stream, graph;
};
static_assert(sizeof(Row) == 40, "row layout");

std::mutex mu;
FILE* rows_f = nullptr;
FILE* names_f = nullptr;
std::unordered_map<std::string, uint32_t> names;
constexpr size_t kBuf = 4u << 20;

uint32_t name_id(const char* s) {
    if (!s) s = "?";
    auto it = names.find(s);
    if (it != names.end()) return it->second;
    const uint32_t id = (uint32_t) names.size() + 1;
    names.emplace(s, id);
    std::fprintf(names_f, "%u\t%s\n", id, s);
    std::fflush(names_f);
    return id;
}

void CUPTIAPI requested(uint8_t** buffer, size_t* size, size_t* max_records) {
    *buffer = (uint8_t*) _aligned_malloc(kBuf, 8);
    *size = kBuf;
    *max_records = 0;
}

void CUPTIAPI completed(CUcontext, uint32_t, uint8_t* buffer, size_t, size_t valid) {
    std::lock_guard<std::mutex> lk(mu);
    CUpti_Activity* rec = nullptr;
    while (cuptiActivityGetNextRecord(buffer, valid, &rec) == CUPTI_SUCCESS) {
        Row r{};
        switch (rec->kind) {
        case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL:
        case CUPTI_ACTIVITY_KIND_KERNEL: {
            auto* k = (CUpti_ActivityKernel9*) rec;
            r = {1, name_id(k->name), k->start, k->end, 0, k->streamId, k->graphId};
            break;
        }
        case CUPTI_ACTIVITY_KIND_MEMCPY: {
            auto* m = (CUpti_ActivityMemcpy6*) rec;
            r = {2, m->copyKind, m->start, m->end, m->bytes, m->streamId, m->graphId};
            break;
        }
        case CUPTI_ACTIVITY_KIND_MEMSET: {
            auto* m = (CUpti_ActivityMemset4*) rec;
            r = {3, 0, m->start, m->end, m->bytes, m->streamId, m->graphId};
            break;
        }
        case CUPTI_ACTIVITY_KIND_RUNTIME: {
            auto* a = (CUpti_ActivityAPI*) rec;
            const char* nm = nullptr;
            cuptiGetCallbackName(CUPTI_CB_DOMAIN_RUNTIME_API, a->cbid, &nm);
            r = {4, name_id(nm), a->start, a->end, 0, a->threadId, a->cbid};
            break;
        }
        default:
            continue;
        }
        std::fwrite(&r, sizeof r, 1, rows_f);
    }
    std::fflush(rows_f);
    _aligned_free(buffer);
}

void clock_row() {
    uint64_t ts = 0;
    cuptiGetTimestamp(&ts);
    LARGE_INTEGER q, f;
    QueryPerformanceCounter(&q);
    QueryPerformanceFrequency(&f);
    Row r{0, 0, ts, (uint64_t) q.QuadPart, (uint64_t) f.QuadPart, 0, 0};
    std::lock_guard<std::mutex> lk(mu);
    std::fwrite(&r, sizeof r, 1, rows_f);
    std::fflush(rows_f);
}

void at_exit() {
    cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
    clock_row();
}

}  // namespace

extern "C" __declspec(dllexport) int InitializeInjection(void) {
    const char* out = std::getenv("CUPTI_TRACE_OUT");
    if (!out || !*out) return 1;
    rows_f = std::fopen(out, "wb");
    names_f = std::fopen((std::string(out) + ".names").c_str(), "w");
    if (!rows_f || !names_f) return 0;
    clock_row();
    cuptiActivityRegisterCallbacks(requested, completed);
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY);
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMSET);
    if (const char* rt = std::getenv("CUPTI_TRACE_RUNTIME"); rt && rt[0] == '1')
        cuptiActivityEnable(CUPTI_ACTIVITY_KIND_RUNTIME);
    // cuptiActivityFlushPeriod() and the exit flush both left the second half of a 160-token decode unwritten (the
    // context goes before atexit runs): a forced flush every half second keeps the file whole up to the last one.
    std::thread([] {
        for (;;) {
            Sleep(500);
            cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
            size_t dropped = 0;
            if (cuptiActivityGetNumDroppedRecords(nullptr, 0, &dropped) == CUPTI_SUCCESS && dropped) {
                std::lock_guard<std::mutex> lk(mu);
                std::fprintf(names_f, "dropped\t%zu\n", dropped);
                std::fflush(names_f);
            }
        }
    }).detach();
    std::atexit(at_exit);
    return 1;
}
