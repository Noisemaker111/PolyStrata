// cupti_trace.cpp - every kernel and copy a CUDA program runs, with its start and end on the card's clock, for
// finding where a prompt read's time goes when no Nsight is installed.  Loaded by the CUDA driver itself:
//
//     set CUDA_INJECTION64_PATH=<build>\cupti_trace.dll
//     set CUPTI_TRACE_OUT=trace.csv
//
// and written to CUPTI_TRACE_OUT as the program runs: a line `# sync <cupti ns> <QueryPerformanceCounter ns>`
// that ties the card's clock to the host's (Python's perf_counter_ns), then kind,start_ns,end_ns,stream,bytes,copy_kind,name.
// engine/bench/prefill_profile.py reads it.  Build (MSVC, CUDA's include and lib dirs):
//     cl /O2 /LD /EHsc cupti_trace.cpp /I<cuda>\include <cuda>\lib\cupti.lib
#include <cupti.h>
#include <windows.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <chrono>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct Rec {
    uint8_t kind;   // 0 kernel, 1 copy, 2 memset
    uint8_t copy_kind;
    uint32_t stream;
    uint64_t start, end, bytes;
    uint32_t name;
};

std::mutex mu;
FILE* out = nullptr;
std::vector<std::string> names;
std::unordered_map<std::string, uint32_t> name_ids;
uint64_t sync_cupti = 0, sync_qpc = 0;   // the same moment on CUPTI's clock and in QueryPerformanceCounter ns

uint32_t name_of(const char* n) {
    const std::string s = n ? n : "?";
    auto it = name_ids.find(s);
    if (it != name_ids.end()) return it->second;
    const uint32_t id = (uint32_t) names.size();
    names.push_back(s);
    name_ids.emplace(s, id);
    return id;
}

void CUPTIAPI buffer_requested(uint8_t** buffer, size_t* size, size_t* max_records) {
    *size = 8u << 20;
    *buffer = (uint8_t*) _aligned_malloc(*size, 8);
    *max_records = 0;
}

void CUPTIAPI buffer_completed(CUcontext, uint32_t, uint8_t* buffer, size_t, size_t valid) {
    CUpti_Activity* r = nullptr;
    std::lock_guard<std::mutex> lk(mu);
    while (cuptiActivityGetNextRecord(buffer, valid, &r) == CUPTI_SUCCESS) {
        Rec x{};
        switch (r->kind) {
        case CUPTI_ACTIVITY_KIND_KERNEL:
        case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL: {
            const auto* k = (const CUpti_ActivityKernel9*) r;
            x = {0, 0, k->streamId, k->start, k->end, 0, name_of(k->name)};
            break;
        }
        case CUPTI_ACTIVITY_KIND_MEMCPY: {
            const auto* m = (const CUpti_ActivityMemcpy5*) r;
            x = {1, m->copyKind, m->streamId, m->start, m->end, m->bytes, name_of("memcpy")};
            break;
        }
        case CUPTI_ACTIVITY_KIND_MEMSET: {
            const auto* m = (const CUpti_ActivityMemset4*) r;
            x = {2, 0, m->streamId, m->start, m->end, m->bytes, name_of("memset")};
            break;
        }
        default:
            continue;
        }
        if (out) {
            std::string n = names[x.name];
            for (char& c : n)
                if (c == ',') c = ';';
            std::fprintf(out, "%u,%llu,%llu,%u,%llu,%u,%s\n", x.kind, (unsigned long long) x.start,
                         (unsigned long long) x.end, x.stream, (unsigned long long) x.bytes, x.copy_kind, n.c_str());
        }
    }
    if (out) std::fflush(out);
    _aligned_free(buffer);
}

// CUPTI hands over a buffer when it is full or flushed.  At exit the CUDA context may be gone, and a flush there
// hung the program, so a thread flushes what is there four times a second instead.
void flusher() {
    for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        cuptiActivityFlushAll(0);
    }
}

}  // namespace

extern "C" __declspec(dllexport) int InitializeInjection(void) {
    cuptiActivityRegisterCallbacks(buffer_requested, buffer_completed);
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY);
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMSET);
    LARGE_INTEGER c, fq;
    QueryPerformanceCounter(&c);
    cuptiGetTimestamp(&sync_cupti);
    QueryPerformanceFrequency(&fq);
    sync_qpc = (uint64_t) ((double) c.QuadPart * 1e9 / (double) fq.QuadPart);
    const char* path = std::getenv("CUPTI_TRACE_OUT");
    out = std::fopen(path && *path ? path : "cupti_trace.csv", "w");
    if (!out) return 0;
    std::fprintf(out, "# sync %llu %llu\n", (unsigned long long) sync_cupti, (unsigned long long) sync_qpc);
    std::fprintf(out, "kind,start_ns,end_ns,stream,bytes,copy_kind,name\n");
    std::thread(flusher).detach();
    return 1;
}
