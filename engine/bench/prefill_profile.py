"""Time one cold prompt read of the Qwen4 flagship on strata-poly, and, with --trace, say where the card's time went.

Starts the engine as the gateway starts latest (the project's tools/latest_engine.py: its flags and environment, a
scratch copy of the expert profile), sends the 14.8K fixture once with greedy picks, and prints the read's time, rate
and the first tokens it wrote (for parity between two builds).  On the RTX 3070 it runs only inside a compute lease
(`compute run --need rtx3070 -- python ...`, the project's bench/engine_proc.py checks it).

--trace loads engine/bench/cupti_trace.dll into the driver and sums, for the read only, the card's time by kernel,
the copies by direction and the time the card had nothing to do.  --second sends a second prompt that shares the
first's leading tokens (a new chat with the same system prompt) and reports how much of it was reused.
"""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

PROJECT = Path(os.environ.get("QWEN4_PROJECT", "."))
sys.path.insert(0, str(PROJECT / "bench"))
sys.path.insert(0, str(PROJECT / "tools"))
import latest_engine  # noqa: E402
from engine_proc import Peaks, require_rtx3070, stop_server  # noqa: E402
from scratch_profile import scratch_eprof  # noqa: E402

MODEL = Path(latest_engine.flag_value(latest_engine.args(), "--model"))
EPROF = Path(latest_engine.flag_value(latest_engine.args(), "--expert-profile"))
FIXTURE = PROJECT / "bench/logs/obl-iq4-prefill-request.json"
CUDA_BIN = Path(os.environ.get("LOCALAPPDATA", "")) / "q4cuda/Library/bin"
ENV = latest_engine.env()


def command(exe: str, extra: list[str], model: Path = MODEL) -> list[str]:
    """latest's launch with `exe`, `model`, a scratch copy of the expert profile and `extra` flags replacing latest's"""
    return latest_engine.command(exe, model=model, expert_profile=scratch_eprof(EPROF, "prefill"), extra=extra)


def gen(proc, tokens: list[int], max_new: int, extra: str = "") -> dict:
    t0 = time.perf_counter()
    sent_ns = time.perf_counter_ns()
    proc.stdin.write(f"GEN {max_new} temperature=0 {extra}".rstrip() + " " + ",".join(map(str, tokens)) + "\n")
    proc.stdin.flush()
    out = {"tokens": []}
    for line in proc.stdout:
        f = line.split()
        if not f:
            continue
        if f[0] == "T":
            out.setdefault("first_token_s", round(time.perf_counter() - t0, 3))
            out.setdefault("first_ns", time.perf_counter_ns())
            out["tokens"].append(int(f[1]))
        elif f[0] == "ERR":
            raise RuntimeError(line.strip())
        elif f[0] == "DONE":
            out.update(prompt=int(f[2]), prompt_ms=float(f[3]), decode_ms=float(f[4]), reused=int(f[8]),
                       read=int(f[14]), wall_s=round(time.perf_counter() - t0, 3))
            out["tok_s"] = round(1000.0 * out["read"] / out["prompt_ms"], 1) if out["prompt_ms"] else None
            out["sha12"] = hashlib.sha256(",".join(map(str, out["tokens"])).encode()).hexdigest()[:12]
            out["wall_ns"] = (sent_ns, out.pop("first_ns", time.perf_counter_ns()))   # the read and its first token
            return out
    raise RuntimeError("engine exited during the request")


def memory(proc) -> dict:
    """The engine's RAM after a request: its working set, what it has committed, and what the machine has free."""
    try:
        import psutil
    except ImportError:
        return {}
    m = psutil.Process(proc.pid).memory_info()
    gib = 1 << 30
    return {"working_set_gib": round(m.rss / gib, 2), "private_gib": round(m.private / gib, 2),
            "system_available_gib": round(psutil.virtual_memory().available / gib, 2)}


def kernel_tag(name: str) -> str:
    """A kernel's short name: the last identifier of its mangled name (namespaces, template arguments dropped)."""
    if not name.startswith("_Z"):
        return name[:40]
    last, i = name, 2
    while i < len(name):
        j = i
        while j < len(name) and name[j].isdigit():
            j += 1
        if j == i:
            if name[i] in "IE" and last != name:
                break
            i += 1
            continue
        n = int(name[i:j])
        last, i = name[j:j + n], j + n
    return last[:40]


def summarize(trace: Path, window: tuple[int, int]) -> dict:
    kern = defaultdict(lambda: [0, 0])
    copies = defaultdict(lambda: [0, 0, 0])
    spans = []
    rows = []
    with trace.open() as f:
        sync = f.readline().split()
        offset = int(sync[2]) - int(sync[3])   # cupti ns - host ns
        for r in csv.DictReader(f):
            rows.append((int(r["kind"]), int(r["start_ns"]), int(r["end_ns"]), int(r["bytes"]), int(r["copy_kind"]),
                         r["name"]))
    if not rows:
        return {}
    lo, hi = window[0] + offset, window[1] + offset
    rows = [r for r in rows if r[2] > lo and r[1] < hi]
    rows.sort(key=lambda r: r[1])
    t_lo, t_hi = lo, hi
    for kind, s, e, b, ck, name in rows:
        if kind == 0:
            kern[name][0] += 1
            kern[name][1] += e - s
            spans.append((s, e))
        elif kind == 1:
            d = {1: "H2D", 2: "D2H", 8: "D2D", 10: "P2P"}.get(ck, f"k{ck}")
            copies[d][0] += 1
            copies[d][1] += e - s
            copies[d][2] += b
    # the card's idle time by the kernels on either side of each gap: a gap's neighbours say what it waited for
    gaps = defaultdict(lambda: [0, 0])
    k_rows = sorted((r for r in rows if r[0] == 0), key=lambda r: r[1])
    end, prev = None, None
    for r in k_rows:
        if end is not None and r[1] > end:
            g = gaps[(kernel_tag(prev[5]), kernel_tag(r[5]))]
            g[0] += r[1] - end
            g[1] += 1
        if end is None or r[2] > end:
            end, prev = r[2], r
    spans.sort()
    busy, cur_s, cur_e = 0, None, None
    for s, e in spans:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                busy += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        busy += cur_e - cur_s
    total = t_hi - t_lo
    top = sorted(kern.items(), key=lambda kv: -kv[1][1])
    return {
        "window_ms": round(total / 1e6, 1),
        "kernel_busy_ms": round(busy / 1e6, 1),
        "kernel_idle_ms": round((total - busy) / 1e6, 1),
        "kernels": [(n[:90], c, round(t / 1e6, 1)) for n, (c, t) in top[:40]],
        "idle_by_neighbours": [(f"{a} -> {b}", c, round(t / 1e6, 1))
                               for (a, b), (t, c) in sorted(gaps.items(), key=lambda kv: -kv[1][0])[:12]],
        "copies": {k: (c, round(t / 1e6, 1), round(b / 2**20, 1)) for k, (c, t, b) in copies.items()},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe", required=True)
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--second", action="store_true", help="then a new chat with the same leading tokens")
    ap.add_argument("--follow", type=int, default=0,
                    help="then the same chat goes on: its answer and N new tokens (a turn 2, as an agent's tool result)")
    ap.add_argument("--sys-at", type=int, default=-1, help="pass sys_at= with the requests (shared prefix length)")
    ap.add_argument("--env", action="append", default=[], help="NAME=VALUE for the engine")
    ap.add_argument("--arg", action="append", default=[], help="extra engine argument")
    ap.add_argument("--out", type=Path, default=Path("prefill_profile.json"))
    ap.add_argument("--model", type=Path, default=MODEL, help="another GGUF of the same model (e.g. DP-Q6Q8-29G)")
    a = ap.parse_args()

    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    tokens = fixture["tokens"]
    env = os.environ.copy()
    env["PATH"] = f"{os.path.dirname(a.exe)}{os.pathsep}{CUDA_BIN}{os.pathsep}{env.get('PATH', '')}"
    env.update(ENV)
    for kv in a.env:
        k, v = kv.split("=", 1)
        env[k] = v
    trace = a.out.with_suffix(".csv")
    if a.trace:
        # the DLL is built by hand (top of cupti_trace.cpp) and not tracked, so a worktree has none: CUPTI_TRACE_DLL
        # names one elsewhere; a missing one used to give a run with no trace and no error
        dll = Path(os.environ.get("CUPTI_TRACE_DLL") or Path(__file__).with_name("cupti_trace.dll"))
        if not dll.is_file():
            sys.exit(f"--trace needs {dll} (build line at the top of cupti_trace.cpp), or CUPTI_TRACE_DLL=<path>")
        env["CUDA_INJECTION64_PATH"] = str(dll)
        env["CUPTI_TRACE_OUT"] = str(trace)
    require_rtx3070("prefill_profile")
    log = a.out.with_suffix(".log")
    t0 = time.perf_counter()
    result = {"exe": a.exe, "env": {k: env[k] for k in sorted(set(ENV) | {kv.split('=')[0] for kv in a.env})},
              "args": a.arg, "model": str(a.model)}
    with log.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(command(a.exe, a.arg, a.model), cwd=PROJECT, env=env, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=lf, text=True, encoding="utf-8",
                                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        wd = Peaks(proc)
        try:
            for line in proc.stdout:
                if line.startswith("READY "):
                    break
            else:
                raise RuntimeError("engine exited before READY")
            result["ready_s"] = round(time.perf_counter() - t0, 3)
            extra = f"sys_at={a.sys_at}" if a.sys_at > 0 else ""
            first = gen(proc, tokens, a.max_new, extra)
            result["first"] = first
            result["first"].update(memory(proc))
            if a.second:
                # a new chat: the same system prompt and tools, another question
                cut = a.sys_at if a.sys_at > 0 else int(fixture.get("sys_at", 0)) or len(tokens) - 200
                tail = [t for t in tokens[cut:]][::-1][:200]
                second = gen(proc, tokens[:cut] + tail, a.max_new, extra)
                result["second"] = second
            if a.follow > 0:
                # the same chat goes on: what it answered, then N new tokens (a tool's output), read after the
                # first request's own work between requests, as a client sends it when the answer is done
                more = tokens[-a.follow:][::-1]
                result["follow"] = gen(proc, tokens + first["tokens"] + more, a.max_new, extra)
                result["follow"].update(memory(proc))
            proc.stdin.close()
            proc.wait(timeout=60)
        except Exception as e:  # noqa: BLE001
            result["error"] = wd.reason or str(e)
        finally:
            wd.stop()
            stop_server(proc)
    windows = {k: result[k].pop("wall_ns") for k in ("first", "second", "follow") if k in result and "wall_ns" in result[k]}
    if a.trace and trace.exists():
        for k in windows:
            result["trace" if k == "first" else f"trace_{k}"] = summarize(trace, windows[k])
    a.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    brief = {k: ({kk: vv for kk, vv in v.items() if kk != "tokens"} if isinstance(v, dict) else v)
             for k, v in result.items() if not k.startswith("trace")}
    print(json.dumps(brief, indent=1)[:3000])
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("strata-poly: read "):
            print(line)
    for key in [k for k in result if k.startswith("trace")]:
        t = result[key]
        print(f"{key}: window {t['window_ms']} ms, kernels busy {t['kernel_busy_ms']} ms, idle {t['kernel_idle_ms']} ms")
        print("copies:", t["copies"])
        for n, c, ms in t["kernels"][:25]:
            print(f"{ms:9.1f} ms {c:7d}  {n}")
        print("idle, by the kernels on either side:")
        for n, c, ms in t["idle_by_neighbours"]:
            print(f"{ms:9.1f} ms {c:7d}  {n}")
    return 0 if "error" not in result else 1


if __name__ == "__main__":
    raise SystemExit(main())
