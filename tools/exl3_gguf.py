#!/usr/bin/env python3
"""A GGUF whose routed experts are an EXL3 mul1 model's (exllamav3, codebook mul1), for strata-poly.

    python tools/exl3_gguf.py --gguf BASE-00001-of-00002.gguf --exl3 EXL3_DIR --out OUT-00001-of-00002.gguf

Every tensor and key of BASE is copied, except each layer's routed experts (ffn_gate_exps / ffn_up_exps /
ffn_down_exps, or ffn_gate_up_exps), which become blk.N.ffn_{gate,up,down}_exps.exl3: I8 [blob, n_expert], one blob an
expert, trellis | suh | svh (engine/src/poly/exl3_mul1.hpp).  strata-poly copies those blobs as any expert's bytes
(RAM, VRAM cache, staging) and multiplies them with its EXL3 kernels.  A layer the EXL3 model has no experts for (the
MTP block) keeps BASE's.  A split BASE stays split: write OUT next to BASE's other shards (hardlink them) under the
same shard name; split.tensors.count is corrected when a joined gate_up becomes two tensors.

Only routed experts change: attention, shared experts, router, embeddings and the PLE table stay BASE's.
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

try:
    import gguf
except ImportError:  # pragma: no cover
    sys.exit("needs the gguf package (pip install gguf, or llama.cpp's gguf-py on PYTHONPATH)")

MUL1 = 0x83DCD12D
PROJ = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}


class Safetensors:
    """The tensor table of every *.safetensors in a directory, read through memory maps."""

    def __init__(self, path: Path):
        files = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
        if not files:
            raise SystemExit(f"no .safetensors in {path}")
        self.table: dict[str, tuple[np.memmap, str, list[int], int, int]] = {}
        for f in files:
            with open(f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                head = json.loads(fh.read(n))
            mm = np.memmap(f, dtype=np.uint8, mode="r")
            for name, t in head.items():
                if name == "__metadata__":
                    continue
                b, e = t["data_offsets"]
                self.table[name] = (mm, t["dtype"], t["shape"], 8 + n + b, 8 + n + e)

    def has(self, name: str) -> bool:
        return name in self.table

    def raw(self, name: str) -> tuple[np.ndarray, str, list[int]]:
        mm, dt, shape, b, e = self.table[name]
        return mm[b:e], dt, shape


def unpack_signs(raw: np.ndarray, length: int) -> np.ndarray:
    """su / sv of older files: one sign a bit, LSB first in u16 words, set = -1 (exllamav3 exl3.py unpack_bf)."""
    words = raw.view(np.uint16)
    bits = (words[np.arange(length) // 16] >> (np.arange(length) % 16)) & 1
    return np.where(bits == 1, np.uint16(0xBC00), np.uint16(0x3C00)).astype(np.uint16)


def blob(st: Safetensors, key: str) -> tuple[bytes, int, int, int]:
    """One linear as trellis | suh | svh, and its k, n, k2."""
    if st.has(key + ".mcg"):
        raise SystemExit(f"{key}: mcg codebook, not mul1")
    if not st.has(key + ".mul1"):
        raise SystemExit(f"{key}: no mul1 marker")
    mark, _, _ = st.raw(key + ".mul1")
    if int(np.asarray(mark).view(np.uint32)[0]) != MUL1:
        raise SystemExit(f"{key}.mul1: unexpected multiplier")
    tr, dt, shape = st.raw(key + ".trellis")
    if dt != "I16" or len(shape) != 3 or shape[2] % 8:
        raise SystemExit(f"{key}.trellis: expected I16 [k/16, n/16, 8*k2], got {dt} {shape}")
    k, n, k2 = shape[0] * 16, shape[1] * 16, shape[2] // 8
    if st.has(key + ".bias"):
        raise SystemExit(f"{key}: bias not supported")

    def vec(half: str, bits: str, length: int) -> np.ndarray:
        if st.has(key + half):
            v, d, s = st.raw(key + half)
            if d != "F16" or v.size != 2 * length:
                raise SystemExit(f"{key}{half}: expected F16 [{length}]")
            return np.asarray(v).view(np.uint16)
        if st.has(key + bits):
            return unpack_signs(np.asarray(st.raw(key + bits)[0]), length)
        raise SystemExit(f"{key}: neither {half} nor {bits}")

    suh, svh = vec(".suh", ".su", k), vec(".svh", ".sv", n)
    return np.asarray(tr).tobytes() + suh.tobytes() + svh.tobytes(), k, n, k2


def exl3_key(layer: int, expert: int, proj: str) -> str:
    return f"model.language_model.layers.{layer}.mlp.experts.{expert}.{PROJ[proj]}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", type=Path, required=True, help="the base GGUF (first shard of a split one)")
    ap.add_argument("--exl3", type=Path, required=True, help="the EXL3 model directory (or one .safetensors)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--layers", type=str, default="", help="only these layers, e.g. 0-3 (a quick check)")
    a = ap.parse_args()

    reader = gguf.GGUFReader(str(a.gguf), "r")
    st = Safetensors(a.exl3)
    arch = str(reader.fields[gguf.Keys.General.ARCHITECTURE].contents())
    n_expert = int(reader.fields[f"{arch}.expert_count"].contents())
    only = set()
    for part in filter(None, a.layers.split(",")):
        lo, _, hi = part.partition("-")
        only.update(range(int(lo), int(hi or lo) + 1))

    pat = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down|gate_up)_exps\.weight$")
    replaced: dict[int, list[str]] = {}
    for t in reader.tensors:
        m = pat.match(t.name)
        if m and (not only or int(m.group(1)) in only) and st.has(exl3_key(int(m.group(1)), 0, "down") + ".trellis"):
            replaced.setdefault(int(m.group(1)), []).append(t.name)
    if not replaced:
        raise SystemExit("no layer of the GGUF has experts in the EXL3 model")
    delta = sum(3 - len(v) for v in replaced.values())

    out = gguf.GGUFWriter(str(a.out), arch, use_temp_file=False)
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        vt = field.types[0]
        sub = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        val = field.contents()
        if field.name == "split.tensors.count":
            val = int(val) + delta
        out.add_key_value(field.name, val, vt, sub_type=sub)
    out.add_key_value("polystrata.exl3.source", a.exl3.resolve().name, gguf.GGUFValueType.STRING)

    # The plan: BASE's tensors in order, each layer's experts swapped for its three EXL3 tensors at the first of them
    plan: list[tuple[str, object]] = []
    for t in reader.tensors:
        m = pat.match(t.name)
        if m and int(m.group(1)) in replaced:
            il = int(m.group(1))
            if t.name == replaced[il][0]:
                plan += [("exl3", (il, p)) for p in ("gate", "up", "down")]
            continue
        plan.append(("copy", t))

    def blobs(il: int, proj: str) -> tuple[np.ndarray, int]:
        first, k, n, k2 = blob(st, exl3_key(il, 0, proj))
        arr = np.empty((n_expert, len(first)), np.int8)
        arr[0] = np.frombuffer(first, np.int8)
        for e in range(1, n_expert):
            b, k_e, n_e, k2_e = blob(st, exl3_key(il, e, proj))
            if (k_e, n_e, k2_e) != (k, n, k2):
                raise SystemExit(f"layer {il} {proj}: expert {e} is {k_e}x{n_e} at {k2_e / 2} bits, expert 0 "
                                 f"{k}x{n} at {k2 / 2}: strata-poly needs one bit rate a tensor")
            arr[e] = np.frombuffer(b, np.int8)
        return arr, k2

    sizes: dict[tuple[int, str], int] = {}
    for kind, what in plan:
        if kind == "copy":
            out.add_tensor_info(what.name, what.data.shape, what.data.dtype, what.data.nbytes, what.tensor_type)
        else:
            il, proj = what
            _, k, n, k2 = blob(st, exl3_key(il, 0, proj))
            nbytes = len(_)
            sizes[what] = nbytes
            out.add_tensor_info(f"blk.{il}.ffn_{proj}_exps.exl3", (n_expert, nbytes), np.dtype(np.int8),
                                n_expert * nbytes, gguf.GGMLQuantizationType.I8)
    out.write_header_to_file()
    out.write_kv_data_to_file()
    out.write_ti_data_to_file()
    for i, (kind, what) in enumerate(plan):
        if kind == "copy":
            out.write_tensor_data(what.data, tensor_endianess=reader.endianess)
        else:
            arr, k2 = blobs(*what)
            out.write_tensor_data(arr)
            print(f"[{i + 1}/{len(plan)}] blk.{what[0]}.ffn_{what[1]}_exps.exl3 {k2 / 2:g} bits, "
                  f"{arr.nbytes / 2**20:.1f} MiB", flush=True)
    out.close()
    print(f"wrote {a.out} ({len(replaced)} layers' experts from {a.exl3})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
