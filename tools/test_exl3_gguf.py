"""tools/exl3_gguf.py on a tiny model: a base GGUF with two MoE layers, an EXL3 directory with experts for one of
them (and older su/sv sign bitfields for one expert), checked tensor by tensor in the output."""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
try:
    import gguf
except ImportError:  # pragma: no cover
    print("skip: no gguf package")
    sys.exit(0)

N_EXPERT, EMBD, FF, K2 = 4, 128, 256, 4   # 2-bit tiles: 8 * k2 = 32 u16 a tile


def write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    head, off, blobs = {}, 0, []
    for name, (dt, shape, raw) in tensors.items():
        head[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(raw)]}
        off += len(raw)
        blobs.append(raw)
    h = json.dumps(head).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def main() -> int:
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:   # Windows: the readers map the files
        td = Path(td)
        base = td / "base.gguf"
        w = gguf.GGUFWriter(str(base), "qwen4exp")
        w.add_uint32("qwen4exp.expert_count", N_EXPERT)
        keep = {}
        for il in range(2):
            for p, shape in (("gate", (N_EXPERT, FF, EMBD)), ("up", (N_EXPERT, FF, EMBD)), ("down", (N_EXPERT, EMBD, FF))):
                a = rng.standard_normal(shape).astype(np.float32)
                w.add_tensor(f"blk.{il}.ffn_{p}_exps.weight", a)
                keep[f"blk.{il}.ffn_{p}_exps.weight"] = a
            a = rng.standard_normal((EMBD,)).astype(np.float32)
            w.add_tensor(f"blk.{il}.attn_norm.weight", a)
            keep[f"blk.{il}.attn_norm.weight"] = a
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()

        tensors, want = {}, {}
        for e in range(N_EXPERT):
            for p, (k, n) in (("gate", (EMBD, FF)), ("up", (EMBD, FF)), ("down", (FF, EMBD))):
                key = f"model.language_model.layers.0.mlp.experts.{e}.{p}_proj"
                tr = rng.integers(0, 65536, (k // 16, n // 16, 8 * K2), dtype=np.uint16)
                suh = rng.standard_normal(k).astype(np.float16)
                svh = rng.standard_normal(n).astype(np.float16)
                tensors[key + ".trellis"] = ("I16", list(tr.shape), tr.tobytes())
                tensors[key + ".mul1"] = ("I32", [], struct.pack("<I", 0x83DCD12D))
                if e == 3 and p == "down":   # older file: signs as bits, set = -1
                    bits = rng.integers(0, 2, k)
                    words = np.zeros(k // 16, np.uint16)
                    for i, b in enumerate(bits):
                        words[i // 16] |= np.uint16(int(b) << (i % 16))
                    tensors[key + ".su"] = ("I16", [k // 16], words.tobytes())
                    suh = np.where(bits == 1, np.float16(-1), np.float16(1)).astype(np.float16)
                else:
                    tensors[key + ".suh"] = ("F16", [k], suh.tobytes())
                tensors[key + ".svh"] = ("F16", [n], svh.tobytes())
                want.setdefault(p, []).append(tr.tobytes() + suh.tobytes() + svh.tobytes())
        exl3 = td / "exl3"
        exl3.mkdir()
        write_safetensors(exl3 / "model.safetensors", tensors)

        out = td / "out.gguf"
        r = subprocess.run([sys.executable, str(HERE / "exl3_gguf.py"), "--gguf", str(base), "--exl3", str(exl3),
                            "--out", str(out)], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        rd = gguf.GGUFReader(str(out))
        names = [t.name for t in rd.tensors]
        assert names == ["blk.0.ffn_gate_exps.exl3", "blk.0.ffn_up_exps.exl3", "blk.0.ffn_down_exps.exl3",
                         "blk.0.attn_norm.weight", "blk.1.ffn_gate_exps.weight", "blk.1.ffn_up_exps.weight",
                         "blk.1.ffn_down_exps.weight", "blk.1.attn_norm.weight"], names
        by = {t.name: t for t in rd.tensors}
        for p in ("gate", "up", "down"):
            t = by[f"blk.0.ffn_{p}_exps.exl3"]
            assert t.tensor_type == gguf.GGMLQuantizationType.I8, t.tensor_type
            blob = len(want[p][0])
            assert [int(x) for x in t.shape] == [blob, N_EXPERT], t.shape
            got = np.asarray(t.data).reshape(N_EXPERT, blob).view(np.uint8)
            for e in range(N_EXPERT):
                assert got[e].tobytes() == want[p][e], (p, e)
        for name, a in keep.items():
            if name.startswith("blk.0.ffn_"):
                continue
            assert np.array_equal(np.asarray(by[name].data).reshape(a.shape), a), name
        assert str(rd.fields["polystrata.exl3.source"].contents()) == "exl3"
    print("test_exl3_gguf: passed")
    return 0


def test_tool():   # tools/check runs these under pytest
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
