"""EXL3 mul1 reference (numpy), transcribed from turboderp-org/exllamav3 @ 1a57275 (2026-12-04).

What each piece follows:
  state window   exllamav3_ext/cpu/moe_mul1.cpp state_end / decode_state_scalar (== quant/exl3_dq.cuh dq)
  codebook       exllamav3_ext/quant/codebook.cuh decode_3inst<2>: half fma(1024 + bytesum(s * 0x83DCD12D),
                 half 0x1eee, half 0xc931); the exact sum fits fp32, so float64 math rounded once to fp16 is that fma
  tile order     moe_mul1.cpp make_tc_perm (== reconstruct.cu's fragment shuffle): state t -> (row, col) of the tile
  forward        modules/quant/exl3.py reconstruct_hgemm: y = had128(had128(x * suh) @ W) * svh, had128 = Sylvester
                 H_128 per 128-block times 1/sqrt(128) (quant/hadamard.cu r_scale)

Used two ways:
  python exl3_mul1_ref.py golden OUT.bin [--k 2048 --n 512 --bits 4 --m 3 --seed 1]
      writes a self-describing golden file the C++ exl3_mul1_test checks bit for bit (dequant) and to 1e-5 (product).
  python exl3_mul1_ref.py real DIR GGUF LAYER EXPERT
      dequantizes real EXL3 tensors (DIR/<key>.trellis.bin ... as fetched from a published quant) and compares them with
      the same expert of a Q8_0 GGUF: cosine near 1 proves layout, bit order, codebook and both rotations end to end.
"""
from __future__ import annotations

import struct
import sys

import numpy as np

MUL1 = 0x83DCD12D
K_INV = np.float16(np.frombuffer(struct.pack("<H", 0x1EEE), np.float16)[0])
K_BIAS = np.float16(np.frombuffer(struct.pack("<H", 0xC931), np.float16)[0])


def tc_perm() -> np.ndarray:
    p = np.zeros(256, np.int32)
    for t in range(32):
        r0 = (t % 4) * 2
        r1, r2, r3 = r0 + 1, r0 + 8, r0 + 9
        c0 = t // 4
        c1 = c0 + 8
        p[t * 8:t * 8 + 8] = [r0 * 16 + c0, r1 * 16 + c0, r2 * 16 + c0, r3 * 16 + c0,
                              r0 * 16 + c1, r1 * 16 + c1, r2 * 16 + c1, r3 * 16 + c1]
    return p


def codebook() -> np.ndarray:
    """fp16 value of every 16-bit state."""
    s = np.arange(65536, dtype=np.uint64)
    x = (s * MUL1) & 0xFFFFFFFF
    bsum = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + (x >> 24)
    h = (1024 + bsum).astype(np.float64)
    return (h * float(K_INV) + float(K_BIAS)).astype(np.float16)


def tile_states(tile_u16: np.ndarray, k2: int) -> np.ndarray:
    """The 256 16-bit states of one packed tile (k2 = bits per weight in half-bits)."""
    words = tile_u16.view(np.uint32)
    nw = 4 * k2
    assert words.size == nw
    out = np.zeros(256, np.uint32)
    for t in range(256):
        b1 = (((t + 1) * k2) >> 1) + 128 * k2
        b0 = b1 - 16
        shift = ((b1 - 1) // 32 + 1) * 32 - b1
        hi = int(words[(b0 // 32) % nw])
        lo = int(words[((b1 - 1) // 32) % nw])
        out[t] = ((hi << 32 | lo) >> shift) & 0xFFFF
    return out


def dequant_inner(trellis: np.ndarray, k2: int) -> np.ndarray:
    """Rotated-basis weight W[k, n] (fp16 values) from trellis [k/16, n/16, 8*k2] int16."""
    kt, nt, w = trellis.shape
    assert w == 8 * k2
    perm = tc_perm()
    cb = codebook()
    tr = trellis.view(np.uint16)
    W = np.zeros((kt * 16, nt * 16), np.float16)
    for i in range(kt):
        for j in range(nt):
            v = cb[tile_states(np.ascontiguousarray(tr[i, j]), k2)]
            tile = np.zeros(256, np.float16)
            tile[perm] = v
            W[i * 16:i * 16 + 16, j * 16:j * 16 + 16] = tile.reshape(16, 16)
    return W


def sylvester(n: int) -> np.ndarray:
    h = np.ones((1, 1))
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


def had128(x: np.ndarray) -> np.ndarray:
    """x[..., d], d % 128 == 0: per-128-block H_128 / sqrt(128), in float64."""
    H = sylvester(128)
    sh = x.shape
    xb = x.reshape(-1, sh[-1] // 128, 128).astype(np.float64)
    return (xb @ H.T * (1.0 / np.sqrt(128.0))).reshape(sh)


def forward(x: np.ndarray, W: np.ndarray, suh: np.ndarray, svh: np.ndarray) -> np.ndarray:
    xh = had128(x.astype(np.float64) * suh.astype(np.float64))
    return had128(xh @ W.astype(np.float64)) * svh.astype(np.float64)


def full_weight(W: np.ndarray, suh: np.ndarray, svh: np.ndarray) -> np.ndarray:
    """Original-basis weight [k, n] (y = x @ Wfull), exl3.py get_weight_tensor."""
    H = sylvester(128) / np.sqrt(128.0)
    k, n = W.shape
    Hk = np.kron(np.eye(k // 128), H)
    Hn = np.kron(np.eye(n // 128), H)
    return (suh.astype(np.float64)[:, None] * (Hk.T @ W.astype(np.float64))) @ Hn.T * svh.astype(np.float64)[None, :]


def golden(path: str, k: int, n: int, k2: int, m: int, seed: int, real_tensors=None) -> None:
    rng = np.random.default_rng(seed)
    if real_tensors is None:
        trellis = rng.integers(0, 65536, size=(k // 16, n // 16, 8 * k2), dtype=np.uint32).astype(np.uint16)
        # Sign vectors with the magnitudes real quants carry (suh ~ +-0.03, svh ~ +-1)
        suh = (rng.choice([-1.0, 1.0], k) * rng.uniform(0.01, 0.05, k)).astype(np.float16)
        svh = (rng.choice([-1.0, 1.0], n) * rng.uniform(0.5, 2.0, n)).astype(np.float16)
    else:
        trellis, suh, svh = real_tensors
        trellis = trellis.view(np.uint16)
    x = rng.standard_normal((m, k)).astype(np.float32)
    W = dequant_inner(trellis, k2)
    y = forward(x, W, suh, svh)
    with open(path, "wb") as f:
        f.write(b"EXL3GOLD")
        f.write(struct.pack("<5i", k, n, k2, m, seed))
        f.write(trellis.tobytes())
        f.write(suh.tobytes())
        f.write(svh.tobytes())
        f.write(x.tobytes())
        f.write(W.tobytes())                       # fp16 bits, [k, n]
        f.write(y.astype(np.float64).tobytes())    # [m, n]
    print(f"golden {path}: k={k} n={n} bits={k2 / 2} m={m} |y|max={np.abs(y).max():.4f}")


def write_safetensors(path: str, tensors: dict) -> None:
    """name -> (dtype string, shape, bytes)."""
    import json
    hdr, off, blobs = {}, 0, []
    for name, (dt, shape, raw) in tensors.items():
        hdr[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
        off += len(raw)
        blobs.append(raw)
    h = json.dumps(hdr).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


def real_golden(d: str, key: str, out_golden: str, out_st: str, m: int = 3) -> None:
    """A golden of a real linear (its trellis and signs, random x) and the linear as a safetensors file."""
    import json
    meta = json.load(open(f"{d}/meta.json"))
    shp = meta[key + ".trellis"]["shape"]
    trellis = load_bin(d, key + ".trellis", np.int16, shp)
    suh = load_bin(d, key + ".suh", np.float16)
    svh = load_bin(d, key + ".svh", np.float16)
    mul1 = load_bin(d, key + ".mul1", np.int32)
    golden(out_golden, shp[0] * 16, shp[1] * 16, shp[2] // 8, m, 5, (trellis, suh, svh))
    write_safetensors(out_st, {key + ".trellis": ("I16", shp, trellis.tobytes()),
                               key + ".suh": ("F16", suh.shape, suh.tobytes()),
                               key + ".svh": ("F16", svh.shape, svh.tobytes()),
                               key + ".mul1": ("I32", [], mul1.tobytes())})


def load_bin(d: str, key: str, dtype, shape=None):
    a = np.fromfile(f"{d}/{key}.bin", dtype)
    return a.reshape(shape) if shape is not None else a


def real(d: str, gguf_path: str, layer: int, expert: int) -> int:
    import gguf  # noqa: E402  (llama.cpp's gguf-py on PYTHONPATH)
    from gguf.quants import dequantize  # noqa: E402

    r = gguf.GGUFReader(gguf_path)
    tens = {t.name: t for t in r.tensors}
    worst = 1.0
    for proj, gname in [("gate_proj", "ffn_gate_exps"), ("up_proj", "ffn_up_exps"), ("down_proj", "ffn_down_exps")]:
        key = f"model.language_model.layers.{layer}.mlp.experts.{expert}.{proj}"
        meta = __import__("json").load(open(f"{d}/meta.json"))
        shp = meta[key + ".trellis"]["shape"]
        trellis = load_bin(d, key + ".trellis", np.int16, shp)
        assert int(load_bin(d, key + ".mul1", np.int32)[0]) & 0xFFFFFFFF == MUL1
        suh = load_bin(d, key + ".suh", np.float16)
        svh = load_bin(d, key + ".svh", np.float16)
        k2 = shp[-1] // 8
        Wf = full_weight(dequant_inner(trellis, k2), suh, svh)          # [k, n]
        t = tens[f"blk.{layer}.{gname}.weight"]
        q = dequantize(np.asarray(t.data)[expert], t.tensor_type).astype(np.float64)   # [n, k]
        ref = q.T
        cos = float((Wf * ref).sum() / np.linalg.norm(Wf) / np.linalg.norm(ref))
        rel = float(np.linalg.norm(Wf - ref) / np.linalg.norm(ref))
        # Any wrong permutation, bit order or rotation gives cos ~ 0
        print(f"{key}: bits={k2 / 2} cos={cos:.6f} rel_err={rel:.4f}")
        worst = min(worst, cos)
    return 0 if worst > 0.99 else 1


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "golden":
        import argparse
        p = argparse.ArgumentParser()
        p.add_argument("out")
        p.add_argument("--k", type=int, default=2048)
        p.add_argument("--n", type=int, default=512)
        p.add_argument("--bits", type=float, default=4)
        p.add_argument("--m", type=int, default=3)
        p.add_argument("--seed", type=int, default=1)
        o = p.parse_args(a[1:])
        golden(o.out, o.k, o.n, int(round(o.bits * 2)), o.m, o.seed)
    elif a and a[0] == "real":
        sys.exit(real(a[1], a[2], int(a[3]), int(a[4])))
    elif a and a[0] == "real-golden":   # DIR KEY OUT_GOLDEN OUT_SAFETENSORS
        real_golden(a[1], a[2], a[3], a[4])
    else:
        print(__doc__)
        sys.exit(2)
