#!/usr/bin/env python3
"""KL divergence and Same top-p of a strata-poly model against a llama.cpp KLD base file, as llama-perplexity
--kl-divergence computes them.

    python tools/poly_kld.py --base q8_base.kld --dump engine/build/poly_logits_dump.exe --model M.gguf [dump args]
    python tools/poly_kld.py --base q8_base.kld --logits prompt_logits.f32      # score a dump made earlier

The base file (llama-perplexity --kl-divergence-base) holds the corpus: n_chunk sequences of n_ctx tokens and, for
each, the log-probs of positions n_ctx/2 .. n_ctx-2.  With --dump the tool writes the tokens next to --out, runs
poly_logits_dump once over every chunk (--sequences, --eval-from n_ctx/2), and scores its dense f32 rows.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np


class Base:
    def __init__(self, path: Path):
        self.path = path
        with open(path, "rb") as f:
            if f.read(8) != b"_logits_":
                raise SystemExit(f"{path}: not a llama.cpp KLD base file")
            self.n_ctx, self.n_vocab, self.n_chunk = struct.unpack("<3i", f.read(12))
        self.first = self.n_ctx // 2
        self.rows = self.n_ctx - 1 - self.first          # rows a chunk
        self.nv = 2 * ((self.n_vocab + 1) // 2) + 4      # u16 a row: f32 scale, f32 min log-prob, the log-probs
        head = 20 + 4 * self.n_ctx * self.n_chunk
        want = head + 2 * self.nv * self.rows * self.n_chunk
        if path.stat().st_size != want:
            raise SystemExit(f"{path}: {path.stat().st_size} bytes, the header says {want}")
        mm = np.memmap(path, np.uint8, "r")
        self.tokens = mm[20:head].view(np.int32).reshape(self.n_chunk, self.n_ctx)
        self.logp = mm[head:].view(np.uint16).reshape(self.n_chunk * self.rows, self.nv)

    def target(self, row: int) -> int:
        c, r = divmod(row, self.rows)
        return int(self.tokens[c, self.first + r + 1])


def score(base: Base, logits: np.ndarray, chunks: int, batch: int = 64) -> dict:
    """llama.cpp perplexity.cpp's kl_divergence loop over the first `chunks` chunks: float32 log-softmax of the model,
    base log-probs below -16 left out of the sum."""
    n = chunks * base.rows
    sums = dict(kld=0.0, kld2=0.0, nll=0.0, nll_base=0.0, same_top=0, p_diff2=0.0)
    klds = np.empty(n, np.float64)
    for b0 in range(0, n, batch):
        b1 = min(n, b0 + batch)
        x = np.asarray(logits[b0:b1], np.float32)
        mx = x.max(axis=1, keepdims=True)
        lse = np.log(np.exp(x - mx, dtype=np.float64).sum(axis=1, keepdims=True)).astype(np.float32)
        logp = x - mx - lse                                               # the model's log-probs
        raw = np.asarray(base.logp[b0:b1])
        hdr = raw[:, :4].copy().view(np.float32)                          # [scale, min_log_prob]
        lpb = hdr[:, :1] * raw[:, 4:4 + base.n_vocab].astype(np.float32) + hdr[:, 1:2]
        keep = lpb > -16.0
        pb = np.where(keep, np.exp(lpb), 0.0)
        kl = (pb * np.where(keep, lpb - logp, 0.0)).sum(axis=1, dtype=np.float64)
        klds[b0:b1] = kl
        tgt = np.array([base.target(r) for r in range(b0, b1)])
        idx = np.arange(b1 - b0)
        nll, nll_b = -logp[idx, tgt].astype(np.float64), -lpb[idx, tgt].astype(np.float64)
        sums["kld"] += kl.sum()
        sums["kld2"] += (kl * kl).sum()
        sums["nll"] += nll.sum()
        sums["nll_base"] += nll_b.sum()
        sums["same_top"] += int((x.argmax(axis=1) == lpb.argmax(axis=1)).sum())
        sums["p_diff2"] += ((np.exp(-nll) - np.exp(-nll_b)) ** 2).sum()
    mean = sums["kld"] / n
    return dict(rows=n, chunks=chunks, kld=mean,
                kld_err=math.sqrt(max(0.0, sums["kld2"] / n - mean * mean) / max(1, n - 1)),
                kld_p99=float(np.percentile(klds, 99)), kld_max=float(klds.max()),
                same_top_pct=100.0 * sums["same_top"] / n,
                ppl=math.exp(sums["nll"] / n), ppl_base=math.exp(sums["nll_base"] / n),
                rms_dp_pct=100.0 * math.sqrt(sums["p_diff2"] / n))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True, help="llama.cpp --kl-divergence-base file")
    ap.add_argument("--logits", type=Path, help="dense f32 rows from poly_logits_dump --format raw")
    ap.add_argument("--dump", type=Path, help="poly_logits_dump to run")
    ap.add_argument("--model", type=Path, help="model for --dump")
    ap.add_argument("--chunks", type=int, default=0, help="only the first N chunks (default all)")
    ap.add_argument("--out", type=Path, default=Path("kld_out"), help="directory for tokens and logits (--dump)")
    ap.add_argument("--json", type=Path, help="also write the result here")
    a, extra = ap.parse_known_args()

    base = Base(a.base)
    chunks = a.chunks or base.n_chunk
    if chunks > base.n_chunk:
        raise SystemExit(f"--chunks {chunks}: the base has {base.n_chunk}")
    if a.dump:
        if not a.model:
            raise SystemExit("--dump needs --model")
        a.out.mkdir(parents=True, exist_ok=True)
        toks = a.out / "tokens.bin"
        np.ascontiguousarray(base.tokens[:chunks]).tofile(toks)
        a.logits = a.out / "prompt_logits.f32"
        cmd = [str(a.dump), str(a.model), "--tokens-bin", str(toks), "--sequences", str(chunks),
               "--eval-from", str(base.first), "--eval-count", str(base.rows), "--format", "raw",
               "--vocab", str(base.n_vocab), "--max-context", str(base.n_ctx), "--out", str(a.out), *extra]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    elif extra:
        raise SystemExit(f"unknown arguments {extra} (dump arguments need --dump)")
    if not a.logits:
        raise SystemExit("give --logits or --dump")
    width = a.logits.stat().st_size // (4 * chunks * base.rows)
    if width * 4 * chunks * base.rows != a.logits.stat().st_size or width < base.n_vocab:
        raise SystemExit(f"{a.logits}: {a.logits.stat().st_size} bytes is not {chunks}x{base.rows} rows of "
                         f">= {base.n_vocab} f32")
    logits = np.memmap(a.logits, np.float32, "r").reshape(chunks * base.rows, width)[:, :base.n_vocab]
    r = score(base, logits, chunks)
    print(f"KLD {r['kld']:.6f} +- {r['kld_err']:.6f}  p99 {r['kld_p99']:.4f}  Same top-p {r['same_top_pct']:.3f}%  "
          f"PPL {r['ppl']:.4f} (base {r['ppl_base']:.4f})  RMS dp {r['rms_dp_pct']:.3f}%  over {r['rows']} rows")
    if a.json:
        a.json.write_text(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
