"""tools/poly_kld.py against a direct float64 KL divergence, on a base file written the way llama-perplexity
--kl-divergence-base writes one."""
from __future__ import annotations

import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import poly_kld  # noqa: E402

N_CTX, N_VOCAB, N_CHUNK = 16, 301, 3


def encode(row: np.ndarray) -> np.ndarray:
    """perplexity.cpp log_softmax(n_vocab, logits, uint16_t*, tok)."""
    mx, mn = row.max(), max(row.min(), row.max() - 16)
    lse = np.float32(np.log(np.exp(row - mx, dtype=np.float64).sum()))
    scale = np.float32((mx - mn) / 65535.0)
    out = np.zeros(2 * ((N_VOCAB + 1) // 2) + 4, np.uint16)
    out[:4] = np.array([scale, mn - mx - lse], np.float32).view(np.uint16)
    out[4:4 + N_VOCAB] = np.where(row > mn, np.rint((row - mn) / scale), 0).astype(np.uint16)
    return out


def main() -> int:
    rng = np.random.default_rng(3)
    first, rows = N_CTX // 2, N_CTX - 1 - N_CTX // 2
    tokens = rng.integers(0, N_VOCAB, (N_CHUNK, N_CTX), dtype=np.int32)
    ref = (rng.standard_normal((N_CHUNK * rows, N_VOCAB)) * 3).astype(np.float32)
    model = ref + (rng.standard_normal(ref.shape) * 0.3).astype(np.float32)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:   # Windows: the scorer maps the files
        td = Path(td)
        (td / "b.kld").write_bytes(b"_logits_" + struct.pack("<3i", N_CTX, N_VOCAB, N_CHUNK) + tokens.tobytes()
                                   + b"".join(encode(r).tobytes() for r in ref))
        model.tofile(td / "m.f32")
        ref.tofile(td / "r.f32")
        base = poly_kld.Base(td / "b.kld")
        got = poly_kld.score(base, np.memmap(td / "m.f32", np.float32, "r").reshape(-1, N_VOCAB), N_CHUNK, batch=4)
        same = poly_kld.score(base, np.memmap(td / "r.f32", np.float32, "r").reshape(-1, N_VOCAB), N_CHUNK)

        def logsm(x):
            x = x.astype(np.float64)
            return x - x.max(1, keepdims=True) - np.log(np.exp(x - x.max(1, keepdims=True)).sum(1, keepdims=True))
        lp, lq = logsm(ref), logsm(model)
        want = (np.exp(lp) * (lp - lq)).sum(1).mean()
        tgt = np.array([tokens[i // rows, first + i % rows + 1] for i in range(len(ref))])
        assert abs(got["kld"] - want) < 1e-3 * want, (got["kld"], want)
        assert abs(got["same_top_pct"] - 100 * np.mean(ref.argmax(1) == model.argmax(1))) < 1e-9, got
        assert abs(got["ppl"] - np.exp(-lq[np.arange(len(ref)), tgt].mean())) < 1e-4 * got["ppl"], got
        assert same["kld"] < 1e-6 and same["same_top_pct"] == 100.0, same

        r = subprocess.run([sys.executable, str(HERE / "poly_kld.py"), "--base", str(td / "b.kld"), "--logits",
                            str(td / "m.f32"), "--chunks", "2"], capture_output=True, text=True)
        assert r.returncode != 0 and "rows" in r.stderr, r.stderr   # 3 chunks of rows are not 2
    print("test_poly_kld: passed")
    return 0


def test_tool():   # tools/check runs these under pytest
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
