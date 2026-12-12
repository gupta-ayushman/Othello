"""Build the C alpha-beta Reversi teacher and generate training/validation .npz shards.

    python3 prep.py --samples 200000 --depth 5 --endgame 10
"""

import argparse
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from reversi.board import score_to_wp

ROOT = Path(__file__).parent
POLICY_TAU = 0.025  # win-probability gap costing a factor of e in target mass (like Pawn's 0.02)
SCORE_SCALE = 0.005  # maps teacher eval (~[-600, +600]) to win probability via sigmoid

SAMPLE_DTYPE = np.dtype(
    [
        ("own", "<u8"),
        ("opp", "<u8"),
        ("n_moves", "u1"),
        ("sqs", "u1", (32,)),
        ("scores", "<i2", (32,)),
    ],
    align=False,
)


def build_teacher():
    src = ROOT / "teacher.c"
    exe = ROOT / "teacher"
    lib = ROOT / "libteacher.dylib"
    if not exe.exists() or exe.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(
            ["clang", "-O3", "-march=native", "-pthread", str(src), "-o", str(exe), "-lm"],
            check=True,
        )
    if not lib.exists() or lib.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(
            ["clang", "-O3", "-march=native", "-pthread", "-DBUILD_SHARED", "-shared", "-fPIC", str(src), "-o", str(lib), "-lm"],
            check=True,
        )
    return exe, lib


def bitboards_to_boards(own: np.ndarray, opp: np.ndarray) -> np.ndarray:
    """Vectorized conversion of (N,) uint64 bitboards to (N, 64) uint8 boards (0=empty, 1=own, 2=opp)."""
    shifts = np.arange(64, dtype=np.uint64)[None, :]
    own_bits = ((own[:, None] >> shifts) & 1).astype(np.uint8)
    opp_bits = ((opp[:, None] >> shifts) & 1).astype(np.uint8)
    return own_bits + 2 * opp_bits


def convert_bin_to_npz(bin_path: Path, out_dir: Path, val_size: int):
    raw = np.fromfile(bin_path, dtype=SAMPLE_DTYPE)
    print(f"loaded {len(raw):,} raw samples", flush=True)

    # Deduplicate by (own, opp) so train and val have zero overlap
    keys = np.empty(len(raw), dtype=[("own", "<u8"), ("opp", "<u8")])
    keys["own"] = raw["own"]
    keys["opp"] = raw["opp"]
    _, uniq_idx = np.unique(keys, return_index=True)
    rng = np.random.default_rng(0)
    rng.shuffle(uniq_idx)
    raw = raw[uniq_idx]
    print(f"unique positions: {len(raw):,}", flush=True)

    n = len(raw)
    boards = bitboards_to_boards(raw["own"], raw["opp"])
    pol_p = np.zeros((n, 64), dtype=np.float16)
    best_sq = np.zeros(n, dtype=np.uint8)
    value = np.zeros(n, dtype=np.float16)

    for i in range(n):
        k = int(raw["n_moves"][i])
        sqs = raw["sqs"][i, :k]
        scs = raw["scores"][i, :k].astype(np.float64)
        wps = 1.0 / (1.0 + np.exp(-np.clip(SCORE_SCALE * scs, -40.0, 40.0)))
        best_i = int(np.argmax(scs))
        best_wp = wps[best_i]
        w = np.exp((wps - best_wp) / POLICY_TAU)
        w /= w.sum()
        pol_p[i, sqs] = w.astype(np.float16)
        best_sq[i] = sqs[best_i]
        value[i] = np.float16(best_wp)

    out_dir.mkdir(parents=True, exist_ok=True)
    v = min(val_size, n // 10)
    np.savez(
        out_dir / "val.npz",
        boards=boards[:v],
        pol_p=pol_p[:v],
        best_sq=best_sq[:v],
        value=value[:v],
    )
    np.savez(
        out_dir / "train.npz",
        boards=boards[v:],
        pol_p=pol_p[v:],
        best_sq=best_sq[v:],
        value=value[v:],
    )
    print(f"wrote {out_dir / 'train.npz'} ({n - v:,}) and {out_dir / 'val.npz'} ({v:,})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--samples", type=int, default=200_000)
    ap.add_argument("--val", type=int, default=10_000)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--endgame", type=int, default=10)
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 8) - 1))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    exe, _ = build_teacher()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / "raw_samples.bin"

    t0 = time.time()
    subprocess.run(
        [
            str(exe),
            str(bin_path),
            str(args.samples),
            str(args.depth),
            str(args.endgame),
            str(args.threads),
            str(args.seed),
        ],
        check=True,
    )
    print(f"teacher generation took {time.time() - t0:.1f}s", flush=True)
    convert_bin_to_npz(bin_path, out_dir, args.val)
    bin_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
