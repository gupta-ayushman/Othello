"""DAgger data generation: play games with ReversiNet (self-play + vs AlphaBeta),
collect visited positions, and label every legal move with the depth-7 / endgame-12 C teacher.

    python3 dagger.py weights/reversi-1m-v2 --out data/dagger.npz --selfplay 2500 --vs-ab 1200
"""

import argparse
import ctypes
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from prep import POLICY_TAU, SAMPLE_DTYPE, SCORE_SCALE, bitboards_to_boards, build_teacher
from reversi.board import Board
from reversi.engine import Engine
from reversi.model import load

ROOT = Path(__file__).parent


def load_teacher_lib():
    _, lib_path = build_teacher()
    lib = ctypes.CDLL(str(lib_path))
    lib.best_move_ab.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ctypes.c_int]
    lib.best_move_ab.restype = ctypes.c_int
    lib.label_positions.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.label_positions.restype = None
    return lib


def boards_to_bitboard_keys(boards_arr: np.ndarray) -> set[tuple[int, int]]:
    """Convert (N, 64) uint8 boards to a set of (own, opp) uint64 tuples for val exclusion."""
    shifts = np.arange(64, dtype=np.uint64)[None, :]
    owns = ((boards_arr == 1).astype(np.uint64) << shifts).sum(axis=1)
    opps = ((boards_arr == 2).astype(np.uint64) << shifts).sum(axis=1)
    return set(zip(owns.tolist(), opps.tolist()))


def collect_selfplay(engine: Engine, n_games: int, seed: int = 1) -> list[tuple[int, int]]:
    rng = np.random.default_rng(seed)
    boards = [Board() for _ in range(n_games)]
    rand_plies = rng.integers(2, 9, size=n_games)
    visited = []
    ply = 0

    while True:
        live = [i for i, b in enumerate(boards) if not b.is_game_over()]
        if not live:
            break
        # Record non-trivial positions after random opening
        for i in live:
            if ply >= rand_plies[i] and boards[i].legal_mask().bit_count() >= 2:
                visited.append((boards[i].own, boards[i].opp))

        rand_group = [i for i in live if ply < rand_plies[i]]
        model_group = [i for i in live if ply >= rand_plies[i]]

        for i in rand_group:
            boards[i].push(int(rng.choice(boards[i].legal_moves())))

        if model_group:
            temp = 0.35 if ply < 16 else 0.0
            picks = engine.best_moves([boards[i] for i in model_group], temperature=temp, rng=rng)
            for i, sq in zip(model_group, picks):
                if rng.random() < 0.06:
                    sq = int(rng.choice(boards[i].legal_moves()))
                boards[i].push(sq)
        ply += 1

    return visited


def collect_vs_ab(engine: Engine, lib, n_games: int, ab_depths: list[int], seed: int = 2) -> list[tuple[int, int]]:
    rng = np.random.default_rng(seed)
    boards = [Board() for _ in range(n_games)]
    model_black = [i % 2 == 0 for i in range(n_games)]
    opp_depths = rng.choice(ab_depths, size=n_games)
    rand_plies = rng.integers(2, 7, size=n_games)
    visited = []
    ply = 0

    with ThreadPoolExecutor(max_workers=max(1, (os.cpu_count() or 8) - 1)) as pool:
        while True:
            live = [i for i, b in enumerate(boards) if not b.is_game_over()]
            if not live:
                break

            rand_group = [i for i in live if ply < rand_plies[i]]
            play_group = [i for i in live if ply >= rand_plies[i]]

            for i in rand_group:
                boards[i].push(int(rng.choice(boards[i].legal_moves())))

            mine = [i for i in play_group if (boards[i].turn == 0) == model_black[i]]
            theirs = [i for i in play_group if i not in set(mine)]

            for i in play_group:
                if boards[i].legal_mask().bit_count() >= 2:
                    visited.append((boards[i].own, boards[i].opp))

            if mine:
                temp = 0.25 if ply < 12 else 0.0
                picks = engine.best_moves([boards[i] for i in mine], temperature=temp, rng=rng)
                for i, sq in zip(mine, picks):
                    boards[i].push(sq)

            if theirs:
                ab_moves = list(
                    pool.map(
                        lambda i: int(lib.best_move_ab(boards[i].own, boards[i].opp, int(opp_depths[i]), 10)),
                        theirs,
                    )
                )
                for i, sq in zip(theirs, ab_moves):
                    boards[i].push(sq)
            ply += 1

    return visited


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", nargs="?", default="weights/reversi-1m-v3")
    ap.add_argument("--out", default="data/dagger2.npz")
    ap.add_argument("--exclude", nargs="+", default=["data/val.npz"])
    ap.add_argument("--selfplay", type=int, default=1500)
    ap.add_argument("--vs-ab", type=int, default=1000)
    ap.add_argument("--ab-depths", type=int, nargs="+", default=[5, 6])
    ap.add_argument("--q-blend", type=float, default=0.3)
    ap.add_argument("--max-positions", type=int, default=100_000)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--endgame", type=int, default=13)
    ap.add_argument("--seed", type=int, default=77)
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 8) - 1))
    args = ap.parse_args()

    t0 = time.time()
    lib = load_teacher_lib()
    model = load(args.checkpoint)
    engine = Engine(model, batch=512, tta=False, q_blend=args.q_blend)

    exclude = set()
    for p in args.exclude:
        if Path(p).exists():
            with np.load(p) as z:
                exclude |= boards_to_bitboard_keys(z["boards"])
    print(f"loaded {len(exclude):,} positions to exclude", flush=True)

    print(f"playing {args.selfplay} self-play games...", flush=True)
    pos_sp = collect_selfplay(engine, args.selfplay, seed=args.seed)
    print(f"  collected {len(pos_sp):,} self-play states in {time.time() - t0:.1f}s", flush=True)

    t1 = time.time()
    print(f"playing {args.vs_ab} games vs AlphaBeta {args.ab_depths}...", flush=True)
    pos_ab = collect_vs_ab(engine, lib, args.vs_ab, args.ab_depths, seed=args.seed + 1)
    print(f"  collected {len(pos_ab):,} vs-AB states in {time.time() - t1:.1f}s", flush=True)

    # Deduplicate and exclude validation / previous DAgger positions
    seen = set(exclude)
    uniq = []
    for p in pos_ab + pos_sp:
        if p not in seen:
            seen.add(p)
            uniq.append(p)

    rng = np.random.default_rng(args.seed + 2)
    rng.shuffle(uniq)
    if len(uniq) > args.max_positions:
        uniq = uniq[: args.max_positions]

    n = len(uniq)
    print(f"labeling {n:,} unique DAgger positions (depth={args.depth}, endgame={args.endgame}, threads={args.threads})...", flush=True)
    owns = np.array([p[0] for p in uniq], dtype=np.uint64)
    opps = np.array([p[1] for p in uniq], dtype=np.uint64)
    raw = np.empty(n, dtype=SAMPLE_DTYPE)

    t2 = time.time()
    lib.label_positions(
        owns.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        opps.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        n,
        args.depth,
        args.endgame,
        args.threads,
        raw.ctypes.data,
    )
    print(f"labeled {n:,} positions in {time.time() - t2:.1f}s", flush=True)

    boards = bitboards_to_boards(raw["own"], raw["opp"])
    pol_p = np.zeros((n, 64), dtype=np.float16)
    q_val = np.zeros((n, 64), dtype=np.float16)
    q_mask = np.zeros((n, 64), dtype=np.uint8)
    best_sq = np.zeros(n, dtype=np.uint8)
    value = np.zeros(n, dtype=np.float16)

    for i in range(n):
        k = int(raw["n_moves"][i])
        if k == 0:
            continue
        sqs = raw["sqs"][i, :k]
        scs = raw["scores"][i, :k].astype(np.float64)
        wps = 1.0 / (1.0 + np.exp(-np.clip(SCORE_SCALE * scs, -40.0, 40.0)))
        best_i = int(np.argmax(scs))
        best_wp = wps[best_i]
        w = np.exp((wps - best_wp) / POLICY_TAU)
        w /= w.sum()
        pol_p[i, sqs] = w.astype(np.float16)
        q_val[i, sqs] = wps.astype(np.float16)
        q_mask[i, sqs] = 1
        best_sq[i] = sqs[best_i]
        value[i] = np.float16(best_wp)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, boards=boards, pol_p=pol_p, q_val=q_val, q_mask=q_mask, best_sq=best_sq, value=value)
    print(f"saved {args.out} ({n:,} positions) | total time {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
