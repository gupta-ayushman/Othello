"""Evaluate ReversiNet (searchless, 1 forward pass/move) against baselines & C alpha-beta engine.

    python3 play.py weights/reversi-1m --games 40 --depths 1 2 3 4 5
"""

import argparse
import ctypes
from pathlib import Path

import numpy as np

from reversi.board import Board, flips_mask
from reversi.engine import Engine
from reversi.model import count_params, load

ROOT = Path(__file__).parent


def load_ab_lib():
    lib = ctypes.CDLL(str(ROOT / "libteacher.dylib"))
    lib.best_move_ab.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ctypes.c_int]
    lib.best_move_ab.restype = ctypes.c_int
    return lib


def random_bot(board: Board, rng: np.random.Generator) -> int:
    legal = board.legal_moves()
    return int(rng.choice(legal))


def greedy_bot(board: Board, rng: np.random.Generator) -> int:
    legal = board.legal_moves()
    counts = [flips_mask(board.own, board.opp, sq).bit_count() for sq in legal]
    best = max(counts)
    best_moves = [sq for sq, c in zip(legal, counts) if c == best]
    return int(rng.choice(best_moves))


def play_match(engine: Engine, opp_fn, games: int, open_plies: int = 4, temp: float = 0.5, seed: int = 0):
    rng = np.random.default_rng(seed)
    boards = [Board() for _ in range(games)]
    model_black = [i % 2 == 0 for i in range(games)]

    while True:
        live = [i for i, b in enumerate(boards) if not b.is_game_over()]
        if not live:
            break
        mine = [i for i in live if (boards[i].turn == 0) == model_black[i]]
        theirs = [i for i in live if i not in set(mine)]

        opening = [i for i in mine if len(boards[i].move_stack) < open_plies]
        rest = [i for i in mine if len(boards[i].move_stack) >= open_plies]
        for group, t in ((opening, temp), (rest, 0.0)):
            if group:
                picks = engine.best_moves([boards[i] for i in group], temperature=t, rng=rng)
                for i, sq in zip(group, picks):
                    boards[i].push(sq)

        for i in theirs:
            sq = opp_fn(boards[i], rng)
            boards[i].push(sq)

    w = d = l = 0
    disc_diffs = []
    for b, is_black in zip(boards, model_black):
        bc, wc = b.counts()
        diff = (bc - wc) if is_black else (wc - bc)
        disc_diffs.append(diff)
        if diff > 0:
            w += 1
        elif diff < 0:
            l += 1
        else:
            d += 1
    score = (w + 0.5 * d) / games
    return w, d, l, score, float(np.mean(disc_diffs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", nargs="?", default="weights/reversi-1m")
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--depths", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--endgame", type=int, default=8)
    ap.add_argument("--no-tta", action="store_true", help="disable 8x D4 test-time symmetry averaging")
    ap.add_argument("--q-blend", type=float, default=0.3, help="blend weight for per-move Q-head logits")
    args = ap.parse_args()

    model = load(args.checkpoint)
    tta = not args.no_tta
    print(f"Loaded {args.checkpoint} ({count_params(model):,} params, tta={'8x' if tta else 'off'}, q_blend={args.q_blend})", flush=True)
    engine = Engine(model, tta=tta, q_blend=args.q_blend)
    lib = load_ab_lib()

    opponents = [
        ("Random", random_bot),
        ("Greedy (max flips)", greedy_bot),
    ]
    for d in args.depths:
        eg = args.endgame if d >= 3 else 0
        opponents.append(
            (
                f"AlphaBeta d={d}" + (f" (eg={eg})" if eg else ""),
                lambda b, rng, depth=d, endgame=eg: int(lib.best_move_ab(b.own, b.opp, depth, endgame)),
            )
        )

    for k, (name, fn) in enumerate(opponents):
        w, d, l, s, avg_diff = play_match(engine, fn, args.games, seed=k + 1)
        print(f"vs {name:<22s}: +{w:2d} ={d:2d} -{l:2d}  score {s:.3f}  avg disc diff {avg_diff:+.1f}", flush=True)


if __name__ == "__main__":
    main()
