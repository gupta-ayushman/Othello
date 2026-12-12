"""Play against ReversiNet in the browser.

    python3 demo.py [weights/reversi-1m-v2] [--port 8088]
"""

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

from reversi.board import Board, flips_mask, mask_to_squares, sq_to_str
from reversi.engine import Engine
from reversi.mcts import MCTS
from reversi.model import count_params, load

PAGE = Path(__file__).parent / "reversi" / "demo.html"


def replay_moves(moves: list[int]):
    """Replay a list of non-pass square moves, returning (board, history, last_move, last_flipped)."""
    b = Board()
    history = []
    last_move = None
    last_flipped = []
    for sq in moves:
        sq = int(sq)
        side = b.turn
        fmask = flips_mask(b.own, b.opp, sq)
        flipped = mask_to_squares(fmask)
        pre_len = len(b.move_stack)
        b.push(sq)
        history.append({"sq": sq, "alg": sq_to_str(sq), "side": side, "flips": len(flipped)})
        # If push appended a forced pass (-1) after sq, record it in history
        if len(b.move_stack) > pre_len + 1 and b.move_stack[-1] == -1:
            history.append({"sq": -1, "alg": "pass", "side": side ^ 1, "flips": 0})
        last_move = sq
        last_flipped = flipped
    return b, history, last_move, last_flipped


def state(board: Board, history: list[dict], last_move: int | None, last_flipped: list[int], engine: Engine) -> dict:
    pol, val = engine.logits([board])
    black_wp = float(val[0]) if board.turn == 0 else 1.0 - float(val[0])
    bc, wc = board.counts()
    over = board.is_game_over()
    winner = board.winner()
    legal = [] if over else board.legal_moves()

    # Softmax policy over legal moves for the optional "AI Vision" heatmap
    policy = {}
    legal_flips = {}
    if legal:
        scores = pol[0][legal]
        probs = np.exp(scores - scores.max())
        probs /= probs.sum()
        for sq, p in zip(legal, probs):
            policy[str(sq)] = round(float(p), 4)
            legal_flips[str(sq)] = mask_to_squares(flips_mask(board.own, board.opp, sq))

    cells = []
    for sq in range(64):
        bit = 1 << sq
        if board.black & bit:
            cells.append(1)
        elif board.white & bit:
            cells.append(2)
        else:
            cells.append(0)

    return {
        "cells": cells,
        "moves": [m for m in board.move_stack if m >= 0],
        "history": history,
        "last_move": last_move,
        "last_flipped": last_flipped,
        "legal": legal,
        "legal_flips": legal_flips,
        "policy": policy,
        "turn": board.turn,  # 0=Black, 1=White
        "black": bc,
        "white": wc,
        "over": over,
        "winner": winner,  # 0=Black, 1=White, None=Draw
        "black_win_prob": black_wp,
    }


def make_handler(engine: Engine, mcts: MCTS, info: dict):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, body, ctype="application/json"):
            data = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/info":
                self.send(200, json.dumps(info))
            else:
                self.send(404, "{}")

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
            try:
                board, history, last_move, last_flipped = replay_moves(req.get("moves", []))
            except ValueError as e:
                self.send(400, json.dumps({"error": str(e)}))
                return
            if self.path == "/api/play" and not board.is_game_over():
                mode = req.get("mode", "searchless")
                if mode == "boss":
                    mv, _, _ = mcts.search(board)
                else:
                    mv = engine.best_moves([board])[0]
                side = board.turn
                flipped = mask_to_squares(flips_mask(board.own, board.opp, mv))
                pre_len = len(board.move_stack)
                board.push(mv)
                history.append({"sq": mv, "alg": sq_to_str(mv), "side": side, "flips": len(flipped)})
                if len(board.move_stack) > pre_len + 1 and board.move_stack[-1] == -1:
                    history.append({"sq": -1, "alg": "pass", "side": side ^ 1, "flips": 0})
                last_move = mv
                last_flipped = flipped
            if self.path in ("/api/play", "/api/state"):
                self.send(200, json.dumps(state(board, history, last_move, last_flipped, engine)))
            else:
                self.send(404, "{}")

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", nargs="?", default="weights/reversi-1m-v3")
    ap.add_argument("--port", type=int, default=8088)
    ap.add_argument("--sims", type=int, default=160)
    args = ap.parse_args()
    model = load(args.checkpoint)
    engine = Engine(model, tta=True, q_blend=0.3)
    mcts = MCTS(model, sims=args.sims, batch_size=16, q_blend=0.3)
    info = {"name": Path(args.checkpoint).name, "params": count_params(model), "tta": True, "sims": args.sims}
    print(f"ReversiNet ({info['params']:,} params, 8x TTA + Q-blend + MCTS-{args.sims}) at http://localhost:{args.port}", flush=True)
    HTTPServer(("127.0.0.1", args.port), make_handler(engine, mcts, info)).serve_forever()


if __name__ == "__main__":
    main()
