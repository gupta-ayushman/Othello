"""Lightweight batched Neural PUCT MCTS ("Boss Mode") powered by ReversiNet.

Runs 100-200 simulations in micro-batches (default batch=16) on Apple Silicon MLX,
taking ~30-60 ms per move while dramatically boosting tactical & endgame strength.
"""

import math
import mlx.core as mx
import numpy as np

from reversi.board import Board, apply_move, encode_bitboards, legal_moves_mask, mask_to_squares


class _Node:
    __slots__ = ("own", "opp", "prior", "n", "w", "children", "expanded", "terminal", "terminal_val")

    def __init__(self, own: int, opp: int, prior: float = 0.0):
        self.own = own
        self.opp = opp
        self.prior = prior
        self.n = 0
        self.w = 0.0
        self.children: dict[int, _Node] = {}
        self.expanded = False
        self.terminal = False
        self.terminal_val = 0.0

    @property
    def q(self) -> float:
        return self.w / self.n if self.n > 0 else 0.0


class MCTS:
    def __init__(self, model, sims: int = 160, batch_size: int = 16, c_puct: float = 1.4, q_blend: float = 0.3):
        self.model = model
        self.sims = sims
        self.batch_size = batch_size
        self.c_puct = c_puct
        self.q_blend = q_blend

    def _eval_batch(self, nodes: list[_Node]):
        arr = np.stack([encode_bitboards(nd.own, nd.opp) for nd in nodes]).astype(np.int32)
        p, v, q = self.model(mx.array(arr), return_q=True)
        p = np.array(p.astype(mx.float32))
        v = np.array(mx.sigmoid(v.astype(mx.float32)))
        q = np.array(q.astype(mx.float32))
        if self.q_blend != 0.0:
            p_max = p.max(axis=-1, keepdims=True)
            p_log = (p - p_max) - np.log(np.exp(p - p_max).sum(axis=-1, keepdims=True))
            p = p_log + self.q_blend * q
        return p, 2.0 * v - 1.0  # value in [-1, +1] for side-to-move

    def _expand(self, node: _Node, logits: np.ndarray) -> None:
        mask = legal_moves_mask(node.own, node.opp)
        if mask == 0:
            opp_mask = legal_moves_mask(node.opp, node.own)
            if opp_mask == 0:
                node.terminal = True
                diff = node.own.bit_count() - node.opp.bit_count()
                node.terminal_val = 1.0 if diff > 0 else (-1.0 if diff < 0 else 0.0)
                node.expanded = True
                return
            # Forced pass: single child with swapped perspective
            node.children[-1] = _Node(node.opp, node.own, prior=1.0)
            node.expanded = True
            return

        legal = mask_to_squares(mask)
        sc = logits[legal]
        probs = np.exp(sc - sc.max())
        probs /= probs.sum()
        for sq, pr in zip(legal, probs):
            nown, nopp = apply_move(node.own, node.opp, sq)
            node.children[sq] = _Node(nopp, nown, prior=float(pr))
        node.expanded = True

    def _select_child(self, node: _Node) -> tuple[int, _Node]:
        sqrt_n = math.sqrt(node.n + 1)
        best_score = -1e18
        best_item = None
        for sq, ch in node.children.items():
            # Child stores value from opponent's perspective, so negate child.q
            u = self.c_puct * ch.prior * sqrt_n / (1 + ch.n)
            score = -ch.q + u
            if score > best_score:
                best_score = score
                best_item = (sq, ch)
        return best_item

    def search(self, board: Board) -> tuple[int, float, dict[int, float]]:
        """Run PUCT MCTS from `board`. Returns (best_sq, stm_win_prob, visit_probs)."""
        root = _Node(board.own, board.opp)
        p0, v0 = self._eval_batch([root])
        self._expand(root, p0[0])
        if root.terminal or len(root.children) == 1:
            sq = next(iter(root.children))
            return sq, float(0.5 * (v0[0] + 1.0)), {sq: 1.0}

        done = 0
        vloss = 1.0
        while done < self.sims:
            k = min(self.batch_size, self.sims - done)
            paths = []
            leaves = []
            leaf_paths = []
            seen_leaves = set()

            for _ in range(k):
                node = root
                path = [node]
                while node.expanded and not node.terminal:
                    _, node = self._select_child(node)
                    path.append(node)
                # Apply virtual loss along path so batch explores diverse branches
                for nd in path:
                    nd.n += 1
                    nd.w -= vloss
                if node.terminal:
                    paths.append((path, node.terminal_val))
                else:
                    if id(node) not in seen_leaves:
                        seen_leaves.add(id(node))
                        leaves.append(node)
                    leaf_paths.append((path, node))

            if leaves:
                pols, vals = self._eval_batch(leaves)
                val_map = {}
                for nd, pl, vl in zip(leaves, pols, vals):
                    self._expand(nd, pl)
                    val_map[id(nd)] = nd.terminal_val if nd.terminal else float(vl)
                for path, nd in leaf_paths:
                    paths.append((path, val_map[id(nd)]))

            # Revert virtual loss and backpropagate true values
            for path, leaf_val in paths:
                val = leaf_val
                for nd in reversed(path):
                    nd.w += vloss + val
                    val = -val
            done += k

        total_n = sum(ch.n for ch in root.children.values())
        visit_probs = {sq: ch.n / max(total_n, 1) for sq, ch in root.children.items()}
        best_sq = max(root.children.items(), key=lambda kv: kv[1].n)[0]
        # Root win probability from side-to-move perspective
        root_wp = float(np.clip(0.5 * (root.q + 1.0), 0.01, 0.99))
        return best_sq, root_wp, visit_probs
