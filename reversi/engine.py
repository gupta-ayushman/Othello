"""Batched searchless move selection with legal-move masking, 8x D4 TTA, and Q-head blending."""

import mlx.core as mx
import numpy as np

from reversi.board import Board, D4_INV_PERMS, D4_PERMS


class Engine:
    def __init__(self, model, batch: int = 512, tta: bool = True, q_blend: float = 0.3):
        self.model = model
        self.batch = batch
        self.tta = tta
        self.q_blend = q_blend

    def _forward_raw(self, arr: np.ndarray):
        pol, val, q = [], [], []
        use_q = self.q_blend != 0.0
        for i in range(0, len(arr), self.batch):
            if use_q:
                p, v, ql = self.model(mx.array(arr[i : i + self.batch]), return_q=True)
                q.append(np.array(ql.astype(mx.float32)))
            else:
                p, v = self.model(mx.array(arr[i : i + self.batch]))
            pol.append(np.array(p.astype(mx.float32)))
            val.append(np.array(mx.sigmoid(v.astype(mx.float32))))
        p_out = np.concatenate(pol)
        v_out = np.concatenate(val)
        if use_q:
            q_out = np.concatenate(q)
            # Blend log-softmax policy with per-move Q-value logit (anti-blunder boost)
            p_max = p_out.max(axis=-1, keepdims=True)
            p_log = (p_out - p_max) - np.log(np.exp(p_out - p_max).sum(axis=-1, keepdims=True))
            p_out = p_log + self.q_blend * q_out
        return p_out, v_out

    def logits(self, boards: list[Board]):
        arr = np.stack([b.encode() for b in boards]).astype(np.int32)
        if not self.tta:
            return self._forward_raw(arr)

        # 8-fold D4 Test-Time Augmentation: evaluate all 8 rotations/flips in one batch
        n = len(arr)
        aug = arr[:, D4_PERMS].reshape(n * 8, 64)
        p_aug, v_aug = self._forward_raw(aug)
        p_aug = p_aug.reshape(n, 8, 64)
        if self.q_blend == 0.0:
            p_max = p_aug.max(axis=-1, keepdims=True)
            p_aug = (p_aug - p_max) - np.log(np.exp(p_aug - p_max).sum(axis=-1, keepdims=True))
        sym_idx = np.arange(8)[None, :, None]
        p_orig = p_aug[np.arange(n)[:, None, None], sym_idx, D4_INV_PERMS[None, :, :]]
        pol = p_orig.mean(axis=1)
        val = v_aug.reshape(n, 8).mean(axis=1)
        return pol, val

    def best_moves(self, boards: list[Board], temperature: float = 0.0, rng=None) -> list[int]:
        if not boards:
            return []
        pol, _ = self.logits(boards)
        out = []
        for b, logits in zip(boards, pol):
            legal = b.legal_moves()
            scores = logits[legal]
            if temperature > 0:
                p = np.exp((scores - scores.max()) / temperature)
                k = (rng or np.random).choice(len(legal), p=p / p.sum())
            else:
                k = int(scores.argmax())
            out.append(legal[k])
        return out
