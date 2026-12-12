"""Train ReversiNet on alpha-beta teacher + DAgger evaluations (ported from Pawn).

    python3 train.py --name reversi-1m-v3 --train-files data/train.npz data/dagger.npz --resume weights/reversi-1m-v2
"""

import argparse
import json
import os
import time
from dataclasses import asdict
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_map, tree_map_with_path

from reversi.board import D4_PERMS
from reversi.model import Config, ReversiNet, count_params, save

POLICY_TAU = 0.025


def _ensure_q_targets(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Ensure every loaded split has q_val (N,64) float16 and q_mask (N,64) uint8."""
    if "q_val" in d and "q_mask" in d:
        return d
    pol_p = d["pol_p"].astype(np.float32)
    val = d["value"].astype(np.float32)[:, None]
    mask = pol_p > 0.0
    max_p = np.maximum(pol_p.max(axis=-1, keepdims=True), 1e-6)
    ratio = np.where(mask, np.maximum(pol_p, 1e-6) / max_p, 1.0)
    q_val = np.clip(val + POLICY_TAU * np.log(ratio), 0.0, 1.0)
    q_val = np.where(mask, q_val, 0.0).astype(np.float16)
    d["q_val"] = q_val
    d["q_mask"] = mask.astype(np.uint8)
    return d


def load_npz_files(paths: list[str]) -> dict[str, np.ndarray]:
    parts = []
    for p in paths:
        with np.load(p) as z:
            d = {k: z[k] for k in z.files}
        parts.append(_ensure_q_targets(d))
    keys = ["boards", "pol_p", "value", "q_val", "q_mask"]
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in keys}


def make_batch(data: dict[str, np.ndarray], idx: np.ndarray, rng: np.random.Generator | None = None):
    boards = data["boards"][idx]
    pol_p = data["pol_p"][idx]
    value = data["value"][idx]
    q_val = data["q_val"][idx]
    q_mask = data["q_mask"][idx]
    if rng is not None:
        # On-the-fly 8-fold D4 dihedral symmetry augmentation
        sym = rng.integers(0, 8, size=len(idx))
        perms = D4_PERMS[sym]
        rows = np.arange(len(idx))[:, None]
        boards = boards[rows, perms]
        pol_p = pol_p[rows, perms]
        q_val = q_val[rows, perms]
        q_mask = q_mask[rows, perms]
    return (
        mx.array(boards.astype(np.int32)),
        mx.array(pol_p.astype(np.float32)),
        mx.array(value.astype(np.float32)),
        mx.array(q_val.astype(np.float32)),
        mx.array(q_mask.astype(np.float32)),
    )


def losses(model, boards, pol_p, value, q_val, q_mask):
    pol, v, q = model(boards, return_q=True)
    pol = pol.astype(mx.float32)
    v = v.astype(mx.float32)
    q = q.astype(mx.float32)
    logp = pol - mx.logsumexp(pol, axis=-1, keepdims=True)
    pl = -(logp * pol_p).sum(-1).mean()
    vl = nn.losses.binary_cross_entropy(v, value, with_logits=True).mean()
    q_bce = nn.losses.binary_cross_entropy(q, q_val, with_logits=True, reduction="none")
    ql = ((q_bce * q_mask).sum(-1) / mx.maximum(q_mask.sum(-1), 1.0)).mean()
    acc = (mx.argmax(pol, axis=-1) == mx.argmax(pol_p, axis=-1)).astype(mx.float32).mean()
    return pl, vl, ql, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="reversi-1m")
    ap.add_argument("--data", default="data")
    ap.add_argument("--train-files", nargs="+", default=None, help="explicit list of train .npz files")
    ap.add_argument("--positions", type=int, default=4_000_000, help="training samples seen")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--muon-lr", type=float, default=0.02)
    ap.add_argument("--adam-lr", type=float, default=3e-3)
    ap.add_argument("--value-weight", type=float, default=0.5)
    ap.add_argument("--q-weight", type=float, default=0.5)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--decay-frac", type=float, default=0.25)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--dim", type=int, default=96)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--no-gab", action="store_true")
    ap.add_argument("--no-aug", action="store_true", help="disable D4 symmetry augmentation")
    ap.add_argument("--resume", default=None, help="path prefix of checkpoint weights to resume from")
    args = ap.parse_args()

    cfg = Config(dim=args.dim, layers=args.layers, heads=args.heads, gab=not args.no_gab)
    model = ReversiNet(cfg)
    if args.resume:
        model.load_weights(args.resume + ".safetensors", strict=False)
        print(f"resumed weights from {args.resume}.safetensors", flush=True)
    n_params = count_params(model)
    print(f"{args.name}: {n_params:,} params {asdict(cfg)}", flush=True)

    train_paths = args.train_files or [os.path.join(args.data, "train.npz")]
    train = load_npz_files(train_paths)
    val = load_npz_files([os.path.join(args.data, "val.npz")])
    n_train = len(train["value"])
    n_val = len(val["value"])
    print(f"train {n_train:,} positions from {train_paths} (x8 D4 aug), val {n_val:,}", flush=True)

    steps = args.positions // args.batch
    warmup = min(args.warmup, max(1, steps // 5))
    decay_start = int(steps * (1 - args.decay_frac))

    def schedule(base):
        warm = optim.linear_schedule(0.0, base, warmup)
        const = optim.linear_schedule(base, base, max(1, decay_start - warmup))
        decay = optim.linear_schedule(base, 0.0, max(1, steps - decay_start))
        return optim.join_schedules([warm, const, decay], [warmup, decay_start])

    opt = optim.MultiOptimizer(
        [optim.Muon(schedule(args.muon_lr), weight_decay=0.0), optim.AdamW(schedule(args.adam_lr), weight_decay=0.0)],
        [lambda path, w: path.startswith("blocks") and w.ndim == 2],
    )

    master = tree_map(lambda x: x.astype(mx.float32), model.parameters())

    def compute_dtype(params):
        low = lambda path, x: x.astype(mx.bfloat16) if path.startswith(("blocks", "templates")) else x
        return tree_map_with_path(low, params)

    model.update(compute_dtype(master))

    def loss_fn(model, *b):
        pl, vl, ql, acc = losses(model, *b)
        return pl + args.value_weight * vl + args.q_weight * ql, (pl, vl, ql, acc)

    grad_fn = nn.value_and_grad(model, loss_fn)

    class State:
        pass

    st = State()
    st.master = master
    state = [model.state, opt.state, st.__dict__]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(*b):
        (_, aux), g = grad_fn(model, *b)
        g = tree_map(lambda x: x.astype(mx.float32), g)
        st.master = opt.apply_gradients(g, st.master)
        model.update(compute_dtype(st.master))
        return aux

    eval_fn = mx.compile(lambda *b: losses(model, *b), inputs=[model.state])

    def evaluate():
        tot = np.zeros(4)
        n = 0
        for i in range(0, n_val, 1024):
            idx = np.arange(i, min(i + 1024, n_val))
            r = eval_fn(*make_batch(val, idx, rng=None))
            k = len(idx)
            tot += np.array([float(x) for x in r]) * k
            n += k
        return tot / n

    os.makedirs("weights", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    log = open(f"checkpoints/{args.name}.log.jsonl", "w")
    rng = np.random.default_rng(0)
    aug_rng = None if args.no_aug else np.random.default_rng(1)
    perm = rng.permutation(n_train)
    pos = 0
    t0 = time.time()
    run = np.zeros(4)
    r = run
    best_val = float("inf")

    for it in range(1, steps + 1):
        if pos + args.batch > n_train:
            perm = rng.permutation(n_train)
            pos = 0
        idx = perm[pos : pos + args.batch]
        pos += args.batch
        out = step(*make_batch(train, idx, rng=aug_rng))
        mx.eval(out, st.master)
        run += np.array([float(x) for x in out])

        if it % 200 == 0:
            el = time.time() - t0
            r = run / 200
            run[:] = 0
            print(
                f"step {it}/{steps} pol {r[0]:.3f} val {r[1]:.4f} q {r[2]:.4f} acc {r[3]:.3f} "
                f"{it * args.batch / el:.0f} pos/s eta {(steps - it) * el / it / 60:.1f}m",
                flush=True,
            )

        if it % args.eval_every == 0 or it == steps:
            pl, vl, ql, acc = evaluate()
            rec = {
                "step": it,
                "seen": it * args.batch,
                "val_pol": float(pl),
                "val_value": float(vl),
                "val_q": float(ql),
                "val_acc": float(acc),
                "train": [float(x) for x in r],
            }
            if pl < best_val:
                best_val = pl
                save(model, f"weights/{args.name}")
            print("EVAL", json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()

    save(model, f"checkpoints/{args.name}_last")
    log.close()
    print(f"done in {(time.time() - t0) / 60:.1f}m | best val_pol {best_val:.4f} -> weights/{args.name}", flush=True)


if __name__ == "__main__":
    main()
