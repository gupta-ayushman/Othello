# ReversiNet — Algorithm, Architecture & Training Log

A complete technical write-up of how **ReversiNet** (a **0.93M-parameter** searchless Reversi / Othello transformer) was ported from [Pawn](../pawn) and iteratively improved from **v1 → v2 → v3** on a single Apple M5 MacBook using **MLX** and a compiled **C bitboard teacher**.

---

## 1. Core Idea

Instead of tree search (MCTS or alpha-beta) at play time, ReversiNet plays in a **single neural network forward pass per move** (zero lookahead). Like Pawn, it is trained via **supervised distillation** from a strong classical search engine, then refined with **DAgger** (targeted self-play + teacher labeling) and **per-move Q-value supervision**.

```mermaid
flowchart LR
    A["C Bitboard Teacher<br/>(PVS + Exact Endgame)"] -->|"Multi-PV scores<br/>for all legal moves"| B["Soft Policy + Value<br/>+ Per-Move Q Targets"]
    B --> C["MLX Training<br/>(Muon + AdamW, 8x D4 Aug)"]
    C --> D["ReversiNet (0.93M)<br/>Searchless Transformer"]
    D -->|"DAgger: Self-Play<br/>& vs AlphaBeta d=4/5"| A
    D -->|"8x D4 TTA<br/>(1 batched pass)"| E["Move Selection<br/>(Legal Mask)"]
```

---

## 2. Board Representation & Bitboard Engine (`reversi/board.py`)

- **Bitboards:** Each state is stored as two 64-bit unsigned integers (`black`, `white`), with squares indexed `0..63` (`sq = row * 8 + col`, `a1 = 0 .. h8 = 63`).
- **Move Generation & Flips:** 8-direction Kogge-Stone bitboard shift-and-fill operations (`legal_moves_mask`, `flips_mask`), handling forced passes automatically when one player has no legal moves.
- **Canonical Side-to-Move Encoding:** The board is always encoded from the current player's perspective into a `(64,)` token array:
  - `0` = empty square
  - `1` = own disc
  - `2` = opponent disc
- **8-Fold Dihedral Symmetry ($D_4$):** Reversi is invariant under 4 rotations × 2 reflections. We precompute `D4_PERMS` `(8, 64)` and inverse permutations `D4_INV_PERMS` `(8, 64)` for both **training augmentation** and **test-time augmentation (TTA)**.

---

## 3. Model Architecture (`reversi/model.py`)

Ported directly from Pawn's encoder-only chess transformer:

| Component | Specification |
|---|---|
| **Input Embeddings** | Piece embedding (`3 → 96`) + learned positional embedding `(64, 96)` |
| **Backbone** | 8 pre-norm Transformer blocks, `dim=96`, `4` heads, `RMSNorm`, **QK-Norm**, SwiGLU MLP (`mlp_mult=2.0`), zero-initialized residual projections (`proj`, `down`) |
| **Geometric Attention Bias (GAB)** | Each layer average-pools the 64 square tokens (`gab_pool=4` → `256` dims), compresses (`32` hidden), and mixes a **shared bank of 16 learned `64×64` attention bias templates** (`templates`), allowing attention to dynamically follow Othello lines, edges, diagonals, and corner geometry |
| **Policy Head (`float32`)** | Per-square linear projection `nn.Linear(96, 1)` → `64` move logits (replaces Pawn's `64×64` bilinear head since Reversi moves are single-square placements) |
| **Value Head (`float32`)** | 3-layer MLP: `96 → 8` per square, flattened (`512 → 64 → 1`) → side-to-move win probability logit |
| **Per-Square Q-Value Head (`float32`, v3)** | `nn.Linear(96, 1)` (+97 params) → predicted win probability logit for every legal square |
| **Total Parameters** | **932,586** (v1, v2) / **932,683** (v3) |

---

## 4. Compiled C Bitboard Teacher (`teacher.c`, `prep.py`)

To replace Stockfish's Lichess evaluation dump used by Pawn, we built a multithreaded C bitboard teacher (`clang -O3 -march=native -pthread`), compiled into both a CLI generator (`teacher`) and a shared library (`libteacher.dylib`) called from Python via `ctypes`.

### Evaluation Function (`eval_board`)
1. **Corners:** High bonus for corner ownership (`a1, h1, a8, h8`).
2. **Corner-Anchored Edge Stability (v2+):** Counts contiguous discs anchored to owned corners along all four edges (guaranteed unflippable).
3. **Dynamic X-squares & C-squares:** Penalized heavily when the adjacent corner is empty; rewarded once the corner is owned.
4. **Good Edges:** Moderate bonus for non-C edge squares.
5. **Mobility:** Phase-weighted difference in legal move counts (critical in opening/midgame).
6. **Frontier Discs:** Penalizes discs adjacent to empty squares (preserves potential mobility).
7. **Phase-Dependent Disc Count:** Slightly discourages early greed, rewards disc count late.
8. **Parity:** Small bonus for having the last move.
9. **Exact Endgame Solver:** When `empty <= endgame_depth` (`10` in v1, `12` in v2/v3), searches to game over and returns exact `100 × (own_discs - opp_discs)`.

### Search Evolution
- **v1:** Negamax Alpha-Beta, `depth=6`, `endgame=10`, 64K-entry per-thread transposition table (`TT_BITS=16`).
- **v2 & v3:** Upgraded to **Principal Variation Search (PVS / Negascout)**, `depth=7`, `endgame=12`, 256K-entry per-thread transposition table (`TT_BITS=18`), shallow TT-warmup pass for deep roots (`d >= 7`), and an exported multithreaded `label_positions(...)` C API for DAgger batch labeling.

### Target Construction
At every recorded position (where `legal_moves >= 2`), the teacher scores **every legal move**:
- **Win probability per move:**
  $$\text{wp}_i = \sigma(0.005 \cdot s_i)$$
- **Soft policy target** ($\tau = 0.025$):
  $$p_i = \frac{\exp\big((\text{wp}_i - \max_j \text{wp}_j) / \tau\big)}{\sum_k \exp\big((\text{wp}_k - \max_j \text{wp}_j) / \tau\big)}$$
- **Value target:** $v = \max_j \text{wp}_j$
- **Per-move Q-value target (v3):** $q_i = \text{wp}_i$ for all legal squares $i$, masked by `q_mask`.

All positions are deduplicated by `(own, opp)` bitboard keys, and validation positions are strictly excluded from both initial training and DAgger sets.

---

## 5. Training Pipeline (`train.py`)

Faithfully follows Pawn's MLX optimization recipe:

- **Loss Function:**
  $$\mathcal{L} = \underbrace{-\sum_{i=0}^{63} p_i \log \text{softmax}(\text{pol})_i}_{\text{Policy Soft Cross-Entropy}} \;+\; 0.5 \cdot \underbrace{\text{BCE}(\hat{v}, v)}_{\text{Value Loss}} \;+\; 0.5 \cdot \underbrace{\frac{\sum_i m_i \, \text{BCE}(\hat{q}_i, q_i)}{\max(\sum_i m_i, 1)}}_{\text{Per-Move Q Loss (v3)}}$$
- **Split Optimizers (`optim.MultiOptimizer`):**
  - **Muon** (`weight_decay=0.0`) for all 2D weight matrices inside `blocks` (`lr`: `0.02` in v1, `0.015` in v2, `0.012` in v3).
  - **AdamW** (`weight_decay=0.0`) for embeddings, norms, GAB 1D parameters, and output heads (`lr`: `3e-3` in v1, `2e-3` in v2/v3).
- **Mixed Precision:**
  - `float32` master weights updated by optimizers.
  - Transformer `blocks` and GAB `templates` cast to `bfloat16` for fast Metal compute.
  - Embeddings and output heads (`piece`, `square`, `norm`, `pol`, `qhead`, `v1/v2/v3`) kept strictly in **`float32`** to prevent logit quantization collapse.
- **On-the-Fly Augmentation:** Every training batch randomly applies one of the 8 $D_4$ symmetries to `boards`, `pol_p`, `q_val`, and `q_mask` (8× effective data diversity).
- **Schedule & Compilation:** Linear warmup → constant LR → linear decay to 0 over the final 25–35%, compiled via `mx.compile` (~1,850–1,930 positions/sec on Apple M5 GPU).

---

## 6. Iterative Progression (v1 → v2 → v3)

### Stage 1 — `reversi-1m` (v1: Baseline Distillation)
- **Data:** 234,436 unique positions (`depth=6, endgame=10`) + 10,000 val (generated in 74s).
- **Training:** ~1.54M samples seen (512K at batch 512 + 1.02M resumed at batch 1024 with linear decay).
- **Result:** 56.7% val top-1 agreement (`val_pol: 1.4555`), 40–0 vs Random, 40–0 vs d=1, 38–2 vs d=3, 15–25 vs d=4, 0–36 vs d=5.

### Stage 2 — 8× $D_4$ Test-Time Symmetry Averaging (`reversi/engine.py`)
- Evaluates all 8 board orientations in a single batched forward pass, normalizes each to log-softmax, un-permutes back via `D4_INV_PERMS`, and averages both policy and value.
- **Zero-retraining gain:** Val top-1 accuracy rose **56.67% → 57.10%**, Greedy match jumped **34–6 → 40–0**.

### Stage 3 — `reversi-1m-v2` (Upgraded PVS Teacher + Deeper/Larger Dataset)
- **Teacher Upgrade:** Added PVS, 256K TT, and corner-anchored edge stability.
- **Data:** 375,354 unique train + 15,000 val positions at `depth=7, endgame=12` (generated in 4m 40s).
- **Training:** Warm-started from v1, +1.54M samples (13.6 min).
- **Result:** `val_pol: 1.5168`, `val_acc: 52.9%` (against harder depth-7 teacher).
  - **Head-to-head vs v1 (100 games):** **+60 =2 -38 (61.0%, +4.5 discs, ~+78 Elo)**.
  - Jumped to **40–0** vs d=2 and **35–5 (87.5%)** vs d=4, but still struggled at **2–38 (5.0%)** vs d=5 due to off-distribution compounding errors.

### Stage 4 — `reversi-1m-v3` (DAgger + Per-Move Q-Value Head)
- **DAgger (`dagger.py`):** Played **2,000 self-play games** + **1,200 games vs AlphaBeta d=4/5** using `reversi-1m-v2`, collected **146,072** unique non-val positions, and labeled every legal move with the depth-7/endgame-12 C teacher in 2m 19s.
- **Per-Move Q-Head:** Added `self.qhead = nn.Linear(96, 1)` (+97 params) with masked BCE loss over all legal squares so the model explicitly learns to distinguish suboptimal moves from major blunders.
- **Training:** Warm-started from v2 on all **521,426** combined positions (`train.npz` + `dagger.npz`), +1.54M samples (13.3 min).
- **Result:** `val_pol` improved `1.5168 → 1.5088`, `val_acc` `52.9% → 53.2%` (peaked at `53.6%`), `val_q: 0.3802`.
  - **Head-to-head vs v2 (100 games):** **+55 =5 -40 (57.5%, +2.4 discs, ~+53 Elo over v2 / ~+130 Elo over v1)**.
  - **vs AlphaBeta d=5 (eg=8)** jumped from **2–38 (5.0%) → 19–21 (47.5%)** and **vs d=3** jumped to a **40–0** sweep.

### Stage 5 — Q-Head Inference Blending (`reversi/engine.py`)
- Blended the trained per-square Q-head logits with log-softmax policy logits at inference: $\text{score}_i = \log \text{softmax}(\text{pol})_i + 0.3 \cdot q_i$.
- **Zero-retraining gain on 15K val set:** Top-1 teacher agreement jumped **53.17% → 54.73% (+1.56%)** with zero extra forward passes.

### Stage 6 — DAgger Round 2 Saturation & Neural MCTS "Boss Mode" (`reversi/mcts.py`)
- Ran a second DAgger round (1,500 self-play + 1,000 games vs AlphaBeta d=5/6 → 100K new positions labeled at `depth=8, endgame=13`, 621K total) and trained `reversi-1m-v4`.
- **Capacity finding:** In a 100-game randomized-opening head-to-head, `v4 vs v3` tied (`+47 =3 -50`, `0.485`), showing the 0.93M-parameter model has effectively saturated its searchless capacity.
- **Batched Neural PUCT MCTS (`mcts.py`):** Pairing `v3` (Q-blended priors + value head) with **160 simulations** in micro-batches of 16 (~27 ms/move on M5) jumped playing strength to **50/50 against AlphaBeta depth 6 (exact 8-ply endgame)**:
  - vs AlphaBeta d=4 (eg=8): **+13 =0 -3 (0.812, +14.9 discs)**
  - vs AlphaBeta d=5 (eg=8): **+8 =0 -8 (0.500)**
  - vs AlphaBeta d=6 (eg=8): **+8 =0 -8 (0.500)**

---

## 7. Benchmark Summary (40-Game Matches, Zero Search)

| Opponent | v1 (no TTA) | v1 (8× TTA) | v2 (depth-7 + TTA) | **v3 (+ DAgger + Q-Head + TTA)** |
|---|---|---|---|---|
| Random | +40 =0 -0 (1.000) | +40 =0 -0 (1.000) | +40 =0 -0 (1.000) | **+40 =0 -0 (1.000)** |
| Greedy (max flips) | +34 =0 -6 (0.850) | +40 =0 -0 (1.000) | +37 =0 -3 (0.925) | **+37 =0 -3 (0.925)** |
| AlphaBeta d=1 | +40 =0 -0 (1.000) | +40 =0 -0 (1.000) | +40 =0 -0 (1.000) | **+39 =0 -1 (0.975)** |
| AlphaBeta d=2 | +29 =0 -11 (0.725) | +27 =0 -13 (0.675) | +40 =0 -0 (1.000) | **+18 =22 -0 (0.725)** |
| AlphaBeta d=3 (eg=8) | +38 =0 -2 (0.950) | +36 =0 -4 (0.900) | +10 =17 -13 (0.463) | **+40 =0 -0 (1.000)** |
| AlphaBeta d=4 (eg=8) | +15 =0 -25 (0.375) | +6 =0 -34 (0.150) | +35 =0 -5 (0.875) | **+34 =0 -6 (0.850)** |
| AlphaBeta d=5 (eg=8) | +0 =4 -36 (0.050) | +0 =7 -33 (0.087) | +2 =0 -38 (0.050) | **+19 =0 -21 (0.475)** |

*(Note: v2 and v3 were benchmarked against the upgraded PVS + edge-stability AlphaBeta engine.)*

---

## 8. Interactive Browser UI (`demo.py`, `reversi/demo.html`)

- Neo-Brutalist dark layout with a classic Othello green board, explicit **Black / White** disc counters, algebraic move log, live win-probability meter + SVG momentum sparkline, hover flip preview (`+N` capture counter + highlighted capture targets), 3D cascading disc-flip animations, optional Web Audio click SFX, and an **AI Vision** toggle that overlays ReversiNet's live move probabilities directly onto the board.

---

## 9. Reproduce End-to-End

```bash
cd /Users/wealthnomics/Downloads/gamechess/reversi

# 1. Generate initial depth-7 / 12-ply exact endgame dataset
python3 prep.py --out data --samples 400000 --val 15000 --depth 7 --endgame 12

# 2. Train base model
python3 train.py --name reversi-1m-v2 --positions 2000000 --batch 1024

# 3. Run DAgger round (self-play + vs AlphaBeta d=4/5, labeled at depth=7/eg=12)
python3 dagger.py weights/reversi-1m-v2 --out data/dagger.npz --selfplay 2000 --vs-ab 1200 --max-positions 160000 --depth 7 --endgame 12

# 4. Fine-tune with DAgger + Per-Move Q-Value supervision
python3 train.py --name reversi-1m-v3 --train-files data/train.npz data/dagger.npz --resume weights/reversi-1m-v2 --positions 1536000 --batch 1024 --muon-lr 0.012 --adam-lr 2e-3 --q-weight 0.5

# 5. Benchmark & play in browser
python3 play.py weights/reversi-1m-v3 --games 40 --depths 1 2 3 4 5
python3 demo.py weights/reversi-1m-v3 --port 8088
```
