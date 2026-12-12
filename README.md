# ReversiNet — Searchless Othello Transformer

A **0.93M-parameter** encoder-only transformer for Reversi / Othello (ported from [Pawn](https://github.com/d3xvn/pawn)) that plays in a **single forward pass per move**—no tree search, no lookahead—plus an optional **160-simulation Neural PUCT MCTS ("Boss Mode")**.

Trained from scratch on a single Apple M5 MacBook using [MLX](https://github.com/ml-explore/mlx) and a multithreaded compiled C bitboard Principal Variation Search (PVS) teacher.

![ReversiNet Browser UI](assets/demo.png)

*Interactive browser UI with classic Othello green board, live win-chance meter & momentum sparkline, hover flip preview, 3D disc flips, AI Vision policy overlay, and live Searchless / Boss (MCTS) switching.*

---

## Highlights & Results (`weights/reversi-1m-v3`, 932,683 params)

- **Searchless (1 forward pass, 8× $D_4$ TTA + Q-head blending):**
  - **40–0 (100%)** vs Random & AlphaBeta depth 3 (exact 8-ply endgame)
  - **34–6 (85.0%)** vs AlphaBeta depth 4 (exact 8-ply endgame)
  - **19–21 (47.5%)** vs AlphaBeta depth 5 (exact 8-ply endgame)
- **Boss Mode (Batched Neural MCTS-160, ~27 ms/move on Apple Silicon):**
  - **13–3 (81.2%)** vs AlphaBeta depth 4 (exact 8-ply endgame)
  - **8–8 (50.0%)** vs AlphaBeta depth 5 & **depth 6** (exact 8-ply endgame)

| Mode | Opponent | W–D–L | Score | Avg Disc Diff |
|---|---|---|---:|---:|
| **Searchless** *(0 search)* | Random | +40 =0 -0 | **1.000** | +29.8 |
| **Searchless** *(0 search)* | Greedy (max flips) | +37 =0 -3 | **0.925** | +28.4 |
| **Searchless** *(0 search)* | AlphaBeta d=1 | +39 =0 -1 | **0.975** | +35.1 |
| **Searchless** *(0 search)* | AlphaBeta d=2 | +18 =22 -0 | **0.725** | +6.3 |
| **Searchless** *(0 search)* | AlphaBeta d=3 (eg=8) | +40 =0 -0 | **1.000** | +17.1 |
| **Searchless** *(0 search)* | AlphaBeta d=4 (eg=8) | +34 =0 -6 | **0.850** | +6.4 |
| **Searchless** *(0 search)* | AlphaBeta d=5 (eg=8) | +19 =0 -21 | **0.475** | -9.4 |
| **Boss Mode** *(MCTS-160)* | AlphaBeta d=4 (eg=8) | +13 =0 -3 | **0.812** | +14.9 |
| **Boss Mode** *(MCTS-160)* | AlphaBeta d=5 (eg=8) | +8 =0 -8 | **0.500** | -2.6 |
| **Boss Mode** *(MCTS-160)* | AlphaBeta d=6 (eg=8) | +8 =0 -8 | **0.500** | -4.1 |

---

## Training & Inference Flow

```mermaid
flowchart LR
    T["C Bitboard PVS Teacher (depth 7, exact 12-ply endgame)"]
    D["Dataset: 521K Unique Boards (Soft Policy + Value + Per-Move Q)"]
    AUG["On-the-Fly 8x D4 Symmetry Augmentation"]
    TR["MLX Training (Muon on 2D Blocks + AdamW on Heads, bf16/fp32)"]
    M["ReversiNet (932,683 params)"]
    DAG["DAgger Rollouts (2,000 Self-Play + 1,200 vs AlphaBeta d=4/5)"]
    INF1["Searchless Mode: 8x D4 TTA + Q-Blend (1 Batched Pass)"]
    INF2["Boss Mode: Batched Neural PUCT MCTS-160 (~27 ms/move)"]

    T -->|"Score all legal moves"| D
    D --> AUG
    AUG --> TR
    TR --> M
    M -->|"Visited states"| DAG
    DAG -->|"Label blind spots"| T
    M --> INF1
    M --> INF2
```

---

## Model Architecture

An encoder-only transformer over the 64 board squares (always encoded canonically from the side-to-move's perspective: `0 = empty`, `1 = own`, `2 = opponent`), using **Geometric Attention Bias (GAB)** to dynamically bias attention along Othello lines, diagonals, edges, and corner structures.

```mermaid
flowchart TD
    IN["Canonical 8x8 Board Tokens (B, 64) in {0, 1, 2}"]
    EMB["Piece Embedding (3 -> 96) + Learned Square Embedding (64 x 96)"]
    CAST["Cast to bfloat16 for Transformer Trunk"]

    subgraph BLK["8x Pre-Norm Transformer Blocks (dim=96, 4 heads)"]
        N1["RMSNorm"]
        QKV["QKV Linear + QK-Norm"]
        GAB["Geometric Attention Bias (Pool 64x4 -> 32 -> Mix 16 Shared 64x64 Templates)"]
        ATTN["Scaled Dot-Product Attention + Zero-Init Proj"]
        N2["RMSNorm + SwiGLU MLP (mult=2.0) + Zero-Init Down"]
        N1 --> QKV
        N1 --> GAB
        QKV --> ATTN
        GAB --> ATTN
        ATTN --> N2
    end

    FP32["Cast to float32 + Final RMSNorm"]
    POL["Policy Head: Linear(96 -> 1) -> 64 Move Logits"]
    QHD["Per-Square Q-Head: Linear(96 -> 1) -> 64 Win-Prob Logits"]
    VAL["Value Head: MLP(96->8 -> Flatten 512->64->1) -> Win Prob"]

    IN --> EMB --> CAST --> BLK --> FP32
    FP32 --> POL
    FP32 --> QHD
    FP32 --> VAL
```

### Why These Design Choices Matter
- **Geometric Attention Bias (GAB):** Shares a bank of 16 learned `64×64` attention bias templates across all 8 layers, giving the model dynamic spatial reasoning over rows, columns, diagonals, and corner-stability patterns within a <1M parameter budget.
- **Mixed Precision (`bf16` trunk + `fp32` heads):** Keeps `float32` master weights and runs blocks in `bfloat16` for speed while keeping embeddings and output heads in `float32` so large logits retain full precision.
- **Per-Square Q-Value Head (+97 params):** Supervises *every* legal square's win probability (not just the top move), reducing blunders and boosting held-out accuracy by **+1.56%** when blended with policy logits at inference (`log_softmax(pol) + 0.3 * q_logit`).
- **8× $D_4$ Symmetry (Train + Inference):** Exploits Othello's 8-way dihedral symmetry for free 8× data augmentation during training and 8-orientation test-time averaging at inference.

For the full algorithmic write-up, ablation progression (`v1 → v2 → v3 → v4`), and teacher heuristics, see [ALGO.md](ALGO.md).

---

## Quickstart

Requires macOS on Apple Silicon (`mlx`, `numpy`) and `clang` (for compiling the C teacher/evaluator).

```bash
pip install mlx numpy
```

**Play in the browser (includes pre-trained `weights/reversi-1m-v3`):**

```bash
python3 demo.py            # http://localhost:8088
```

**Run benchmark matches against Random, Greedy & C AlphaBeta:**

```bash
python3 play.py weights/reversi-1m-v3 --games 40 --depths 1 2 3 4 5 --q-blend 0.3
```

**Reproduce training from scratch:**

```bash
# 1. Generate 400K depth-7 / 12-ply exact-endgame positions
python3 prep.py --out data --samples 400000 --val 15000 --depth 7 --endgame 12

# 2. Train base model
python3 train.py --name reversi-1m-v2 --positions 2000000 --batch 1024

# 3. Run DAgger round (self-play + vs AlphaBeta d=4/5, labeled at depth 7 / eg=12)
python3 dagger.py weights/reversi-1m-v2 --out data/dagger.npz --selfplay 2000 --vs-ab 1200 --max-positions 160000 --depth 7 --endgame 12

# 4. Fine-tune with DAgger + Per-Move Q-Value supervision
python3 train.py --name reversi-1m-v3 --train-files data/train.npz data/dagger.npz --resume weights/reversi-1m-v2 --positions 1536000 --batch 1024 --muon-lr 0.012 --adam-lr 2e-3 --q-weight 0.5
```

---

## Repository Layout

| Path | Description |
|---|---|
| `reversi/board.py` | 64-bit bitboard Reversi engine, canonical encoding, $D_4$ symmetry tables |
| `reversi/model.py` | `ReversiNet` transformer with shared-bank GAB, policy, Q-value & value heads |
| `reversi/engine.py` | Batched searchless inference with legal-move masking, 8× TTA & Q-blending |
| `reversi/mcts.py` | Batched Neural PUCT MCTS ("Boss Mode") |
| `reversi/demo.html` | Interactive modern Othello browser UI |
| `teacher.c` | Multithreaded C bitboard PVS + exact-endgame teacher & batch labeler |
| `prep.py` | Compiles `teacher.c` and builds deduplicated `.npz` datasets |
| `dagger.py` | Self-play + vs-AlphaBeta DAgger rollout collector & C batch labeler |
| `train.py` | MLX training loop (Muon + AdamW, `bf16`/`fp32`, 8× $D_4$ aug, Q-head loss) |
| `play.py` | Match evaluation harness against baselines and C AlphaBeta |
| `demo.py` | Local web server powering the browser UI |
| `weights/` | Pre-trained `reversi-1m-v3` checkpoint (~1.9 MB) |
| `ALGO.md` | Detailed technical report and full training progression |

## Acknowledgements

Architecture and training recipe adapted from [Pawn](https://github.com/d3xvn/pawn) (Deven Joshi), building on Geometric Attention Bias from [Chessformer](https://arxiv.org/abs/2605.19091) and searchless distillation from [Grandmaster-Level Chess Without Search](https://arxiv.org/abs/2402.04494).
