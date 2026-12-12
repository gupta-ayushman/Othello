/*
 * Fast bitboard Reversi / Othello PVS Alpha-Beta teacher engine & multithreaded data generator.
 *
 * Upgraded with:
 *   - Principal Variation Search (PVS / Negascout)
 *   - Larger per-thread Transposition Table (256K entries)
 *   - Corner-anchored edge stability + dynamic X/C-square + mobility + frontier + parity eval
 *   - Exact endgame solver with fast move ordering
 *
 * Build CLI generator:
 *   clang -O3 -march=native -pthread teacher.c -o teacher -lm
 * Build shared library (for play.py evaluation):
 *   clang -O3 -march=native -DBUILD_SHARED -shared -fPIC teacher.c -o libteacher.dylib -lm
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

#define NOT_A_FILE 0xFEFEFEFEFEFEFEFEULL
#define NOT_H_FILE 0x7F7F7F7F7F7F7F7FULL

#define INIT_BLACK ((1ULL << 28) | (1ULL << 35))
#define INIT_WHITE ((1ULL << 27) | (1ULL << 36))

#define INF 1000000
#define TT_BITS 18
#define TT_SIZE (1 << TT_BITS)
#define TT_MASK (TT_SIZE - 1)

enum { TT_EXACT = 0, TT_LOWER = 1, TT_UPPER = 2 };

typedef struct {
    uint64_t own;
    uint64_t opp;
    int32_t score;
    int8_t depth;
    uint8_t flag;
    int8_t best_sq;
} TTEntry;

typedef struct {
    TTEntry tt[TT_SIZE];
    uint64_t rng_state;
} SearchCtx;

static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static inline uint64_t hash_pos(uint64_t own, uint64_t opp) {
    uint64_t h = own * 0x9E3779B97F4A7C15ULL ^ (opp * 0xBF58476D1CE4E5B9ULL);
    h ^= h >> 30;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 31;
    return h;
}

static inline uint64_t legal_moves(uint64_t own, uint64_t opp) {
    uint64_t empty = ~(own | opp);
    uint64_t moves = 0, t;

    uint64_t m = opp & NOT_A_FILE;
    t = (own << 1) & m;
    t |= (t << 1) & m; t |= (t << 1) & m; t |= (t << 1) & m; t |= (t << 1) & m; t |= (t << 1) & m;
    moves |= (t << 1) & NOT_A_FILE & empty;

    m = opp & NOT_H_FILE;
    t = (own >> 1) & m;
    t |= (t >> 1) & m; t |= (t >> 1) & m; t |= (t >> 1) & m; t |= (t >> 1) & m; t |= (t >> 1) & m;
    moves |= (t >> 1) & NOT_H_FILE & empty;

    t = (own << 8) & opp;
    t |= (t << 8) & opp; t |= (t << 8) & opp; t |= (t << 8) & opp; t |= (t << 8) & opp; t |= (t << 8) & opp;
    moves |= (t << 8) & empty;

    t = (own >> 8) & opp;
    t |= (t >> 8) & opp; t |= (t >> 8) & opp; t |= (t >> 8) & opp; t |= (t >> 8) & opp; t |= (t >> 8) & opp;
    moves |= (t >> 8) & empty;

    m = opp & NOT_A_FILE;
    t = (own << 9) & m;
    t |= (t << 9) & m; t |= (t << 9) & m; t |= (t << 9) & m; t |= (t << 9) & m; t |= (t << 9) & m;
    moves |= (t << 9) & NOT_A_FILE & empty;

    m = opp & NOT_H_FILE;
    t = (own << 7) & m;
    t |= (t << 7) & m; t |= (t << 7) & m; t |= (t << 7) & m; t |= (t << 7) & m; t |= (t << 7) & m;
    moves |= (t << 7) & NOT_H_FILE & empty;

    m = opp & NOT_A_FILE;
    t = (own >> 7) & m;
    t |= (t >> 7) & m; t |= (t >> 7) & m; t |= (t >> 7) & m; t |= (t >> 7) & m; t |= (t >> 7) & m;
    moves |= (t >> 7) & NOT_A_FILE & empty;

    m = opp & NOT_H_FILE;
    t = (own >> 9) & m;
    t |= (t >> 9) & m; t |= (t >> 9) & m; t |= (t >> 9) & m; t |= (t >> 9) & m; t |= (t >> 9) & m;
    moves |= (t >> 9) & NOT_H_FILE & empty;

    return moves;
}

static inline uint64_t calc_flips(uint64_t own, uint64_t opp, int sq) {
    uint64_t bit = 1ULL << sq;
    uint64_t flipped = 0, t, m;

    m = opp & NOT_A_FILE;
    t = (bit << 1) & m;
    t |= (t << 1) & m; t |= (t << 1) & m; t |= (t << 1) & m; t |= (t << 1) & m; t |= (t << 1) & m;
    if ((t << 1) & NOT_A_FILE & own) flipped |= t;

    m = opp & NOT_H_FILE;
    t = (bit >> 1) & m;
    t |= (t >> 1) & m; t |= (t >> 1) & m; t |= (t >> 1) & m; t |= (t >> 1) & m; t |= (t >> 1) & m;
    if ((t >> 1) & NOT_H_FILE & own) flipped |= t;

    t = (bit << 8) & opp;
    t |= (t << 8) & opp; t |= (t << 8) & opp; t |= (t << 8) & opp; t |= (t << 8) & opp; t |= (t << 8) & opp;
    if ((t << 8) & own) flipped |= t;

    t = (bit >> 8) & opp;
    t |= (t >> 8) & opp; t |= (t >> 8) & opp; t |= (t >> 8) & opp; t |= (t >> 8) & opp; t |= (t >> 8) & opp;
    if ((t >> 8) & own) flipped |= t;

    m = opp & NOT_A_FILE;
    t = (bit << 9) & m;
    t |= (t << 9) & m; t |= (t << 9) & m; t |= (t << 9) & m; t |= (t << 9) & m; t |= (t << 9) & m;
    if ((t << 9) & NOT_A_FILE & own) flipped |= t;

    m = opp & NOT_H_FILE;
    t = (bit << 7) & m;
    t |= (t << 7) & m; t |= (t << 7) & m; t |= (t << 7) & m; t |= (t << 7) & m; t |= (t << 7) & m;
    if ((t << 7) & NOT_H_FILE & own) flipped |= t;

    m = opp & NOT_A_FILE;
    t = (bit >> 7) & m;
    t |= (t >> 7) & m; t |= (t >> 7) & m; t |= (t >> 7) & m; t |= (t >> 7) & m; t |= (t >> 7) & m;
    if ((t >> 7) & NOT_A_FILE & own) flipped |= t;

    m = opp & NOT_H_FILE;
    t = (bit >> 9) & m;
    t |= (t >> 9) & m; t |= (t >> 9) & m; t |= (t >> 9) & m; t |= (t >> 9) & m; t |= (t >> 9) & m;
    if ((t >> 9) & NOT_H_FILE & own) flipped |= t;

    return flipped;
}

static const int8_t MOVE_ORDER_WEIGHT[64] = {
    120, -25,  20,   5,   5,  20, -25, 120,
    -25, -45,  -5,  -5,  -5,  -5, -45, -25,
     20,  -5,  15,   3,   3,  15,  -5,  20,
      5,  -5,   3,   3,   3,   3,  -5,   5,
      5,  -5,   3,   3,   3,   3,  -5,   5,
     20,  -5,  15,   3,   3,  15,  -5,  20,
    -25, -45,  -5,  -5,  -5,  -5, -45, -25,
    120, -25,  20,   5,   5,  20, -25, 120,
};

static inline uint64_t frontier_discs(uint64_t discs, uint64_t empty) {
    uint64_t adj = ((empty & NOT_H_FILE) << 1) | ((empty & NOT_A_FILE) >> 1) |
                   (empty << 8) | (empty >> 8) |
                   ((empty & NOT_H_FILE) << 9) | ((empty & NOT_A_FILE) << 7) |
                   ((empty & NOT_H_FILE) >> 7) | ((empty & NOT_A_FILE) >> 9);
    return discs & adj;
}

/* Count corner-anchored stable discs along the 4 edges (guaranteed unflippable). */
static inline int edge_stable_count(uint64_t discs) {
    uint64_t stable = 0;
    // Bottom edge (0..7)
    if (discs & (1ULL << 0)) {
        for (int sq = 0; sq < 8 && (discs & (1ULL << sq)); sq++) stable |= (1ULL << sq);
        for (int sq = 0; sq < 64 && (discs & (1ULL << sq)); sq += 8) stable |= (1ULL << sq);
    }
    if (discs & (1ULL << 7)) {
        for (int sq = 7; sq >= 0 && (discs & (1ULL << sq)); sq--) stable |= (1ULL << sq);
        for (int sq = 7; sq < 64 && (discs & (1ULL << sq)); sq += 8) stable |= (1ULL << sq);
    }
    if (discs & (1ULL << 56)) {
        for (int sq = 56; sq < 64 && (discs & (1ULL << sq)); sq++) stable |= (1ULL << sq);
        for (int sq = 56; sq >= 0 && (discs & (1ULL << sq)); sq -= 8) stable |= (1ULL << sq);
    }
    if (discs & (1ULL << 63)) {
        for (int sq = 63; sq >= 56 && (discs & (1ULL << sq)); sq--) stable |= (1ULL << sq);
        for (int sq = 63; sq >= 0 && (discs & (1ULL << sq)); sq -= 8) stable |= (1ULL << sq);
    }
    return __builtin_popcountll(stable);
}

static inline int eval_board(uint64_t own, uint64_t opp) {
    uint64_t empty = ~(own | opp);
    int n_empty = __builtin_popcountll(empty);
    int my_discs = __builtin_popcountll(own);
    int opp_discs = __builtin_popcountll(opp);

    if (n_empty == 0) {
        return (my_discs - opp_discs) * 100;
    }

    uint64_t my_moves = legal_moves(own, opp);
    uint64_t opp_moves = legal_moves(opp, own);
    if (my_moves == 0 && opp_moves == 0) {
        return (my_discs - opp_discs) * 100;
    }

    int score = 0;

    // 1. Corners + corner-anchored stable edge discs
    const uint64_t CORNERS = 0x8100000000000081ULL;
    score += 200 * (__builtin_popcountll(own & CORNERS) - __builtin_popcountll(opp & CORNERS));
    if ((own | opp) & CORNERS) {
        score += 42 * (edge_stable_count(own) - edge_stable_count(opp));
    }

    // 2. Dynamic X-squares and C-squares
    static const int corner_sq[4] = {0, 7, 56, 63};
    static const int x_sq[4] = {9, 14, 49, 54};
    static const int c_sq[4][2] = {{1, 8}, {6, 15}, {48, 57}, {55, 62}};
    for (int i = 0; i < 4; i++) {
        uint64_t cbit = 1ULL << corner_sq[i];
        uint64_t xbit = 1ULL << x_sq[i];
        uint64_t c1 = 1ULL << c_sq[i][0];
        uint64_t c2 = 1ULL << c_sq[i][1];
        if (empty & cbit) {
            if (own & xbit) score -= 95;
            if (opp & xbit) score += 95;
            if (own & c1) score -= 45;
            if (opp & c1) score += 45;
            if (own & c2) score -= 45;
            if (opp & c2) score += 45;
        } else if (own & cbit) {
            if (own & xbit) score += 18;
        } else {
            if (opp & xbit) score -= 18;
        }
    }

    // 3. Good edges (non-corner, non-C)
    const uint64_t GOOD_EDGES = 0x3C0000000000003CULL | 0x0000818181810000ULL;
    score += 14 * (__builtin_popcountll(own & GOOD_EDGES) - __builtin_popcountll(opp & GOOD_EDGES));

    // 4. Mobility (crucial in opening/midgame)
    int my_mob = __builtin_popcountll(my_moves);
    int opp_mob = __builtin_popcountll(opp_moves);
    int mob_w = (n_empty > 24) ? 32 : (n_empty > 12 ? 22 : 12);
    score += mob_w * (my_mob - opp_mob);

    // 5. Frontier discs (fewer frontier discs = more potential mobility)
    int my_front = __builtin_popcountll(frontier_discs(own, empty));
    int opp_front = __builtin_popcountll(frontier_discs(opp, empty));
    score -= 11 * (my_front - opp_front);

    // 6. Disc count (avoid greed early, value late)
    if (n_empty < 16) {
        score += 14 * (my_discs - opp_discs);
    } else if (n_empty > 34) {
        score -= 3 * (my_discs - opp_discs);
    }

    // 7. Parity
    if (n_empty & 1) score += 12;
    else score -= 12;

    return score;
}

static int pvs(SearchCtx *ctx, uint64_t own, uint64_t opp, int depth, int alpha, int beta, int passed) {
    uint64_t empty = ~(own | opp);
    int n_empty = __builtin_popcountll(empty);
    if (n_empty == 0) {
        return (__builtin_popcountll(own) - __builtin_popcountll(opp)) * 100;
    }

    uint64_t moves = legal_moves(own, opp);
    if (moves == 0) {
        if (passed) {
            return (__builtin_popcountll(own) - __builtin_popcountll(opp)) * 100;
        }
        return -pvs(ctx, opp, own, depth, -beta, -alpha, 1);
    }

    if (depth <= 0) {
        return eval_board(own, opp);
    }

    int orig_alpha = alpha;
    uint64_t h = hash_pos(own, opp);
    TTEntry *te = &ctx->tt[h & TT_MASK];
    int tt_move = -1;
    if (te->own == own && te->opp == opp) {
        tt_move = te->best_sq;
        if (te->depth >= depth) {
            if (te->flag == TT_EXACT) return te->score;
            if (te->flag == TT_LOWER && te->score > alpha) alpha = te->score;
            else if (te->flag == TT_UPPER && te->score < beta) beta = te->score;
            if (alpha >= beta) return te->score;
        }
    }

    int sqs[32];
    int prio[32];
    int n = 0;
    uint64_t m = moves;
    while (m) {
        int sq = __builtin_ctzll(m);
        m &= m - 1;
        sqs[n] = sq;
        prio[n] = (sq == tt_move) ? 1000 : MOVE_ORDER_WEIGHT[sq];
        n++;
    }

    int best_score = -INF;
    int best_sq = sqs[0];
    for (int i = 0; i < n; i++) {
        int best_j = i;
        for (int j = i + 1; j < n; j++) {
            if (prio[j] > prio[best_j]) best_j = j;
        }
        int sq = sqs[best_j];
        sqs[best_j] = sqs[i]; prio[best_j] = prio[i];

        uint64_t fl = calc_flips(own, opp, sq);
        uint64_t nown = own | (1ULL << sq) | fl;
        uint64_t nopp = opp ^ fl;

        int sc;
        if (i == 0) {
            sc = -pvs(ctx, nopp, nown, depth - 1, -beta, -alpha, 0);
        } else {
            // Null-window probe (PVS)
            sc = -pvs(ctx, nopp, nown, depth - 1, -alpha - 1, -alpha, 0);
            if (sc > alpha && sc < beta) {
                sc = -pvs(ctx, nopp, nown, depth - 1, -beta, -sc, 0);
            }
        }

        if (sc > best_score) {
            best_score = sc;
            best_sq = sq;
        }
        if (sc > alpha) alpha = sc;
        if (alpha >= beta) break;
    }

    te->own = own;
    te->opp = opp;
    te->score = best_score;
    te->depth = (int8_t)depth;
    te->best_sq = (int8_t)best_sq;
    if (best_score <= orig_alpha) te->flag = TT_UPPER;
    else if (best_score >= beta) te->flag = TT_LOWER;
    else te->flag = TT_EXACT;

    return best_score;
}

static void score_all_moves(SearchCtx *ctx, uint64_t own, uint64_t opp, int depth, int endgame_depth,
                            int *out_sqs, int *out_scores, int *out_n) {
    int n_empty = __builtin_popcountll(~(own | opp));
    int d = (n_empty <= endgame_depth) ? n_empty : depth;
    uint64_t m = legal_moves(own, opp);
    int n = 0;
    while (m) {
        int sq = __builtin_ctzll(m);
        m &= m - 1;
        uint64_t fl = calc_flips(own, opp, sq);
        uint64_t nown = own | (1ULL << sq) | fl;
        uint64_t nopp = opp ^ fl;
        // Shallow warmup to seed TT move ordering when searching deep
        if (d >= 7) {
            pvs(ctx, nopp, nown, d - 3, -INF, INF, 0);
        }
        int sc = -pvs(ctx, nopp, nown, d - 1, -INF, INF, 0);
        out_sqs[n] = sq;
        out_scores[n] = sc;
        n++;
    }
    *out_n = n;
}

/* Exported C API for Python ctypes (used by play.py) */
int best_move_ab(uint64_t own, uint64_t opp, int depth, int endgame_depth) {
    SearchCtx *ctx = (SearchCtx *)calloc(1, sizeof(SearchCtx));
    int sqs[32], scores[32], n = 0;
    score_all_moves(ctx, own, opp, depth, endgame_depth, sqs, scores, &n);
    free(ctx);
    if (n == 0) return -1;
    int best_i = 0;
    for (int i = 1; i < n; i++) {
        if (scores[i] > scores[best_i]) best_i = i;
    }
    return sqs[best_i];
}

int eval_position_ab(uint64_t own, uint64_t opp, int depth, int endgame_depth) {
    SearchCtx *ctx = (SearchCtx *)calloc(1, sizeof(SearchCtx));
    int n_empty = __builtin_popcountll(~(own | opp));
    int d = (n_empty <= endgame_depth) ? n_empty : depth;
    int sc = pvs(ctx, own, opp, d, -INF, INF, 0);
    free(ctx);
    return sc;
}

/* Binary sample record written to disk */
#pragma pack(push, 1)
typedef struct {
    uint64_t own;
    uint64_t opp;
    uint8_t n_moves;
    uint8_t sqs[32];
    int16_t scores[32];
} Sample;
#pragma pack(pop)

static inline int clamp_i16(int v) {
    if (v > 32000) return 32000;
    if (v < -32000) return -32000;
    return v;
}

typedef struct {
    const uint64_t *owns;
    const uint64_t *opps;
    Sample *out;
    int start;
    int end;
    int depth;
    int endgame_depth;
} LabelArgs;

static void *label_worker(void *arg) {
    LabelArgs *la = (LabelArgs *)arg;
    SearchCtx *ctx = (SearchCtx *)calloc(1, sizeof(SearchCtx));
    for (int i = la->start; i < la->end; i++) {
        uint64_t own = la->owns[i];
        uint64_t opp = la->opps[i];
        int sqs[32], scores[32], n = 0;
        score_all_moves(ctx, own, opp, la->depth, la->endgame_depth, sqs, scores, &n);
        Sample *s = &la->out[i];
        s->own = own;
        s->opp = opp;
        s->n_moves = (uint8_t)n;
        for (int k = 0; k < n; k++) {
            s->sqs[k] = (uint8_t)sqs[k];
            s->scores[k] = (int16_t)clamp_i16(scores[k]);
        }
    }
    free(ctx);
    return NULL;
}

/* Exported multithreaded batch labeler for DAgger (called via ctypes) */
void label_positions(const uint64_t *owns, const uint64_t *opps, int n,
                     int depth, int endgame_depth, int threads, Sample *out) {
    if (threads < 1) threads = 1;
    if (threads > n) threads = n;
    pthread_t *ths = (pthread_t *)malloc(sizeof(pthread_t) * threads);
    LabelArgs *args = (LabelArgs *)malloc(sizeof(LabelArgs) * threads);
    int chunk = (n + threads - 1) / threads;
    int launched = 0;
    for (int t = 0; t < threads; t++) {
        int s = t * chunk;
        int e = s + chunk;
        if (e > n) e = n;
        if (s >= e) break;
        args[t].owns = owns;
        args[t].opps = opps;
        args[t].out = out;
        args[t].start = s;
        args[t].end = e;
        args[t].depth = depth;
        args[t].endgame_depth = endgame_depth;
        pthread_create(&ths[t], NULL, label_worker, &args[t]);
        launched++;
    }
    for (int t = 0; t < launched; t++) {
        pthread_join(ths[t], NULL);
    }
    free(ths);
    free(args);
}

typedef struct {
    int tid;
    int target_samples;
    int depth;
    int endgame_depth;
    double temp;
    double eps;
    uint64_t seed;
    Sample *buf;
    int count;
} WorkerArgs;

static void *worker_fn(void *arg) {
    WorkerArgs *w = (WorkerArgs *)arg;
    SearchCtx *ctx = (SearchCtx *)calloc(1, sizeof(SearchCtx));
    ctx->rng_state = w->seed ? w->seed : 123456789ULL;
    w->count = 0;

    while (w->count < w->target_samples) {
        uint64_t own = INIT_BLACK;
        uint64_t opp = INIT_WHITE;
        int rand_plies = 2 + (int)(xorshift64(&ctx->rng_state) % 9); // 2..10 random opening moves
        int ply = 0;

        while (1) {
            uint64_t moves = legal_moves(own, opp);
            if (moves == 0) {
                if (legal_moves(opp, own) == 0) break;
                uint64_t tmp = own; own = opp; opp = tmp;
                continue;
            }

            int sqs[32], scores[32], n = 0;
            int chosen = -1;

            if (ply < rand_plies) {
                uint64_t m = moves;
                while (m) {
                    sqs[n++] = __builtin_ctzll(m);
                    m &= m - 1;
                }
                chosen = sqs[xorshift64(&ctx->rng_state) % n];
            } else {
                int n_legal = __builtin_popcountll(moves);
                if (n_legal == 1) {
                    chosen = __builtin_ctzll(moves);
                } else {
                    score_all_moves(ctx, own, opp, w->depth, w->endgame_depth, sqs, scores, &n);
                    if (w->count < w->target_samples) {
                        Sample *s = &w->buf[w->count++];
                        s->own = own;
                        s->opp = opp;
                        s->n_moves = (uint8_t)n;
                        for (int i = 0; i < n; i++) {
                            s->sqs[i] = (uint8_t)sqs[i];
                            s->scores[i] = (int16_t)clamp_i16(scores[i]);
                        }
                    }
                    double u = (double)(xorshift64(&ctx->rng_state) >> 11) * (1.0 / 9007199254740992.0);
                    if (u < w->eps) {
                        chosen = sqs[xorshift64(&ctx->rng_state) % n];
                    } else {
                        int best_sc = scores[0];
                        for (int i = 1; i < n; i++) if (scores[i] > best_sc) best_sc = scores[i];
                        double probs[32], sum = 0.0;
                        for (int i = 0; i < n; i++) {
                            double z = (scores[i] - best_sc) / w->temp;
                            probs[i] = (z < -30.0) ? 0.0 : exp(z);
                            sum += probs[i];
                        }
                        double r = ((double)(xorshift64(&ctx->rng_state) >> 11) * (1.0 / 9007199254740992.0)) * sum;
                        double acc = 0.0;
                        chosen = sqs[n - 1];
                        for (int i = 0; i < n; i++) {
                            acc += probs[i];
                            if (r <= acc) { chosen = sqs[i]; break; }
                        }
                    }
                }
            }

            uint64_t fl = calc_flips(own, opp, chosen);
            uint64_t nown = own | (1ULL << chosen) | fl;
            uint64_t nopp = opp ^ fl;
            own = nopp;
            opp = nown;
            ply++;
        }
    }

    free(ctx);
    return NULL;
}

#ifndef BUILD_SHARED
int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <out.bin> <num_samples> [depth=7] [endgame=12] [threads=9] [seed=42]\n", argv[0]);
        return 1;
    }
    const char *out_path = argv[1];
    int total = atoi(argv[2]);
    int depth = (argc > 3) ? atoi(argv[3]) : 7;
    int endgame = (argc > 4) ? atoi(argv[4]) : 12;
    int threads = (argc > 5) ? atoi(argv[5]) : 9;
    uint64_t seed = (argc > 6) ? strtoull(argv[6], NULL, 10) : 42ULL;

    pthread_t *ths = (pthread_t *)malloc(sizeof(pthread_t) * threads);
    WorkerArgs *args = (WorkerArgs *)malloc(sizeof(WorkerArgs) * threads);

    int per_t = (total + threads - 1) / threads;
    for (int i = 0; i < threads; i++) {
        args[i].tid = i;
        args[i].target_samples = per_t;
        args[i].depth = depth;
        args[i].endgame_depth = endgame;
        args[i].temp = 75.0;
        args[i].eps = 0.14;
        args[i].seed = seed * 6364136223846793005ULL + (uint64_t)(i + 1) * 1442695040888963407ULL;
        args[i].buf = (Sample *)malloc(sizeof(Sample) * per_t);
        pthread_create(&ths[i], NULL, worker_fn, &args[i]);
    }

    FILE *fp = fopen(out_path, "wb");
    if (!fp) { perror("fopen"); return 1; }

    int written = 0;
    for (int i = 0; i < threads; i++) {
        pthread_join(ths[i], NULL);
        int to_write = args[i].count;
        if (written + to_write > total) to_write = total - written;
        if (to_write > 0) {
            fwrite(args[i].buf, sizeof(Sample), to_write, fp);
            written += to_write;
        }
        free(args[i].buf);
    }
    fclose(fp);
    free(ths);
    free(args);
    printf("generated %d samples (depth=%d, endgame=%d, threads=%d) -> %s\n",
           written, depth, endgame, threads, out_path);
    return 0;
}
#endif
