"""Bitboard Reversi / Othello engine and canonical board encoding.

Everything is seen from the side to move:
  0 = empty
  1 = own disc (current player)
  2 = opponent disc

Squares are indexed 0..63 where sq = row * 8 + col (row 0 = rank 1 / 'a1', row 7 = rank 8 / 'h8').
"""

import math
import numpy as np

N_PIECE = 3  # 0: empty, 1: own, 2: opponent

MASK_FULL = (1 << 64) - 1
NOT_A_FILE = 0xFEFEFEFEFEFEFEFE
NOT_H_FILE = 0x7F7F7F7F7F7F7F7F

# Initial standard Othello setup:
# d4 (row 3, col 3 = 27) = White, e4 (row 3, col 4 = 28) = Black
# d5 (row 4, col 3 = 35) = Black, e5 (row 4, col 4 = 36) = White
INIT_BLACK = (1 << 28) | (1 << 35)
INIT_WHITE = (1 << 27) | (1 << 36)


def _shift_e(x: int) -> int:
    return (x & NOT_H_FILE) << 1


def _shift_w(x: int) -> int:
    return (x & NOT_A_FILE) >> 1


def _shift_n(x: int) -> int:
    return (x << 8) & MASK_FULL


def _shift_s(x: int) -> int:
    return x >> 8


def _shift_ne(x: int) -> int:
    return ((x & NOT_H_FILE) << 9) & MASK_FULL


def _shift_nw(x: int) -> int:
    return ((x & NOT_A_FILE) << 7) & MASK_FULL


def _shift_se(x: int) -> int:
    return (x & NOT_H_FILE) >> 7


def _shift_sw(x: int) -> int:
    return (x & NOT_A_FILE) >> 9


_SHIFTS = (_shift_e, _shift_w, _shift_n, _shift_s, _shift_ne, _shift_nw, _shift_se, _shift_sw)


def legal_moves_mask(own: int, opp: int) -> int:
    """Return 64-bit mask of legal move squares for `own` against `opp`."""
    empty = ~(own | opp) & MASK_FULL
    moves = 0
    for shift in _SHIFTS:
        t = shift(own) & opp
        t |= shift(t) & opp
        t |= shift(t) & opp
        t |= shift(t) & opp
        t |= shift(t) & opp
        t |= shift(t) & opp
        moves |= shift(t) & empty
    return moves


def flips_mask(own: int, opp: int, sq: int) -> int:
    """Return 64-bit mask of opponent discs flipped by placing at `sq`."""
    bit = 1 << sq
    flipped = 0
    for shift in _SHIFTS:
        t = shift(bit) & opp
        t |= shift(t) & opp
        t |= shift(t) & opp
        t |= shift(t) & opp
        t |= shift(t) & opp
        t |= shift(t) & opp
        if shift(t) & own:
            flipped |= t
    return flipped


def apply_move(own: int, opp: int, sq: int) -> tuple[int, int]:
    """Play `sq` for `own`; returns (new_own, new_opp) from the same player's perspective."""
    f = flips_mask(own, opp, sq)
    return own | (1 << sq) | f, opp ^ f


def mask_to_squares(mask: int) -> list[int]:
    out = []
    while mask:
        lsb = mask & -mask
        out.append(lsb.bit_length() - 1)
        mask ^= lsb
    return out


def sq_to_str(sq: int) -> str:
    return f"{chr(ord('a') + (sq % 8))}{(sq // 8) + 1}"


def str_to_sq(s: str) -> int:
    return (ord(s[1]) - ord("1")) * 8 + (ord(s[0].lower()) - ord("a"))


def encode_bitboards(own: int, opp: int) -> np.ndarray:
    """Encode (own, opp) bitboards into a (64,) uint8 array: 0=empty, 1=own, 2=opp."""
    arr = np.zeros(64, dtype=np.uint8)
    m = own
    while m:
        lsb = m & -m
        arr[lsb.bit_length() - 1] = 1
        m ^= lsb
    m = opp
    while m:
        lsb = m & -m
        arr[lsb.bit_length() - 1] = 2
        m ^= lsb
    return arr


def score_to_wp(score: float, scale: float = 0.08) -> float:
    """Map evaluation score (centipawn-like or disc-diff scaled) to win probability in [0, 1]."""
    x = max(-40.0, min(40.0, scale * score))
    return 1.0 / (1.0 + math.exp(-x))


# Precomputed D4 symmetry permutation tables for 64 squares (8 symmetries)
def _build_d4_perms() -> np.ndarray:
    perms = np.zeros((8, 64), dtype=np.int32)
    for sym in range(8):
        rot = sym & 3
        flip = sym >> 2
        for r in range(8):
            for c in range(8):
                nr, nc = r, c
                if flip:
                    nc = 7 - nc
                for _ in range(rot):
                    nr, nc = nc, 7 - nr
                perms[sym, r * 8 + c] = nr * 8 + nc
    return perms


D4_PERMS = _build_d4_perms()
D4_INV_PERMS = np.argsort(D4_PERMS, axis=1).astype(np.int32)


class Board:
    """Mutable Reversi / Othello board with automatic forced-pass handling."""

    def __init__(self, black: int = INIT_BLACK, white: int = INIT_WHITE, turn: int = 0):
        # turn: 0 = Black, 1 = White
        self.black = black
        self.white = white
        self.turn = turn
        self.move_stack: list[int] = []  # -1 represents a forced pass

    def copy(self) -> "Board":
        b = Board(self.black, self.white, self.turn)
        b.move_stack = list(self.move_stack)
        return b

    @property
    def own(self) -> int:
        return self.black if self.turn == 0 else self.white

    @property
    def opp(self) -> int:
        return self.white if self.turn == 0 else self.black

    def legal_mask(self) -> int:
        return legal_moves_mask(self.own, self.opp)

    def legal_moves(self) -> list[int]:
        return mask_to_squares(self.legal_mask())

    def is_game_over(self) -> bool:
        return legal_moves_mask(self.black, self.white) == 0 and legal_moves_mask(self.white, self.black) == 0

    def push(self, sq: int) -> None:
        """Apply legal move `sq` (0..63), switching turn and auto-passing if opponent has no move."""
        if sq < 0 or sq >= 64:
            raise ValueError(f"square out of range: {sq}")
        if not (self.legal_mask() & (1 << sq)):
            raise ValueError(f"illegal move: {sq_to_str(sq)}")
        new_own, new_opp = apply_move(self.own, self.opp, sq)
        if self.turn == 0:
            self.black, self.white = new_own, new_opp
        else:
            self.white, self.black = new_own, new_opp
        self.move_stack.append(sq)
        self.turn ^= 1
        # Auto-pass if next player has no legal move but the other player does
        if self.legal_mask() == 0 and legal_moves_mask(self.opp, self.own) != 0:
            self.move_stack.append(-1)
            self.turn ^= 1

    def encode(self) -> np.ndarray:
        return encode_bitboards(self.own, self.opp)

    def counts(self) -> tuple[int, int]:
        """Returns (black_count, white_count)."""
        return self.black.bit_count(), self.white.bit_count()

    def winner(self) -> int | None:
        """Returns 0 for Black win, 1 for White win, None for draw (or game not over)."""
        if not self.is_game_over():
            return None
        b, w = self.counts()
        if b > w:
            return 0
        if w > b:
            return 1
        return None

    def to_ascii(self) -> str:
        legal = self.legal_mask()
        lines = ["  a b c d e f g h"]
        for r in range(7, -1, -1):
            row = []
            for c in range(8):
                bit = 1 << (r * 8 + c)
                if self.black & bit:
                    row.append("●")
                elif self.white & bit:
                    row.append("○")
                elif legal & bit:
                    row.append("·")
                else:
                    row.append(".")
            lines.append(f"{r + 1} {' '.join(row)}")
        b, w = self.counts()
        turn_str = "Black (●)" if self.turn == 0 else "White (○)"
        lines.append(f"Turn: {turn_str} | Black: {b}  White: {w}")
        return "\n".join(lines)
