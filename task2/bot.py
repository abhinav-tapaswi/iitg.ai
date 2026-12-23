"""A compact, offline alpha-beta chess bot for the Square One tournament."""
from __future__ import annotations

import time
from typing import Dict, Optional, Tuple

import chess
import chess.polyglot

MATE = 100_000
INF = 1_000_000
VALUES = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 335,
          chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}

_deadline = 0.0
_nodes = 0
_tt: Dict[int, Tuple[int, int, int, Optional[chess.Move]]] = {}
_killers: Dict[int, Tuple[Optional[chess.Move], Optional[chess.Move]]] = {}


class _Timeout(Exception):
    pass


def _check_time() -> None:
    if time.monotonic() >= _deadline:
        raise _Timeout


def _evaluate(board: chess.Board) -> int:
    """Static score from side-to-move perspective, in approximate centipawns."""
    score = 0
    phase = 0
    for piece_type in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        phase += len(board.pieces(piece_type, chess.WHITE)) * (1 if piece_type != chess.QUEEN else 2)
        phase += len(board.pieces(piece_type, chess.BLACK)) * (1 if piece_type != chess.QUEEN else 2)
    endgame = phase <= 6

    for color in (chess.WHITE, chess.BLACK):
        sign = 1 if color == chess.WHITE else -1
        for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING):
            for sq in board.pieces(pt, color):
                f, r = chess.square_file(sq), chess.square_rank(sq)
                relr = r if color == chess.WHITE else 7 - r
                center = 7 - (abs(2 * f - 7) + abs(2 * r - 7)) // 2
                val = VALUES[pt]
                if pt == chess.PAWN:
                    val += relr * 7 + center * 2
                elif pt in (chess.KNIGHT, chess.BISHOP):
                    val += center * (5 if pt == chess.KNIGHT else 3)
                elif pt == chess.ROOK:
                    val += relr * 2
                elif pt == chess.KING:
                    val += center * (4 if endgame else -4)
                score += sign * val
        # Bishop pair and doubled/isolated pawn penalties.
        if len(board.pieces(chess.BISHOP, color)) >= 2:
            score += sign * 28
        pawns = board.pieces(chess.PAWN, color)
        for file_no in range(8):
            count = sum(1 for sq in pawns if chess.square_file(sq) == file_no)
            if count > 1:
                score -= sign * 12 * (count - 1)
            if count and not any(chess.square_file(sq) in (file_no - 1, file_no + 1) for sq in pawns):
                score -= sign * 10 * count
    # A small tempo bonus discourages passive equality when a useful move exists.
    score += 8 if board.turn == chess.WHITE else -8
    return score if board.turn == chess.WHITE else -score


def _order(board: chess.Board, moves, tt_move, ply: int):
    k1, k2 = _killers.get(ply, (None, None))
    def key(move):
        if move == tt_move:
            return 10_000_000
        if board.is_capture(move):
            victim = board.piece_type_at(move.to_square)
            if board.is_en_passant(move):
                victim = chess.PAWN
            attacker = board.piece_type_at(move.from_square) or chess.PAWN
            return 1_000_000 + 10 * VALUES.get(victim, 0) - VALUES[attacker]
        if move.promotion:
            return 900_000 + VALUES[move.promotion]
        if move == k1:
            return 800_000
        if move == k2:
            return 700_000
        return 0
    return sorted(moves, key=key, reverse=True)


def _quiesce(board: chess.Board, alpha: int, beta: int, ply: int) -> int:
    global _nodes
    _nodes += 1
    if (_nodes & 127) == 0:
        _check_time()
    if board.is_game_over(claim_draw=True):
        if board.is_checkmate():
            return -MATE + ply
        return 0
    in_check = board.is_check()
    stand = -INF if in_check else _evaluate(board)
    if stand >= beta:
        return beta
    if stand > alpha:
        alpha = stand
    moves = list(board.legal_moves) if in_check else list(board.generate_legal_captures())
    for move in _order(board, moves, None, ply):
        board.push(move)
        value = -_quiesce(board, -beta, -alpha, ply + 1)
        board.pop()
        if value >= beta:
            return beta
        if value > alpha:
            alpha = value
    return alpha


def _search(board: chess.Board, depth: int, alpha: int, beta: int, ply: int) -> int:
    global _nodes
    _nodes += 1
    if (_nodes & 127) == 0:
        _check_time()
    if board.is_game_over(claim_draw=True):
        if board.is_checkmate():
            return -MATE + ply
        return 0
    if depth <= 0:
        return _quiesce(board, alpha, beta, ply)

    original_alpha = alpha
    key = chess.polyglot.zobrist_hash(board)
    entry = _tt.get(key)
    tt_move = entry[3] if entry else None
    if entry and entry[0] >= depth:
        _, value, flag, _ = entry
        if flag == 0:
            return value
        if flag < 0:
            beta = min(beta, value)
        else:
            alpha = max(alpha, value)
        if alpha >= beta:
            return value

    best = -INF
    best_move = None
    for move in _order(board, list(board.legal_moves), tt_move, ply):
        board.push(move)
        value = -_search(board, depth - 1, -beta, -alpha, ply + 1)
        board.pop()
        if value > best:
            best, best_move = value, move
        if value > alpha:
            alpha = value
        if alpha >= beta:
            if not board.is_capture(move):
                old = _killers.get(ply, (None, None))
                if move != old[0]:
                    _killers[ply] = (move, old[0])
            break
    flag = 1 if best <= original_alpha else (-1 if best >= beta else 0)
    if len(_tt) > 200_000:
        _tt.clear()
    _tt[key] = (depth, best, flag, best_move)
    return best


def get_move(fen: str) -> str:
    """Return exactly one legal UCI move for a standard-chess FEN."""
    global _deadline, _nodes, _tt, _killers
    board = chess.Board(fen)
    legal = list(board.legal_moves)
    if not legal:
        raise ValueError("position has no legal move")
    # Always have a legal answer before starting the time-bounded search.
    fallback = max(legal, key=lambda m: (board.is_capture(m), m.promotion or 0))
    _deadline = time.monotonic() + 0.82
    _nodes = 0
    _tt = {}
    _killers = {}
    best_move = fallback
    for depth in range(1, 32):
        try:
            alpha, beta = -INF, INF
            candidate = best_move
            best_score = -INF
            tt_move = _tt.get(chess.polyglot.zobrist_hash(board), (0, 0, 0, None))[3]
            for move in _order(board, list(board.legal_moves), tt_move, 0):
                board.push(move)
                score = -_search(board, depth - 1, -beta, -alpha, 1)
                board.pop()
                if score > best_score:
                    best_score, candidate = score, move
                alpha = max(alpha, score)
            best_move = candidate
        except _Timeout:
            break
        if abs(best_score) >= MATE - 64:
            break
    return best_move.uci()
