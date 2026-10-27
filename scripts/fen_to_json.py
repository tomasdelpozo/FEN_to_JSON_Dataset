"""Reusable deterministic reference converter; no inference or piece-history guesses."""
import re
import chess

SQUARE_ORDER = [f"{file}{rank}" for rank in range(8, 0, -1) for file in "abcdefgh"]
FIELDS = ("board", "turn", "castling", "en_passant", "halfmove_clock", "fullmove_number")


def parse_fen(fen: str) -> chess.Board:
    if type(fen) is not str or len(fen.split()) != 6:
        raise ValueError("FEN must be a string containing exactly six fields")
    fields = fen.split()
    if not re.fullmatch(r"0|[1-9][0-9]*", fields[4]):
        raise ValueError("Invalid halfmove clock")
    if not re.fullmatch(r"[1-9][0-9]*", fields[5]):
        raise ValueError("Invalid fullmove number")
    board = chess.Board(fen)
    if not board.is_valid():
        raise ValueError(f"Invalid chess position: status={board.status()}")
    if board.fen(en_passant="fen") != fen:
        raise ValueError("FEN must use canonical standard notation and spacing")
    return board


def fen_to_json(fen: str) -> dict:
    board = parse_fen(fen)
    pieces = {}
    for square in SQUARE_ORDER:
        piece = board.piece_at(chess.parse_square(square))
        if piece is not None:
            pieces[square] = piece.symbol()
    return {
        "board": pieces,
        "turn": "w" if board.turn else "b",
        "castling": board.castling_xfen(),
        "en_passant": chess.square_name(board.ep_square) if board.ep_square is not None else "-",
        "halfmove_clock": board.halfmove_clock,
        "fullmove_number": board.fullmove_number,
    }
