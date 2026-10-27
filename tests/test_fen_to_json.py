import pytest
import chess
from scripts.fen_to_json import fen_to_json
from scripts.validate_dataset import json_to_fen


def test_starting_position():
    result = fen_to_json(chess.STARTING_FEN)
    assert len(result["board"]) == 32
    assert list(result["board"])[0] == "a8"
    assert list(result["board"])[-1] == "h1"
    assert result["board"]["e1"] == "K"
    assert result["turn"] == "w"
    assert result["castling"] == "KQkq"
    assert result["en_passant"] == "-"
    assert result["halfmove_clock"] == 0
    assert result["fullmove_number"] == 1
    assert json_to_fen(result) == chess.STARTING_FEN


def test_en_passant_without_legal_capture():
    board = chess.Board()
    board.push_san("e4")
    assert not board.has_legal_en_passant()
    fen = board.fen(en_passant="fen")
    result = fen_to_json(fen)
    assert result["en_passant"] == "e3"
    assert result["turn"] == "b"
    assert json_to_fen(result) == fen


@pytest.mark.parametrize("fen", ["", "8/8/8/8/8/8/8/8 w - - 0 1", chess.STARTING_FEN + " extra",
                                      chess.STARTING_FEN.replace("0 1", "0 0"),
                                      chess.STARTING_FEN.replace("0 1", "-1 1"),
                                      chess.STARTING_FEN.replace("KQkq", "qkQK"),
                                      chess.STARTING_FEN.replace("w K", "x K")])
def test_reject_invalid_or_noncanonical(fen):
    with pytest.raises(ValueError):
        fen_to_json(fen)


def test_mate_castling_and_counters():
    board = chess.Board()
    for san in ("f3", "e5", "g4", "Qh4#"):
        board.push_san(san)
    assert board.is_checkmate()
    result = fen_to_json(board.fen(en_passant="fen"))
    assert result["halfmove_clock"] == 1
    assert result["fullmove_number"] == 3
    assert json_to_fen(result) == board.fen(en_passant="fen")


def test_legal_en_passant_promotion_and_stalemate():
    board = chess.Board()
    for san in ("e4", "a6", "e5", "d5"):
        board.push_san(san)
    assert board.has_legal_en_passant()
    assert fen_to_json(board.fen(en_passant="fen"))["en_passant"] == "d6"
    for fen in ("7k/P7/6K1/8/8/8/8/8 w - - 0 1", "7k/5Q2/6K1/8/8/8/8/8 b - - 4 40"):
        assert json_to_fen(fen_to_json(fen)) == fen
    board = chess.Board("7k/P7/6K1/8/8/8/8/8 w - - 0 1")
    board.push_uci("a7a8q")
    assert fen_to_json(board.fen())["board"]["a8"] == "Q"


@pytest.mark.parametrize("rights", ["KQkq", "Kq", "Qk", "KQ", "kq", "K", "Q", "k", "q", "-"])
def test_castling_combinations(rights):
    fen = f"r3k2r/8/8/8/8/8/8/R3K2R w {rights} - 17 52"
    result = fen_to_json(fen)
    assert result["castling"] == rights
    assert result["halfmove_clock"] == 17
    assert result["fullmove_number"] == 52
    assert json_to_fen(result) == fen
