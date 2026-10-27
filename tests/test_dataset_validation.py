import copy
import json
import io
import pytest
import chess
import chess.pgn
from scripts.fen_to_json import fen_to_json
from scripts.validate_dataset import validate_example, validate_files, loads
from scripts.generate_dataset import rejection_reason, replay, select_positions
from scripts.common import config, game_split
import random


def example():
    return {"fen": chess.STARTING_FEN, "json": fen_to_json(chess.STARTING_FEN)}


def test_valid_example():
    validate_example(example())


@pytest.mark.parametrize("mutation", [
    lambda e: e.update(extra=True),
    lambda e: e["json"].update(extra=1),
    lambda e: e["json"].update(turn="black"),
    lambda e: e["json"].update(castling="-"),
    lambda e: e["json"].update(en_passant="e3"),
    lambda e: e["json"].update(halfmove_clock=False),
    lambda e: e["json"].update(fullmove_number="1"),
    lambda e: e["json"]["board"].update(a3="P"),
    lambda e: e["json"]["board"].pop("a8"),
    lambda e: e["json"]["board"].update(a8="x"),
    lambda e: e["json"]["board"].update(z9="P"),
    lambda e: e["json"].update(board=dict(reversed(list(e["json"]["board"].items())))),
])
def test_corruption_rejected(mutation):
    value = example()
    mutation(value)
    with pytest.raises(ValueError):
        validate_example(value)


def test_duplicate_json_keys():
    with pytest.raises(ValueError, match="Repeated JSON key"):
        loads('{"fen":"a","fen":"b"}')


def test_duplicate_fens_and_wrong_size(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    line = json.dumps(example()) + "\n"
    a.write_text(line, encoding="utf-8")
    b.write_text(line, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate FEN"):
        validate_files({"train": a, "test": b}, {"train": 1, "test": 1})
    with pytest.raises(ValueError, match="Wrong train size"):
        validate_files({"train": a}, {"train": 2})
    a.write_text(line * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate FEN"):
        validate_files({"train": a}, {"train": 2})


def test_invalid_json(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text("{broken}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="train.jsonl:1"):
        validate_files({"train": path}, {"train": 1})


def test_deterministic_game_partition_and_spacing():
    cfg = config()
    assert game_split("https://lichess.org/abcdef12", cfg) == game_split("https://lichess.org/abcdef12", cfg)
    positions = [{"ply": n + 1, "promotion_move": False} for n in range(90)]
    selected = select_positions(positions, "test", random.Random(42), cfg)
    plies = [p["ply"] for p in selected]
    assert len(plies) == cfg["max_positions_per_game"]
    assert all(b - a >= cfg["minimum_ply_gap"] for a, b in zip(plies, plies[1:]))


def test_pgn_filters_and_replay():
    game = chess.pgn.read_game(io.StringIO('[Event "Rated Blitz game"]\n[Site "https://lichess.org/example1"]\n[White "Alice"]\n[Black "Bob"]\n[Result "1-0"]\n[Termination "Normal"]\n\n1. e4 e5 2. Nf3 Nc6 1-0\n'))
    assert rejection_reason(game) is None
    assert replay(game)[0]["fen"].split()[3] == "e3"
    game.headers["WhiteTitle"] = "BOT"
    assert rejection_reason(game) == "nonhuman_or_unknown"
    del game.headers["WhiteTitle"]
    game.headers["Variant"] = "Chess960"
    assert rejection_reason(game) == "unsupported_variant"
