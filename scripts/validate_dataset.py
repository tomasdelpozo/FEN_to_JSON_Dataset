"""Independent schema, reference-board, round-trip, leakage and source-replay audit."""
import hashlib
import json
import re
import sys
import time
from collections import Counter, defaultdict
import chess
import chess.pgn
from common import ROOT, SPLITS, config, game_split, open_pgn, raw_path, sha256, write_json

JSON_FIELDS = {"board", "turn", "castling", "en_passant", "halfmove_clock", "fullmove_number"}
SQUARES = [f"{f}{r}" for r in range(8, 0, -1) for f in "abcdefgh"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Repeated JSON key: {key}")
        result[key] = value
    return result


def loads(line):
    return json.loads(line, object_pairs_hook=no_duplicate_keys)


def json_to_fen(value):
    """Rebuild ranks by run-length encoding occupied-square JSON (no Board.fen)."""
    ranks = []
    for rank in range(8, 0, -1):
        encoded, empty = "", 0
        for file in "abcdefgh":
            piece = value["board"].get(f"{file}{rank}")
            if piece is None:
                empty += 1
            else:
                if empty:
                    encoded += str(empty)
                    empty = 0
                encoded += piece
        if empty:
            encoded += str(empty)
        ranks.append(encoded)
    return " ".join(["/".join(ranks), value["turn"], value["castling"], value["en_passant"],
                     str(value["halfmove_clock"]), str(value["fullmove_number"])])


def validate_example(example):
    require(type(example) is dict and set(example) == {"fen", "json"}, "Wrong top-level fields")
    fen, value = example["fen"], example["json"]
    require(type(fen) is str and len(fen.split()) == 6, "FEN must have six fields")
    fields = fen.split()
    require(re.fullmatch(r"0|[1-9][0-9]*", fields[4]) is not None, "Invalid halfmove clock")
    require(re.fullmatch(r"[1-9][0-9]*", fields[5]) is not None, "Invalid fullmove counter")
    board = chess.Board(fen)
    require(board.is_valid(), f"Invalid position: {board.status()}")
    require(board.fen(en_passant="fen") == fen, "Noncanonical FEN")
    require(type(value) is dict and set(value) == JSON_FIELDS, "Wrong target JSON fields")
    pieces = value["board"]
    require(type(pieces) is dict, "board must be a dictionary")
    for square, piece in pieces.items():
        require(square in SQUARES, f"Invalid square: {square}")
        require(type(piece) is str and piece in "PNBRQKpnbrqk" and len(piece) == 1, "Invalid piece symbol")
    expected = {chess.square_name(s): p.symbol() for s, p in board.piece_map().items()}
    require(pieces == expected, "Occupied squares differ from reference board")
    require(list(pieces) == [s for s in SQUARES if s in pieces], "Wrong board serialization order")
    for key, expected_value in zip(("turn", "castling", "en_passant"), fields[1:4]):
        require(type(value[key]) is str and value[key] == expected_value, f"Mismatch: {key}")
    for key, text in zip(("halfmove_clock", "fullmove_number"), fields[4:]):
        require(type(value[key]) is int and value[key] == int(text), f"Mismatch/type error: {key}")
    require(json_to_fen(value) == fen, "Independent round trip differs from FEN")
    return board


def validate_files(paths, expected_sizes):
    seen, counts, hashes = set(), {}, {}
    for split, path in paths.items():
        hashes[split] = []
        count = 0
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                try:
                    example = loads(line)
                    validate_example(example)
                    fen = example["fen"]
                    require(fen not in seen, "Duplicate FEN within/across splits")
                    seen.add(fen)
                    hashes[split].append(hashlib.sha256(fen.encode()).hexdigest())
                    count += 1
                except Exception as exc:
                    raise ValueError(f"{path.name}:{line_number}: {exc}") from exc
        require(count == expected_sizes[split], f"Wrong {split} size: {count}, expected {expected_sizes[split]}")
        counts[split] = count
    require(len(seen) == sum(expected_sizes.values()), "Incorrect unique total")
    return counts, hashes


def validate_provenance(hashes, cfg):
    by_index = defaultdict(list)
    rows_seen, assignments = set(), {}
    path = ROOT / "reports/provenance.jsonl"
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = loads(line)
            split, number, game_id = record["split"], record["line"], record["game_id"]
            require(split in SPLITS and type(number) is int and 1 <= number <= len(hashes[split]), "Invalid provenance row")
            require((split, number) not in rows_seen, "Duplicate provenance row")
            rows_seen.add((split, number))
            require(record["fen_sha256"] == hashes[split][number - 1], "Provenance hash mismatch")
            require(game_split(game_id, cfg) == split, "Incorrect game assignment")
            require(game_id not in assignments or assignments[game_id] == split, "Source game leaks across splits")
            assignments[game_id] = split
            require(type(record["source_game_index"]) is int and record["source_game_index"] > 0, "Invalid game index")
            require(type(record["ply"]) is int and record["ply"] > 0, "Invalid ply")
            require(type(record["promotions_so_far"]) is int and record["promotions_so_far"] >= 0, "Invalid promotion count")
            require(type(record["promoted_piece_present"]) is bool and type(record["promotion_move"]) is bool, "Invalid promotion flag")
            by_index[record["source_game_index"]].append(record)
    require(len(rows_seen) == sum(map(len, hashes.values())), "Missing provenance rows")
    for records in by_index.values():
        plies = sorted(r["ply"] for r in records)
        require(len(records) <= cfg["max_positions_per_game"], "Too many positions from a game")
        require(all(b - a >= cfg["minimum_ply_gap"] for a, b in zip(plies, plies[1:])), "Adjacent sample positions")
    # Verify all sidecar claims against the original source, not against the generator.
    verified = 0
    with open_pgn(raw_path(cfg)) as source:
        index = 0
        while game := chess.pgn.read_game(source):
            index += 1
            if index not in by_index:
                continue
            records = by_index[index]
            require(not game.errors, f"PGN parsing error in selected game {index}")
            require(all(r["game_id"] == game.headers["Site"] for r in records), "Source game identity mismatch")
            require(all(r["utc_date"] == game.headers["UTCDate"] for r in records), "Source date mismatch")
            require(game.headers.get("Variant", "Standard") == "Standard", "Variant in selected source")
            require(game.headers.get("Result") in ("1-0", "0-1", "1/2-1/2"), "Unfinished selected source")
            require(game.headers.get("Termination") in ("Normal", "Time forfeit"), "Abnormal selected source")
            for color in ("White", "Black"):
                require(game.headers.get(f"{color}Title", "").upper() != "BOT", "BOT in selected source")
                require(f"{color}AILevel" not in game.headers, "AI in selected source")
            board = game.board()
            require(type(board) is chess.Board and not board.chess960 and board.fen() == chess.STARTING_FEN, "Nonstandard initial board")
            wanted = {r["ply"]: r for r in records}
            promotions = 0
            for ply, move in enumerate(game.mainline_moves(), 1):
                require(board.is_legal(move), f"Illegal source move at {index}:{ply}")
                promotions += int(move.promotion is not None)
                board.push(move)
                require(board.is_valid(), "Invalid replayed position")
                if ply in wanted:
                    record = wanted.pop(ply)
                    fen_hash = hashlib.sha256(board.fen(en_passant="fen").encode()).hexdigest()
                    require(fen_hash == record["fen_sha256"], "Source replay FEN mismatch")
                    require(promotions == record["promotions_so_far"], "Promotion history mismatch")
                    require(bool(board.promoted) == record["promoted_piece_present"], "Promoted-piece history mismatch")
                    require(bool(move.promotion) == record["promotion_move"], "Promotion move mismatch")
                    verified += 1
            require(not wanted, "Source game ends before recorded ply")
            if index % 1000 < 2:
                print(f"Source audit: {verified:,} positions", flush=True)
            if verified == len(rows_seen):
                break
    require(verified == len(rows_seen), "Could not verify all source positions")
    return len(assignments), verified


def main():
    started = time.perf_counter()
    cfg = config()
    report = ROOT / "reports"
    report.mkdir(exist_ok=True)
    try:
        require(sha256(raw_path(cfg)) == cfg["source_sha256"], "Raw source checksum mismatch")
        manifest = loads((report / "generation_manifest.json").read_text(encoding="utf-8"))
        require(manifest["config_sha256"] == sha256(ROOT / "config.json"), "Config changed after generation")
        for filename, digest in manifest["code_sha256"].items():
            require(sha256(ROOT / "scripts" / filename) == digest, f"Code changed after generation: {filename}")
        paths = {s: ROOT / "data/processed" / f"{s}.jsonl" for s in SPLITS}
        counts, hashes = validate_files(paths, {s: cfg[f"{s}_size"] for s in SPLITS})
        file_hashes = {s: sha256(p) for s, p in paths.items()}
        require(file_hashes == manifest["files_sha256"], "Dataset differs from generation manifest")
        require(sha256(report / "provenance.jsonl") == manifest["provenance_sha256"], "Provenance checksum mismatch")
        games, verified = validate_provenance(hashes, cfg)
        require(games == manifest["source_games_selected"], "Selected game count mismatch")
        summary = {"status": "PASS", "examples_per_split": counts, "total_examples": sum(counts.values()),
                   "unique_fens": sum(counts.values()), "source_games_selected": games,
                   "source_positions_replayed_verified": verified, "files_sha256": file_hashes,
                   "provenance_sha256": sha256(report / "provenance.jsonl"),
                   "checks": ["strict JSON and exact schema/types", "six canonical FEN fields", "python-chess validity",
                              "piece map and serialization order", "turn/castling/en passant/counters",
                              "independent exact round trip", "global FEN uniqueness", "exact split sizes",
                              "one provenance row per example", "deterministic game separation",
                              "complete legal source-game replay", "promotion history", "source/config/output checksums"],
                   "seconds": round(time.perf_counter() - started, 3)}
        write_json(report / "validation_summary.json", summary)
        (report / "validation_report.txt").write_text(
            "PASS\n" + json.dumps(summary, indent=2) + "\n\nScope: all implemented checks passed. This is not a proof of absence of every possible software defect.\n", encoding="utf-8")
        print(f"PASS: {sum(counts.values()):,} unique examples; {games:,} disjoint source games; full source replay verified.")
    except Exception as exc:
        write_json(report / "validation_summary.json", {"status": "FAIL", "error": str(exc)})
        (report / "validation_report.txt").write_text(f"FAIL: {exc}\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
