"""Compute descriptive statistics from actual validated rows and replay-audited history."""
import json
import sys
from collections import Counter, defaultdict
import chess
from common import ROOT, SPLITS, config, sha256, write_json


def new_accumulator():
    return {"counts": Counter(), "piece_counts": Counter(), "fullmove_numbers": Counter(),
            "castling": Counter(), "phases": Counter()}


def finalize(acc):
    counts = acc["counts"]
    n = counts["examples"]
    pieces = acc["piece_counts"]
    return {
        **dict(counts),
        "white_to_move_percentage": round(100 * counts["white_to_move"] / n, 4),
        "black_to_move_percentage": round(100 * counts["black_to_move"] / n, 4),
        "average_number_of_pieces": round(sum(k * v for k, v in pieces.items()) / n, 4),
        "minimum_number_of_pieces": min(pieces), "maximum_number_of_pieces": max(pieces),
        "piece_count_distribution": dict(sorted(pieces.items())),
        "fullmove_number_distribution": dict(sorted(acc["fullmove_numbers"].items())),
        "castling_rights_distribution": dict(sorted(acc["castling"].items())),
        "phase_heuristic_distribution": dict(acc["phases"]),
    }


def main():
    cfg = config()
    reports = ROOT / "reports"
    validation = json.loads((reports / "validation_summary.json").read_text(encoding="utf-8"))
    if validation["status"] != "PASS":
        raise ValueError("Complete validation must pass before statistics are published")
    manifest = json.loads((reports / "generation_manifest.json").read_text(encoding="utf-8"))
    current_hashes = {s: sha256(ROOT / "data/processed" / f"{s}.jsonl") for s in SPLITS}
    if current_hashes != validation["files_sha256"] or sha256(reports / "provenance.jsonl") != validation["provenance_sha256"]:
        raise ValueError("Dataset/provenance changed after validation")
    history = {}
    source_games = {s: set() for s in SPLITS}
    with (reports / "provenance.jsonl").open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            history[record["split"], record["line"]] = record
            source_games[record["split"]].add(record["game_id"])
    total = new_accumulator()
    per_split = {}
    unique = set()
    four_field_splits = defaultdict(set)
    for split in SPLITS:
        accumulator = new_accumulator()
        with (ROOT / "data/processed" / f"{split}.jsonl").open(encoding="utf-8") as source:
            for i, line in enumerate(source, 1):
                row = json.loads(line)
                fen = row["fen"]
                unique.add(fen)
                four_field_splits[" ".join(fen.split()[:4])].add(split)
                board = chess.Board(fen)
                n_pieces = len(board.piece_map())
                record = history[split, i]
                phase = "endgame" if n_pieces <= 10 else ("opening" if board.fullmove_number <= 10 else "middlegame")
                flags = {
                    "examples": 1, "white_to_move": int(board.turn), "black_to_move": int(not board.turn),
                    "with_castling_rights": int(bool(board.castling_rights)),
                    "without_castling_rights": int(not board.castling_rights),
                    "with_en_passant_target": int(board.ep_square is not None),
                    "with_legal_en_passant_capture": int(board.has_legal_en_passant()),
                    "in_check": int(board.is_check()), "checkmate": int(board.is_checkmate()),
                    "stalemate": int(board.is_stalemate()),
                    "after_promotion_in_game_history": int(record["promotions_so_far"] > 0),
                    "with_current_promoted_piece_from_history": int(record["promoted_piece_present"]),
                    "immediately_after_promotion": int(record["promotion_move"]),
                    "five_or_fewer_pieces": int(n_pieces <= 5),
                }
                for acc in (total, accumulator):
                    acc["counts"].update(flags)
                    acc["piece_counts"][n_pieces] += 1
                    acc["fullmove_numbers"][board.fullmove_number] += 1
                    acc["castling"][fen.split()[2]] += 1
                    acc["phases"][phase] += 1
        per_split[split] = {**finalize(accumulator), "source_games_selected": len(source_games[split])}
    result = {
        "total_examples": sum(per_split[s]["examples"] for s in SPLITS), "unique_fens": len(unique),
        "examples_per_split": {s: per_split[s]["examples"] for s in SPLITS},
        "source_games_processed": manifest["source_games_processed"],
        "source_games_selected": manifest["source_games_selected"],
        "invalid_games_skipped": manifest["invalid_games_skipped"],
        "all_skip_reasons": manifest["skip_reasons"],
        "duplicate_positions_rejected": manifest["duplicate_positions_rejected"],
        "selected_game_utc_date_range": manifest["selected_game_utc_date_range"],
        "overall": finalize(total), "per_split": per_split,
        "four_field_position_keys_shared_across_splits": sum(len(v) > 1 for v in four_field_splits.values()),
        "definitions": {
            "source_games_processed": "PGN records read in archive order through quota completion, not whole archive",
            "phase_heuristic": "endgame = <=10 pieces; otherwise opening = fullmove<=10; otherwise middlegame. Descriptive heuristic, not an objective chess phase annotation.",
            "promotion": "Verified legal replay from standard starting position. Current promoted pieces use board.promoted; after-promotion history includes positions after the promoted piece was captured.",
            "test_distribution": "Random spaced per-game sample from an archive prefix, capped at eight per game, conditioned on global FEN uniqueness; no rare-category oversampling. Not an IID sample of all Lichess positions.",
            "four_field_similarity": "Same piece placement, turn, castling, en passant; clocks excluded. Shared keys are disclosed, not prohibited by exact six-field FEN deduplication."
        },
        "validation": validation,
    }
    write_json(reports / "statistics.json", result)
    print("PASS: statistics written to reports/statistics.json")
    print(json.dumps({k: result[k] for k in ("total_examples", "unique_fens", "examples_per_split", "source_games_processed", "source_games_selected")}, indent=2))
    print(json.dumps({k: result["overall"][k] for k in ("in_check", "checkmate", "stalemate", "with_en_passant_target", "with_current_promoted_piece_from_history")}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
