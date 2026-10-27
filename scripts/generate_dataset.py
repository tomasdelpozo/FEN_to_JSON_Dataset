"""Stream real PGN games into deterministic, globally unique position datasets."""
import hashlib
import json
import logging
import platform
import random
import sys
import time
from collections import Counter
from contextlib import ExitStack
import chess
import chess.pgn
from common import ROOT, SPLITS, config, game_split, open_pgn, raw_path, sha256, write_json
from fen_to_json import fen_to_json


def rejection_reason(game):
    h = game.headers
    if game.errors:
        return "parsing_errors"
    if h.get("Variant", "Standard") != "Standard":
        return "unsupported_variant"
    if any(h.get(f"{color}Title", "").upper() == "BOT" or f"{color}AILevel" in h
           or h.get(color, "").lower() in ("", "?", "anonymous", "lichess ai", "stockfish")
           for color in ("White", "Black")):
        return "nonhuman_or_unknown"
    if not h.get("Event", "").startswith("Rated "):
        return "not_rated_human_archive_game"
    if h.get("Result") not in ("1-0", "0-1", "1/2-1/2"):
        return "unfinished"
    if h.get("Termination") not in ("Normal", "Time forfeit"):
        return "abnormal_termination"
    if not h.get("Site", "").startswith("https://lichess.org/"):
        return "missing_game_identity"
    try:
        board = game.board()
        if type(board) is not chess.Board or board.chess960 or not board.is_valid():
            return "invalid_initial_board"
        # Restrict to the conventional start, so promotion history is fully known.
        if board.fen(en_passant="fen") != chess.STARTING_FEN:
            return "nonstandard_start"
    except ValueError:
        return "invalid_initial_board"
    return None


def replay(game):
    """Validate the complete game before releasing any of its positions."""
    board = game.board()
    positions = []
    promotions = 0
    for ply, move in enumerate(game.mainline_moves(), 1):
        if not board.is_legal(move):
            raise ValueError(f"Illegal move at ply {ply}")
        promotions += int(move.promotion is not None)
        board.push(move)
        if not board.is_valid():
            raise ValueError(f"Invalid board at ply {ply}")
        positions.append({
            "fen": board.fen(en_passant="fen"), "ply": ply,
            "promotions_so_far": promotions,
            "promoted_piece_present": bool(board.promoted),
            "promotion_move": bool(move.promotion),
        })
    return positions


def select_positions(positions, split, rng, cfg):
    """Random spaced sample; train/validation additionally prioritize terminal/history cases."""
    if not positions:
        return []
    order = list(range(len(positions)))
    rng.shuffle(order)
    preferred = []
    if split != "test":
        # Final recorded positions include resignation/time losses as well as mates.
        preferred = [len(positions) - 1]
        promotions = [i for i, p in enumerate(positions) if p["promotion_move"]]
        rng.shuffle(promotions)
        preferred += promotions[:1]
    selected = []
    for i in preferred + order:
        if all(abs(i - j) >= cfg["minimum_ply_gap"] for j in selected):
            selected.append(i)
            if len(selected) == cfg["max_positions_per_game"]:
                break
    return [positions[i] for i in sorted(selected)]


def main():
    started = time.perf_counter()
    cfg = config()
    path = raw_path(cfg)
    if not path.exists() or sha256(path) != cfg["source_sha256"]:
        raise ValueError("Missing/unverified archive. Run scripts/download_games.py first.")
    output = ROOT / "data/processed"
    reports = ROOT / "reports"
    output.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    # Invalidate previous validation status before any new generation attempt.
    write_json(reports / "validation_summary.json", {"status": "NOT_RUN"})
    (reports / "validation_report.txt").write_text("NOT_RUN: dataset generation started; rerun complete validation.\n", encoding="utf-8")
    targets = {s: cfg[f"{s}_size"] for s in SPLITS}
    counts = Counter({s: 0 for s in SPLITS})
    rejected = Counter()
    seen_fens, seen_games, selected_games = set(), set(), set()
    processed = duplicates = eligible = 0
    min_date, max_date = "9999", ""
    logging.basicConfig(filename=reports / "pgn_parse_errors.log", level=logging.WARNING, filemode="w")
    with ExitStack() as stack:
        files = {s: stack.enter_context((output / f"{s}.jsonl.tmp").open("w", encoding="utf-8", newline="\n")) for s in SPLITS}
        provenance = stack.enter_context((reports / "provenance.jsonl.tmp").open("w", encoding="utf-8", newline="\n"))
        pgn = stack.enter_context(open_pgn(path))
        while game := chess.pgn.read_game(pgn):
            processed += 1
            game_id = game.headers.get("Site", "")
            # Assignment is fixed from the source ID before any move extraction.
            split = game_split(game_id, cfg)
            reason = rejection_reason(game)
            if reason:
                rejected[reason] += 1
                continue
            if game_id in seen_games:
                rejected["duplicate_game"] += 1
                continue
            seen_games.add(game_id)
            if counts[split] >= targets[split]:
                rejected["partition_already_full"] += 1
                continue
            try:
                positions = replay(game)
            except ValueError:
                rejected["illegal_sequence"] += 1
                continue
            if not positions:
                rejected["no_moves"] += 1
                continue
            eligible += 1
            digest = hashlib.sha256(f'{cfg["random_seed"]}:sample:{game_id}'.encode()).digest()
            rng = random.Random(int.from_bytes(digest, "big"))
            for position in select_positions(positions, split, rng, cfg):
                fen = position["fen"]
                if fen in seen_fens:
                    duplicates += 1
                    continue
                if counts[split] == targets[split]:
                    break
                example = {"fen": fen, "json": fen_to_json(fen)}
                files[split].write(json.dumps(example, separators=(",", ":")) + "\n")
                counts[split] += 1
                seen_fens.add(fen)
                selected_games.add(game_id)
                date = game.headers.get("UTCDate", "unknown")
                min_date, max_date = min(min_date, date), max(max_date, date)
                record = {"split": split, "line": counts[split], "game_id": game_id,
                          "source_game_index": processed, "utc_date": date,
                          "fen_sha256": hashlib.sha256(fen.encode()).hexdigest(), **position}
                # FEN itself is only required in the dataset; hash binds this sidecar.
                del record["fen"]
                provenance.write(json.dumps(record, separators=(",", ":")) + "\n")
            if processed % 500 == 0:
                print(f"Games {processed:,}; examples {sum(counts.values()):,}; {dict(counts)}", flush=True)
            if all(counts[s] == targets[s] for s in SPLITS):
                break
    if dict(counts) != targets:
        raise RuntimeError(f"Source exhausted: {dict(counts)}; required {targets}. Temporary files are incomplete.")
    for split in SPLITS:
        (output / f"{split}.jsonl.tmp").replace(output / f"{split}.jsonl")
    (reports / "provenance.jsonl.tmp").replace(reports / "provenance.jsonl")
    manifest = {
        "status": "GENERATION_COMPLETE", "validation_report": "reports/validation_summary.json", "config": cfg,
        "source_sha256": sha256(path), "config_sha256": sha256(ROOT / "config.json"),
        "source_games_processed": processed, "source_games_eligible_replayed": eligible,
        "source_games_selected": len(selected_games), "skip_reasons": dict(rejected),
        "invalid_games_skipped": sum(rejected[k] for k in ("parsing_errors", "invalid_initial_board", "illegal_sequence")),
        "duplicate_positions_rejected": duplicates, "examples_per_split": dict(counts),
        "selected_game_utc_date_range": [min_date, max_date],
        "seconds": round(time.perf_counter() - started, 3),
        "python": platform.python_version(), "chess": chess.__version__,
        "files_sha256": {s: sha256(output / f"{s}.jsonl") for s in SPLITS},
        "provenance_sha256": sha256(reports / "provenance.jsonl"),
        "code_sha256": {p.name: sha256(p) for p in sorted((ROOT / "scripts").glob("*.py"))},
    }
    write_json(reports / "generation_manifest.json", manifest)
    print(f"PASS: generated {sum(counts.values()):,} examples from {processed:,} processed games", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
