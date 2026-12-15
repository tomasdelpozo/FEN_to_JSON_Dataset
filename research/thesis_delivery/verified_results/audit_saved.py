"""Codex-assisted read-only archive re-evaluation. Run with the dataset Python environment."""
import argparse
import collections
import json
from pathlib import Path
import re
import sys

import chess

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
sys.path.insert(0, str(WORKSPACE / "fen_json_rag_experiment"))
from evaluation import FIELDS, parse, score


def reference(fen):
    board = chess.Board(fen)
    _, turn, castling, ep, halfmoves, move = fen.split()
    assert board.is_valid() and board.fen(en_passant="fen") == fen
    return dict(board={chess.square_name(s): p.symbol() for s, p in board.piece_map().items()},
                turn=turn, castling=castling, en_passant=ep, halfmove_clock=int(halfmoves),
                fullmove_number=int(move))


def audit_studies(history):
    files = ("nemotron_resultados_completos.json", "cribado_15/resultados_finales.json")
    audit = {}
    for filename in files:
        archive = json.loads((history / filename).read_bytes())
        records = archive.get("jobs", archive.get("results"))
        coverage = collections.Counter(row["status"] for row in records)
        counts = collections.Counter()
        for row in records:
            if row["status"] != "completed":
                continue
            data = row.get("result") or row["data"]
            ref = reference(data["fen"])
            assert ref == data["reference"]
            incomplete = data["finish_reason"] in {"limit", "time_limit", "error", "interrupted", "unknown"}
            final = data["final_response"]
            original = data["evaluation"]
            try:
                parsed = parse(final)
                valid_json = True
            except (TypeError, ValueError):
                parsed = None
                valid_json = False
            if original.get("strict_json") is not None:
                assert valid_json == original["strict_json"], (filename, row.get("id"), row["model"])
            exact = not incomplete and score(parsed, ref)["exact_match"]
            assert exact == bool(original.get("fully_correct")), (filename, row.get("id"), data["fen"])
            counts["references"] += 1
            counts["strict_exact"] += exact
            if not incomplete and isinstance(parsed, dict):
                for field in FIELDS:
                    if field in parsed:
                        original_field = original.get("fields", {}).get(field)
                        if original_field is not None:
                            assert original_field == (type(parsed[field]) is type(ref[field]) and
                                                      parsed[field] == ref[field])
                counts["strict_objects"] += 1
        audit[filename] = {"coverage": dict(coverage), **counts}
    return audit


def audit_online():
    folder = WORKSPACE / "fen_json_rag_25_pilot/online_submissions"
    prior = json.loads((folder / "online_evaluation.json").read_bytes())
    summary = {}
    for model in prior:
        key = model["key"]
        raw = (folder / f"{key}_raw.txt").read_text(encoding="utf-8")
        try:
            batch = parse(raw)
            raw_valid = True
        except ValueError:
            assert key == "chatgpt"
            batch = parse(re.sub(r"\\+\r?\n", "\n", raw).replace("&#x20;", " "))
            raw_valid = False
        results = batch["results"]
        by_id = {item["id"]: item["json"] for item in results}
        assert len(by_id) == len(results) == 20
        assert raw_valid == model["strict_as_pasted"]
        counts = collections.Counter()
        for record in model["positions"]:
            ref = reference(record["fen"])
            result = score(by_id[record["id"]], ref)
            assert record["reference"] == ref
            for metric in result:
                assert result[metric] == record[metric], (key, record["id"], metric)
            counts["positions"] += 1
            counts["strict_exact_content"] += result["exact_match"]
        summary[key] = {"raw_batch_parses": raw_valid, **counts}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", required=True, type=Path)
    args = parser.parse_args()
    report = {"strict_replay": audit_studies(args.history), "online_from_raw": audit_online()}
    (HERE / "saved_response_recheck.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

