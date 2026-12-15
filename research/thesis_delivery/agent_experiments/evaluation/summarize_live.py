"""Codex-assisted reproducible read-only scorer of the archived baseline and live traces."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

AREA = Path(__file__).resolve().parents[1]
WORK = AREA.parents[1]
sys.path[:0] = [str(AREA / "source"), str(WORK / "fen_json_rag_experiment")]
from feedback import evaluate
from run_pilot import outcomes, previous_attempts, read_cases


def read_trace(path):
    events = [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()]
    assert events[0]["event"] == "start" and events[-1]["event"] == "end"
    return events


def dec(seconds):
    m, s = divmod(round(seconds), 60)
    return f"{m}m {s:02d}s" if m else f"{s}s"


def main():
    archive = WORK / "fen_json_rag_25_pilot/resultados_modelos_locales.json"
    cases = read_cases(archive)
    raw = AREA / "raw_results"
    phases = [raw / "live_trace.jsonl", raw / "live_continuation_trace.jsonl"]
    registration, responses, unknown = previous_attempts(phases, cases)
    all_events = [read_trace(path) for path in phases]
    assert registration == sum(phase[-1]["new_generation_reservations"] for phase in all_events)
    proof = {event["id"]: event for phase in all_events for event in phase if event["event"] == "paired_result"}
    assert set(proof) == {case["position"] for case in cases}
    metrics = ("json_valid", "schema_valid", "validator_pass", "board_match", "exact_match",
               "piece_precision", "piece_recall", "piece_f1", "square_accuracy")
    rows = []
    for case in cases:
        key = case["position"]
        reference = case["request"]["reference"]
        initial_raw = case["result"]["raw_output"]
        attempts, final_raw = responses.get(key, (0, initial_raw))
        before, after = evaluate(initial_raw, reference), evaluate(final_raw, reference)
        saved = proof[key]
        assert saved["initial"] == before and saved["final"] == after
        assert saved["correction_attempts"] == attempts
        labels = outcomes(before, after)
        assert labels == saved["outcomes"]
        if before["json_valid"] and not after["json_valid"]:
            labels.append("degraded_json")
        if before["piece_f1"] is not None and after["piece_f1"] is None:
            labels.append("lost_board_evaluability")
        rows.append({
            "case": key, "validation_id": case["request"]["validation_id"], "fen": case["request"]["fen"],
            "completed_attempts": attempts, "stop": saved["stop"],
            "outcomes": labels, "initial": before, "final": after,
        })
    reports = {}
    for stage in ("initial", "final"):
        reports[stage] = {}
        for metric in metrics:
            values = [row[stage][metric] for row in rows if row[stage][metric] is not None]
            reports[stage][metric] = {
                "n": len(values), "mean": mean(values) if values else None,
                "successes": sum(values) if values and type(values[0]) is bool else None,
            }
    comparison = {}
    for metric in ("piece_precision", "piece_recall", "piece_f1", "square_accuracy"):
        deltas = [row["final"][metric] - row["initial"][metric] for row in rows
                  if row["initial"][metric] is not None and row["final"][metric] is not None]
        comparison[metric] = {"n": len(deltas), "mean_paired_delta": mean(deltas) if deltas else None}
    references = {case["position"]: case["request"]["reference"] for case in cases}
    generation = []
    for phase in all_events:
        for event in phase:
            if event["event"] != "response":
                continue
            response = event["response"]
            metrics_for_attempt = evaluate(response["text"], references[event["id"]])
            generation.append({
                "case": event["id"], "attempt": event["attempt"], "roundtrip_seconds": event["seconds"],
                "finish": response["finish"], "usage": response["usage"], "metrics": metrics_for_attempt,
            })
    elapsed = [phase[-1]["seconds"] for phase in all_events]
    counts = {
        "new_calls": len(generation), "reserved_calls": registration, "unknown_cases": len(unknown),
        "wall_display": dec(elapsed[-1]) + " continuation",
        "initial_validator": reports["initial"]["validator_pass"]["successes"],
        "final_validator": reports["final"]["validator_pass"]["successes"],
        "initial_exact": reports["initial"]["exact_match"]["successes"],
        "final_exact": reports["final"]["exact_match"]["successes"],
    }
    summary = {
        "status": "preliminary_live_pilot", "case_count": len(rows),
        "dataset": "five archived Nemotron zero-shot validation cases, ordered by PILOT ID",
        "counts": counts, "initial_setup_seconds": elapsed[0], "continuation_seconds": elapsed[1],
        "total_execution_seconds": sum(elapsed),
        "generation_roundtrip_seconds_sum": sum(x["roundtrip_seconds"] for x in generation),
        "response_log": generation, "metrics": reports, "common_case_deltas": comparison, "cases": rows,
        "trace_sha256": {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in phases},
        "unknown_case_ids": sorted(unknown),
    }
    out = Path(__file__).resolve().parent
    (out / "live_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    fields = ("case", "validation_id", "completed_attempts", "stop", "outcomes")
    columns = [f"{stage}_{metric}" for stage in ("initial", "final") for metric in metrics]
    with (out / "case_results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*fields, *columns])
        writer.writeheader()
        for row in rows:
            flat = {key: row[key] for key in fields}
            flat["outcomes"] = ",".join(flat["outcomes"])
            for stage in ("initial", "final"):
                flat.update({f"{stage}_{metric}": row[stage][metric] for metric in metrics})
            writer.writerow(flat)
    with (out / "attempt_results.csv").open("w", encoding="utf-8", newline="") as stream:
        attempt_fields = ("case", "attempt", "finish", "roundtrip_seconds")
        writer = csv.DictWriter(stream, fieldnames=[*attempt_fields, *metrics, "piece_square_errors"])
        writer.writeheader()
        for attempt in generation:
            writer.writerow({**{key: attempt[key] for key in attempt_fields},
                             **{key: attempt["metrics"][key] for key in (*metrics, "piece_square_errors")}})
    print(json.dumps({**counts, "execution_s": elapsed, "roundtrips": generation,
                      "outcomes": [(row["case"], row["outcomes"]) for row in rows]}, indent=2))


if __name__ == "__main__":
    main()

