"""Codex-generated. Reaggregate saved records with explicit denominators and hashes."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

OUT = Path(__file__).resolve().parent
PILOT = OUT.parents[1] / "fen_json_rag_25_pilot"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    args = parser.parse_args()
    reports = args.dataset / "reports"
    sources = {
        "dataset_manifest": reports / "generation_manifest.json",
        "dataset_validation": reports / "validation_summary.json",
        "dataset_stats": reports / "statistics.json",
        "legacy": args.history / "resultados_benchmark.json",
        "screen": args.history / "cribado_15/resultados_finales.json",
        "nemotron": args.history / "nemotron_resultados_completos.json",
        "rag_rows": PILOT / "resultados_modelos_locales.json",
        "rag_audit": PILOT / "audit_reproducibility/audit_results.json",
        "online": PILOT / "online_submissions/online_evaluation.json",
        "phoenix_status": OUT / "phoenix_status.json",
        "agent_live": OUT.parent / "agent_experiments/evaluation/live_summary.json",
    }
    followup = OUT.parent / "agent_experiments/evaluation/high_budget_summary.json"
    if followup.is_file():
        sources["agent_high"] = followup
    hashes = {key: {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
              for key, path in sources.items()}
    dd = {key: json.loads(path.read_bytes()) for key, path in sources.items()}
    dataset_checks = {}
    manifest = dd["dataset_manifest"]
    assert dd["dataset_validation"]["status"] == "PASS"
    results = []

    def add(study, group, metric, value, n, source, status="verified_descriptive"):
        results.append(dict(study=study, group=group, metric=metric, value=value, denominator=n,
                            evidence_status=status, source=source,
                            source_sha256=hashes.get(source, {}).get("sha256", "")))

    for split, expected in manifest["examples_per_split"].items():
        digest = hashlib.sha256()
        rows = 0
        with (args.dataset / "data/processed" / f"{split}.jsonl").open("rb") as stream:
            for line in stream:
                digest.update(line)
                rows += 1
        assert rows == expected == dd["dataset_validation"]["examples_per_split"][split]
        assert digest.hexdigest() == manifest["files_sha256"][split]
        dataset_checks[split] = {"rows": rows, "sha256": digest.hexdigest()}
        add("dataset", split, "rows", rows, 100000, "dataset_manifest")
    for metric in ("source_games_selected", "duplicate_positions_rejected"):
        add("dataset", "overall", metric, manifest[metric], "", "dataset_manifest")
    for metric in ("with_castling_rights", "with_en_passant_target", "with_legal_en_passant_capture",
                   "after_promotion_in_game_history", "with_current_promoted_piece_from_history",
                   "five_or_fewer_pieces", "in_check", "checkmate", "stalemate", "white_to_move"):
        add("dataset", "overall", metric, dd["dataset_stats"]["overall"][metric], 100000, "dataset_stats")

    add("legacy_screen", "overall", "saved_responses", len(dd["legacy"]["results"]), "", "legacy",
        "verified_incomplete")
    groups = defaultdict(list)
    for job in dd["screen"]["jobs"]:
        groups[job["model"]].append(job)
    for name, jobs in groups.items():
        done = [job for job in jobs if job["status"] == "completed"]
        state_counts = Counter(job["status"] for job in jobs)
        add("screening_15", name, "completed", len(done), len(jobs), "screen")
        for state, count in state_counts.items():
            if state != "completed":
                add("screening_15", name, state, count, len(jobs), "screen", "verified_incomplete")
        for metric in ("strict_json", "schema_correct", "fully_correct"):
            add("screening_15", name, metric,
                sum(bool(job["result"]["evaluation"].get(metric)) for job in done), len(done), "screen")

    nemotron = [r for r in dd["nemotron"]["results"] if r["status"] == "completed"]
    assert len(nemotron) == 192
    nem_groups = {"overall": nemotron}
    for factor in ("temperature", "shots", "instruction", "position_id"):
        for record in nemotron:
            nem_groups.setdefault(f"{factor}={record[factor]}", []).append(record)

    def exact(row):
        return bool(row["data"]["evaluation"].get("fully_correct"))

    for name, items in nem_groups.items():
        for metric, condition in (
            ("strict_json", lambda row: bool(row["data"]["evaluation"].get("strict_json"))),
            ("fully_correct", exact), ("output_limit", lambda row: row["data"]["finish_reason"] == "limit"),
        ):
            add("nemotron_factorial", name, metric, sum(condition(row) for row in items), len(items), "nemotron")
    cells = defaultdict(list)
    for record in nemotron:
        cells[f"{record['temperature']} / {record['shots']} / {record['instruction']}"].append(record)
    for name, items in cells.items():
        add("nemotron_cells", name, "fully_correct", sum(map(exact, items)), len(items), "nemotron")
    field_rows = [r["data"]["evaluation"].get("fields", {}) for r in nemotron]
    for field in ("board", "turn", "castling", "en_passant", "halfmove_clock", "fullmove_number"):
        observed = [fields[field] for fields in field_rows if field in fields and fields[field] is not None]
        add("nemotron_fields", field, "field_correct", sum(observed), len(observed), "nemotron")
    pairs = dd["nemotron"]["consistency_pairs"]
    for field in ("same_final_text", "same_structure", "both_correct"):
        eligible = [pair[field] for pair in pairs if pair[field] is not None]
        add("nemotron_repeats", "overall", field, sum(eligible), len(eligible), "nemotron")

    raw_index = {(row["model"], row["condition"], row["position"]): row for row in dd["rag_rows"]}
    for name, rows in dd["rag_audit"]["groups"].items():
        model, condition = name[2:-2].split("', '")
        for row in rows:
            raw = raw_index[model, condition, row["id"]]["result"]
            assert raw["strict_json"] == row["strict_json"]
            assert raw["evaluation"]["exact_match"] == row["strict_exact"]
            assert raw["relaxed_exact"] == row["relaxed_exact"]
        for metric in ("strict_json", "strict_exact", "relaxed_schema", "relaxed_exact", "limit"):
            add("rag_pilot_5", condition, metric, sum(bool(row[metric]) for row in rows), len(rows), "rag_audit")
        add("rag_pilot_5", condition, "median_seconds", round(median(row["seconds"] for row in rows), 2),
            len(rows), "rag_audit")

    for model in dd["online"]:
        raw_file = PILOT / "online_submissions" / (model["key"] + "_raw.txt")
        assert hashlib.sha256(raw_file.read_bytes()).hexdigest() == model["raw_sha256"]
        for metric, field in (("exact", "exact_match"), ("board", "board_match"),
                              ("schema", "schema_valid")):
            total = sum(bool(row[field]) for row in model["positions"])
            assert total == model["summary"][metric]
            add("online_batched", model["key"], metric, total, len(model["positions"]), "online")
        add("online_batched", model["key"], "strict_as_pasted_batch", int(model["strict_as_pasted"]), 1, "online")

    stopped = dd["phoenix_status"]["original_rag_20"]
    for metric in ("completed", "reserved_outcome_unknown", "pending"):
        add("rag_20", "2026-11-20 checkpoint", metric, stopped[metric], stopped["planned"],
            "phoenix_status", "verified_incomplete")
    pilot = dd["agent_live"]
    for stage, group in pilot["metrics"].items():
        for metric, stat in group.items():
            value = stat["successes"] if stat["successes"] is not None else stat["mean"]
            typed_metric = metric if stat["successes"] is not None else f"mean_{metric}"
            add("agent_live", stage, typed_metric, value, stat["n"], "agent_live", "preliminary_pilot")
    add("agent_live", "operations", "new_calls", pilot["counts"]["new_calls"], "", "agent_live",
        "preliminary_pilot")
    for metric in ("initial_setup_seconds", "continuation_seconds", "total_execution_seconds",
                   "generation_roundtrip_seconds_sum"):
        add("agent_live", "operations", metric, round(pilot[metric], 3), "", "agent_live", "preliminary_pilot")
    if "agent_high" in dd:
        high = dd["agent_high"]
        for case, items in high["cases"].items():
            for arm in ("original_second_retry", "same_prompt_replay", "higher_budget_baseline", "higher_budget_final"):
                item = items[arm]
                group = f"{case} / {arm}"
                for metric in ("configured_tokens", "generated_tokens", "prompt_tokens", "finish", "cutoff_phase"):
                    add("agent_high", group, metric, item[metric], "", "agent_high", "preliminary_selected_cases")
                for metric in ("json_valid", "schema_valid", "validator_pass", "exact_match", "piece_square_errors"):
                    value = item["metrics"][metric]
                    add("agent_high", group, metric, int(value) if value is not None else "", 1,
                        "agent_high", "preliminary_selected_cases")
        for metric in ("new_calls", "cumulative_reservations", "execution_seconds", "roundtrip_seconds_sum"):
            add("agent_high", "operations", metric, high[metric], "", "agent_high", "preliminary_selected_cases")

    with (OUT / "consolidated_results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    (OUT / "source_hashes.json").write_text(
        json.dumps({"sources": hashes, "dataset_files_verified": dataset_checks}, indent=2) + "\n",
        encoding="utf-8")
    print(f"Wrote {len(results)} aggregate records. Verified split hashes and online raw payload hashes.")


if __name__ == "__main__":
    main()

