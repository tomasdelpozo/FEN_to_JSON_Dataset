"""Codex-assisted token-cutoff audit and re-evaluation of the separate high-budget run."""
import csv
import hashlib
import json
from pathlib import Path
import sys

AREA = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
WORK = AREA.parents[1]
sys.path[:0] = [str(AREA / "source"), str(WORK / "fen_json_rag_experiment")]
from feedback import evaluate
from run_pilot import read_cases


def read_trace(path):
    events = [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()]
    assert events[0]["event"] == "start" and events[-1]["event"] == "end"
    return events


def describe(event, cap, reference):
    reply = event["response"]
    answer = reply["text"]
    metrics = evaluate(answer, reference)
    phase = None
    if reply["finish"] == "length":
        if not answer.strip() and reply.get("reasoning"):
            phase = "reasoning_or_before_visible_answer"
        elif answer.lstrip().startswith("{") and not metrics["json_valid"]:
            phase = "incomplete_visible_json"
        else:
            phase = "other_visible_output"
    usage = reply["usage"]
    assert usage["completion_tokens"] <= cap
    if reply["finish"] == "length":
        assert usage["completion_tokens"] == cap
    return {
        "id": event["id"], "attempt": event["attempt"], "arm": event.get("arm", "correction"),
        "configured_tokens": cap, "generated_tokens": usage["completion_tokens"],
        "prompt_tokens": usage["prompt_tokens"], "preflight_prompt_tokens": reply.get("preflight_prompt_tokens"),
        "finish": reply["finish"], "cutoff_phase": phase,
        "reasoning_chars": len(reply.get("reasoning") or ""), "answer_chars": len(answer),
        "answer_tail": answer[-106:], "roundtrip_seconds": event["seconds"], "metrics": metrics,
    }


def main():
    raw = AREA / "raw_results"
    original_path, followup_path = (raw / "live_continuation_trace.jsonl", raw / "high_budget_trace.jsonl")
    old, new = read_trace(original_path), read_trace(followup_path)
    archive = read_cases(WORK / "fen_json_rag_25_pilot/resultados_modelos_locales.json")
    by_id = {row["position"]: row for row in archive}
    low_cap = json.loads((AREA / "configurations/pilot.json").read_bytes())["generation"]["max_tokens"]
    high_cap = new[0]["generation"]["max_tokens"]
    context = next(event["context"] for event in new if event["event"] == "backend_loaded")
    selected = new[0]["selected_positions"]
    original = [e for e in old if e["event"] == "response" and e["attempt"] == 2]
    followups = [e for e in new if e["event"] == "response"]
    reserved = [e for e in new if e["event"] == "reserved"]
    assert new[-1]["new_generation_reservations"] == len(reserved)
    assert new[-1]["cumulative_generation_reservations"] <= 15
    raw_low = {event["id"]: event for event in original}
    assert sorted(raw_low) == sorted(selected)
    low_prompts = {e["id"]: e["prompt"] for e in old if e["event"] == "reserved" and e["attempt"] == 2}
    replay_prompts = {e["id"]: e["prompt"] for e in reserved if e.get("arm") == "same_prompt_replay"}
    base_prompts = {e["id"]: e["prompt"] for e in reserved if e.get("arm") == "matched_high_budget_baseline"}
    assert low_prompts == replay_prompts
    assert base_prompts == {key: by_id[key]["request"]["prompt"] for key in selected}
    setting_keys = ("temperature", "seed", "top_p", "top_k", "repeat_penalty")
    previous = json.loads((AREA / "configurations/pilot.json").read_bytes())["generation"]
    assert all(previous[key] == new[0]["generation"][key] for key in setting_keys)
    audited = []
    summary = {}
    for case in selected:
        row = by_id[case]
        reference = row["request"]["reference"]
        low = describe(raw_low[case], low_cap, reference)
        audited.append({**low, "arm": "original_second_retry"})
        runs = [event for event in followups if event["id"] == case]
        high = [describe(event, high_cap, reference) for event in runs]
        audited.extend(high)
        stored_replay = next(e for e in new if e["event"] == "replay_result" and e["id"] == case)
        replay = next(item for item in high if item["arm"] == "same_prompt_replay")
        replay_raw = next(e for e in runs if e.get("arm") == "same_prompt_replay")
        assert replay["metrics"] == stored_replay["metrics"]
        old_text = raw_low[case]["response"]["text"]
        prefix_exact = replay_raw["response"]["text"].startswith(old_text)
        baseline = next(item for item in high if item["arm"] == "matched_high_budget_baseline")
        paired = next(e for e in new if e["event"] == "high_paired_result" and e["id"] == case)
        assert baseline["metrics"] == paired["initial"]
        corrections = [item for item in high if item["arm"] == "correction"]
        assert (corrections[-1] if corrections else baseline)["metrics"] == paired["final"]
        assert len(corrections) <= 2
        summary[case] = {
            "configured_original_cap": low_cap,
            "original_second_retry": low, "same_prompt_replay": replay, "visible_prefix_matches": prefix_exact,
            "original_archived_baseline": {
                "generated_tokens": row["result"]["metrics"]["output_tokens"],
                "metrics": evaluate(row["result"]["raw_output"], reference),
            },
            "higher_budget_baseline": baseline,
            "higher_budget_final": corrections[-1] if corrections else baseline,
            "higher_budget_retry_count": len(corrections),
            "higher_budget_outcomes": paired["outcomes"],
        }
    for row in audited:
        if row["configured_tokens"] == high_cap:
            assert row["preflight_prompt_tokens"] + high_cap <= context
    output = {
        "status": "separate_preliminary_length_followup", "context_tokens": context,
        "configured_tokens": high_cap, "new_calls": len(followups), "new_reservations": len(reserved),
        "cumulative_reservations": new[-1]["cumulative_generation_reservations"],
        "execution_seconds": new[-1]["seconds"],
        "roundtrip_seconds_sum": sum(x["seconds"] for x in followups),
        "trace_sha256": hashlib.sha256(followup_path.read_bytes()).hexdigest(),
        "cases": summary,
    }
    (OUT / "high_budget_summary.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    fields = ("id", "arm", "attempt", "configured_tokens", "generated_tokens", "prompt_tokens",
              "preflight_prompt_tokens", "finish", "cutoff_phase", "reasoning_chars", "answer_chars",
              "roundtrip_seconds")
    score_cols = ("json_valid", "schema_valid", "validator_pass", "board_match", "exact_match",
                  "piece_precision", "piece_recall", "piece_f1", "square_accuracy", "piece_square_errors")
    with (OUT / "high_budget_attempts.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*fields, *score_cols])
        writer.writeheader()
        for row in audited:
            writer.writerow({**{k: row[k] for k in fields}, **{k: row["metrics"][k] for k in score_cols}})
    print("New / reserved / cumulative:", output["new_calls"], output["new_reservations"],
          output["cumulative_reservations"])
    print("Execution seconds:", output["execution_seconds"])
    for row in audited:
        print(row["id"], row["arm"], row["attempt"], row["generated_tokens"], row["finish"],
              row["metrics"]["validator_pass"], row["metrics"]["exact_match"])


if __name__ == "__main__":
    main()

