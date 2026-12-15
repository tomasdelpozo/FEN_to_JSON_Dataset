"""Codex-generated. Separate higher-token pilot over the two affected Nemotron cases."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import signal
import sys
import time

from run_pilot import ROOT, build_generator, load_backend, outcomes, previous_attempts, read_cases
from run_pilot import shared_lock, timeout


CAP = 4096
MAX_FOLLOWUP = 8


def events(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def affected(prompts, all_cases):
    replay = {}
    finished = set()
    for event in prompts:
        if event.get("attempt") != 2:
            continue
        if event["event"] == "reserved":
            replay[event["id"]] = event["prompt"]
        if event["event"] == "response" and event["response"]["finish"] == "length":
            finished.add(event["id"])
    if len(finished) != 2 or not finished <= replay.keys():
        raise ValueError("Expected the two saved second-retry length terminations and prompts.")
    return [(row, replay[row["position"]]) for row in all_cases if row["position"] in finished]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--evaluator-dir", required=True, type=Path)
    parser.add_argument("--initial-trace", required=True, type=Path)
    parser.add_argument("--original-results-trace", required=True, type=Path)
    parser.add_argument("--trace", required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.evaluator_dir.resolve()))
    from feedback import Trace, evaluate, run_case

    rows = read_cases(args.archive)
    original_calls, _, uncertain = previous_attempts(
        [args.initial_trace, args.original_results_trace], rows,
    )
    if original_calls != 4 or uncertain or original_calls + MAX_FOLLOWUP > 15:
        raise ValueError("Original call history is incompatible with the remaining budget.")
    cases = affected(events(args.original_results_trace), rows)
    config = json.loads((ROOT / "configurations/pilot.json").read_text(encoding="utf-8"))
    settings = {**config["generation"], "max_tokens": CAP}

    def standalone(trace, stage, case, prompt, generate):
        if trace.calls - original_calls >= MAX_FOLLOWUP or trace.calls >= 15:
            raise RuntimeError("Follow-up generation budget exhausted.")
        trace.calls += 1
        trace.append("reserved", id=case, arm=stage, attempt=0, call=trace.calls, prompt=prompt)
        started = time.monotonic()
        try:
            response = generate(prompt, float("inf"))
        except Exception as exc:
            trace.append("call_error", id=case, arm=stage, attempt=0, error_type=type(exc).__name__,
                         seconds=time.monotonic() - started)
            return None
        trace.append("response", id=case, arm=stage, attempt=0, response=response,
                     seconds=time.monotonic() - started)
        return response

    start = time.monotonic()
    trace = Trace(args.trace)
    trace.calls = original_calls
    trace.append("start", live=True, study="high_budget_followup",
                 started_utc=datetime.now(timezone.utc).isoformat(), original_reserved_calls=original_calls,
                 followup_max_calls=MAX_FOLLOWUP, selected_positions=[row["position"] for row, _ in cases],
                 model=config["model"], generation=settings)
    signal.signal(signal.SIGTERM, timeout)
    server = None
    try:
        with shared_lock():
            try:
                server, guard, load_seconds = load_backend(config["model"], trace)
                trace.append("backend_loaded", load_seconds=load_seconds, context=server.ctx)
                generate = build_generator(server, guard, settings)
                for row, replay in cases:
                    case = row["position"]
                    response = standalone(trace, "same_prompt_replay", case, replay, generate)
                    if response is not None:
                        reference = row["request"]["reference"]
                        trace.append("replay_result", id=case, metrics=evaluate(response["text"], reference))
                for row, _ in cases:
                    case = row["position"]
                    request = row["request"]
                    initial = standalone(trace, "matched_high_budget_baseline", case, request["prompt"], generate)
                    if initial is None:
                        continue
                    reference = request["reference"]
                    before = evaluate(initial["text"], reference)
                    trace.append("high_baseline", id=case, fen=request["fen"], reference_id=request["validation_id"],
                                 metrics=before, archived_metrics=evaluate(row["result"]["raw_output"], reference))
                    final, attempts, stop = run_case(
                        case, request["fen"], initial["text"], generate, trace, float("inf"),
                        initial_provenance="matched_high_budget_baseline",
                    )
                    after = evaluate(final, reference)
                    trace.append("high_paired_result", id=case, initial=before, final=after,
                                 correction_attempts=attempts, stop=stop, outcomes=outcomes(before, after))
            finally:
                if server is not None:
                    server.close()
    except Exception as exc:
        trace.append("run_error", error_type=type(exc).__name__)
        raise
    finally:
        trace.append("end", new_generation_reservations=trace.calls-original_calls,
                     cumulative_generation_reservations=trace.calls, seconds=time.monotonic()-start)
        trace.close()


if __name__ == "__main__":
    main()

