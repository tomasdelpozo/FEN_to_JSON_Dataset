"""Codex-generated Phoenix prototype. Instructor approval pending."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request


ROOT = Path(__file__).resolve().parents[1]


def call_json(server, endpoint, payload, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Pilot deadline reached.")
    request = urllib.request.Request(
        server.url + endpoint, data=json.dumps(payload).encode(),
        headers={"Authorization": "Bearer " + server.token, "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=min(remaining, 300)) as response:
        return json.load(response)


def model_digest(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def load_backend(model, trace):
    home = Path.home()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TFM_GGUF_CTX="8192")
    sys.path.insert(0, str(home / "tfm-ai-lab"))
    study = home / "nemotron-fen-study-20261112"
    sys.path.append(str(study))
    spec = importlib.util.spec_from_file_location("historical_runner", study / "runner.py")
    prior = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prior)
    prior.gpu_clear()
    cache = home / ".cache/huggingface/hub" / ("models--" + model["repo"].replace("/", "--"))
    revision = (cache / "refs/main").read_text().strip()
    if revision != model["revision"]:
        raise RuntimeError("Cached revision differs from the predeclared checkpoint.")
    trace.append("setup_stage", stage="checking_checkpoint", revision=revision)
    with (cache / "snapshots" / revision / model["filename"]).open("rb") as stream:
        if model_digest(stream) != model["file_sha256"]:
            raise RuntimeError("Cached GGUF hash differs.")
    binary = home / "llama.cpp/build-cuda/bin/llama-server"
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(home / "cuda-11.8/lib64") + ":" + env.get("LD_LIBRARY_PATH", "")
    trace.append("setup_stage", stage="checking_backend_version")
    version = subprocess.run([str(binary), "--version"], env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, check=True).stdout.strip()
    if version != model["server_version"]:
        raise RuntimeError("llama-server version differs from the recorded backend.")
    trace.append("setup_stage", stage="starting_cached_model", backend_version=version)
    prior.gpu_clear()
    catalog = next(item for item in prior.lab.catalog() if item["repo"] == model["repo"])
    _, server, load_seconds = prior.lab.engine_load({**catalog, "gguf_file": model["filename"]})
    return server, prior.gpu_clear, load_seconds


def build_generator(server, guard, settings):
    def generate(prompt, limit):
        guard()
        messages = [{"role": "user", "content": prompt}]
        template = call_json(server, "/apply-template", {"messages": messages}, limit)["prompt"]
        token_count = len(call_json(server, "/tokenize", {
            "content": template, "add_special": True, "parse_special": True,
        }, limit)["tokens"])
        if token_count + settings["max_tokens"] > server.ctx:
            raise ValueError("Prompt exceeds context after reserving the output allowance.")
        data = call_json(server, "/v1/chat/completions", {
            "model": "local", "stream": False, "messages": messages, **settings,
        }, limit)
        choice = data["choices"][0]
        return {"text": choice["message"].get("content") or "", "finish": choice.get("finish_reason"),
                "reasoning": choice["message"].get("reasoning_content"), "usage": data.get("usage"),
                "preflight_prompt_tokens": token_count, "requested_max_tokens": settings["max_tokens"]}
    return generate


def timeout(signum, frame):
    raise TimeoutError("Pilot execution interrupted or at its deadline.")


def outcomes(before, after):
    labels = []
    if not before["validator_pass"] and after["validator_pass"]:
        labels.append("invalid_to_valid")
    if not before["exact_match"] and after["exact_match"]:
        labels.append("incorrect_to_correct")
    if after["validator_pass"] and not after["exact_match"]:
        labels.append("valid_but_incorrect")
    if before["exact_match"] and not after["exact_match"]:
        labels.append("degraded_exact")
    if (before["piece_f1"] is not None and after["piece_f1"] is not None
            and after["piece_f1"] < before["piece_f1"]):
        labels.append("degraded_piece_f1")
    return labels or ["no_improvement" if not after["exact_match"] else "remained_correct"]


def read_cases(source):
    data = json.loads(source.read_text(encoding="utf-8"))
    rows = sorted(
        (row for row in data if row["condition"] == "nemotron_sin" and row["state"] == "completed"),
        key=lambda row: row["position"],
    )
    if len(rows) != 5 or len({row["position"] for row in rows}) != 5:
        raise ValueError("Expected five unique completed archived Nemotron cases.")
    return rows


def previous_attempts(paths, cases):
    """Reconstruct durable attempts without resending completed or uncertain requests."""
    baselines = {row["position"]: row["result"]["raw_output"] for row in cases}
    reservations, responses = set(), {}
    for path in paths:
        events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if not events or events[-1]["event"] != "end" or not events[0].get("live"):
            raise ValueError("Prior trace must be a closed live execution.")
        for event in events:
            case = event.get("id")
            if event["event"] == "baseline" and baselines.get(case) != event["raw"]:
                raise ValueError("Prior trace used a different archived baseline.")
            if event["event"] not in ("reserved", "response"):
                continue
            attempt = event["attempt"]
            key = (case, attempt)
            if case not in baselines or attempt not in (1, 2):
                raise ValueError("Invalid prior case ID or attempt.")
            if event["event"] == "reserved":
                if key in reservations or (attempt == 2 and (case, 1) not in responses):
                    raise ValueError("Prior reservations are duplicated or out of sequence.")
                reservations.add(key)
            else:
                if key not in reservations or key in responses:
                    raise ValueError("Prior response has no unique reservation.")
                responses[key] = event["response"]["text"]
    if len(reservations) > 15:
        raise ValueError("Prior reservations exceed the total call budget.")
    latest = {case: (attempt, raw) for (case, attempt), raw in sorted(responses.items())}
    uncertain = {case for case, _ in reservations.difference(responses)}
    return len(reservations), latest, uncertain


@contextmanager
def shared_lock():
    """Use the existing Phoenix lock so this pilot cannot overlap the RAG runner."""
    import fcntl

    with (Path.home() / "fen-json-rag-20261120/runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--evaluator-dir", required=True, type=Path)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--live", action="store_true", help="Run the preliminary research pilot on Phoenix.")
    parser.add_argument("--wall-seconds", type=float, help="Optional bound that includes setup and cleanup.")
    parser.add_argument("--prior-trace", action="append", type=Path, default=[],
                        help="Closed live trace to preserve completed and uncertain reservations.")
    args = parser.parse_args()
    sys.path.insert(0, str(args.evaluator_dir.resolve()))
    from feedback import Trace, evaluate, run_case

    config = json.loads((ROOT / "configurations/pilot.json").read_text(encoding="utf-8"))
    cases = read_cases(args.archive)
    if args.wall_seconds is not None and args.wall_seconds <= 18:
        parser.error("--wall-seconds must exceed the shutdown allowance of 18 seconds")
    prior_calls, previous, uncertain = previous_attempts(args.prior_trace, cases)
    start = time.monotonic()
    deadline = float("inf") if args.wall_seconds is None else start + args.wall_seconds - 18
    trace = Trace(args.trace)
    trace.calls = prior_calls
    trace.append("start", live=args.live, archive=str(args.archive.name),
                 started_utc=datetime.now(timezone.utc).isoformat(),
                 budget={"positions": 5, "retries": 2, "calls": 15, "wall_seconds": args.wall_seconds},
                 prior_reservations=prior_calls)
    server = None

    def execute():
        nonlocal server
        if args.live:
            server, guard, load_seconds = load_backend(config["model"], trace)
            trace.append("backend_loaded", load_seconds=load_seconds, model=config["model"])
            generate = build_generator(server, guard, config["generation"])

        pairs = []
        for row in cases:
            position = row["position"]
            request, result = row["request"], row["result"]
            initial = result["raw_output"]
            before = evaluate(initial, request["reference"])
            trace.append("baseline", id=position, fen=request["fen"], validation_id=request["validation_id"],
                         archived_prompt=request["prompt"], raw=initial,
                         seconds=result["metrics"]["seconds"], metrics=before)
            if args.live:
                if position in uncertain:
                    attempts, final = previous.get(position, (0, initial))
                    stop = "prior_call_unknown"
                else:
                    final, attempts, stop = run_case(
                        position, request["fen"], initial, generate, trace, deadline,
                        min_remaining=config["min_call_seconds"], previous=previous.get(position),
                    )
                after = evaluate(final, request["reference"])
                pairs.append((before, after))
                trace.append("paired_result", id=position, correction_attempts=attempts, stop=stop,
                             initial=before, final=after, outcomes=outcomes(before, after))
                if stop == "call_error":
                    break
        if pairs:
            metrics = ("json_valid", "validator_pass", "exact_match", "board_match",
                       "piece_precision", "piece_recall", "piece_f1", "square_accuracy")
            aggregates = {}
            for i, stage in enumerate(("initial", "final")):
                aggregates[stage] = {}
                for name in metrics:
                    values = [pair[i][name] for pair in pairs if pair[i][name] is not None]
                    aggregates[stage][name] = {
                        "n": len(values), "mean": sum(values) / len(values) if values else None,
                    }
            trace.append("aggregate", paired_cases=len(pairs), **aggregates)

    try:
        if args.live:
            signal.signal(signal.SIGALRM, timeout)
            signal.signal(signal.SIGTERM, timeout)
            if args.wall_seconds is not None:
                signal.setitimer(signal.ITIMER_REAL, max(.001, deadline - time.monotonic()))
            with shared_lock():
                try:
                    execute()
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                    if server is not None:
                        server.close()
        else:
            execute()
    except Exception as exc:
        trace.append("run_error", error_type=type(exc).__name__)
        raise
    finally:
        if args.live:
            signal.setitimer(signal.ITIMER_REAL, 0)
        trace.append("end", new_generation_reservations=trace.calls - prior_calls,
                     cumulative_generation_reservations=trace.calls, seconds=time.monotonic() - start)
        trace.close()


if __name__ == "__main__":
    main()

