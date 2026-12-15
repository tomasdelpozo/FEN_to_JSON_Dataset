# Nemotron deterministic validation and correction

**Preliminary research.** The student requested the live experiments. Instructor approval for directive-generated code and associated results in assessed work remains pending. The controller, tests and summary scripts were generated with OpenAI Codex and are marked in source and the contribution log.

## Original protocol and results

Use the five archived Nemotron zero-shot responses from the five-position validation study, in ascending PILOT ID. The archived initial candidates use the same pinned NVIDIA-Nemotron-3.5-Bolt-E4B-4GB Q4_K_M GGUF through llama-server as the correction run. No new baseline calls were needed. The condition differs from the earlier 4,096-token Nemotron factorial study. The original correction cap was 2,048 generated tokens, with an 8,192-token context window.

For each candidate the Python checker receives only its text. Parse, exact schema, case-sensitive piece codes, unique coordinates and basic material counts determine whether to request a revision. The correction prompt contains the original FEN, quoted candidate and candidate-only errors, with no reference label. The first pass terminates. Otherwise the latest response is returned when both retries are used. Reference-based metrics run independently after generation.

Two of five candidates triggered retries. All four calls completed. Validator pass stayed at 3/5 and exact match stayed at 1/5. Strict JSON fell from 4/5 to 3/5. Both first revisions returned schema-valid JSON and still violated pawn limits. Both second revisions used 2,048 generated tokens and stopped mid-JSON inside the board object. Case 005 lost a parseable board. The three boards evaluable at both stages are unchanged.

The initial Phoenix setup ran for 818.47 seconds and ended at the timed backend version probe, before inference. The GPU and model cache were available. The shared storage array was running a consistency check while the checkpoint was being read. The user removed time restrictions, and a continuation reused the checkpoint and original reservations. The continuation ran for 283.21 seconds including setup and shutdown. Total execution across both phases was 1,101.68 seconds (18m 22s). Four correction round trips took 123.04 seconds in total including prompt preflight. There was no unresolved reservation. The owned server shut down after the run.

## Higher-token follow-up

The follow-up targets only PILOT_001 and PILOT_005, selected by their original second-retry length termination. It uses 4,096 generated tokens, the same checkpoint and sampling settings, and the same 8,192-token context. Prompt tokens are checked before generation. Two same-prompt replays isolate the cap change at the affected second attempt. A separate two-case arm generates fresh zero-shot baselines using the original baseline prompts and the 4,096 cap. It applies the same validator and correction policy at 4,096 where required. Results are reported on the two selected cases separately from the original five-case study. No more than eight new calls can occur in the follow-up, and at most 12 across both experiments under the project cap of 15.

The two same-prompt replays finished with 2,115 and 2,228 generated tokens and complete JSON objects. Neither passed validation or exactness. In the matched-cap arm both baseline and final exactness were 0/2. One final lost parseability because of a duplicate square and one reduced square errors from 15 to 13. Eight follow-up calls ran in 450.10 seconds including setup and shutdown. The complete diagnosis, per-stage limits and measurements are in [the separate follow-up report](evaluation/TOKEN_BUDGET_FOLLOWUP.md).

## Files

- source/feedback.py contains the validator, correction loop, separate metrics and durable trace.
- source/run_pilot.py contains the Phoenix launcher and reservation-aware continuation.
- source/run_high_budget.py contains the separate same-prompt replay and matched-cap baseline arm.
- configurations/pilot.json records the original checkpoint, SHA-256, server version, context and decoding configuration. The high-token runner overrides the cap only.
- tests/test_feedback.py and tests/test_high_budget.py contain 14 deterministic checks using synthetic or archived-style fixtures. The model is mocked.
- raw_results/archive_preflight.jsonl contains baseline-only checks. raw_results/live_trace.jsonl and raw_results/live_continuation_trace.jsonl are the original pilot phases. raw_results/high_budget_trace.jsonl is the separate follow-up.
- evaluation/case_results.csv and attempt_results.csv contain original paired and per-attempt evaluations. evaluation/live_summary.json includes operational timing.
- evaluation/high_budget_attempts.csv and high_budget_summary.json contain the 4,096-token follow-up and the original cutoff diagnosis.

## Reproduce the offline verification

From the workspace root, run these commands with Python 3.10 or later:

    python -B -m unittest discover -s thesis_delivery/agent_experiments/tests -v
    python -B thesis_delivery/agent_experiments/evaluation/summarize_live.py
    python -B thesis_delivery/agent_experiments/evaluation/summarize_high_budget.py

The Phoenix launchers reuse the existing lab model loader and the existing RAG evaluator. The archive is fen_json_rag_25_pilot/resultados_modelos_locales.json, or its five Nemotron rows. Use a fresh trace path for any independently authorized replication and supply earlier closed traces when continuing an unfinished run. Existing completed or uncertain reservations consume the cumulative call budget. No model downloads are performed.

