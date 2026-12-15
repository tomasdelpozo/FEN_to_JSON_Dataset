# Nemotron token-budget follow-up | Preliminary, 8 December 2026

**Finding.** Both original second correction attempts reached a 2,048-token generation cap while emitting the visible JSON board. Raising the cap to 4,096 allowed both exact-prompt replays to return complete, parseable JSON. Neither replay passed the validator or matched the reference. In the independent, matched-cap baseline-to-correction comparison, exactness and validator passes both stayed at 0/2.

## Where the original attempts stopped

| Case | Configured cap | Generated tokens | Prompt tokens | Finish | Observed boundary |
|---|---:|---:|---:|---|---|
| PILOT_001 | 2,048 | 2,048 | 558 | length | Visible JSON inside a partially emitted board key following a2 |
| PILOT_005 | 2,048 | 2,048 | 568 | length | Visible JSON inside the c1 board key |

The backend supplied reasoning and visible answer in separate fields. Both saved responses had nonempty reasoning, followed by a visible object starting with the board key; neither object closed. Generated-token totals include reasoning and answer tokens reported by the backend. The response telemetry does not separately count reasoning tokens. Prompt plus completion was 2,606 and 2,616 tokens, respectively, well below the configured 8,192-token context window.

## A. Same second-attempt prompts, cap increased to 4,096

| Case | Generated tokens | Finish | Strict JSON | Schema | Candidate validator | Exact |
|---|---:|---|---|---|---|---|
| PILOT_001 | 2,115 | stop | Yes | Pass | Fail, too many pawns | No |
| PILOT_005 | 2,228 | stop | Yes | Fail | Fail, invalid piece values and too many board entries | No |

The replay verifies exact equality of the submitted prompt text, with the checkpoint and requested decoding settings retained. The visible prefixes changed in both replays, so these are fresh controlled requests rather than continuations of the original strings. Under the higher cap, 2/2 replays parsed and 0/2 were correct.

## B. Fresh baselines and corrections, all at the same 4,096 cap

| Case | Stage | Generated tokens | Finish | Strict JSON | Validator | Exact |
|---|---|---:|---|---|---|---|
| PILOT_001 | Baseline | 2,154 | stop | Yes | Fail | No |
| PILOT_001 | Retry 1 | 4,096 | length, inside board JSON | No | Fail | No |
| PILOT_001 | Retry 2 | 3,801 | stop, duplicate a6 key | No | Fail | No |
| PILOT_005 | Baseline | 1,587 | stop | Yes | Fail | No |
| PILOT_005 | Retry 1 | 1,594 | stop | Yes | Fail | No |
| PILOT_005 | Retry 2 | 2,133 | stop | Yes | Fail | No |

- PILOT_001 lost parseability, including in its final response that stopped before the cap. A duplicate square key caused the strict parser to reject that final response.
- PILOT_005 reduced piece-square errors from 15 to 14 to 13 across the three outputs. Piece F1 rose from 0.742 to 0.774. Even the final answer exceeded board material bounds and failed strict exact match.
- Both baselines and all correction prompts passed context preflight. The largest prompt had 839 tokens, leaving 7,353 under the window. All requests reused the same pinned Q4_K_M GGUF and backend on Phoenix.

The exact replays show that the original 2,048 limit cut visible JSON and that structural/content failures persisted when more tokens were available. The fresh matched-cap runs show mixed partial behavior with no exact gain on the two selected cases. They include one additional length termination at 4,096 and one normal stop with a duplicate key. The selected sample is too narrow to estimate overall correction effectiveness. The control compares baseline to feedback, without a retry-only arm that could isolate the incremental effect of feedback.

**Operational accounting.** Eight follow-up calls completed, including two same-prompt replays, two matched-cap baselines and four correction attempts. Phoenix execution was 450.10 seconds including verification, loading and shutdown. Correction and baseline round trips accounted for 328.76 seconds. With the four original calls, the cumulative total was 12, below the cap of 15. The original five-case records and all corresponding raw outputs are preserved.

[Per-attempt CSV](high_budget_attempts.csv) · [Verification summary](high_budget_summary.json) · [Raw follow-up trace](../raw_results/high_budget_trace.jsonl) · [Original five-case results](case_results.csv)

