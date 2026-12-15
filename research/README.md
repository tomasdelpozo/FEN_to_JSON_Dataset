# MSc Thesis 1 research archive

The experiments assess whether small language models can convert a FEN chess position into a six-field JSON object that exactly preserves it. The dataset's deterministic parser supplies the reference.

| Study | Code and evidence | Observed result |
|---|---|---|
| Local screen and earlier trials | [Runners and lab](historical_code/), [final screen](historical_results/cribado_15/), [earlier responses](historical_results/) | 15 configurations, 45 planned and 36 recorded as completed. Nemotron led with 2/3 exact. |
| Earlier Nemotron factorial study | [Study code](historical_code/nemotron_study/), [configuration and timeline](phoenix/nemotron/), [raw results](historical_results/nemotron_resultados_completos.json) | 20/192 exact across three validation positions. |
| December screening follow-ups | [Qwen3.5 9B](phoenix/qwen35_followup/), [Qwen3 8B and other diagnostic runs](phoenix/screening_followups/) | Qwen3 8B reached 3/3 strict exact. Qwen3.5 9B reached 0/3 strict and 3/3 after removing the trailing special-token pair. Both models hit the original first-input timeout and skipped the other two. The reruns removed both the time and output-token caps. |
| Five-position RAG pilot | [Pilot, independent audit and raw local responses](fen_json_rag_25_pilot/) | Retrieval improved post-extraction schema compliance under some conditions. Qwen2.5 1.5B reached zero exact matches in all seven conditions. |
| Online comparison | [Raw batches and evaluator](fen_json_rag_25_pilot/online_submissions/) | Four services, 18–20 exact out of 20 after documented handling of raw submissions. Provider versions and internal tool use are unverified. |
| Interrupted 20-position RAG experiment | [Code and inputs](fen_json_rag_experiment/), [Phoenix ledger and status](phoenix/interrupted_rag/) | 22 of 160 requests completed, one reservation of unknown outcome, 137 pending. Pilot jobs share the ledger and have distinct IDs. |
| Candidate validation and regeneration | [Prototype, tests, traces and evaluations](thesis_delivery/agent_experiments/) | Five-case pilot remained at 1/5 exact. Separate two-case higher-token evaluation remained at 0/2 exact. |

[Cross-study tables and verifiers](thesis_delivery/verified_results/) identify the scores, denominators and evidence digests. The dataset revision referenced in the thesis is `c081d20ca63ccab71a81d97e888d090d0cd5b517`.

## Reproduce from archived responses

Run from the repository root with Python 3.10 or later. These steps require no GPU or API credentials.

~~~sh
python -m pip install -r requirements.txt
python -m pytest -q tests
python -B -m unittest discover -s research/thesis_delivery/agent_experiments/tests -q
python -B research/thesis_delivery/verified_results/audit_followups.py
~~~

The last command rebuilds reference objects from FEN and checks the six saved follow-up responses under both scoring policies. Use the commands below in a disposable clone if you want to keep archived summaries byte-for-byte, since these scripts write refreshed JSON and CSV beside the analysis code.

~~~sh
python -B research/thesis_delivery/verified_results/audit_saved.py --history research/historical_results
python -B research/fen_json_rag_25_pilot/audit_reproducibility/audit_experiment.py
python -B research/thesis_delivery/verified_results/consolidate.py --dataset . --history research/historical_results
python -B research/thesis_delivery/agent_experiments/evaluation/summarize_live.py
python -B research/thesis_delivery/agent_experiments/evaluation/summarize_high_budget.py
~~~

These commands re-score the screen, factorial study and raw online batches, check retrieval rankings against the training split, verify saved split and response hashes, and rebuild correction summaries. The RAG audit scans 80,000 training rows for each target. For plots, install Matplotlib and run `python research/thesis_delivery/figures/build_figures.py --statistics reports/statistics.json`. The [online prompts](fen_json_rag_experiment/) can be submitted through service interfaces. The saved raw batches are the reproducible basis for the comparison.

## Rerun inference on compatible hardware

The historical launchers target Linux with CUDA, cached model checkpoints and, for GGUF, a compatible `llama-server` under `~/llama.cpp/build-cuda/bin/`. Install the dataset requirements plus the relevant PyTorch, Transformers, Accelerate, bitsandbytes and ReportLab packages. Use the saved manifests for versions and checkpoint revisions. The original RAG setup recorded PyTorch 2.3.1+cu118 and Transformers 4.44.2, while the December follow-ups used PyTorch 2.6.0+cu118 and Transformers 5.20.2. The lab expects checkpoints to have been downloaded separately.

1. **Screen and factorial study.** Place `historical_code/lab.py` and `historical_code/fen_validation.py` in `~/tfm-ai-lab/` and stage `historical_code/nemotron_study/` in `~/nemotron-fen-study-20261112/`. Copy the [archived configuration](phoenix/nemotron/config.json) to `study/config.json` in the study directory for screening. Run `python /path/to/research/historical_code/screening_15.py`. It writes JSON, CSV and a PDF under `~/fen-screening-20261113/`. For a fresh factorial run with the dataset checkout at `~/FEN_to_JSON_Dataset`, execute `python prepare.py new-study` and `python runner.py new-study` from the Nemotron study directory.
2. **December follow-ups.** Copy each follow-up script directory and its manifest to scratch locations. Export `SCREENING_ARCHIVE` with the absolute path to the published `historical_results/cribado_15/resultados_finales.json`. In the December 11 directory run `python case.py "Qwen3 8B" 1 original` and repeat with `2` and `3`. In the December 10 directory copy only the scripts, run `python prep.py` to generate the manifest, then run `python case.py 1` and repeat with `2` and `3`. Compare the output case JSON files with the archive. Some diagnostic launch scripts retain the original server layout for provenance.
3. **RAG.** Stage `fen_json_rag_experiment/` in `~/fen-json-rag-20261120/`. Add `demonstrations_v3.json` and `manifest_v2.json` from [the interrupted run evidence](phoenix/interrupted_rag/). The runner checks input and model hashes. Run `python runner.py --max-new 2` with a fresh ledger for a smoke run. For the five-position design, place `fen_json_rag_25_pilot/` in a separate run directory and copy the saved `audit_reproducibility/pilot.json` and `control_fixed_examples.json` to its root. With the RAG directory staged and a separate writable ledger, run `python run_pilot.py --preflight`, then `python run_pilot.py`, `python run_controls.py` and `python run_extra_models.py`. These scripts require the original environment or a compatible reconstruction. Analyze the archived ledger in read-only mode.
4. **Correction prototype.** Use the [pinned checkpoint and backend](thesis_delivery/agent_experiments/configurations/pilot.json), the lab and Nemotron study setup, and an existing `~/fen-json-rag-20261120/` directory for the process lock. From the repository root run `python research/thesis_delivery/agent_experiments/source/run_pilot.py --archive research/fen_json_rag_25_pilot/resultados_modelos_locales.json --evaluator-dir research/fen_json_rag_experiment --trace new-pilot.jsonl`. This checks archived baselines. Add `--live` and a fresh trace path to request corrections. The higher-token runner's `--help` lists the earlier phase traces needed for its matched-budget replay.

## Provenance

The [publication redaction log](publication_path_redactions.json) gives original and public checksums for archives whose machine-specific path strings were replaced for publication. The archived reports still cite the original evidence checksums.
