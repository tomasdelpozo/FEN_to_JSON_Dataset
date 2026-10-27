# Supervisor briefing: deterministic chess parsing dataset

## Research deliverable

A fully executed Python pipeline produces **100,000 unique FEN-to-JSON pairs** from real rated standard Lichess games. The reference labels are deterministic Python outputs. No AI models have been trained or evaluated.

| Split | Rows | Source games contributing |
|---|---:|---:|
| Train | 80,000 | 11,504 |
| Validation | 10,000 | 1,444 |
| Test | 10,000 | 1,464 |

The generator processed 14,703 records from the official January 2013 archive (121,332 games available). The approximately 18 MB compressed source is retained, with its published SHA-256 verified. Source metadata records the acquisition time and CC0 license provenance.

## Evidence to inspect

1. `validation_report.txt` and `validation_summary.json`: full dataset schema/validity audit, independent exact FEN round trips, global uniqueness, game separation and original-source replay for every selected position.
2. `statistics.json`: actual distributions and per-split counts, including 4,808 recorded en passant targets, 3,737 mates, 98 stalemates and 3,407 positions with a surviving promoted piece verified from move history.
3. `reproducibility_report.json`: SHA-256 comparison of two complete generation executions.
4. `unit_tests.txt` / `unit_tests.xml`: automated test results covering conversion, corruption rejection, duplicates, PGN filtering and sampling.
5. `generation_manifest.json`, `provenance.jsonl` and `../data/raw/source_metadata.json`: source identity, game-to-row mapping and source/configuration/code/output checksums.
6. `../README.md`, `../config.json`, `../scripts/fen_to_json.py`, `../scripts/validate_dataset.py` and samples from the three JSONL files.

## Decisions and limitations

Games are assigned by seeded SHA-256 before extraction. Each game supplies at most eight sampled positions, separated by at least four plies. A global set removes identical six-field FENs. Train and validation prioritize recorded final positions and promotion moves; test has no rare-case prioritization.

This is a historical archive-prefix sample spanning selected UTCDate values 2012-12-31 through 2013-01-04, not a representative sample of all chess. Known bots/AI and unknown players are filtered using PGN metadata; historical unmarked automation cannot be independently ruled out. Game-level separation does not remove repeated players or semantic overlap. In particular, 72 four-field position keys occur across splits when counters are ignored. These limitations are measured or explicitly documented.

The test set should be frozen before later experiments. Use training data for fitting, validation for choices and tuning, and test only for final evaluation. The parsing task is deterministic; the thesis will compare implementation/inference approaches on correctness, cost and effort rather than argue that learning is necessary.

## Reproduction

From the project directory with dependencies installed:

```powershell
.\.venv\Scripts\python.exe scripts/run_pipeline.py --verify-reproducibility
```

Audit without regenerating:

```powershell
.\.venv\Scripts\python.exe scripts/validate_dataset.py
.\.venv\Scripts\python.exe scripts/generate_statistics.py
```
