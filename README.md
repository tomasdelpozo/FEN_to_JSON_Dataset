# Reproducible FEN-to-JSON Chess Dataset

An MSc Thesis 1 project for Budapest University of Technology and Economics (BME). The dataset contains **100,000 unique, six-field FEN strings and deterministic JSON targets**, derived from legal replay of real Lichess rated standard games. The dataset pipeline and reports are described below. The [research archive](research/README.md) contains experiment code, raw responses, metrics and commands to reproduce the analysis without running inference.

## Research motivation

FEN parsing is a deterministic programming task that conventional software can solve exactly. This dataset supplies reference outputs for a later comparison of manually written programs, AI-assisted programming, agentic programming, zero-shot and few-shot inference, and potentially small-model fine-tuning or LoRA. The thesis can compare correctness, computational cost, development time, human effort and efficiency without claiming that machine learning is necessary for parsing FEN.

Reference JSON is generated exclusively by Python code using python-chess. No language model labels, explanations or generated chess positions occur in the dataset.

## Delivered files and observed results

| Partition | Examples | Contributing source games |
|---|---:|---:|
| Training | 80,000 | 11,504 |
| Validation | 10,000 | 1,444 |
| Test | 10,000 | 1,464 |
| Total | 100,000 | 14,412 |

The generator read 14,703 source records, replayed 14,646 eligible games, rejected 9,701 duplicate candidate FENs, excluded 29 games under the nonhuman/unknown-player filter, and bypassed 28 games whose assigned partition was already full. No parsing-error or illegal-sequence games were encountered in this processed prefix. Some replayed games contributed no unique selected positions. These counts describe the executed extraction, not the entire source archive.

All implemented validation checks passed in the delivered execution. Consult the machine-readable reports for the current status; a PASS establishes those checks, not a mathematical proof that every possible defect is absent.

```text
FEN_to_JSON_Dataset/
  config.json
  requirements.txt
  pytest.ini
  README.md
  .gitignore
  data/
    raw/
      lichess_db_standard_rated_2013-01.pgn.zst
      source_metadata.json
    processed/
      train.jsonl
      validation.jsonl
      test.jsonl
  scripts/
    common.py
    download_games.py
    fen_to_json.py
    generate_dataset.py
    validate_dataset.py
    generate_statistics.py
    run_pipeline.py
  tests/
    conftest.py
    test_fen_to_json.py
    test_dataset_validation.py
  reports/
    generation_manifest.json
    provenance.jsonl
    validation_report.txt
    validation_summary.json
    statistics.json
    reproducibility_report.json
    unit_tests.txt
    unit_tests.xml
    pgn_parse_errors.log
    supervisor_summary.md
```

## Source, license and acquisition

Source: the [official Lichess Open Database](https://database.lichess.org/), January 2013 rated standard archive, advertised as 121,332 games and approximately 17.8 MB compressed (decimal units). The complete small archive is downloaded; only a prefix is processed until every quota is filled. Modern multi-gigabyte monthly archives are unnecessary for this task.

- Exact URL: [lichess_db_standard_rated_2013-01.pgn.zst](https://database.lichess.org/standard/lichess_db_standard_rated_2013-01.pgn.zst)
- Archive period: January 2013. Actual selected `UTCDate` values span **2012-12-31 through 2013-01-04**, including the boundary dates present in this official archive.
- Source database license: **CC0 1.0**, as stated on the Lichess database page. The source game's public availability and license do not establish authorship of the software in this repository.
- Published [SHA-256 checksum list](https://database.lichess.org/standard/sha256sums.txt):

```text
aa40b3671fa3cf1072eb182892cd90b0e1e003a4a5943492f64b77e7f3fd1635
```

`data/raw/source_metadata.json` records the actual acquisition timestamp in UTC, source URL, archive name, byte count, HTTP response headers, checksum and license source. The downloader verifies pre-existing archives rather than downloading them again, retries transient errors three times, writes new downloads to `.part` files and only promotes a checksum-verified download to the final path. Compressed PGN is decoded through a streaming Zstandard reader, avoiding a large decompressed copy. Large raw files and the virtual environment are excluded from Git.

If automatic downloading is unavailable, open the exact archive link above in a browser and save it as `data/raw/lichess_db_standard_rated_2013-01.pgn.zst`. Leave it compressed. Then rerun `python scripts/download_games.py`; the same checksum check applies and metadata records a pre-existing/manual acquisition. Do not substitute another archive under the same filename.

## Environment and reproducible commands

The delivered run used **Python 3.12.10**, python-chess 1.999 (the distribution that depends on `chess`), chess 1.11.2, zstandard 0.23.0 and pytest 8.3.5. Direct and transitive test dependencies are pinned in `requirements.txt`. Only a CPU is required; this workload needs no dedicated GPU and uses bounded per-game PGN storage plus a global set of 100,000 selected FENs. Paths use `pathlib`; text files use UTF-8. JSONL is written with LF line endings for consistent hashes across Windows and other systems.

In PowerShell, from the parent directory:

```powershell
Set-Location 'C:\Users\tomas\Documents\TFM\FEN_to_JSON_Dataset'
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/run_pipeline.py --verify-reproducibility
```

On another computer, change only the first path to the copied project's location. On macOS/Linux use `.venv/bin/python` in place of `.venv\Scripts\python.exe`. Downloading requires Internet access; generation and auditing operate offline after the archive and dependencies are present.

This execution environment initially prevented the virtual environment's `ensurepip` bootstrap. The environment's existing pip successfully installed into the created virtual environment using:

```powershell
python -m pip --python .venv/Scripts/python.exe install -r requirements.txt
```

This is a fallback for an environment that has a working base pip and a created virtual-environment interpreter; it is unnecessary on a normal successful `venv` setup. The sandbox also restricted the default pytest temporary directory; `pytest.ini` directs test temporary files into `.pytest_tmp` within the project.

The single pipeline command runs unit tests, verifies/downloads the archive, generates the datasets, optionally regenerates them for byte-for-byte reproducibility verification, validates every row with source replay, then calculates statistics. It stops on any nonzero subprocess result. Unit-test evidence is saved in text and JUnit XML. The reproducibility option requires identical hashes for all three datasets and the provenance sidecar across two independent complete generator executions. Runtime measurements and acquisition timestamps are intentionally outside this byte-identity comparison.

Equivalent individual commands, using the activated environment's `python`, are:

```powershell
python -m pytest -q --junitxml=reports/unit_tests.xml
python scripts/download_games.py
python scripts/generate_dataset.py
python scripts/validate_dataset.py
python scripts/generate_statistics.py
```

To audit the delivered files without regeneration:

```powershell
.\.venv\Scripts\python.exe scripts/validate_dataset.py
.\.venv\Scripts\python.exe scripts/generate_statistics.py
```

Configuration is centralized in `config.json`. Seed 42, partition sizes, maximum eight positions per game and minimum four-ply spacing control the delivered dataset. Changing configuration or scripts requires regeneration: the validation script checks the recorded configuration and script hashes. Preserve the current config, source checksum, source metadata, code, manifests and provenance when distributing an experiment snapshot. Generation uses temporary output files and publishes them only after exact quotas have been reached. Starting a generation invalidates the previous validation status. The separate `validation_summary.json` is authoritative for validation; `generation_manifest.json` records generation completion only.

## PGN processing and eligibility

Games are parsed with `chess.pgn.read_game`. Standard chess is accepted only when the `Variant` tag is absent or `Standard`, and the board is an ordinary non-Chess960 board. The implementation restricts starts to the conventional initial position, ensuring complete promotion history. Each accepted game has identified players, a rated event, a public Lichess Site identifier, a completed result (`1-0`, `0-1` or `1/2-1/2`) and `Normal` or `Time forfeit` termination.

Known bots (`WhiteTitle`/`BlackTitle` = `BOT`), AI-level headers, explicitly named Lichess AI/Stockfish opponents and unknown/anonymous players are excluded. This filter supplies real public rated player games and rejects identifiable computer games. Historical metadata cannot independently guarantee that every account was operated exclusively by a human; undisclosed automation or computer assistance remains a source limitation.

Parsing-error games are rejected. The entire main line is replayed from the initial board before any position from that game is written. Every move must be legal and every resulting board must pass `is_valid()`. Null moves and illegal continuations are rejected. A completed recorded result is not required to correspond to checkmate because real games often end by resignation or time loss. Zero-move games contribute no samples. PGN parser diagnostics go to `reports/pgn_parse_errors.log` rather than disappearing silently.

Only positions after actual moves are eligible. The initial position is documented and unit-tested, but is not injected as an artificial dataset example. All extracted FENs use `board.fen(en_passant="fen")`.

## Partitioning, deduplication and provenance

Before move extraction, the source Site identifier and fixed seed are hashed with SHA-256. The first eight digest bytes, interpreted as an unsigned big-endian integer, are reduced modulo the configured total; the configured 80/10/10 size intervals determine train, validation or test. This assignment is independent of position content and never migrates a game to fill another partition. Repeated source game identifiers are rejected.

A single global set rejects exact six-field FEN duplicates across and within all partitions. First occurrence in archive traversal order wins. This includes clocks in the identity, as required. Duplicate candidate counts describe selected candidates rejected by this set, not every repetition in all replayed positions. The generator continues through additional games until all three exact quotas are satisfied, then stops; games assigned to already-full partitions do not supply examples to another split.

`reports/provenance.jsonl` is a separate sidecar with one record per dataset row. It records split, one-based line number, source Site identifier, one-based source game index, UTCDate, ply, SHA-256 of the FEN, promotion count so far, whether a promoted piece currently remains and whether the sampled move was a promotion. No provenance or labels are embedded in model examples. The manifest binds dataset, provenance, source, configuration and code checksums.

The independent audit checks these mappings and replays every contributing game directly from the original archive, verifying each selected FEN hash, ply and promotion claim. No source game contributes rows to more than one partition.

## Diversity and test-set interpretation

Each game contributes at most eight positions, with a minimum separation of four plies between selected positions. A SHA-256-derived per-game random seed makes sampling reproducible without depending on Python's randomized `hash()` function. Within train and validation, the final recorded position and up to one randomly chosen promotion move are considered before randomly ordered remaining positions; spacing still applies. This improves terminal-position, endgame and promotion coverage using actual played moves.

Test selection uses only randomly ordered, spaced candidates with the same per-game cap; it does not prioritize final positions, promotions, mates or other rare categories. This is a broadly distributed cluster sample from the eligible source prefix, conditioned on exact FEN uniqueness. It is **not** an IID sample of every move on Lichess. Short games may supply fewer than eight positions; duplicate candidates are not replaced within that game. Final quota trimming may further reduce a game's contribution.

The phase statistics are explicit descriptive heuristics: endgame means ten or fewer pieces; among other positions, opening means fullmove number at most ten, and middlegame is the remainder. They are not authoritative chess-phase labels. Promotion statistics come from verified move history and python-chess's promoted-piece bitmask, never unusual material inferred from FEN alone.

## Exact example and target schema

Each physical UTF-8 JSONL line has exactly two top-level keys, `fen` and `json`. The following complete example is expanded for readability:

```json
{
  "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
  "json": {
    "board": {
      "a8": "r", "b8": "n", "c8": "b", "d8": "q",
      "e8": "k", "f8": "b", "g8": "n", "h8": "r",
      "a7": "p", "b7": "p", "c7": "p", "d7": "p",
      "e7": "p", "f7": "p", "g7": "p", "h7": "p",
      "a2": "P", "b2": "P", "c2": "P", "d2": "P",
      "e2": "P", "f2": "P", "g2": "P", "h2": "P",
      "a1": "R", "b1": "N", "c1": "B", "d1": "Q",
      "e1": "K", "f1": "B", "g1": "N", "h1": "R"
    },
    "turn": "w",
    "castling": "KQkq",
    "en_passant": "-",
    "halfmove_clock": 0,
    "fullmove_number": 1
  }
}
```

| Target field | Type | Meaning |
|---|---|---|
| `board` | object | Occupied algebraic squares only; values are single symbols from `PNBRQKpnbrqk` |
| `turn` | string | Exactly `w` or `b` |
| `castling` | string | Any valid canonical subsequence of `KQkq`, or `-` |
| `en_passant` | string | Recorded standard-FEN target square or `-` |
| `halfmove_clock` | integer | Nonnegative halfmoves since pawn move/capture |
| `fullmove_number` | integer | Positive fullmove counter |

Board keys are serialized a8 through h8, then a7 through h7, down to a1 through h1; empty squares are omitted. Target fields appear in the order shown. No extra annotations or null squares are emitted. The reusable `scripts/fen_to_json.py:fen_to_json` function parses a six-field FEN, checks chess validity and canonical standard notation, and returns this structure. It deliberately rejects abbreviated, noncanonical and invalid inputs rather than silently normalizing them.

En passant follows standard recorded-target semantics: after `1. e4`, the target is `e3` even though Black has no legal en passant capture. Move counters and castling rights survive exactly. The independent inverse function compresses runs of empty squares from the JSON board into FEN ranks and appends the remaining five fields; it does not return the original string or call `Board.fen()` for reconstruction.

## Validation and testing

`validate_dataset.py` audits every row and fails with the file and line number when an example is invalid. Checks include JSON syntax and duplicate object keys; exact outer/inner fields and types; six canonical FEN fields; python-chess parsing and position validity; legal square names and piece symbols; exact occupied-square maps and their serialization order; turn, castling, en passant and both counters; independent exact JSON-to-FEN round trips; no duplicate FENs; exact per-split and total sizes; configuration, script and file checksums; complete, uniquely bound provenance; deterministic game partitioning; per-game caps and spacing; and legal source replay with promotion history verification.

Unit tests cover the full initial position, recorded en passant without a capture, legal en passant, checkmate, stalemate, promotion, ten castling configurations, counters, malformed/noncanonical FENs, missing/extra/corrupted board data, incorrect JSON types and metadata, duplicate JSON keys, duplicate FENs inside and across partitions, malformed JSONL, incorrect dataset sizes, PGN bot/variant filters, replay and sample spacing. Current execution evidence is in `reports/unit_tests.txt` and `reports/unit_tests.xml`.

The statistical script requires a PASS audit and matching dataset/provenance hashes before publishing results. `statistics.json` includes separate per-split distributions and definitions, source processing/rejection counts, and the complete validation summary.

## Observed diversity

| Property | Actual count/value |
|---|---:|
| Unique FENs | 100,000 |
| White / Black to move | 49,905 / 50,095 |
| Average / minimum / maximum pieces | 22.9821 / 2 / 32 |
| Opening / middlegame / endgame heuristic | 25,700 / 66,891 / 7,409 |
| Positions with / without castling rights | 39,803 / 60,197 |
| Recorded en passant target | 4,808 |
| Legal en passant capture available | 137 |
| Side to move in check (including mate) | 11,945 |
| Checkmate / stalemate | 3,737 / 98 |
| After a promotion somewhere in game history | 4,316 |
| A promoted piece currently remains, verified by history | 3,407 |
| Immediately after a promotion move | 1,587 |
| Five or fewer pieces | 1,761 |

White-to-move percentages are 49.8775% / 49.12% / 50.91% in train/validation/test. Average piece counts are 22.8728 / 23.1576 / 23.6809. Rare-case proportions intentionally differ because training and validation prioritize final positions and promotions; the test contains 78 mates, one stalemate and 211 positions after a historical promotion. Do not interpret the aggregate mate percentage as the natural frequency in all Lichess positions. Full piece-count, fullmove-number and castling-rights distributions are in the JSON report.

## Limitations and experimental discipline

The delivered sample comes from an early, temporally restricted prefix of one archive, with a selected UTCDate range of 2012-12-31 to 2013-01-04. It reflects historical rated online play, its player population, time controls, repeated opponents and openings. It does not represent modern Lichess, all human chess, over-the-board play or uniformly distributed legal chess states. Player identities are not separated across partitions. Future work can use additional months or a pre-registered whole-archive sampling design if temporal or population representativeness is necessary.

Exact six-field FEN deduplication and game separation do not eliminate semantic similarity. **72 distinct four-field position keys** (placement, turn, castling, en passant, ignoring counters) occur in more than one split. Related openings, transpositions, near-identical boards and the same move sequence in different games may also remain. This is disclosed rather than hidden; the present acceptance rule requires exact FEN uniqueness, not semantic or opening-family disjointness. A future board-generalization study may require stricter grouping and regenerated quotas.

python-chess position validity checks do not alone prove historical reachability; replay from the standard start supplies a legal trajectory for these examples. The converter and portions of the audit share python-chess as a trusted chess reference, so common-library defects remain possible despite independent JSON reconstruction. Dependency versions, legal replay, unit tests and checksums improve auditability but do not eliminate all software risk.

Keep the primary test files sealed during later development: train or fine-tune only on `train.jsonl`, use `validation.jsonl` for model selection and hyperparameters, and evaluate the frozen final method once on `test.jsonl`. Descriptive test-set audits in this project verify the data; they perform no model evaluation or tuning. Rare-case subsets may be reported separately with explicit selection criteria. Future experimental accuracy metrics and compute/human-effort measurements are outside this pipeline.

## Suggested supervisor review

Start with `reports/supervisor_summary.md`, this README, `reports/validation_report.txt`, `reports/statistics.json`, `reports/reproducibility_report.json` and the unit-test evidence. Then inspect several lines from each processed JSONL, `config.json`, `scripts/fen_to_json.py` and `scripts/validate_dataset.py`. For source auditing, show `data/raw/source_metadata.json`, `reports/generation_manifest.json` and selected rows of the provenance sidecar. The compressed source is retained locally and excluded from Git.

## Primary references

- [Lichess Open Database: archives, CC0 statement, BOT tags and export notes](https://database.lichess.org/)
- [Official archive download list](https://database.lichess.org/standard/list.txt)
- [Official archive SHA-256 list](https://database.lichess.org/standard/sha256sums.txt)
- [python-chess core documentation: validity, FEN, en passant and promoted-piece tracking](https://python-chess.readthedocs.io/en/latest/core.html)
- [python-chess PGN documentation](https://python-chess.readthedocs.io/en/latest/pgn.html)
