"""Run the complete reproducible pipeline and retain execution evidence."""
import argparse
import json
import subprocess
import sys
from common import ROOT, SPLITS, sha256, write_json


def run(script):
    print(f"\nRunning {script}", flush=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / script)], cwd=ROOT, check=True)


def fingerprints():
    paths = [ROOT / "data/processed" / f"{s}.jsonl" for s in SPLITS]
    paths += [ROOT / "reports/provenance.jsonl"]
    return {str(p.relative_to(ROOT)): sha256(p) for p in paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-reproducibility", action="store_true", help="Generate twice and require byte-identical dataset/provenance files")
    args = parser.parse_args()
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    tests = subprocess.run([sys.executable, "-m", "pytest", "-q", "--junitxml=reports/unit_tests.xml"],
                           cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    (reports / "unit_tests.txt").write_text(tests.stdout + tests.stderr, encoding="utf-8")
    print(tests.stdout, flush=True)
    tests.check_returncode()
    run("download_games.py")
    run("generate_dataset.py")
    if args.verify_reproducibility:
        first = fingerprints()
        run("generate_dataset.py")
        second = fingerprints()
        result = {"status": "PASS" if first == second else "FAIL", "first_run_sha256": first,
                  "second_run_sha256": second,
                  "scope": "Two independent full generation executions; exact bytes of all three JSONL files and the provenance sidecar. Timing fields in the generation manifest are intentionally excluded."}
        write_json(reports / "reproducibility_report.json", result)
        if first != second:
            raise ValueError("Reproducibility check failed")
        print("PASS: two full generations produced identical SHA-256 fingerprints", flush=True)
    run("validate_dataset.py")
    run("generate_statistics.py")
    print("\nPASS: complete dataset pipeline finished successfully", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
