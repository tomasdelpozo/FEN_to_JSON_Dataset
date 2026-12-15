"""Re-score the six archived December Qwen responses without model inference."""

import json

from audit_saved import WORKSPACE, parse, reference, score


def exact(text, expected):
    try:
        candidate = parse(text)
    except (TypeError, ValueError):
        return False
    return score(candidate, expected)["exact_match"]


def main():
    screening = WORKSPACE / "historical_results/cribado_15/resultados_finales.json"
    original = json.loads(screening.read_bytes())["jobs"]
    suffix = "<|im_end|>\n<|endoftext|>"
    cases = {
        "Qwen3 8B": ("screening_followups/qwen3-8b-p*-original.json", (3, 3)),
        "Qwen3.5 9B": ("qwen35_followup/case-*.json", (0, 3)),
    }
    for model, (pattern, expected_counts) in cases.items():
        jobs = [job for job in original if job["model"] == model]
        assert [job["result"]["finish_reason"] for job in jobs] == [
            "time_limit", "skipped_time", "skipped_time"
        ]
        assert not jobs[0]["result"]["evaluation"].get("fully_correct")
        paths = sorted((WORKSPACE / "phoenix").glob(pattern))
        assert len(paths) == len(jobs) == 3
        strict_count = 0
        cleaned_count = 0
        for path, job in zip(paths, jobs):
            row = json.loads(path.read_bytes())
            expected = reference(row["fen"])
            assert row["position_id"] == job["position_id"]
            assert row["reference"] == expected and row["finish_reason"] == "eos"
            final = row["final_response"].rstrip()
            strict = exact(row["final_response"], expected)
            if model == "Qwen3.5 9B":
                assert final.endswith(suffix)
                assert strict == row["strict_exact"]
            else:
                assert strict == row["screening_score"]["exact_match"]
            cleaned = exact(final.removesuffix(suffix), expected)
            strict_count += strict
            cleaned_count += cleaned
            print(f"{model} {row['position_id']}: strict={strict}, "
                  f"after suffix removal={cleaned}, seconds={row['elapsed_s']:.2f}")
        assert (strict_count, cleaned_count) == expected_counts
        print(f"{model}: {strict_count}/3 strict, {cleaned_count}/3 after suffix removal")


if __name__ == "__main__":
    main()
