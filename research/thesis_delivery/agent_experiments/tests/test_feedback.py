"""Codex-generated tests. Synthetic fixtures and mocked calls only."""
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "fen_json_rag_experiment"),
                str(ROOT / "thesis_delivery/agent_experiments/source")]
from feedback import Trace, evaluate, run_case, validate
from run_pilot import previous_attempts

BASE = {"board": {"e1": "K", "e8": "k"}, "turn": "w", "castling": "-", "en_passant": "-",
        "halfmove_clock": 0, "fullmove_number": 10}
GOOD = json.dumps(BASE)
FEN = "4k3/8/8/8/8/8/8/4K3 w - - 0 10"


class ValidatorTest(unittest.TestCase):
    def test_strict_parse_and_duplicates(self):
        fence = chr(96) * 3
        for raw in ('{', 'null', '[]', 'NaN', fence + 'json\n' + GOOD + '\n' + fence,
                    GOOD.replace('"e1": "K"', '"e1": "K", "e1": "R"'),
                    GOOD.replace('"turn": "w"', '"turn": "w", "turn": "b"')):
            with self.subTest(raw=raw):
                self.assertTrue(validate(raw)[1])

    def test_schema_and_material(self):
        for key, value in (("turn", "x"), ("fullmove_number", 0), ("halfmove_clock", True),
                           ("en_passant", "a7"), ("castling", "qK"), ("board", []),
                           ("board", {"i7": "K", "a1": "?"}),
                           ("board", {"e1": "K", "e8": "k", "a8": "P"}),
                           ("board", {"e1": "K", "e8": "k", **{
                               f"{f}{r}": "P" for f in "abc" for r in "234"}}),
                           ("board", {**{f"{f}{r}": "q" for f in "abcdefgh" for r in "2345"},
                                      "e1": "K", "e8": "k"})):
            with self.subTest(key=key, value=value):
                self.assertTrue(validate(json.dumps({**BASE, key: value}))[1])

    def test_promoted_piece_and_oracle_separation(self):
        value = {**BASE, "board": {**BASE["board"], "a2": "Q", "b2": "Q"}}
        self.assertFalse(validate(json.dumps(value))[1])
        metrics = evaluate(json.dumps(value), BASE)
        self.assertTrue(metrics["validator_pass"])
        self.assertFalse(metrics["exact_match"])
        self.assertAlmostEqual(metrics["piece_precision"], .5)
        self.assertAlmostEqual(metrics["piece_recall"], 1)
        self.assertAlmostEqual(metrics["piece_f1"], 2/3)
        self.assertAlmostEqual(metrics["square_accuracy"], 62/64)

    def test_invalid_board_metric_missing(self):
        metrics = evaluate('{"board":{"i9":"X"}}', BASE)
        self.assertIsNone(metrics["piece_f1"])
        self.assertFalse(metrics["exact_match"])

    def test_schema_fields(self):
        self.assertTrue(validate(json.dumps({**BASE, "extra": 0}))[1])
        missing = {k: v for k, v in BASE.items() if k != "board"}
        self.assertTrue(validate(json.dumps(missing))[1])


class LoopTest(unittest.TestCase):
    def exercise(self, initial, responses, budget=600, calls=0, previous=None):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "trace.jsonl"
            trace = Trace(path)
            trace.calls = calls
            queue = iter(responses)

            def generate(prompt, deadline):
                self.assertIn(FEN, prompt)
                answer = next(queue)
                if isinstance(answer, Exception):
                    raise answer
                return {"text": answer, "finish": "stop"}

            try:
                result = run_case("mock", FEN, initial, generate, trace, time.monotonic() + budget,
                                  previous=previous)
            finally:
                trace.close()
            return result, [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def test_valid_baseline_stops(self):
        result, events = self.exercise(GOOD, [])
        self.assertEqual(result, (GOOD, 0, "validated"))
        self.assertEqual([x["event"] for x in events], ["candidate", "case_end"])

    def test_success_and_durable_order(self):
        result, events = self.exercise("{}", ["{", GOOD])
        self.assertEqual(result, (GOOD, 2, "validated"))
        self.assertEqual([x["event"] for x in events],
                         ["candidate", "reserved", "response", "candidate",
                          "reserved", "response", "candidate", "case_end"])
        self.assertEqual(events[5]["response"]["text"], GOOD)
        self.assertIn("Missing fields", events[1]["prompt"])
        self.assertNotIn(GOOD, events[1]["prompt"])

    def test_two_retries(self):
        result, events = self.exercise("{}", ["{", "[]"])
        self.assertEqual(result, ("[]", 2, "retry_limit"))
        self.assertEqual(sum(event["event"] == "reserved" for event in events), 2)

    def test_budget_and_deadline(self):
        for kwargs in ({"budget": 0}, {"calls": 15}):
            result, events = self.exercise("{}", [], **kwargs)
            self.assertEqual(result, ("{}", 0, "budget"))
            self.assertFalse(any(event["event"] == "reserved" for event in events))

    def test_error_preserves_candidate(self):
        result, events = self.exercise("{}", [TimeoutError()])
        self.assertEqual(result, ("{}", 0, "call_error"))
        self.assertEqual(events[2]["error_type"], "TimeoutError")

    def test_resume_uses_only_remaining_attempt(self):
        result, events = self.exercise("{}", [GOOD], calls=1, previous=(1, "{"))
        self.assertEqual(result, (GOOD, 2, "validated"))
        self.assertEqual([x["attempt"] for x in events if x["event"] == "reserved"], [2])

    def test_registry_preserves_unknown_reservations(self):
        baseline = [{"position": "mock", "result": {"raw_output": GOOD}}]
        events = [
            {"event": "start", "live": True},
            {"event": "baseline", "id": "mock", "raw": GOOD},
            {"event": "reserved", "id": "mock", "attempt": 1},
            {"event": "end"},
        ]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "trace.jsonl"
            path.write_text("\n".join(map(json.dumps, events)), encoding="utf-8")
            self.assertEqual(previous_attempts([path], baseline), (1, {}, {"mock"}))
            with self.assertRaises(ValueError):
                previous_attempts([path, path], baseline)


if __name__ == "__main__":
    unittest.main()

