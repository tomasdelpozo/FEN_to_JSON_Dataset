"""Codex-generated. Verifies the follow-up protocol without inference."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1] / "source"
sys.path.insert(0, str(SOURCE))
from run_high_budget import affected
from run_pilot import build_generator


class HighBudgetTest(unittest.TestCase):
    def test_selects_second_retries_with_a_length_stop_only(self):
        rows = [{"position": case} for case in ("001", "002", "005")]
        records = [
            {"id": case, "attempt": 2, "event": "reserved", "prompt": "p" + case}
            for case in ("001", "002", "005")
        ] + [
            {"id": case, "attempt": 2, "event": "response",
             "response": {"finish": "stop" if case == "002" else "length"}}
            for case in ("001", "002", "005")
        ]
        self.assertEqual([(row["position"], prompt) for row, prompt in affected(records, rows)],
                         [("001", "p001"), ("005", "p005")])

    def test_context_blocks_generation_and_allowed_request_keeps_cap(self):
        server = SimpleNamespace(ctx=8192)
        guard = lambda: None
        settings = {"max_tokens": 4096}
        generate = build_generator(server, guard, settings)
        with patch("run_pilot.call_json", side_effect=[{"prompt": "rendered"}, {"tokens": list(range(4097))}]) as call:
            with self.assertRaises(ValueError):
                generate("input", float("inf"))
            self.assertEqual([x.args[1] for x in call.call_args_list], ["/apply-template", "/tokenize"])
        payload = {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}], "usage": {}}
        with patch("run_pilot.call_json", side_effect=[{"prompt": "rendered"}, {"tokens": [1, 2]}, payload]) as call:
            self.assertEqual(generate("input", float("inf"))["requested_max_tokens"], 4096)
            self.assertEqual(call.call_args.args[1], "/v1/chat/completions")
            self.assertEqual(call.call_args.args[2]["max_tokens"], 4096)


if __name__ == "__main__":
    unittest.main()

