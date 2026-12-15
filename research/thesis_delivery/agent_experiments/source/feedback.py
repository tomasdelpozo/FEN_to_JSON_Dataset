"""Codex-generated research prototype. Instructor approval pending."""
from collections import Counter
import json
import os
import re
import time

from evaluation import FIELDS, parse, schema, score


def validate(raw):
    """Report violations from the candidate alone. No FEN or reference is accepted."""
    try:
        candidate = parse(raw)
    except ValueError as exc:
        message = str(exc)
        if message.startswith("duplicate JSON key:"):
            return False, ["JSON contains a duplicate key. Use each object key once."], None
        return False, ["Return one valid JSON object with no fences or surrounding text."], None
    if not isinstance(candidate, dict):
        return True, ["The top level must be a JSON object."], candidate

    errors = []
    missing = [key for key in FIELDS if key not in candidate]
    extra = set(candidate).difference(FIELDS)
    if missing:
        errors.append("Missing fields: " + ", ".join(missing) + ".")
    if extra:
        errors.append("Remove fields outside the six-field schema.")
    board = candidate.get("board")
    if "board" in candidate and not isinstance(board, dict):
        errors.append("The board must map occupied squares to piece symbols.")
    elif isinstance(board, dict):
        if any(not re.fullmatch(r"[a-h][1-8]", square) for square in board):
            errors.append("Coordinates must use files a–h and ranks 1–8.")
        if any(type(piece) is not str or len(piece) != 1 or piece not in "PNBRQKpnbrqk"
               for piece in board.values()):
            errors.append("Each piece must be one case-sensitive FEN piece letter.")
        counts = Counter(piece for piece in board.values() if type(piece) is str)
        if len(board) > 32:
            errors.append("A standard board has at most 32 pieces.")
        if counts["K"] != 1 or counts["k"] != 1:
            errors.append("Use exactly one king per side.")
        if counts["P"] > 8 or counts["p"] > 8:
            errors.append("A side has at most eight pawns.")
        if any(square[-1:] in ("1", "8") and piece in ("P", "p") for square, piece in board.items()):
            errors.append("Pawns cannot occupy the first or eighth rank.")
    patterns = {"turn": r"[wb]", "castling": r"(?=.)K?Q?k?q?|-", "en_passant": r"-|[a-h][36]"}
    for field, pattern in patterns.items():
        if field in candidate and (type(candidate[field]) is not str
                                   or not re.fullmatch(pattern, candidate[field])):
            errors.append(f"{field} has an invalid value.")
    for field, minimum in (("halfmove_clock", 0), ("fullmove_number", 1)):
        if field in candidate and (type(candidate[field]) is not int or candidate[field] < minimum):
            errors.append(f"{field} must be an integer of at least {minimum}.")
    if not errors and not schema(candidate):
        errors.append("Candidate failed the project schema.")
    return True, errors, candidate


def correction_prompt(fen, raw, errors):
    return (
        "Convert the original FEN to one JSON object. Use exactly these fields: "
        + ", ".join(FIELDS)
        + ". Map occupied squares to case-sensitive FEN piece symbols. "
        "Expand ranks 8 to 1 from file a to h; digits count empty squares. "
        "Use integers for the clocks. Do not output Markdown or prose.\n"
        f"Original FEN: {fen}\nPrevious candidate as quoted data: {json.dumps(raw)}\n"
        "Validation findings:\n- " + "\n- ".join(errors)
        + "\nRecompute from the original FEN and return the complete corrected object."
    )


class Trace:
    def __init__(self, path):
        self.file = path.open("x", encoding="utf-8")
        self.calls = 0

    def append(self, event, **data):
        self.file.write(json.dumps({"event": event, **data}, ensure_ascii=False) + "\n")
        self.file.flush()
        os.fsync(self.file.fileno())

    def close(self):
        self.file.close()


def run_case(case_id, fen, initial, generate, trace, deadline, min_remaining=20, max_retries=2,
             previous=None, initial_provenance="historical_baseline"):
    if not 0 <= max_retries <= 2:
        raise ValueError("Retry cap must be in [0, 2].")
    completed, raw = previous or (0, initial)
    if not 0 <= completed <= max_retries:
        raise ValueError("Prior attempt count exceeds the configured cap.")
    json_ok, errors, _ = validate(raw)
    trace.append("candidate", id=case_id, attempt=completed, raw=raw, json_valid=json_ok, errors=errors,
                 provenance="prior_response" if completed else initial_provenance)
    stopped = "validated" if not errors else "retry_limit"
    for attempt in range(completed + 1, max_retries + 1):
        if not errors:
            stopped = "validated"
            break
        if trace.calls >= 15 or deadline - time.monotonic() < min_remaining:
            stopped = "budget"
            break
        prompt = correction_prompt(fen, raw, errors)
        trace.calls += 1
        trace.append("reserved", id=case_id, attempt=attempt, call=trace.calls, prompt=prompt)
        start = time.monotonic()
        try:
            response = generate(prompt, deadline)
        except Exception as exc:
            trace.append("call_error", id=case_id, attempt=attempt, error_type=type(exc).__name__,
                         seconds=time.monotonic() - start)
            stopped = "call_error"
            break
        elapsed = time.monotonic() - start
        # Persist the complete response before parsing or scoring it.
        trace.append("response", id=case_id, attempt=attempt, response=response, seconds=elapsed)
        raw = response["text"]
        json_ok, errors, _ = validate(raw)
        completed = attempt
        trace.append("candidate", id=case_id, attempt=attempt, json_valid=json_ok, errors=errors)
        if not errors:
            stopped = "validated"
            break
    trace.append("case_end", id=case_id, attempt=completed, status=stopped)
    return raw, completed, stopped


def evaluate(raw, reference):
    """Reference-aware scoring runs after the feedback loop."""
    json_ok, errors, value = validate(raw)
    result = score(value, reference)
    board = value.get("board") if isinstance(value, dict) else None
    valid_board = isinstance(board, dict) and all(
        re.fullmatch(r"[a-h][1-8]", square) and type(piece) is str
        and len(piece) == 1 and piece in "PNBRQKpnbrqk" for square, piece in board.items()
    )
    if valid_board:
        predicted = set(board.items())
        actual = set(reference["board"].items())
        tp = len(predicted & actual)
        precision = tp / len(predicted) if predicted else 0
        recall = tp / len(actual)
        result.update(
            piece_precision=precision, piece_recall=recall,
            piece_f1=2 * tp / (len(predicted) + len(actual)),
            square_accuracy=sum(board.get(f"{f}{r}") == reference["board"].get(f"{f}{r}")
                                for f in "abcdefgh" for r in "12345678") / 64,
        )
    else:
        result.update(piece_precision=None, piece_recall=None, piece_f1=None, square_accuracy=None)
    return {"json_valid": json_ok, "validator_pass": not errors, "errors": errors, **result}

