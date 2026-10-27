"""Shared paths, deterministic partitioning, and source I/O."""
import hashlib
import io
import json
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "validation", "test")


def config():
    result = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    sizes = [result[f"{s}_size"] for s in SPLITS]
    if any(type(n) is not int or n <= 0 for n in sizes):
        raise ValueError("Split sizes must be positive integers")
    if sum(sizes) != result["total_examples"]:
        raise ValueError("Split sizes do not sum to total_examples")
    if result["chess_variant"] != "standard":
        raise ValueError("Only standard chess is supported")
    return result


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def raw_path(cfg):
    return ROOT / "data" / "raw" / cfg["source_url"].rsplit("/", 1)[1]


def game_split(game_id, cfg):
    digest = hashlib.sha256(f'{cfg["random_seed"]}:{game_id}'.encode()).digest()
    slot = int.from_bytes(digest[:8], "big") % cfg["total_examples"]
    if slot < cfg["train_size"]:
        return "train"
    if slot < cfg["train_size"] + cfg["validation_size"]:
        return "validation"
    return "test"


@contextmanager
def open_pgn(path):
    if Path(path).suffix == ".zst":
        import zstandard
        with Path(path).open("rb") as compressed:
            with zstandard.ZstdDecompressor().stream_reader(compressed) as reader:
                with io.TextIOWrapper(reader, encoding="utf-8", errors="strict") as text:
                    yield text
    else:
        with Path(path).open(encoding="utf-8", errors="strict") as text:
            yield text
