"""Download the small official archive once; verify its published SHA-256."""
import json
import sys
import time
from datetime import datetime, timezone
from urllib.request import Request, urlopen
from common import ROOT, config, raw_path, sha256, write_json


def main():
    cfg = config()
    path = raw_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = ROOT / "data/raw/source_metadata.json"
    if path.exists():
        if sha256(path) != cfg["source_sha256"]:
            raise ValueError(f"Existing archive has incorrect SHA-256: {path}")
        if metadata.exists():
            print(f"Verified existing archive: {path}")
            return
        response_headers = {}
        acquisition = "Verified pre-existing or manually downloaded archive"
    else:
        partial = path.with_suffix(path.suffix + ".part")
        for attempt in range(3):
            try:
                request = Request(cfg["source_url"], headers={"User-Agent": "FEN-to-JSON-MSc-Dataset/1.0"})
                with urlopen(request, timeout=60) as response, partial.open("wb") as output:
                    response_headers = dict(response.headers)
                    downloaded = 0
                    while chunk := response.read(1024 * 1024):
                        output.write(chunk)
                        downloaded += len(chunk)
                        print(f"Downloaded {downloaded / 1024**2:.1f} MiB", flush=True)
                if sha256(partial) != cfg["source_sha256"]:
                    raise ValueError("Downloaded archive SHA-256 does not match official checksum")
                partial.replace(path)
                break
            except (OSError, ValueError) as exc:
                if attempt == 2:
                    raise RuntimeError(
                        f"Download failed: {exc}. Manually save {cfg['source_url']} to {path}, then rerun."
                    ) from exc
                time.sleep(2)
        acquisition = "Full official compressed archive downloaded via HTTPS"
    write_json(metadata, {
        "url": cfg["source_url"], "archive": path.name, "month": cfg["archive_month"],
        "license": cfg["license"], "license_source": "https://database.lichess.org/",
        "checksum_source": "https://database.lichess.org/standard/sha256sums.txt",
        "sha256": sha256(path), "bytes": path.stat().st_size,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "acquisition": acquisition, "response_headers": response_headers,
        "human_filter_limitation": "Rated standard archive; excludes BOT titles, AI headers and anonymous players. Historical unmarked automation cannot be independently ruled out."
    })
    print(f"PASS: archive verified: {path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
