import hashlib
import json
import os
from pathlib import Path
src = Path(os.environ["SCREENING_ARCHIVE"])
raw = src.read_bytes()
sha = hashlib.sha256(raw).hexdigest()
assert sha in {
    "e2120f9e94e66e6f9429a22bf9f1230fa34153c095b28839117fdb817198cc1e",
    "1648cd67c62dd0cf50b59dd1fd3cc86a274168845bb8c0ae6e97bc23d02747f0",
}
data = json.loads(raw)
selected = data["design"]["positions"]
assert [p["id"] for p in selected] == ["validation:9955", "validation:1398", "validation:8800"]
manifest = {"source_sha256": sha, "positions": selected, "demonstrations": [x["id"] for x in data["design"]["examples"]],
            "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a", "temperature": 0.0, "selection": "original screening positions"}
with Path("manifest.json").open("x", encoding="utf-8") as file:
    json.dump(manifest,file,ensure_ascii=False,indent=2)
