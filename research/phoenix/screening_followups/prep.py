import json
from pathlib import Path
src=Path.home()/"fen-screening-20261113/results.json"
j=json.loads(src.read_bytes())
assert [p["id"] for p in j["design"]["positions"]]==["validation:9955","validation:1398","validation:8800"]
manifest={"archive_sha256":"e2120f9e94e66e6f9429a22bf9f1230fa34153c095b28839117fdb817198cc1e",
"models":{"Qwen3 4B":{"slug":"qwen3-4b","rev":"1cfa9a7208912126459214e8b04321603b3df60c"},"Qwen3 8B":{"slug":"qwen3-8b","rev":"b968826d9c46dd6066d109eabc6255188de91218"},"DeepSeek R1 Distill Qwen 7B":{"slug":"deepseek-7b","rev":"916b56a44061fd5cd7d6a8fb632557ed4f724f60"},"Gemma 3 4B":{"slug":"gemma3-4b","rev":"093f9f388b31de276ce2de164bdc2081324b9767"},"Gemma 4 E4B":{"slug":"gemma4-e4b","rev":"4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"},"LiquidAI LFM3 1.7B":{"slug":"lfm3-1.7b","rev":"cd0c74c575b5c416f3011b5b4c298077f26ca8c2"}}}
with Path("manifest.json").open("x",encoding="utf-8") as file:
    json.dump(manifest,file,indent=2)
