import hashlib,json,os,sys,traceback
from pathlib import Path
h=Path.home()
sys.path[:0]=[str(h/"tfm-ai-lab"),str(h/"nemotron-fen-study-20261112")]
import lab
from runner import req,run_one,gpu_clear
from core import prompt,FIELDS
src=(h/"fen-screening-20261113/results.json").read_bytes()
assert hashlib.sha256(src).hexdigest()=="e2120f9e94e66e6f9429a22bf9f1230fa34153c095b28839117fdb817198cc1e"
data=json.loads(src)
cfg=data["design"]
n=int(sys.argv[1])
mode=sys.argv[2]
pos=cfg["positions"][n-1]
name="LiquidAI LFM3 1.7B"
output=Path(f"lfm3-1.7b-p{n}-{mode}.json")
server=None
row={"model":name,"position_id":pos["id"],"mode":mode}
try:
    spec=next(x for x in lab.catalog() if x["name"]==name)
    spec["gguf_file"]="LFM3-1.7B-Q4_K_M.gguf"
    cached=h/".cache/huggingface/hub/models--LiquidAI--LFM3-1.7B-GGUF"
    assert (cached/"refs/main").read_text().strip()=="cd0c74c575b5c416f3011b5b4c298077f26ca8c2"
    gpu_clear()
    _,server,load=lab.engine_load(spec)
    historical=next(j["result"] for j in data["jobs"] if j["model"]==name and j["position_id"]==pos["id"])
    user=prompt(pos["fen"],5,"guided",cfg["examples"])
    prepared=req(server,"/apply-template",{"messages":[{"role":"user","content":user}]})["prompt"]
    assert prepared==historical["formatted_prompt"]
    count=len(req(server,"/tokenize",{"content":prepared,"add_special":True,"parse_special":True})["tokens"])
    settings={k:v for k,v in historical["sent_parameters"].items() if k not in ("temperature","seed","n_predict","stream","return_tokens")}
    if mode=="grammar":
        schema={"type":"object","properties":{
            "board":{"type":"object","additionalProperties":{"type":"string","enum":list("PNBRQKpnbrqk")}},
            "turn":{"type":"string","enum":["w","b"]},"castling":{"type":"string"},"en_passant":{"type":"string"},
            "halfmove_clock":{"type":"integer"},"fullmove_number":{"type":"integer"}},
            "required":list(FIELDS),"additionalProperties":False}
        settings["json_schema"]=schema
    cfg={**cfg,"sampling":settings,"max_output_tokens":server.ctx-count-1}
    print("GENERATING",name,pos["id"],mode,"context",server.ctx,flush=True)
    row.update(run_one(server,cfg,pos,(pos["id"],0.0,5,"guided",1,20261112)))
    row.update(model=name,mode=mode,load_seconds=load)
    ev=row["evaluation"]
    board=ev.get("board_metrics")
    legal={f+str(k) for f in "abcdefgh" for k in range(1,9)}
    row["square_errors"]=sum(s in legal for kind in ("missing","extra","wrong_piece") for s in board[kind]) if board else None
    row["metadata_correct"]=sum(ev.get("fields",{}).get(k) is True for k in FIELDS[1:]) if ev.get("status")=="complete" else None
    row["metadata_total"]=5 if row["metadata_correct"] is not None else None
except Exception as e:
    row.update(finish_reason="error",error=str(e),traceback=traceback.format_exc())
finally:
    if server is not None:
        server.close()
    with output.open("x",encoding="utf-8") as f:json.dump(row,f,ensure_ascii=False,indent=2)
    print("RESULT",name,n,mode,row.get("finish_reason"),flush=True)
