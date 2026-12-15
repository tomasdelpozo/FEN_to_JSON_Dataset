"""Five validation positions x five retrieval depths; shared persistent inference ledger."""
import argparse,fcntl,hashlib,json,os,sqlite3,sys,time,traceback
from pathlib import Path
HOME=Path.home();ROOT=Path(__file__).resolve().parent;OLD=HOME/'fen-json-rag-20261120';sys.path[:0]=[str(OLD),str(HOME/'tfm-ai-lab'),str(HOME/'nemotron-fen-study-20261112')]
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import lab
from evaluation import parse,score
from fen_validation import evaluate
import importlib.util
spec=importlib.util.spec_from_file_location('gpu_guard',HOME/'nemotron-fen-study-20261112/runner.py');guard=importlib.util.module_from_spec(spec);spec.loader.exec_module(guard)
TASK='Convert the FEN into exactly one JSON object with exactly these keys: board, turn, castling, en_passant, halfmove_clock, fullmove_number. The board maps every occupied square to its case-sensitive FEN piece symbol; omit empty squares. FEN ranks run from 8 to 1 and files a to h; digits count empty squares. Copy turn, castling and en_passant exactly from FEN, including -; the two clocks are integers. Output JSON only, with no explanation.'
DEPTHS=(5,10,15,20,25); BUDGET=200
D=json.loads((ROOT/'pilot.json').read_text());positions=D['positions'];model=next(x for x in lab.catalog() if x['name']=='Qwen2.5 1.5B')
def prompt(p,k):
 s=TASK+'\n'
 for e in p['examples'][:k]:s+='\nExample FEN: '+e['fen']+'\nExample JSON: '+json.dumps(e['json'],separators=(',',':'))+'\n'
 return s+'\nFEN: '+p['fen']+'\nJSON:'
def preflight():
 from transformers import AutoTokenizer,AutoConfig
 t=AutoTokenizer.from_pretrained(model['repo'],local_files_only=True,trust_remote_code=False);cfg=AutoConfig.from_pretrained(model['repo'],local_files_only=True,trust_remote_code=False); limit=cfg.max_position_embeddings
 lengths=[]
 for p in positions:
  text=t.apply_chat_template([{'role':'user','content':prompt(p,25)}],tokenize=False,add_generation_prompt=True);n=len(t(text,add_special_tokens=False)['input_ids']);lengths.append(n)
  if n+2048>limit:raise RuntimeError(f'Context too long: {n}+2048 > {limit}')
 print('PREFLIGHT context_limit',limit,'25-example input tokens',lengths,'plus up to 2048 output tokens',flush=True)
 return lengths
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--preflight',action='store_true');a=ap.parse_args()
 lengths=preflight()
 if a.preflight:return
 with (OLD/'runner.lock').open('a') as lk:
  fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
  db=sqlite3.connect(OLD/'results.sqlite3',timeout=30);db.execute('PRAGMA synchronous=FULL')
  for k in DEPTHS:
   for p in positions:db.execute('INSERT OR IGNORE INTO jobs(id,model,condition,position,state) VALUES(?,?,?,?,?)',(f'pilot25|{k}|{p["id"]}',model['name'],f'pilot_rag_{k}',p['id'],'pending'))
  db.commit()
  uncertain=db.execute("select count(*) from jobs where id like 'pilot25|%' and state='reserved'").fetchone()[0]
  if uncertain:raise RuntimeError('Pilot contains interrupted reserved request; inspect before resume')
  guard.gpu_clear();tok,instance,loadtime=lab.engine_load(model);lab._ACTIVE.update(repo=model['repo'],loaded=(tok,instance,loadtime))
  import torch
  try:
   for k in DEPTHS:
    for p in positions:
     id=f'pilot25|{k}|{p["id"]}';state=db.execute('select state from jobs where id=?',(id,)).fetchone()[0]
     if state!='pending':continue
     guard.gpu_clear();q=prompt(p,k);formatted=tok.apply_chat_template([{'role':'user','content':q}],tokenize=False,add_generation_prompt=True);inputs=tok(formatted,return_tensors='pt',add_special_tokens=False).to('cuda');n=int(inputs['input_ids'].shape[-1]);
     if n+2048>instance.config.max_position_embeddings:raise RuntimeError('Context overflow before reservation')
     request={'fen':p['fen'],'position':p['id'],'validation_id':p['source_id'],'pieces':p['pieces'],'reference':p['reference'],'model':model,'condition':f'RAG top-{k}','k':k,'prompt':q,'retrieved_example_ids':[e['source_id'] for e in p['examples'][:k]],'retrieval_seconds':p['retrieval_seconds'],'input_tokens':n,'temperature':0,'max_new_tokens':2048,'load_seconds':loadtime}
     db.execute('BEGIN IMMEDIATE');used=db.execute("select count(*) from jobs where state!='pending'").fetchone()[0]
     if used>=BUDGET:db.rollback();raise RuntimeError('200-request budget exhausted')
     if db.execute("update jobs set state='reserved',request_json=? where id=? and state='pending'",(json.dumps(request),id)).rowcount!=1:db.rollback();raise RuntimeError('duplicate reservation')
     db.commit();print('START',f'k={k}',p['id'],f'pieces={p["pieces"]}',f'input_tokens={n}',f'budget={used+1}/200',flush=True)
     started=time.monotonic();torch.cuda.reset_peak_memory_stats()
     try:
      with torch.inference_mode():out=instance.generate(**inputs,max_new_tokens=2048,do_sample=False,repetition_penalty=1.0,pad_token_id=tok.eos_token_id,max_time=600)
      generated=out[0][n:];raw=tok.decode(generated,skip_special_tokens=True)
      try:v=parse(raw);json_ok=True
      except (ValueError,TypeError):v=None;json_ok=False
      strict=score(v,p['reference']);lenient=evaluate(raw,p['reference']);metrics={'seconds':time.monotonic()-started,'output_tokens':len(generated),'gpu_peak_allocated_gib':round(torch.cuda.max_memory_allocated()/1024**3,3),'input_tokens':n,'time_or_output_limit_possible':len(generated)>=2048 or time.monotonic()-started>=599}
      result={'raw_output':raw,'strict_json':json_ok,'parsed_json':v,'evaluation':strict,'relaxed_extracted_json':lenient['json_extracted'],'relaxed_schema':lenient['schema_correct'],'relaxed_exact':lenient['semantic_correct'],'metrics':metrics,'error':None};newstate='completed'
     except Exception as e:
      result={'error':repr(e),'traceback':traceback.format_exc(),'metrics':{'seconds':time.monotonic()-started}};newstate='failed'
     db.execute('update jobs set state=?,result_json=? where id=?',(newstate,json.dumps(result,ensure_ascii=False),id));db.commit()
     print('RESULT',f'k={k}',p['id'],f'state={newstate}',f'strict_json={result.get("strict_json")}',f'schema={result.get("evaluation",{}).get("schema_valid")}',f'exact={result.get("evaluation",{}).get("exact_match")}',f'relaxed_schema={result.get("relaxed_schema")}',f'relaxed_exact={result.get("relaxed_exact")}',f'seconds={result["metrics"]["seconds"]:.1f}',f'error={result.get("error")}',flush=True)
     if newstate=='failed':raise RuntimeError('Pilot paused after generation failure; completed results preserved')
     del inputs,out,generated;torch.cuda.empty_cache()
  finally:lab.release_active();db.close()
 print('PILOT_FINISHED',flush=True)
if __name__=='__main__':main()

