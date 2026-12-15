"""Single-process SQLite reservation ledger and inference runner (Linux/Phoenix)."""
import argparse,datetime,fcntl,hashlib,json,os,sqlite3,subprocess,sys,time,traceback,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parent; HOME=Path.home(); os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TFM_GGUF_CTX='8192')
sys.path[:0]=[str(HOME/'tfm-ai-lab'),str(HOME/'nemotron-fen-study-20261112')]
import lab
import importlib.util
spec=importlib.util.spec_from_file_location('prior_gpu_guard',HOME/'nemotron-fen-study-20261112/runner.py'); prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior);gpu_clear=prior.gpu_clear
from core import split_reasoning
from evaluation import parse,score

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def atomic(path,obj):
 tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf8'); os.replace(tmp,path)
def load(name):return json.loads((ROOT/name).read_text(encoding='utf8'))
def status(state,**kw):atomic(ROOT/'status.json',{'state':state,'updated_utc':now(),**kw})
BUDGET=200
CONDITIONS=[('Qwen2.5 1.5B','zero'),('Qwen2.5 1.5B','fixed2'),('Qwen2.5 1.5B','retrieved2'),('Qwen2.5 1.5B','fixed4'),('Qwen2.5 1.5B','retrieved4'),('Nemotron 3.5 Bolt E4B','zero'),('Nemotron 3.5 Bolt E4B','fixed2'),('Nemotron 3.5 Bolt E4B','retrieved2')]
TASK='Convert the FEN into exactly one JSON object with exactly these keys: board, turn, castling, en_passant, halfmove_clock, fullmove_number. The board maps every occupied square to its case-sensitive FEN piece symbol; omit empty squares. FEN ranks run from 8 to 1 and files a to h; digits count empty squares. Copy turn, castling and en_passant exactly from FEN, including -; the two clocks are integers. Output JSON only, with no explanation.'
def make_prompt(fen,examples):
 s=TASK+'\n'
 for ex in examples:s+='\nExample FEN: '+ex['fen']+'\nExample JSON: '+json.dumps(ex['json'],separators=(',',':'))+'\n'
 return s+'\nFEN: '+fen+'\nJSON:'
def init(db):
 db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA synchronous=FULL');db.execute('CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, model TEXT NOT NULL, condition TEXT NOT NULL, position TEXT NOT NULL, state TEXT NOT NULL, request_json TEXT, result_json TEXT)');db.commit()
 fens=load('benchmark_fens.json')
 for model,condition in CONDITIONS:
  for p in fens:db.execute('INSERT OR IGNORE INTO jobs(id,model,condition,position,state) VALUES(?,?,?,?,?)',(model+'|'+condition+'|'+p['id'],model,condition,p['id'],'pending'))
 db.commit()
def reserve(db,id,request):
 db.execute('BEGIN IMMEDIATE'); count=db.execute("SELECT COUNT(*) FROM jobs WHERE state!='pending'").fetchone()[0]
 if count>=BUDGET:db.rollback();raise RuntimeError('Inference budget exhausted')
 cursor=db.execute("UPDATE jobs SET state='reserved',request_json=? WHERE id=? AND state='pending'",(json.dumps(request,ensure_ascii=False),id))
 if cursor.rowcount!=1:db.rollback();raise RuntimeError('Job already reserved')
 db.commit();return count+1
def snapshot(db):
 return dict(db.execute('SELECT state,COUNT(*) FROM jobs GROUP BY state').fetchall())
def infer(model,tok,instance,prompt):
 start=time.monotonic(); messages=[{'role':'user','content':prompt}]
 if model['backend']=='hf':
  import torch
  formatted=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
  inputs=tok(formatted,return_tensors='pt',add_special_tokens=False).to('cuda');n=int(inputs['input_ids'].shape[-1]);
  if n+2048>8192:raise RuntimeError('prompt exceeds configured context')
  with torch.inference_mode():out=instance.generate(**inputs,max_new_tokens=2048,do_sample=False,repetition_penalty=1.0,pad_token_id=tok.eos_token_id,max_time=600)
  generated=out[0][n:];raw=tok.decode(generated,skip_special_tokens=True);finish='length' if len(generated)>=2048 else 'finished_or_timeout';tokens=len(generated)
 else:
  payload={'model':'local','messages':messages,'stream':False,'max_tokens':2048,'temperature':0,'seed':20261120,'top_p':1,'top_k':1,'repeat_penalty':1.0}
  req=urllib.request.Request(instance.url+'/v1/chat/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer '+instance.token})
  with urllib.request.urlopen(req,timeout=900) as response: data=json.loads(response.read())
  choice=data['choices'][0]; msg=choice['message']; raw=msg.get('content') or '';reason=msg.get('reasoning_content');finish=choice.get('finish_reason');tokens=(data.get('usage') or {}).get('completion_tokens');n=(data.get('usage') or {}).get('prompt_tokens')
 return raw,{'reasoning_content':reason if model['backend']=='gguf' else None,'elapsed_s':time.monotonic()-start,'finish_reason':finish,'input_tokens':n,'output_tokens':tokens}
def execute(db,limit,selected_model=None):
 refs=load('benchmark_ground_truth.json'); fens={x['id']:x['fen'] for x in load('benchmark_fens.json')}; demos=load('demonstrations_v3.json'); catalog=lab.catalog(); performed=0
 for modelname,condition in CONDITIONS:
  if selected_model and modelname!=selected_model:continue
  rows=db.execute("SELECT id,position FROM jobs WHERE model=? AND condition=? AND state='pending' ORDER BY position",(modelname,condition)).fetchall()
  if not rows:continue
  model=next(x for x in catalog if x['name']==modelname);gpu_clear()
  if not lab.cached(model['repo']):raise RuntimeError('Model weights unavailable offline: '+modelname)
  tok,instance,loadtime=lab.engine_load(model);lab._ACTIVE.update(repo=model['repo'],loaded=(tok,instance,loadtime))
  try:
   for id,pos in rows:
    gpu_clear(); examples=[] if condition=='zero' else (demos['fixed'] if condition.startswith('fixed') else demos['retrieved'][pos])[:int(condition[-1])]; prompt=make_prompt(fens[pos],examples)
    cache=HOME/'.cache/huggingface/hub'/('models--'+model['repo'].replace('/','--')); ref=cache/'refs/main'; revision=ref.read_text().strip() if ref.exists() else None
    request={'model':model,'model_revision':revision,'position':pos,'fen':fens[pos],'condition':condition,'prompt':prompt,'retrieved_example_ids':[e['source_id'] for e in examples], 'reference':refs[pos], 'temperature':0,'max_output_tokens':2048,'seed':20261120,'model_load_seconds':loadtime,'created_utc':now(),'retrieval_seconds':demos['retrieval_seconds'][pos] if condition.startswith('retrieved') else 0.0,'retrieval_note':'query latency excludes one-time index preparation, separately recorded in demonstrations_v3.json'}
    count=reserve(db,id,request); status('RUNNING',budget_used=count,counts=snapshot(db),last_job=id); start=time.monotonic()
    try:
     raw,metrics=infer(model,tok,instance,prompt); reason,final,mode=split_reasoning(raw)
     try:parsed=parse(raw); valid=True
     except (ValueError,TypeError):parsed=None;valid=False
     result={'raw_output':raw,'final_output':final,'reasoning':reason,'reasoning_separation':mode,'json_parse_success':valid,'parsed_json':parsed,'evaluation':score(parsed,refs[pos]),'metrics':metrics,'error':None,'finished_utc':now()};state='completed'
    except Exception as exc:
     result={'raw_output':None,'json_parse_success':False,'parsed_json':None,'evaluation':score(None,refs[pos]),'metrics':{'elapsed_s':time.monotonic()-start},'error':repr(exc),'traceback':traceback.format_exc(),'finished_utc':now()};state='failed'
    db.execute('UPDATE jobs SET state=?,result_json=? WHERE id=?',(state,json.dumps(result,ensure_ascii=False),id));db.commit();performed+=1
    print(now(),id,state,'budget',count,flush=True);status('RUNNING',budget_used=count,counts=snapshot(db),last_job=id)
    if limit and performed>=limit:return
  finally:
   lab.release_active()
 if not limit:
  status('FINALIZING',counts=snapshot(db));from preliminary_report import generate;report=generate(db,ROOT); subprocess.run(['pdfinfo',str(report)],check=True,stdout=subprocess.DEVNULL); summary=load('summary.json');
  if len(summary.get('groups',[]))!=len(CONDITIONS):raise RuntimeError('Final summary missing conditions')
  counts=snapshot(db)
  if counts.get('pending',0) or counts.get('reserved',0) or counts.get('failed',0):raise RuntimeError('Some jobs are pending, failed or have uncertain outcomes; inspect ledger')
  status('COMPLETED',budget_used=sum(counts.values()),counts=counts)
def verify_manifest():
 manifest=load('manifest_v2.json')
 def digest(path):
  h=hashlib.sha256()
  with path.open('rb') as f:
   for block in iter(lambda:f.read(1048576),b''):h.update(block)
  return h.hexdigest()
 for name,expected in manifest['code_sha256'].items():
  if digest(ROOT/name)!=expected:raise RuntimeError('Experiment file changed: '+name)
 for model in manifest['models']:
  cache=HOME/'.cache/huggingface/hub'/('models--'+model['repo'].replace('/','--'));ref=cache/'refs/main'
  if ref.read_text().strip()!=model['snapshot']:raise RuntimeError('Model revision changed: '+model['repo'])
  for f in model['files']:
   if digest(cache/'snapshots'/model['snapshot']/f['name'])!=f['sha256']:raise RuntimeError('Model file changed: '+f['name'])
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--max-new',type=int,default=0);ap.add_argument('--model');a=ap.parse_args()
 with (ROOT/'runner.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);db=sqlite3.connect(ROOT/'results.sqlite3',timeout=30)
  try:
   init(db)
   verify_manifest()
   if db.execute("SELECT COUNT(*) FROM jobs WHERE state='reserved'").fetchone()[0]:raise RuntimeError('An earlier request has unknown outcome; never retry automatically; inspect ledger')
   status('PREPARING',counts=snapshot(db));execute(db,a.max_new,a.model)
   if a.max_new:status('PREPARING',counts=snapshot(db),note='Smoke run stopped after requested number of jobs')
  except Exception as e:
   status('FAILED',error=repr(e),counts=snapshot(db));raise
  finally:db.close()
if __name__=='__main__':main()
