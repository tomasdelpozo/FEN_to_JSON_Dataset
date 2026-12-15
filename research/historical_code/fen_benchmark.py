"""Restartable FEN benchmark; inference workers are isolated and time bounded."""
import csv, contextlib, datetime, hashlib, json, os, random, re, select, signal, sqlite3, subprocess, sys, time, uuid
from collections import Counter, defaultdict
from pathlib import Path
from fen_validation import evaluate

NAMES=['SmolLM2 135M','Qwen2.5 1.5B','Qwen2.5 7B','Qwen2.5 14B','DeepSeek R1 Distill Qwen 7B','Nemotron 3.5 Bolt E4B']
DATASET=Path.home()/'FEN_to_JSON_Dataset'
PROMPT='''Convert the supplied six-field chess FEN to exactly one JSON object, with no markdown or extra text. Use exactly these six keys: board, turn, castling, en_passant, halfmove_clock, fullmove_number. board is an object mapping only occupied squares (e.g. "e4") to their single FEN piece symbols (uppercase white, lowercase black). Expand digits in the FEN piece placement as empty squares; rank 8 comes first, files a to h. turn is the FEN active-color string "w" or "b". castling is the FEN castling string, or "-". en_passant is the FEN target square even if no capture is legal, or "-". halfmove_clock and fullmove_number are JSON integers. Output valid JSON only.\nFEN: {fen}'''
VERSION='fen-benchmark-1.0'

def tables(db):
 db.executescript('''CREATE TABLE IF NOT EXISTS fen_experiments(id TEXT PRIMARY KEY, created TEXT, status TEXT, config TEXT, updated TEXT);
 CREATE TABLE IF NOT EXISTS fen_results(experiment TEXT, model TEXT, position_id INTEGER, temperature REAL, repetition INTEGER, data TEXT, PRIMARY KEY(experiment,model,position_id,temperature,repetition));''');db.commit()

def stamp(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def environment():
 import platform, importlib.metadata
 versions={}
 for name in ('torch','transformers','bitsandbytes','reportlab','pynvml'):
  try: versions[name]=importlib.metadata.version(name)
  except importlib.metadata.PackageNotFoundError: versions[name]=None
 hashes={}
 for name in ('fen_benchmark.py','fen_validation.py','lab.py'):
  try: hashes[name]=hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
  except OSError: hashes[name]=None
 return {'python':platform.python_version(),'packages':versions,'sha256':hashes}
def commit():
 try: return subprocess.check_output(['git','-C',str(DATASET),'rev-parse','HEAD'],text=True,timeout=10).strip()
 except Exception: return 'unavailable'

def selected(n,seed):
 rows=[]
 with (DATASET/'data/processed/test.jsonl').open(encoding='utf-8') as f:
  for i,line in enumerate(f):
   v=json.loads(line); rows.append({'id':i+1,'fen':v['fen'],'reference':v['json']})
 if n<1 or n>len(rows): raise ValueError('Invalid number of positions')
 return random.Random(seed).sample(rows,n)

def make_config(lab, models, count=20, temps=(0.,.6), repeats=3, repeat_positions=3, seed=42, budget=1800, tokens=512):
 if len(set(temps))!=len(temps) or not temps or any(not 0<=t<=2 for t in temps): raise ValueError('Invalid temperatures')
 if repeats<0 or repeat_positions<0 or budget<=0 or not 32<=tokens<=2048: raise ValueError('Invalid settings')
 items=selected(count,seed)
 chosen=random.Random(seed+1).sample([v['id'] for v in items],min(repeat_positions,count))
 return {'models':models,'positions':items,'temperatures':list(temps),'repeats':repeats,'repeat_ids':chosen,'seed':seed,'budget_s':budget,'tokens':tokens,'context':4096,'prompt':PROMPT,'dataset_commit':commit(),'code_version':VERSION,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'environment':environment(),'hardware':lab.resources(),'generation':{'top_p':0.95,'do_sample': 'temperature > 0','max_new_tokens':tokens,'inference_seeds':'SHA-256 derived from experiment seed, model ID, position ID, temperature, repetition'},'repetitions_enabled':None,'created_utc':stamp()}

def jobs(cfg,model):
 for p in cfg['positions']:
  for t in cfg['temperatures']:
   yield (p,t,0)
 if cfg.get('repetitions_enabled'):
  for p in cfg['positions']:
   if p['id'] in cfg['repeat_ids']:
    for t in cfg['temperatures']:
     for r in range(1,cfg['repeats']+1): yield (p,t,r)

def new_exp(db,cfg):
 tables(db); eid=str(uuid.uuid4()); now=stamp()
 db.execute('INSERT INTO fen_experiments VALUES(?,?,?,?,?)',(eid,now,'pending',json.dumps(cfg,ensure_ascii=False),now));db.commit();return eid

def history(db):
 tables(db)
 return db.execute('SELECT id,created,status FROM fen_experiments ORDER BY created DESC').fetchall()

def get(db,eid):
 row=db.execute('SELECT config,status FROM fen_experiments WHERE id=?',(eid,)).fetchone()
 if not row: raise ValueError('Experiment not found')
 return json.loads(row[0]),row[1]

def state(db,eid,status,cfg):
 db.execute('UPDATE fen_experiments SET status=?,config=?,updated=? WHERE id=?',(status,json.dumps(cfg,ensure_ascii=False),stamp(),eid));db.commit()

def records(db,eid):
 return [json.loads(r[0]) for r in db.execute('SELECT data FROM fen_results WHERE experiment=? ORDER BY model,position_id,temperature,repetition',(eid,))]

def estimate(db,cfg):
 # Per-model observed averages include loading separately; no invented throughput.
 by=defaultdict(list)
 for model,data in db.execute('SELECT model,data FROM fen_results'):
  try:
   met=json.loads(data)['metrics']; sec=met.get('total_s')
   if sec is not None and sec>0: by[model].append(float(sec))
  except (ValueError,KeyError,TypeError): pass
 n=len(cfg['positions'])*len(cfg['temperatures']); extra=len(cfg['repeat_ids'])*len(cfg['temperatures'])*cfg['repeats']
 missing=[m['name'] for m in cfg['models'] if not by[m['name']]]
 if missing: return None,missing
 # Load times are included only when observed; unknown load makes estimate unavailable.
 loads={}
 for model,data in db.execute('SELECT model,data FROM fen_results'):
  try:
   x=json.loads(data).get('metrics',{}).get('load_s')
   if x is not None and x>0: loads.setdefault(model,[]).append(float(x))
  except (ValueError,TypeError): pass
 missing=[m['name'] for m in cfg['models'] if not loads.get(m['name'])]
 if missing: return None,missing
 total=sum(sum(loads[m['name']])/len(loads[m['name']])+(n+extra)*sum(by[m['name']])/len(by[m['name']]) for m in cfg['models'])
 return total,[]

def worker():
 import lab
 try:
  spec=json.loads(sys.stdin.readline()); model=spec['model']
  with contextlib.redirect_stdout(sys.stderr):
   if not lab.cached(model['repo']): raise RuntimeError('Model absent from local cache; downloading disabled')
   tok,obj,load=lab.engine_load(model)
  print(json.dumps({'ready':True,'load_s':load}),flush=True)
  for line in sys.stdin:
   req=json.loads(line)
   try:
    cfg={'temp':req['temp'],'tokens':req['tokens'],'context':req['context'],'load_s':load,'seed':req['seed'],'capture_reasoning':True}
    random.seed(req['seed'])
    if model['backend']=='hf':
     import torch
     torch.manual_seed(req['seed'])
     if torch.cuda.is_available(): torch.cuda.manual_seed_all(req['seed'])
    with contextlib.redirect_stdout(sys.stderr):
     answer,metrics=lab.generate(model,tok,obj,[{'role':'user','content':req['prompt']}],cfg)
    print(json.dumps({'answer':answer,'metrics':metrics},ensure_ascii=False),flush=True)
   except Exception as exc:
    print(json.dumps({'error':repr(exc)}),flush=True)
    return  # Never start another inference if a generation thread may still be running.
 except BaseException as exc:
  print(json.dumps({'error':repr(exc)}),flush=True)
 finally:
  try:
   if hasattr(obj,'close'): obj.close()
  except Exception: pass

class GPUBusy(RuntimeError): pass

# Allow sharing with light compute activity, but do not add load to a heavily
# occupied device. SM utilisation is a conservative proxy, not a throughput guarantee.
GPU_FOREIGN_SM_LIMIT = None
GPU_OBSERVATION = {'shared': False, 'foreign_sm_peak_pct': 0, 'device_sm_peak_pct': 0}

def reset_gpu_observation():
 GPU_OBSERVATION.update(shared=False, foreign_sm_peak_pct=0, device_sm_peak_pct=0)

def gpu_guard():
 import pynvml as n
 try:
  n.nvmlInit(); h=n.nvmlDeviceGetHandleByIndex(0)
  foreign=[]
  for item in n.nvmlDeviceGetComputeRunningProcesses(h):
   try: owner=os.stat('/proc/'+str(item.pid)).st_uid
   except FileNotFoundError: continue
   if owner!=os.getuid(): foreign.append(item.pid)
  device=int(n.nvmlDeviceGetUtilizationRates(h).gpu)
  GPU_OBSERVATION['device_sm_peak_pct']=max(GPU_OBSERVATION['device_sm_peak_pct'],device)
  if foreign:
   GPU_OBSERVATION['shared']=True
   try:
    samples=n.nvmlDeviceGetProcessUtilization(h,0)
    usage={int(x.pid):int(x.smUtil) for x in samples}
    if any(pid not in usage for pid in foreign): raise RuntimeError('missing process utilization sample')
    foreign_sm=min(100,sum(usage[pid] for pid in foreign))
   except Exception:
    # With incomplete attribution, fail closed using device-wide utilisation.
    foreign_sm=device
   GPU_OBSERVATION['foreign_sm_peak_pct']=max(GPU_OBSERVATION['foreign_sm_peak_pct'],foreign_sm)
  memory=n.nvmlDeviceGetMemoryInfo(h)
  if memory.free < 384*1024**2:
   raise GPUBusy(f'GPU free memory fell below 384 MiB ({memory.free//(1024**2)} MiB available)')
  return dict(GPU_OBSERVATION)
 except GPUBusy: raise
 except Exception as exc: raise GPUBusy('Cannot verify GPU availability: '+str(exc)) from exc
 finally:
  with contextlib.suppress(Exception): n.nvmlShutdown()

def receive(proc,deadline):
 while True:
  gpu_guard()
  remaining=deadline-time.monotonic()
  if remaining<=0: raise TimeoutError('Time budget exhausted')
  if select.select([proc.stdout],[],[],min(2,remaining))[0]: break
  if proc.poll() is not None: raise RuntimeError('Worker exited; see worker log')
 line=proc.stdout.readline()
 if not line: raise RuntimeError('Worker exited; see worker log')
 return json.loads(line)

def stop_worker(p):
 if p and p.poll() is None:
  # Includes the private llama-server child, never other users' processes.
  try: os.killpg(p.pid,signal.SIGTERM)
  except ProcessLookupError: return
  try: p.wait(timeout=5)
  except subprocess.TimeoutExpired:
   try: os.killpg(p.pid,signal.SIGKILL)
   except ProcessLookupError: pass
   p.wait(timeout=5)

def run(lab,eid,only_models=None,budget_override=None):
 db=lab.conn; tables(db); cfg,status=get(db,eid)
 if status=='complete': print('Experiment already complete.'); return
 primary=len(cfg['models'])*len(cfg['positions'])*len(cfg['temperatures'])
 extra=len(cfg['models'])*len(cfg['repeat_ids'])*len(cfg['temperatures'])*cfg['repeats']
 estimate_s,missing=estimate(db,cfg)
 print(f'Planned: {primary} main + {extra} additional = {primary+extra} inferences.')
 print('Estimate from observed loading and inference: '+(f'{estimate_s/60:.1f} min (approximate)' if estimate_s is not None else 'unavailable; no observations for '+', '.join(missing)))
 if cfg['repetitions_enabled'] is None:
  cfg['repetitions_enabled']=bool(extra and estimate_s is not None and estimate_s <= cfg['budget_s']*.85)
  if extra and not cfg['repetitions_enabled']: print('Additional repetitions disabled to prioritize main evaluation; consistency comparisons will be unavailable or limited. Reconfigure for a separate run if needed.')
 budget=cfg['budget_s'] if budget_override is None else min(cfg['budget_s'],max(1,float(budget_override))); deadline=time.monotonic()+budget; start=time.monotonic()
 cfg.pop('stop_reason',None)
 invocation={'started_utc':stamp(),'environment':environment()}
 cfg.setdefault('invocations',[]).append(invocation)
 state(db,eid,'running',cfg); completed={(r['model'],r['position_id'],r['temperature'],r['repetition']) for r in records(db,eid)}
 total=sum(1 for m in cfg['models'] for _ in jobs(cfg,m)); done=len(completed); start_done=done
 logdir=lab.DATA/'fen_benchmarks'/eid;logdir.mkdir(parents=True,exist_ok=True)
 try:
  for model_index,model in enumerate(cfg['models']):
   if only_models is not None and model['name'] not in only_models:continue
   todo=[(p,t,r) for p,t,r in jobs(cfg,model) if (model['name'],p['id'],t,r) not in completed]
   if not todo: continue
   if time.monotonic()>=deadline: break
   pworker=None
   # Fairly divide the remaining time across pending models when explicitly requested.
   free=lab.resources().get('vram_free_gib',0)
   candidates=cfg['models'][model_index:]
   remaining_models=max(1,sum(1 for m in candidates if m['backend']=='gguf' or m['size']*(.7 if m['quant']=='nf4' else 2.15)+1.2 <= free-.35))
   model_deadline=min(deadline,time.monotonic()+max(30,(deadline-time.monotonic())/remaining_models)) if cfg.get('fair_model_budget') and only_models is None else deadline
   try:
    gpu_guard()
    with (logdir/'worker.log').open('a',encoding='utf-8') as log:
     pworker=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--worker'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1,start_new_session=True)
     pworker.stdin.write(json.dumps({'model':model})+'\n');pworker.stdin.flush()
     ready=receive(pworker,model_deadline)
     if 'error' in ready: raise RuntimeError(ready['error'])
     cfg.get('model_errors',{}).pop(model['name'],None)
     for pos,temp,rep in todo:
      if time.monotonic()>=deadline: break
      seed_material=f"{cfg['seed']}|{model['repo']}|{pos['id']}|{temp}|{rep}"
      inference_seed=int.from_bytes(hashlib.sha256(seed_material.encode()).digest()[:4],'big') & 0x7fffffff
      request={'fen':pos['fen'],'prompt':cfg['prompt'].format(fen=pos['fen']),'temp':temp,'tokens':cfg['tokens'],'context':cfg['context'],'seed':inference_seed}
      reset_gpu_observation()
      pworker.stdin.write(json.dumps(request)+'\n');pworker.stdin.flush()
      reply=receive(pworker,model_deadline)
      data={'model':model['name'],'model_repo':model['repo'],'backend':model['backend'],'quant':model['quant'],'position_id':pos['id'],'fen':pos['fen'],'reference':pos['reference'],'temperature':temp,'repetition':rep,'inference_seed':inference_seed,'invocation_started_utc':invocation['started_utc'],'gpu_sharing':dict(GPU_OBSERVATION),'answer':reply.get('answer'),'metrics':reply.get('metrics',{}),'error':reply.get('error')}
      if data['answer'] is not None: data.update(evaluate(data['answer'],pos['reference']))
      db.execute('INSERT OR REPLACE INTO fen_results VALUES(?,?,?,?,?,?)',(eid,model['name'],pos['id'],temp,rep,json.dumps(data,ensure_ascii=False)));db.commit();done+=1
      elapsed=time.monotonic()-start; eta=(elapsed/(done-start_done)*(total-done)) if done>start_done else None
      print(f"{done}/{total} | {model['name']} | elapsed {elapsed:.0f}s | ETA {eta:.0f}s | budget remaining {max(0,deadline-time.monotonic()):.0f}s",flush=True)
      if reply.get('error'):
       cfg.setdefault('model_errors',{})[model['name']]=reply['error'];break
   except GPUBusy as exc:
    cfg['stop_reason']=str(exc);cfg['gpu_observation_at_stop']=dict(GPU_OBSERVATION);print(str(exc)+'; stopping our worker and preserving results.'); break
   except TimeoutError:
    if time.monotonic()>=deadline:
     cfg['stop_reason']='Time budget exhausted';print('Budget reached; current inference was interrupted and is not counted.'); break
    cfg.setdefault('model_time_slices_exhausted',[]).append(model['name']);print('Model time allocation reached; preserving completed results and continuing.')
   except Exception as exc:
    # One model's load failure is recorded separately, not mistaken for failed inferences.
    cfg.setdefault('model_errors',{})[model['name']]=repr(exc);state(db,eid,'running',cfg)
    print('Model failed: '+repr(exc))
   finally: stop_worker(pworker)
 except KeyboardInterrupt:
  cfg['stop_reason']='Interrupted by user';print('Interrupted; saved results can be resumed.')
 finally:
  actual=len(records(db,eid)); state(db,eid,'complete' if actual==total else 'partial',cfg)
  try: export(db,eid,lab.DATA)
  except Exception as exc: print('Export failed: '+repr(exc))
 print('Experiment ID:',eid,'; saved records:',actual,'/',total)

def consistency(rows):
 groups=defaultdict(list)
 for x in rows:
  if x.get('answer') is not None: groups[(x['model'],x['position_id'],x['temperature'])].append(x)
 out=[]
 for (model,pos,temp),rs in groups.items():
  if len(rs)<2: continue
  canonical=[json.dumps(r['parsed'],sort_keys=True,separators=(',',':'),ensure_ascii=False) for r in rs if r.get('valid_json') or r.get('json_extracted')]
  counts=Counter(canonical); common=max(counts.values(),default=0)
  out.append({'model':model,'position_id':pos,'temperature':temp,'runs':len(rs),'most_common_count':common,'correct_count':sum(bool(r.get('semantic_correct')) for r in rs),'semantically_equivalent_count':common,'consistency_percent':100*common/len(rs)})
 return out

def export(db,eid,base):
 from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Preformatted,KeepTogether
 from reportlab.lib import colors
 from reportlab.lib.styles import getSampleStyleSheet
 from reportlab.lib.units import mm
 from reportlab.graphics.shapes import Drawing
 from reportlab.graphics.charts.barcharts import VerticalBarChart
 from xml.sax.saxutils import escape
 cfg,status=get(db,eid); rows=records(db,eid); out=Path(base)/'fen_benchmarks'/eid;out.mkdir(parents=True,exist_ok=True)
 payload={'id':eid,'status':status,'config':cfg,'results':rows,'consistency':consistency(rows)}
 (out/'results.json').write_text(json.dumps(payload,indent=2,ensure_ascii=False),encoding='utf-8')
 with (out/'results.csv').open('w',encoding='utf-8',newline='') as f:
  fields=['model','model_repo','backend','quant','position_id','fen','reference','temperature','repetition','inference_seed','invocation_started_utc','gpu_sharing','answer','valid_json','json_extracted','strict_format','schema_correct','semantic_correct','incorrect_fields','reasoning','metrics','error']
  w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader()
  for row in rows: w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})
 styles=getSampleStyleSheet(); normal=styles['BodyText']; small=styles['Code'];small.fontSize=6.5;small.leading=8
 def para(s,style=normal): return Paragraph(escape(str(s)).replace('\n','<br/>'),style)
 def table(data,widths=None):
  t=Table([[para(x) for x in r] for r in data],colWidths=widths,repeatRows=1,hAlign='LEFT')
  t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#dfeaf5')),('GRID',(0,0),(-1,-1),.3,colors.grey),('VALIGN',(0,0),(-1,-1),'TOP'),('FONTSIZE',(0,0),(-1,-1),8)]));return t
 def heading(s): return Paragraph(escape(s),styles['Heading2'])
 def val(num,den): return f'{100*num/den:.1f}% ({num}/{den})' if den else 'N/A'
 primary=[x for x in rows if x['repetition']==0 and x.get('answer') is not None]
 evaluated=[x for x in rows if x.get('answer') is not None]
 intended=len(cfg['models'])*len(cfg['positions'])*len(cfg['temperatures'])
 story=[Paragraph('FEN-to-JSON Translation Benchmark — Accuracy, Consistency and Temperature Sensitivity',styles['Title']),para('Experiment '+eid+' | Status: '+status),Spacer(1,8),heading('1. Executive summary'),para(f"Recorded {len(rows)} results, including {len(primary)} of {intended} main responses. Missing, interrupted and failed runs are not counted as incorrect or successful. Repetitions enabled: {cfg.get('repetitions_enabled')}."),heading('2. Objective and methodology'),para('Models translate FEN to JSON using one shared prompt. Strict format, JSON validity, schema and semantic equality are evaluated separately. Schema and semantic comparison can use a single extracted Markdown JSON block, while the original response remains invalid JSON and fails strict format. Structural comparison ignores key ordering. Accuracy and consistency are distinct; identical wrong answers do not count as correct.'),heading('3. Dataset and selected FEN positions'),para(f"Dataset commit: {cfg['dataset_commit']}. Test-set line numbers identify positions; {len(cfg['positions'])} positions sampled with seed {cfg['seed']}. The detailed annex contains all selected positions and references."),heading('4. Models and hardware'),para(json.dumps(cfg['hardware'],ensure_ascii=False)),para('; '.join(f"{m['name']} ({m['repo']}; {m['backend']}, {m['quant']})" for m in cfg['models'])),heading('5. Experimental settings'),para(f"Temperatures: {cfg['temperatures']}; requested extra repeats: {cfg['repeats']} on {len(cfg['repeat_ids'])} positions; enabled: {cfg['repetitions_enabled']}; max new tokens: {cfg['tokens']}; session budget: {cfg['budget_s']} s; seed: {cfg['seed']}. The budget applies to each invocation/resume; completion is not guaranteed. Code version: {cfg['code_version']}; SHA-256: {cfg['code_sha256']}."),para('Environment and invocation history: '+json.dumps({'initial':cfg.get('environment'),'invocations':cfg.get('invocations',[])},ensure_ascii=False)),para('Prompt: '+cfg['prompt']),heading('6–7. Results and accuracy by model and temperature')]
 summary=[['Model','Temp','Valid JSON','Schema','Semantic','Strict']]
 for m in cfg['models']:
  for temp in cfg['temperatures']:
   rr=[x for x in primary if x['model']==m['name'] and x['temperature']==temp]; n=len(rr)
   summary.append([m['name'],str(temp),val(sum(x.get('valid_json',False) for x in rr),n),val(sum(x.get('schema_correct',False) for x in rr),n),val(sum(x.get('semantic_correct',False) for x in rr),n),val(sum(x.get('strict_format',False) for x in rr),n)])
 story.append(table(summary,[115,31,79,79,79,79]))
 if primary:
  chart=Drawing(470,190);bar=VerticalBarChart();bar.x=35;bar.y=60;bar.width=400;bar.height=110
  per=[];labels=[]
  for m in cfg['models']:
   rr=[x for x in primary if x['model']==m['name']];
   if rr: per.append(100*sum(x.get('semantic_correct',False) for x in rr)/len(rr));labels.append(m['name'][:15])
  if per:
   bar.data=[per];bar.categoryAxis.categoryNames=labels;bar.categoryAxis.labels.angle=35;bar.categoryAxis.labels.fontSize=6;bar.valueAxis.valueMin=0;bar.valueAxis.valueMax=100;bar.valueAxis.valueStep=25;chart.add(bar);story.extend([Spacer(1,10),para('Semantic accuracy (%) across available main responses; temperatures pooled.'),chart])
 story.append(heading('8–9. Consistency and temperature sensitivity'))
 cs=consistency(rows)
 if cs:
  tt=[['Model','Position','Temp','Common / n','Correct / n','Consistency']]
  for x in cs: tt.append([x['model'],str(x['position_id']),str(x['temperature']),f"{x['most_common_count']}/{x['runs']}",f"{x['correct_count']}/{x['runs']}",f"{x['consistency_percent']:.1f}%"])
  story.append(table(tt,[115,52,35,85,85,90]))
  paired=defaultdict(dict)
  for c in cs: paired[(c['model'],c['position_id'])][c['temperature']]=c
  for key,values in paired.items():
   if 0.0 in values and 0.6 in values:
    a,b=values[0.0],values[0.6]
    story.append(para(f"{key[0]}, position {key[1]}: consistency change (0.6 minus 0.0) = {b['consistency_percent']-a['consistency_percent']:+.1f} percentage points; correct responses {a['correct_count']}/{a['runs']} versus {b['correct_count']}/{b['runs']}."))
  story.append(para('Most common frequency counts structurally identical parsed JSON; invalid outputs remain in the denominator. Compare temperatures only for matched model and position. Small samples do not support strong conclusions.'))
 else: story.append(para('Not available: fewer than two responses per model, position and temperature.'))
 story.append(heading('10. Performance and VRAM'))
 perf=[['Model','Mean inference s','Tokens/s','GPU peak GiB','Energy Wh']]
 for m in cfg['models']:
  rr=[x['metrics'] for x in evaluated if x['model']==m['name']]
  def avg(key):
   a=[v[key] for v in rr if v.get(key) is not None]; return f'{sum(a)/len(a):.3f}' if a else 'N/A'
  perf.append([m['name'],avg('total_s'),avg('tokens_per_s_approx'),avg('gpu_mem_peak_gib'),avg('energy_gpu_wh_est')])
 story.extend([table(perf,[140,85,75,80,82]),para('GPU memory and energy are device-wide estimates and may include other users. Shared-device observations for each inference are in the JSON and CSV. Foreign process activity can affect throughput; sharing is recorded but impact on other processes is not measured. Output token counts for the HF backend are approximate.'),heading('11. Error analysis'),para('Stop reason: '+str(cfg.get('stop_reason','none recorded'))+'; GPU observation: '+json.dumps(cfg.get('gpu_observation_at_stop',{}))),para('Model-level errors: '+json.dumps(cfg.get('model_errors',{}),ensure_ascii=False)),para('Incorrect fields among available responses: '+str(dict(Counter(k for r in evaluated for k in r.get('incorrect_fields',[]))))),heading('12. Conclusions and limitations'),para('Interpret only observed results. Missing runs, strict-format failures, truncated responses, model loading failures, and shared-device measurements limit comparisons. Small samples and partial experiments do not establish that larger models perform better. Detailed raw responses and per-inference metrics are in the annex and JSON/CSV exports.')])
 SimpleDocTemplate(str(out/'report.pdf'),pagesize=(595,842),leftMargin=45,rightMargin=45,topMargin=42,bottomMargin=42).build(story)
 ann=[Paragraph('Detailed annex — positions and original responses',styles['Title']),para('Experiment '+eid+' | '+status)]
 for pos in cfg['positions']:
  ann.extend([heading('Position '+str(pos['id'])),para('FEN: '+pos['fen']),para('Reference: '+json.dumps(pos['reference'],ensure_ascii=False))])
  rr=[x for x in rows if x['position_id']==pos['id']]
  if not rr: ann.append(para('No completed response recorded.'))
  for r in rr:
   ann.extend([heading(f"{r['model']} | temperature {r['temperature']} | repetition {r['repetition']}"),para('Result: '+json.dumps({k:r.get(k) for k in ('valid_json','strict_format','schema_correct','semantic_correct','incorrect_fields','error','metrics')},ensure_ascii=False)),para('Raw response: '+str(r.get('answer')))])
 SimpleDocTemplate(str(out/'annex.pdf'),pagesize=(595,842),leftMargin=45,rightMargin=45,topMargin=42,bottomMargin=42).build(ann)
 print('PDF and exports:',out)
 return out

def menu(lab):
 tables(lab.conn)
 while True:
  print('\nFEN → JSON: 1. Predeterminado  2. Personalizado  3. Prueba rápida  4. Historial  5. Reanudar  6. Generar PDF  0. Volver')
  op=lab.ask('> ')
  if op=='0': return
  try:
   if op in ('1','2','3'):
    allm=lab.catalog(); models=[next(m for m in allm if m['name']==name) for name in NAMES]
    if op=='3': models=models[:2];count=2;temps=[0.,.6];rep=1;rp=2;budget=1800
    else: count=20;temps=[0.,.6];rep=3;rp=3;budget=1800
    seed=42;tokens=512
    if op=='2':
     for i,m in enumerate(models,1): print(i,m['name'])
     s=lab.ask('Modelos (números separados por coma, vacío=todos): ')
     if s: models=[models[int(i)-1] for i in s.split(',')]
     count=int(lab.ask('Posiciones [20]: ') or count)
     temps=[float(t) for t in (lab.ask('Temperaturas [0,0.6] (separadas por espacio): ') or '0 0.6').split()]
     rep=int(lab.ask('Repeticiones adicionales [3]: ') or rep);rp=int(lab.ask('Posiciones repetidas [3]: ') or rp)
     seed=int(lab.ask('Semilla [42]: ') or seed);budget=float(lab.ask('Presupuesto segundos [1800]: ') or budget)
     tokens=int(lab.ask('Máximo tokens de salida [512]: ') or tokens)
    cfg=make_config(lab,models,count,temps,rep,rp,seed,budget,tokens)
    if op=='3': cfg['repetitions_enabled']=True
    if lab.ask('Crear y ejecutar este experimento [s/N]: ').lower()!='s':continue
    lab.release_active();eid=new_exp(lab.conn,cfg);run(lab,eid)
   elif op=='4':
    for x in history(lab.conn):print(*x)
   elif op=='5':
    eid=lab.ask('ID experimento: ');lab.release_active();run(lab,eid)
   elif op=='6':export(lab.conn,lab.ask('ID experimento: '),lab.DATA)
  except (ValueError,StopIteration,IndexError,OSError,sqlite3.Error) as e: print('Error:',e)

if __name__=='__main__' and '--worker' in sys.argv: worker()
