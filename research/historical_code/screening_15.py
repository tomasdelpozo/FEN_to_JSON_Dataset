import os,sys,time,json,csv,traceback,threading,gc,datetime
from pathlib import Path
from xml.sax.saxutils import escape
HOME=Path.home(); OUT=HOME/'fen-screening-20261113'; OUT.mkdir(exist_ok=True)
sys.path[:0]=[str(HOME/'tfm-ai-lab'),str(HOME/'nemotron-fen-study-20261112')]
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TFM_GGUF_CTX='8192')
import lab
from core import prompt,evaluate,split_reasoning
from runner import run_one,gpu_clear
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import landscape,A4
cfg=json.loads((HOME/'nemotron-fen-study-20261112/study/config.json').read_text())
models=lab.catalog(); positions=cfg['positions']; statefile=OUT/'results.json'
priority=['Qwen2.5 14B','Nemotron 3.5 Bolt E4B','Qwen2.5 7B','DeepSeek R1 Distill Qwen 7B','Qwen2.5 1.5B','SmolLM2 135M']
models.sort(key=lambda m:priority.index(m['name']) if m['name'] in priority else len(priority)+lab.catalog().index(m))
def save(data):
 tmp=statefile.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf8');os.replace(tmp,statefile)
def export(data):
 jobs=data['jobs']; keys=['model','repo','backend','quant','position_id','difficulty','status','finish_reason','error','strict_json','schema_correct','fully_correct','board_correct','turn','castling','en_passant','halfmove_clock','fullmove_number','pieces_correct','pieces_missing','pieces_extra','pieces_wrong','elapsed_s','input_tokens','output_tokens','vram_peak_gib','raw_response']
 with (OUT/'results.csv').open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
  for j in jobs:
   r=j.get('result') or {};e=r.get('evaluation') or {};m=r.get('metrics') or {};b=e.get('board_metrics') or {};fields=e.get('fields') or {}
   row={k:j.get(k) for k in keys};row.update({k:r.get(k) for k in ('finish_reason','error','raw_response')});row.update({k:e.get(k) for k in ('strict_json','schema_correct','fully_correct')});row.update({k:fields.get(k) for k in ('turn','castling','en_passant','halfmove_clock','fullmove_number')});row['board_correct']=fields.get('board');row.update(pieces_correct=b.get('correctly_placed'),pieces_missing=len(b['missing']) if 'missing' in b else None,pieces_extra=len(b['extra']) if 'extra' in b else None,pieces_wrong=len(b['wrong_piece']) if 'wrong_piece' in b else None,elapsed_s=m.get('elapsed_s'),input_tokens=m.get('input_tokens'),output_tokens=m.get('output_tokens'),vram_peak_gib=m.get('device_vram_peak_gib'));w.writerow(row)
 styles=getSampleStyleSheet(); small=styles['BodyText'];small.fontSize=7;small.leading=8.5
 def p(s):return Paragraph(escape(str(s)).replace('\n','<br/>'),small)
 table=[[p(x) for x in ['Model / backend','Status','Valid JSON','Schema','Exact','Board','Limit','Seconds']]]
 for model in models:
  rr=[x for x in jobs if x['model']==model['name']]; done=[x['result'] for x in rr if x.get('result') and x.get('status')=='completed']; ev=[x.get('evaluation',{}) for x in done]; n=len(done)
  ct=lambda k:sum(x.get(k) is True for x in ev)
  table.append([p(model['name']+' / '+model['backend']+' '+model['quant']),p('/'.join(x['status'] for x in rr)),p(f'{ct("strict_json")}/{n}'),p(f'{ct("schema_correct")}/{n}'),p(f'{ct("fully_correct")}/{n}'),p(f'{sum((x.get("fields") or {}).get("board") is True for x in ev)}/{n}'),p(sum(x.get('finish_reason')=='limit' for x in done)),p(round(sum((x.get('metrics') or {}).get('elapsed_s',0) or 0 for x in done),1))])
 t=Table(table,colWidths=[190,105,62,55,45,45,45,55],repeatRows=1);t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.lightblue),('GRID',(0,0),(-1,-1),.3,colors.grey),('VALIGN',(0,0),(-1,-1),'TOP')]))
 story=[Paragraph('FEN to JSON: exploratory model screening',styles['Title']),Spacer(1,10),p('Three positions; guided five-shot prompt; temperature 0; one independent response each; maximum 4096 output tokens. Counts use completed responses as denominators. No statistical ranking or consistency claim is possible from three positions. Backends and quantization differ. VRAM is device-wide and can include other GPU processes.'),Spacer(1,10),t,PageBreak(),Paragraph('Individual results and error analysis',styles['Heading1'])]
 for j in jobs:
  r=j.get('result') or {};e=r.get('evaluation') or {};b=e.get('board_metrics') or {};fs=e.get('fields') or {};story.append(p(f"{j['model']} | {j['difficulty']} | {j['status']} | finish={r.get('finish_reason')} | exact={e.get('fully_correct')} | JSON={e.get('strict_json')} | schema={e.get('schema_correct')} | fields={fs} | correct pieces={b.get('correctly_placed')} missing={len(b['missing']) if 'missing' in b else 'N/A'} extra={len(b['extra']) if 'extra' in b else 'N/A'} wrong={len(b['wrong_piece']) if 'wrong_piece' in b else 'N/A'} | error={r.get('error')}"));story.append(Spacer(1,4))
 story.extend([Spacer(1,10),Paragraph('Interpretation and next steps',styles['Heading2']),p('Select candidates using exact conversion, valid JSON and error patterns; inspect the complete responses in JSON or CSV. Next evaluate independent unseen positions and repeated generations at multiple temperatures. Backend, quantization, prompt, truncation and shared GPU can affect results; no fine-tuning was used.')])
 SimpleDocTemplate(str(OUT/'report.pdf'),pagesize=landscape(A4),leftMargin=25,rightMargin=25,topMargin=25,bottomMargin=25).build(story)
def checkpoint(data):save(data);export(data)
if statefile.exists():
 data=json.loads(statefile.read_text())
 for j in data['jobs']:
  r=j.get('result') or {};raw=r.get('raw_response','')
  if r.get('finish_reason')=='time_limit' and 0 < (r.get('metrics') or {}).get('elapsed_s',0) < 295:
   r['previous_finish_reason']='time_limit';r['finish_reason']='eos';r['final_response']=r.get('visible_response');r['evaluation']=evaluate(r['final_response'],r['reference'])
   for other in data['jobs']:
    if other['model']==j['model'] and other['status']=='skipped_time':other.setdefault('previous_attempts',[]).append(other['result']);other.update(status='pending',result=None)
  if j['backend']=='hf' and '</think>' in raw and '<think>' not in raw:
   clean=raw
   for marker in ('<｜end▁of▁sentence｜>','<|im_end|>','<|endoftext|>','</s>'):
    if clean.endswith(marker):clean=clean[:-len(marker)]
   reason,answer,mode=split_reasoning('<think>'+clean)
   r.update(reasoning=reason,final_response=answer,reasoning_separation=mode,evaluation=evaluate(answer,r['reference'],incomplete=r.get('finish_reason') in ('limit','time_limit','error','interrupted','unknown')))
  if os.environ.get('SCREEN_RETRY_LOADS')=='1' and j['status']=='load_error':
   j.setdefault('previous_attempts',[]).append(j['result']);j.update(status='pending',result=None)
  if j['model']=='Qwen2.5 14B' and j['status']=='inference_error' and 'GPU free VRAM below 384 MiB' in str((j.get('result') or {}).get('error')):
   j.setdefault('previous_attempts',[]).append(j['result']);j.update(status='pending',result=None)
 checkpoint(data)
else:
 data={'design':{'temperature':0.0,'shots':5,'instruction':'guided','max_output_tokens':4096,'repetitions':1,'original_config':str(HOME/'nemotron-fen-study-20261112/study/config.json'),'positions':positions,'examples':cfg['examples'],'sampling_nemotron':cfg['sampling']},'jobs':[dict(model=m['name'],repo=m['repo'],backend=m['backend'],quant=m['quant'],position_id=p['id'],difficulty=p['difficulty'],status='pending',result=None) for m in models for p in positions]};checkpoint(data)
for m in models:
 jobs=[j for j in data['jobs'] if j['model']==m['name'] and j['status']=='pending']
 if not jobs:continue
 first=next(j for j in data['jobs'] if j['model']==m['name'] and j['difficulty']=='simple')
 if (first.get('result') or {}).get('finish_reason')=='time_limit':
  for j in jobs:j.update(status='skipped_time',result={'error':'Skipped after first position reached 300-second time limit','finish_reason':'skipped_time'})
  checkpoint(data);print('SKIPPED remaining positions after 300s',m['name'],flush=True);continue
 print('LOADING',m['name'],flush=True)
 try:
  gpu_clear()
  if not lab.cached(m['repo']):raise RuntimeError('Model not present in local cache; downloads disabled')
  tok,model,load=lab.engine_load(m);lab._ACTIVE.update(repo=m['repo'],loaded=(tok,model,load))
 except Exception as ex:
  print('LOAD ERROR',m['name'],repr(ex),flush=True)
  for j in jobs:j.update(status='load_error',result={'error':repr(ex),'finish_reason':'load_error'})
  checkpoint(data);continue
 try:
  for j in jobs:
   try:
    if m['backend']=='hf':
     import torch
     gc.collect();torch.cuda.empty_cache()
    gpu_clear();pos=next(p for p in positions if p['id']==j['position_id']); user=prompt(pos['fen'],5,'guided',cfg['examples']); start=time.monotonic()
    if m['backend']=='gguf':
     r=run_one(model,cfg,pos,(pos['id'],0.0,5,'guided',1,20261112))
    else:
     import torch
     formatted=tok.apply_chat_template([{'role':'user','content':user}],tokenize=False,add_generation_prompt=True)
     if user not in formatted:raise RuntimeError('Prompt changed by chat template')
     ins=tok(formatted,return_tensors='pt',add_special_tokens=False).to('cuda');ninput=int(ins['input_ids'].shape[-1]);stop=threading.Event();samples=[];mon=threading.Thread(target=lab.sample_resources,args=(stop,samples),daemon=True);mon.start()
     try:
      with torch.inference_mode(): out=model.generate(**ins,max_new_tokens=4096,do_sample=False,repetition_penalty=1.1,pad_token_id=tok.eos_token_id,max_time=300)
     finally:stop.set();mon.join(timeout=2)
     generated=out[0][ninput:]; raw=tok.decode(generated,skip_special_tokens=False); visible=tok.decode(generated,skip_special_tokens=True);reason,answer,mode=split_reasoning(visible);count=int(generated.shape[0]); elapsed=time.monotonic()-start
     last=int(generated[-1]) if count else None; eos=tok.eos_token_id; eos=eos if isinstance(eos,list) else [eos]; finish='eos' if last in eos else ('limit' if count>=4096 else ('time_limit' if elapsed>=295 else 'eos'))
     # Some templates prefill the opening thought marker. Preserve generated
     # closing markers when decoding, then remove only the terminal EOS token.
     clean=tok.decode(generated[:-1] if last in eos else generated,skip_special_tokens=False)
     if '<think>' not in clean and '</think>' not in clean:clean=visible
     if '</think>' in clean and '<think>' not in clean:clean='<think>'+clean
     reason,answer,mode=split_reasoning(clean)
     e=evaluate(answer,pos['reference'],incomplete=finish in ('limit','time_limit'))
     r={'position_id':pos['id'],'fen':pos['fen'],'reference':pos['reference'],'user_prompt':user,'formatted_prompt':formatted,'prompt_verified_contiguous':True,'raw_response':raw,'visible_response':visible,'final_response':answer,'reasoning':reason,'reasoning_separation':mode,'finish_reason':finish,'error':None,'evaluation':e,'metrics':{'elapsed_s':elapsed,'input_tokens':ninput,'output_tokens':count,'tokens_per_s':count/elapsed if elapsed else None,'device_vram_peak_gib':max((x.get('gpu_mem_gib',0) for x in samples),default=None)},'parameters':{'do_sample':False,'repetition_penalty':1.1,'max_new_tokens':4096,'max_time':300}}
     del out,generated,ins;gc.collect();torch.cuda.empty_cache()
    r['load_seconds']=load;j.update(status='completed' if r.get('finish_reason') not in ('error','interrupted','unknown') else 'inference_error',result=r)
   except Exception as ex:j.update(status='inference_error',result={'error':repr(ex),'traceback':traceback.format_exc(),'finish_reason':'error'})
   checkpoint(data);print('RESULT',m['name'],j['difficulty'],j['status'],(j.get('result') or {}).get('finish_reason'),(j.get('result') or {}).get('evaluation',{}).get('fully_correct'),flush=True)
   if j['difficulty']=='simple' and (j.get('result') or {}).get('finish_reason')=='time_limit':
    for other in jobs:
     if other['status']=='pending':other.update(status='skipped_time',result={'error':'Skipped after first position reached 300-second time limit','finish_reason':'skipped_time'})
    checkpoint(data);print('SKIPPED remaining positions after 300s',m['name'],flush=True);break
 finally:
  lab.release_active();del model,tok;gc.collect()
  try:
   import torch
   torch.cuda.empty_cache()
  except Exception:pass
print('SCREENING FINISHED',flush=True)
