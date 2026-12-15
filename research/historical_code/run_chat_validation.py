import contextlib,csv,datetime,gc,hashlib,json,os,re,sys,time,uuid
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
import lab,chat_improved as chat
from fen_validation import parse_json,valid_schema

NAMES=['Qwen2.5 1.5B','Qwen2.5 7B','Qwen2.5 14B','DeepSeek R1 Distill Qwen 7B','Nemotron 3.5 Bolt E4B']
FEN='rn1qk1nr/pb1p1pp1/1p1pp3/3P3p/2P1P3/P1N5/1P3PPP/R2QKBNR b KQkq - 0 9'
FIELDS=('board','turn','castling','en_passant','halfmove_clock','fullmove_number')

def reference(fen):
 placement,turn,castling,ep,half,full=fen.split(); board={}
 for row,rank in zip(placement.split('/'),range(8,0,-1)):
  file=0
  for ch in row:
   if ch.isdigit():file+=int(ch)
   else:board['abcdefgh'[file]+str(rank)]=ch;file+=1
  if file!=8:raise ValueError('Invalid rank')
 return {'board':board,'turn':turn,'castling':castling,'en_passant':ep,'halfmove_clock':int(half),'fullmove_number':int(full)}

def evaluate(answer,met,ref):
 interrupted=met.get('finish_reason') in ('length','error','interrupted_other_user') or bool(met.get('error'))
 if interrupted:return {'valid_json':None,'schema_correct':None,'semantic_correct':None,'incorrect_fields':None,'status':'not evaluable: response incomplete or error'}
 strict=True;extracted=False;parsed=None
 try:parsed=parse_json(answer)
 except Exception:
  strict=False
  # Evaluate a single fenced block or an unambiguous terminal JSON object separately.
  blocks=re.findall(r'```(?:json)?\s*([\s\S]*?)\s*```',answer,re.I)
  candidates=blocks if len(blocks)==1 else []
  if not candidates:
   candidates=[answer[m.start():].strip() for m in re.finditer(r'\{',answer)]
  for candidate in candidates:
   try:
    value=parse_json(candidate)
    if isinstance(value,dict) and any(k in value for k in FIELDS):parsed=value;extracted=True;break
   except (ValueError,TypeError):pass
 if parsed is None:return {'valid_json':False,'json_extracted':False,'schema_correct':None,'semantic_correct':None,'incorrect_fields':None,'status':'invalid JSON; content not structurally evaluable'}
 schema=valid_schema(parsed)
 incorrect=[k for k in FIELDS if not isinstance(parsed,dict) or type(parsed.get(k)) is not type(ref[k]) or parsed.get(k)!=ref[k]]
 semantic=not incorrect
 status=('correct' if semantic and schema and strict else ('semantic errors' if schema and incorrect else ('incorrect schema' if not schema else 'JSON extracted from non-JSON response')))
 return {'valid_json':strict,'json_extracted':extracted,'schema_correct':bool(schema),'semantic_correct':semantic,'incorrect_fields':incorrect,'status':status}

def model_revision(m):
 root=Path.home()/'.cache/huggingface/hub'/('models--'+m['repo'].replace('/','--'));p=root/'refs/main'
 result={'repo':m['repo'],'cached_revision':p.read_text().strip() if p.exists() else None,'quantization':m['quant'],'backend':m['backend']}
 if m['backend']=='gguf':
  files=list((root/'snapshots').glob('*/*.gguf')) if (root/'snapshots').exists() else []
  q=[x for x in files if 'Q4_K_M' in x.name.upper()]
  if len(q)==1:result['gguf_filename']=q[0].name
  elif len(files)==1:result['gguf_filename']=files[0].name
 return result

def save(out,data):
 tmp=out/'results.tmp';tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(tmp,out/'results.json')

def report(out,data):
 style=getSampleStyleSheet();body=style['BodyText'];small=style['Code'];small.fontSize=7;small.leading=9
 def para(x):return Paragraph(escape(str(x)).replace('\n','<br/>'),body)
 def cell(x):return Paragraph(escape(str(x)),body)
 def value(x):return 'N/A' if x is None else str(x)
 story=[Paragraph('Interactive Chat: Five-Model FEN-to-JSON Evaluation',style['Title']),para('Experiment: '+data['id']+' | '+data['status']),para('One requested inference per model, temperature 0, output limit 4096, new conversation for each. A model is marked pending if the GPU is occupied or loading fails. Model-specific chat templates are applied by each backend; no separate system message is provided.'),para('The input prompt, model outputs, raw decoded output or separate reasoning, and per-inference metadata are preserved in results.json. Incomplete answers are not scored as content errors. Whole-response JSON validity is separate from the structural evaluation of an unambiguously extracted final JSON object.'),Spacer(1,10)]
 table=[['Model','State','Input / output','Finish','JSON / schema / correct']]
 for r in data['results']:
  mt=r.get('metrics',{});ev=r.get('evaluation',{});table.append([r['name'],r['status'],f"{value(mt.get('input_tokens'))} / {value(mt.get('output_tokens'))}",value(mt.get('finish_reason')),f"{value(ev.get('valid_json'))} / {value(ev.get('schema_correct'))} / {value(ev.get('semantic_correct'))}"])
 t=Table([[cell(v) for v in row] for row in table],colWidths=[110,70,80,80,100],repeatRows=1);t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.lightblue),('GRID',(0,0),(-1,-1),.3,colors.grey),('VALIGN',(0,0),(-1,-1),'TOP')]));story.append(t)
 story.extend([Spacer(1,10),para('Reference FEN: '+FEN),para('Deterministic reference JSON: '+json.dumps(data['reference'],ensure_ascii=False)),para('Prompt sent to each model:'),para(data['prompt'])])
 for r in data['results']:
  story.extend([PageBreak(),Paragraph(escape(r['name']),style['Heading1']),para('Status: '+r['status']+'; model: '+json.dumps(r['model'],ensure_ascii=False)),para('Metrics and evaluation: '+json.dumps({'metrics':{k:v for k,v in r.get('metrics',{}).items() if k not in ('raw_decoded','formatted_prompt','reasoning')},'evaluation':r.get('evaluation'),'error':r.get('error')},ensure_ascii=False)),para('Full assistant response:'),para(r.get('answer') if r.get('answer') is not None else '[No response]')])
  formatted=r.get('metrics',{}).get('formatted_prompt','')
  prefix=formatted.split(data['prompt'],1)[0] if data['prompt'] in formatted else '[template text does not contain prompt as an exact contiguous string]'
  story.extend([Spacer(1,8),para('Model chat-template prefix before the user prompt (may include an automatic system message):'),para(prefix)])
  if r.get('metrics',{}).get('reasoning'):story.extend([Spacer(1,8),para('Separate reasoning generated by backend:'),para(r['metrics']['reasoning'])])
 SimpleDocTemplate(str(out/'report.pdf'),leftMargin=45,rightMargin=45).build(story)

def main():
 prompt=Path(__file__).with_name('chat_exact_prompt.txt').read_text(encoding='utf-8')
 assert prompt.endswith('JSON:') and FEN in prompt
 ref=reference(FEN);dataset=Path.home()/'FEN_to_JSON_Dataset/data/processed/test.jsonl'
 matches=[json.loads(line)['json'] for line in dataset.open(encoding='utf-8') if FEN in line]
 if not matches or any(x!=ref for x in matches):raise RuntimeError('Reference does not match dataset')
 models=[next(m for m in lab.catalog() if m['name']==name) for name in NAMES]
 if len(sys.argv)>1:
  out=Path(sys.argv[1]);data=json.loads((out/'results.json').read_text(encoding='utf-8'))
  if data['prompt']!=prompt or data['reference']!=ref:raise RuntimeError('Stored prompt or reference mismatch')
  for r in data['results']:
   if r['status']=='inferencing':r['status']='interrupted';r['error']='Previous inference interrupted; not repeated.'
  data['status']='running'
 else:
  eid='chat-validation-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6]
  out=lab.DATA/'chat_validation'/eid;out.mkdir(parents=True)
  data={'id':eid,'status':'running','created_utc':lab.timestamp(),'prompt':prompt,'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'reference':ref,'temperature':0.0,'output_limit':4096,'context':8192,'hardware':lab.resources(),'results':[{'name':m['name'],'model':model_revision(m),'status':'pending'} for m in models]}
 save(out,data);print('OUTPUT_DIR',out,flush=True)
 for i,m in enumerate(models):
  r=data['results'][i]
  if r['status'] in ('completed','interrupted','error'):continue
  r.pop('error',None);r['status']='loading';tok=None;model=None;save(out,data)
  try:
   chat.gpu_clear()
   if not lab.cached(m['repo']):raise RuntimeError('Model not present in local cache; no download attempted')
   if m['backend']=='gguf':os.environ['TFM_GGUF_CTX']='8192'
   try:tok,model,load=lab.engine_load(m)
   finally:os.environ.pop('TFM_GGUF_CTX',None)
   lab._ACTIVE.update(repo=m['repo'],loaded=(tok,model,load));chat.gpu_clear()
   settings={'temp':0.0,'tokens':4096,'context':8192,'load_s':load,'seed':42}
   messages=[{'role':'user','content':prompt}]
   r['status']='inferencing';r['prompt_received']=messages[0]['content'];save(out,data)
   t=time.monotonic();answer,met=chat.generate(lab,m,tok,model,messages,settings,show=False)
   r.update(answer=answer,metrics=met,evaluation=evaluate(answer,met,ref),status='completed' if met.get('finish_reason') not in ('error','interrupted_other_user') and not met.get('error') else 'interrupted',elapsed_inference_s=round(time.monotonic()-t,3))
   print(m['name'],r['status'],r['evaluation']['status'],'output',met.get('output_tokens'),'finish',met.get('finish_reason'),flush=True)
  except BaseException as e:
   r['status']='pending' if r['status']=='loading' else 'error';r['error']=repr(e);print(m['name'],r['status'],r['error'],flush=True)
   if isinstance(e,KeyboardInterrupt):raise
  finally:
   lab.release_active();tok=None;model=None;gc.collect()
   with contextlib.suppress(Exception):
    import torch
    if torch.cuda.is_available():torch.cuda.empty_cache()
   save(out,data)
 data['status']='complete' if all(r['status']=='completed' for r in data['results']) else 'partial';data['finished_utc']=lab.timestamp();save(out,data)
 try:report(out,data);print('REPORT',out/'report.pdf',flush=True)
 except Exception as e:print('REPORT_ERROR',repr(e),flush=True)
 print('FINISHED',data['status'],flush=True)
if __name__=='__main__':main()
