import json,re,sys,hashlib,collections,heapq
from pathlib import Path
ROOT=Path(__file__).resolve().parent; PILOT=ROOT.parent; DATASET=Path(__file__).resolve().parents[3];sys.path.insert(0,str(DATASET/'scripts'))
from fen_to_json import fen_to_json,parse_fen
pilot=json.loads((ROOT/'pilot.json').read_text(encoding='utf8'));fixed=json.loads((ROOT/'control_fixed_examples.json').read_text(encoding='utf8'))['examples'];rows=json.loads((PILOT/'resultados_modelos_locales.json').read_text(encoding='utf8')); assert len(rows)==45 and all(r['state']=='completed' for r in rows)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(DATASET/'data/processed/train.jsonl')==pilot['train_sha256']
assert sha(DATASET/'data/processed/validation.jsonl')==pilot['validation_sha256']
validation=[json.loads(line) for line in (DATASET/'data/processed/validation.jsonl').open(encoding='utf8')]
for p in pilot['positions']:
 n=int(p['source_id'].split(':')[1]); r=validation[n-1];assert r['fen']==p['fen'] and r['json']==p['reference']==fen_to_json(p['fen'])
for row in rows:
 ref=fen_to_json(row['request']['fen']);assert row['request']['reference']==ref
# Complete reference labels for all training examples shown in prompts.
for p in pilot['positions']:
 for e in p['examples']:assert fen_to_json(e['fen'])==e['json']
for e in fixed:assert fen_to_json(e['fen'])==e['json']
# Independent top-k distance, using dataset piece maps and separately constructed counts.
queries=[(x['fen'],x['reference']['board']) for x in pilot['positions']]; heaps=[[] for _ in queries];show={int(e['source_id'].split(':')[1]):e for p in pilot['positions'] for e in p['examples']}
for e in fixed:show[int(e['source_id'].split(':')[1])]=e

def vector(fen,b):
 c=collections.Counter(b.values());f=fen.split();return b,c,f[1],f[2],f[3]!='-'
qv=[vector(f,b) for f,b in queries];train_count=0;overlaps=[]
for n,line in enumerate((DATASET/'data/processed/train.jsonl').open(encoding='utf8'),1):
 x=json.loads(line);b=x['json']['board'];f=x['fen']; train_count=n
 if n in show:assert show[n]['fen']==f and show[n]['json']==x['json']
 v=vector(f,b)
 for i,q in enumerate(qv):
  if b==q[0]:overlaps.append((n,i))
  if b==q[0]:continue
  dist=sum(b.get(s)!=q[0].get(s) for s in set(b)|set(q[0]))+.5*sum(abs(v[1][piece]-q[1][piece]) for piece in 'PNBRQKpnbrqk')+2*sum(v[j]!=q[j] for j in (2,3,4))
  h=heaps[i];it=(-dist,-n)
  if len(h)<25:heapq.heappush(h,it)
  elif it>h[0]:heapq.heapreplace(h,it)
assert not overlaps,overlaps
for p in pilot['positions']:
 for e in fixed:assert e['json']['board']!=p['reference']['board']
for i,p in enumerate(pilot['positions']):
 calculated=sorted([(-d,-n) for d,n in heaps[i]]); recorded=[(e['distance'],int(e['source_id'].split(':')[1])) for e in p['examples']]; assert calculated==recorded,(p['id'],calculated[:3],recorded[:3])
for p in pilot['positions']:
 for r in rows:
  q=r['request']
  if q['position']!=p['id']:continue
  cond=r['condition'];k=q['k']
  examples=p['examples'][:k] if cond.startswith('pilot_rag_') else fixed[:5] if cond=='fijos_5' else []
  assert q['retrieved_example_ids']==[e['source_id'] for e in examples]
  text='Convert the FEN into exactly one JSON object with exactly these keys: board, turn, castling, en_passant, halfmove_clock, fullmove_number. The board maps every occupied square to its case-sensitive FEN piece symbol; omit empty squares. FEN ranks run from 8 to 1 and files a to h; digits count empty squares. Copy turn, castling and en_passant exactly from FEN, including -; the two clocks are integers. Output JSON only, with no explanation.\n'
  for e in examples:text+='\nExample FEN: '+e['fen']+'\nExample JSON: '+json.dumps(e['json'],separators=(',',':'))+'\n'
  text+='\nFEN: '+q['fen']+'\nJSON:'
  assert text==q['prompt'],r['id']
# Re-evaluate without project evaluators: exact schema/types, duplicate keys; secondary Markdown extraction.
def pairs(xs):
 d={}
 for k,v in xs:
  if k in d:raise ValueError('duplicate key')
  d[k]=v
 return d
def parse(s):return json.loads(s,object_pairs_hook=pairs,parse_constant=lambda x: (_ for _ in ()).throw(ValueError('nonfinite')))
fields={'board','turn','castling','en_passant','halfmove_clock','fullmove_number'}
def check(obj,ref):
 if type(obj)!=dict or set(obj)!=fields:return False,False
 b=obj['board'];valid=type(b)==dict and all(type(k)==str and re.fullmatch('[a-h][1-8]',k) and type(v)==str and v in 'PNBRQKpnbrqk' and len(v)==1 for k,v in b.items()) and type(obj['turn'])==str and obj['turn'] in ('w','b') and type(obj['castling'])==str and bool(re.fullmatch(r'-|K?Q?k?q?',obj['castling'])) and bool(obj['castling']) and type(obj['en_passant'])==str and bool(re.fullmatch(r'-|[a-h][36]',obj['en_passant'])) and type(obj['halfmove_clock'])==int and obj['halfmove_clock']>=0 and type(obj['fullmove_number'])==int and obj['fullmove_number']>=1
 return bool(valid),bool(valid and all(type(obj[k])==type(ref[k]) and obj[k]==ref[k] for k in fields))
groups=collections.defaultdict(list);mismatches=[]
for row in rows:
 r=row['result'];raw=r['raw_output'];ref=fen_to_json(row['request']['fen']);
 try:o=parse(raw);strict=True
 except (ValueError,TypeError):o=None;strict=False
 sv,se=check(o,ref);extracted=False;out=o
 if not strict:
  fences=re.findall(r'```(?:json)?\s*([\s\S]*?)\s*```',raw,re.I)
  if len(fences)==1:
   try:out=parse(fences[0]);extracted=True
   except (ValueError,TypeError):pass
 lv,le=check(out,ref)
 for name,actual,recorded in [('strict_json',strict,r['strict_json']),('strict_schema',sv,r['evaluation']['schema_valid']),('strict_exact',se,r['evaluation']['exact_match']),('relaxed_schema',lv,r['relaxed_schema']),('relaxed_exact',le,r['relaxed_exact'])]:
  if actual!=recorded:mismatches.append({'id':row['id'],'metric':name,'audit':actual,'recorded':recorded})
 board=out.get('board') if type(out)==dict else None;allowed='PNBRQKpnbrqk';invalid=[]
 if type(board)==dict:invalid=[(k,v) for k,v in board.items() if not (type(k)==str and re.fullmatch('[a-h][1-8]',k) and type(v)==str and len(v)==1 and v in allowed)]
 groups[(row['model'],row['condition'])].append({'id':row['position'],'strict_json':strict,'strict_exact':se,'relaxed_schema':lv,'relaxed_exact':le,'extracted':extracted,'invalid_board_entries':len(invalid),'board_entries':len(board) if type(board)==dict else None,'seconds':r['metrics']['seconds'],'tokens':r['metrics']['output_tokens'],'limit':r['metrics']['time_or_output_limit_possible'],'field_errors':r['evaluation']['incorrect_fields']})
online=json.loads((ROOT/'online_evaluation.json').read_text(encoding='utf8'));online_disagreements=[]
for model in online:
 assert len(model['positions'])==20
 for row in model['positions']:
  ref=fen_to_json(row['fen']);assert row['reference']==ref
  valid,exact=check(row['response'],ref)
  for name,actual,recorded in [('schema',valid,row['schema_valid']),('exact',exact,row['exact_match'])]:
   if actual!=recorded:online_disagreements.append({'model':model['key'],'id':row['id'],'metric':name})
 print('online',model['key'],'valid',sum(check(x['response'],x['reference'])[0] for x in model['positions']),'exact',sum(check(x['response'],x['reference'])[1] for x in model['positions']))
print('online scoring disagreements:',len(online_disagreements))
print('dataset hashes verified; target references',len(pilot['positions']),'training examples',len(show),'training rows',train_count,'top-25 rankings independently reproduced; prompts verified',len(rows))
print('independent scoring disagreements:',len(mismatches))
for key,v in groups.items():print(key,'n',len(v),'strict JSON',sum(x['strict_json'] for x in v),'schema after extraction',sum(x['relaxed_schema'] for x in v),'exact after extraction',sum(x['relaxed_exact'] for x in v),'limit',sum(x['limit'] for x in v),'invalid board entries',sum(x['invalid_board_entries'] for x in v))
out={'checks':{'train_rows':train_count,'ground_truth_fens':len(pilot['positions']),'training_examples':len(show),'top25_retrieval_verified':True,'prompts_verified':len(rows),'independent_metric_disagreements':mismatches,'online_reference_objects':sum(len(x['positions']) for x in online),'online_scoring_disagreements':online_disagreements},'groups':{str(k):v for k,v in groups.items()}}
(ROOT/'audit_results.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
