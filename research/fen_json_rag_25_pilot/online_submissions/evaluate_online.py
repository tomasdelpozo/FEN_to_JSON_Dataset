import json,re,sys,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent;work=root.parent.parent/'fen_json_rag_experiment';sys.path.insert(0,str(work))
from evaluation import parse,score
truth=json.loads((work/'benchmark_ground_truth.json').read_text(encoding='utf8'));fens={x['id']:x['fen'] for x in json.loads((work/'benchmark_fens.json').read_text(encoding='utf8'))};result=[]
for key,name in [('deepseek','DeepSeek, versión no confirmada'),('chatgpt','ChatGPT GPT-6 Instant (declarado)'),('gemini','Gemini 4 Hydrogen (declarado)'),('claude','Claude Sonnet 5.5 medio (declarado)')]:
 path=root/(key+'_raw.txt');raw=path.read_text(encoding='utf8');clean=raw;transforms=[];strict=True
 try: obj=parse(raw)
 except Exception as e:
  strict=False
  if key!='chatgpt':raise
  clean=re.sub(r'\\+\r?\n','\n',raw).replace('&#x20;',' ');transforms=['Suprimidos grupos de barras invertidas al final de línea y convertida la entidad HTML &#x20; en espacio; se conserva el original.']
  obj=parse(clean)
 if type(obj)!=dict or set(obj)!={'results'} or type(obj['results'])!=list:raise ValueError(name+' estructura de respuesta incorrecta')
 by={};duplicates=[]
 for x in obj['results']:
  if type(x)!=dict or set(x)!={'id','json'} or type(x['id'])!=str:raise ValueError('Entrada malformada')
  if x['id'] in by:duplicates.append(x['id'])
  else:by[x['id']]=x['json']
 if duplicates:raise ValueError('IDs duplicados '+repr(duplicates))
 unknown=sorted(set(by)-set(truth));missing=sorted(set(truth)-set(by));positions=[]
 for id,ref in truth.items():
  val=by.get(id);positions.append({'id':id,'fen':fens[id],'status':'received' if id in by else 'missing','response':val,'reference':ref,**score(val,ref)})
 result.append({'key':key,'name':name,'raw_path':str(path),'raw_sha256':hashlib.sha256(raw.encode()).hexdigest(),'raw_text':raw,'strict_as_pasted':strict,'transforms':transforms,'missing_ids':missing,'unknown_ids':unknown,'positions':positions,'summary':{'received':sum(x['status']=='received' for x in positions),'schema':sum(x['schema_valid'] for x in positions),'exact':sum(x['exact_match'] for x in positions),'board':sum(x['board_match'] for x in positions)}})
 print(name,'strict_as_pasted',strict,'summary',result[-1]['summary'],'missing',missing,'unknown',unknown)
 for x in positions:
  if not x['exact_match']:print(' ',x['id'],'wrong',','.join(x['incorrect_fields']),'squares',x['piece_square_errors'])
(root/'online_evaluation.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
print('Identical structured outputs between sources:')
for i,a in enumerate(result):
 for b in result[i+1:]:
  same=sum(x['response']==y['response'] for x,y in zip(a['positions'],b['positions']));print(a['key'],b['key'],same,'of 20')

