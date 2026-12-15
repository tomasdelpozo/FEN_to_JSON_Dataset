"""Import one raw online response per model. Does not invoke models or create final report."""
import argparse, json, hashlib
from pathlib import Path
from evaluation import parse,score
p=argparse.ArgumentParser(); p.add_argument('--online-results',required=True,help='Directory of model subdirectories, each containing response.json and metadata.json'); p.add_argument('--output',required=True); a=p.parse_args()
root=Path(__file__).resolve().parent; truth=json.loads((root/'benchmark_ground_truth.json').read_text(encoding='utf-8')); source=Path(a.online_results); dest=Path(a.output)
if dest.exists(): raise SystemExit('Output already exists; choose a new directory to preserve prior imports.')
models=sorted(x for x in source.iterdir() if x.is_dir());
if not models: raise SystemExit('No model subdirectories found.')
results=[]
for folder in models:
 meta=json.loads((folder/'metadata.json').read_text(encoding='utf-8')); raw=(folder/'response.json').read_text(encoding='utf-8-sig'); item={'source':str(folder),'metadata':meta,'raw_response':raw,'raw_sha256':hashlib.sha256(raw.encode()).hexdigest(),'parse_success':False,'errors':[],'positions':[]}
 if not all(isinstance(meta.get(k),str) and meta[k].strip() for k in ('provider','model','version')): item['errors'].append('metadata requires provider, model, and version')
 try:
  obj=parse(raw); item['parse_success']=True
  if type(obj)!=dict or set(obj)!={'results'} or type(obj['results'])!=list: raise ValueError('expected only a results array')
  byid={}
  for row in obj['results']:
   if type(row)!=dict or set(row)!={'id','json'} or type(row['id'])!=str: item['errors'].append('invalid response item'); continue
   id=row['id']
   if id in byid: item['errors'].append('duplicate ID: '+id); byid[id]=None
   else: byid[id]=row
  item['errors'] += ['unknown ID: '+i for i in sorted(set(byid)-set(truth))]
  for id,ref in truth.items():
   row=byid.get(id)
   if row is None: item['positions'].append({'id':id,'status':'missing_or_duplicate','schema_valid':False,'exact_match':False,'board_match':False,'piece_square_errors':None,'incorrect_fields':list(ref)}); continue
   item['positions'].append({'id':id,'status':'received','parsed_json':row['json'],**score(row['json'],ref)})
 except (ValueError,TypeError) as e: item['errors'].append(str(e))
 item['summary']={'denominator':len(truth),'received':len(item['positions']) and sum(x['status']=='received' for x in item['positions']),'schema_valid':sum(x['schema_valid'] for x in item['positions']),'exact_match':sum(x['exact_match'] for x in item['positions'])}
 results.append(item)
dest.mkdir(parents=True); (dest/'online_evaluation.json').write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n',encoding='utf-8'); print('Saved',dest/'online_evaluation.json')
