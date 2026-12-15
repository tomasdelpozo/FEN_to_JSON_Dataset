import sqlite3,json,sys,re,collections
from pathlib import Path
sys.path.insert(0,str(Path.home()/'tfm-ai-lab'))
from fen_validation import evaluate
c=sqlite3.connect(Path.home()/'fen-json-rag-20261120/results.sqlite3')
d=collections.defaultdict(collections.Counter)
for model,condition,req,res in c.execute("select model,condition,request_json,result_json from jobs where state='completed'"):
 q=json.loads(req);r=json.loads(res);x=d[(model,condition)];x['n']+=1;x['strict_json']+=int(r['json_parse_success']);x['exact_strict']+=int(r['evaluation']['exact_match']);
 try:
  v=evaluate(r['raw_output'],q['reference']);x['extracted_schema']+=int(v['schema_correct']);x['extracted_exact']+=int(v['semantic_correct']);x['extracted_only']+=int(v['json_extracted'])
 except Exception as e: print('error',str(e))
for k,v in d.items(): print(k,dict(v))
