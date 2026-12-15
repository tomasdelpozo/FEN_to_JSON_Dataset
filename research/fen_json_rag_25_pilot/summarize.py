import json,sqlite3,sys
from pathlib import Path
sys.path.insert(0,str(Path.home()/'tfm-ai-lab'))
from fen_validation import evaluate
c=sqlite3.connect(Path.home()/'fen-json-rag-20261120/results.sqlite3')
for id,req,res in c.execute("select id,request_json,result_json from jobs where id like 'pilot25|%' and state='completed' order by rowid"):
 q=json.loads(req);r=json.loads(res);e=evaluate(r.get('raw_output',''),q['reference']);x=e.get('parsed'); ref=q['reference'];board=x.get('board') if type(x)==dict else None
 err=sum(board.get(s)!=ref['board'].get(s) for s in set(board)|set(ref['board'])) if type(board)==dict else None
 print(id,'schema',e['schema_correct'],'exact',e['semantic_correct'],'fields',','.join(e['incorrect_fields']),'square_errors',err)
