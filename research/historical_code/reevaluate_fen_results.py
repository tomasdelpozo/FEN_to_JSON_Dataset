import hashlib,json
from pathlib import Path
import lab,fen_benchmark as b
from fen_validation import evaluate
eid='eeee1853-77ad-4e04-aa34-91e8d9702e9d'
sha=hashlib.sha256((Path(__file__).parent/'fen_validation.py').read_bytes()).hexdigest()
rows=lab.conn.execute('SELECT model,position_id,temperature,repetition,data FROM fen_results WHERE experiment=?',(eid,)).fetchall()
for model,pos,temp,rep,data in rows:
 r=json.loads(data)
 if r.get('answer') is not None:
  r.update(evaluate(r['answer'],r['reference']));r['evaluation_sha256']=sha
  lab.conn.execute('UPDATE fen_results SET data=? WHERE experiment=? AND model=? AND position_id=? AND temperature=? AND repetition=?',(json.dumps(r,ensure_ascii=False),eid,model,pos,temp,rep))
lab.conn.commit();b.export(lab.conn,eid,lab.DATA)
print('Reevaluated',len(rows),'saved responses; validation SHA-256',sha)
