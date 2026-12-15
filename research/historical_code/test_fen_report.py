import sqlite3,tempfile,json,subprocess
from pathlib import Path
from types import SimpleNamespace
import fen_benchmark as b
from fen_validation import evaluate
ref={'board':{'a8':'k','h1':'K'},'turn':'w','castling':'-','en_passant':'-','halfmove_clock':0,'fullmove_number':1}
db=sqlite3.connect(':memory:');b.tables(db)
cfg={'models':[{'name':'SYNTHETIC','repo':'example/test','backend':'hf','quant':'fp16'}],'positions':[{'id':1,'fen':'synthetic','reference':ref}],'temperatures':[0.0,0.6],'repeat_ids':[1],'repeats':1,'seed':42,'budget_s':30,'tokens':512,'context':4096,'prompt':b.PROMPT,'dataset_commit':'synthetic','code_version':'test','code_sha256':'test','hardware':{},'repetitions_enabled':True}
eid=b.new_exp(db,cfg)
for t in [0.0,0.6]:
 for r in [0,1]:
  raw=json.dumps(ref); row={'model':'SYNTHETIC','model_repo':'example/test','backend':'hf','quant':'fp16','position_id':1,'fen':'synthetic','reference':ref,'temperature':t,'repetition':r,'answer':raw,'metrics':{'total_s':1},'error':None};row.update(evaluate(raw,ref))
  db.execute('INSERT INTO fen_results VALUES(?,?,?,?,?,?)',(eid,'SYNTHETIC',1,t,r,json.dumps(row)))
db.commit();b.state(db,eid,'complete',cfg)
with tempfile.TemporaryDirectory() as tmp:
 path=b.export(db,eid,Path(tmp));assert len(b.consistency(b.records(db,eid)))==2
 for name in ('report.pdf','annex.pdf'):
  subprocess.run(['pdfinfo',str(path/name)],check=True,stdout=subprocess.DEVNULL)
  assert (path/name).stat().st_size>1000
 report=subprocess.check_output(['pdftotext',str(path/'report.pdf'),'-'],text=True)
 assert 'percentage points' in report and '100.0%' in report
 print('Synthetic report, repeated-position comparison and PDF validation: PASS')
