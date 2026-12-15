import json,sqlite3,subprocess,sys,tempfile
from pathlib import Path
import runner
root=Path(__file__).resolve().parent;truth=json.loads((root/'benchmark_ground_truth.json').read_text())
with tempfile.TemporaryDirectory() as d:
 d=Path(d); x=d/'input'/'SYNTHETIC';x.mkdir(parents=True);(x/'metadata.json').write_text(json.dumps({'provider':'SYNTHETIC','model':'test','version':'test'})); ids=list(truth)
 for n in range(4):(x/f'response{n+1}.json').write_text(json.dumps({'results':[{'id':i,'json':truth[i]} for i in ids[n*5:n*5+5]]}))
 db=sqlite3.connect(d/'synthetic.sqlite');runner.init(db);db.close()
 subprocess.run([sys.executable,str(root/'finalize_report.py'),'--online-results',str(d/'input'),'--ledger',str(d/'synthetic.sqlite'),'--output',str(d/'SYNTHETIC_OUTPUT')],check=True)
 r=json.loads((d/'SYNTHETIC_OUTPUT'/'online_evaluation.json').read_text())[0];assert r['summary']['exact']==20 and r['summary']['received']==20 and not r['errors'];assert (d/'SYNTHETIC_OUTPUT'/'FEN_JSON_RAG_Final_Report.pdf').stat().st_size>1000
 print('PASS synthetic phase-2 four-batch import and PDF; no real responses used')
