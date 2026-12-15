import json,sqlite3,zipfile
from pathlib import Path
root=Path(__file__).resolve().parent;db=sqlite3.connect(f'file:{Path.home()}/fen-json-rag-20261120/results.sqlite3?mode=ro',uri=True);rows=db.execute("select id,model,condition,position,state,request_json,result_json from jobs where id like 'pilot25|%' order by rowid").fetchall();db.close();results=[]
for id,model,cond,pos,state,req,res in rows:results.append({'id':id,'model':model,'condition':cond,'position':pos,'state':state,'request':json.loads(req) if req else None,'result':json.loads(res) if res else None})
if len(results)!=25 or any(x['state']!='completed' for x in results):raise SystemExit('Pilot is incomplete; refusing final export')
out=root/'resultados_piloto_RAG.json';out.write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
with zipfile.ZipFile(root/'Paquete_piloto_RAG.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
 for name in ('Memoria_RAG_Qwen_25_ejemplos.pdf','resultados_piloto_RAG.json','pilot.json','prepare_pilot.py','run_pilot.py','generate_report.py','summarize.py'):z.write(root/name,name)
print('EXPORTED',out,'and package')
