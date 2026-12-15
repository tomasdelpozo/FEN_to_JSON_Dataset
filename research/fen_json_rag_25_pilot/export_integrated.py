import json,sqlite3,zipfile
from pathlib import Path
root=Path(__file__).resolve().parent;db=sqlite3.connect(f'file:{Path.home()}/fen-json-rag-20261120/results.sqlite3?mode=ro',uri=True);rows=db.execute("select id,model,condition,position,state,request_json,result_json from jobs where id like 'pilot25|%' or id like 'control25|%' or id like 'extramodel|%' order by rowid").fetchall();db.close();results=[]
for id,model,cond,pos,state,req,res in rows:results.append({'id':id,'model':model,'condition':cond,'position':pos,'state':state,'request':json.loads(req) if req else None,'result':json.loads(res) if res else None})
if len(results)!=45 or any(x['state']!='completed' for x in results):raise SystemExit('45-result comparison incomplete; refusing final export')
out=root/'resultados_modelos_locales.json';out.write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
with zipfile.ZipFile(root/'Paquete_RAG_locales_online.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
 for name in ('Memoria_RAG_comparacion_locales_online.pdf','resultados_modelos_locales.json','pilot.json','control_fixed_examples.json','prepare_pilot.py','prepare_controls.py','run_pilot.py','run_controls.py','run_extra_models.py','generate_integrated_report.py','online_evaluation.json','deepseek_raw.txt','chatgpt_raw.txt','gemini_raw.txt','claude_raw.txt'):z.write(root/name,name)
 for file in (Path.home()/'fen-json-rag-20261120'/'evaluation.py',Path.home()/'fen-json-rag-20261120'/'prepare_demonstrations.py',Path.home()/'tfm-ai-lab'/'fen_validation.py',Path.home()/'fen-json-rag-20261120'/'manifest_v2.json'):
  if file.exists():z.write(file,'dependencias/'+file.name)
print('EXPORTED',len(results),'responses; archive test pending')
