"""Verify internal consistency of a completed real study without inference."""
import collections,csv,json,sqlite3,subprocess,sys
from pathlib import Path
from core import prompt,split_reasoning,evaluate
p=Path(sys.argv[1]);cfg=json.loads((p/'config.json').read_text());db=sqlite3.connect(p/'study.sqlite3');rows=db.execute('select id,position_id,temperature,shots,instruction,repetition,seed,status,data from runs').fetchall();db.close()
assert len(rows)==192 and len({x[0] for x in rows})==192
positions={x['id']:x for x in cfg['positions']};counts=collections.Counter(x[7] for x in rows)
result=json.loads((p/'results.json').read_text());csvrows=list(csv.DictReader((p/'results.csv').open(encoding='utf8',newline='')))
assert len(result['results'])==len(csvrows)==192
byid={x['id']:x for x in result['results']};csvbyid={x['id']:x for x in csvrows};problems=[]
for rid,pid,temp,shots,instruction,rep,seed,status,raw in rows:
 if status!='completed':continue
 r=json.loads(raw);ref=positions[pid]['reference'];reason,final,mode=split_reasoning(r['raw_response']);ev=evaluate(final,ref,r['finish_reason'] in ('limit','error','interrupted','unknown'))
 if r['user_prompt']!=prompt(positions[pid]['fen'],shots,instruction,cfg['examples']):problems.append(rid+': prompt')
 if r['user_prompt'] not in r['formatted_prompt']:problems.append(rid+': template')
 if r['preflight_input_tokens']!=r['metrics']['input_tokens']:problems.append(rid+': token count')
 if mode!=r['reasoning_separation'] or ev!=r['evaluation']:problems.append(rid+': evaluation')
 if byid[rid]['data']['raw_response']!=r['raw_response'] or csvbyid[rid]['raw_response']!=r['raw_response']:problems.append(rid+': raw export')
 for k in ('temperature','top_k','top_p','min_p','repeat_penalty','repeat_last_n','seed','n_predict'):
  if abs(float(r['server_generation_settings'][k])-float(r['sent_parameters'][k]))>1e-5:problems.append(rid+': '+k)
 if r['finish_reason']=='limit' and (r['evaluation'].get('fully_correct') is not None or any(v is False for v in (r['evaluation'].get('fields') or {}).values())):problems.append(rid+': truncated scoring')
subprocess.run(['pdfinfo',str(p/'report.pdf')],stdout=subprocess.DEVNULL,check=True)
report=subprocess.check_output(['pdftotext',str(p/'report.pdf'),'-'],text=True)
if '192' not in report or 'Nemotron' not in report:problems.append('report coverage')
audit={'counts':dict(counts),'checked_completed':counts['completed'],'problems':problems,'status':'passed' if not problems else 'failed'}
(p/'results_audit.json').write_text(json.dumps(audit,indent=2));print(audit)
if problems:raise SystemExit(1)
