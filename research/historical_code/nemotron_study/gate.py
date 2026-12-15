"""Operational gate: no automatic continuation on missing, truncated or inconsistent data."""
import json,sqlite3
from pathlib import Path

def validate(out):
 cfg=json.loads((Path(out)/'config.json').read_text());db=sqlite3.connect(Path(out)/'study.sqlite3')
 checks=cfg['validation_check_ids'];rows={x[0]:x[1:] for x in db.execute('select id,status,data from runs where id in ('+','.join('?'*len(checks))+')',checks)};db.close()
 pending=[i for i in checks if i not in rows or rows[i][0]!='completed']
 if pending:return {'status':'pending','remaining':len(pending),'problems':[]}
 problems=[]
 for key in checks:
  r=json.loads(rows[key][1]);g=r.get('server_generation_settings') or {};m=r.get('metrics') or {};p=r['sent_parameters'];tag=key+': '
  if not r.get('prompt_verified_contiguous') or r.get('user_prompt','') not in r.get('formatted_prompt',''):problems.append(tag+'prompt mismatch')
  finish=r.get('finish_reason');ev=r.get('evaluation') or {}
  if finish not in ('eos','word','limit') or not r.get('raw_response'):problems.append(tag+'generation or raw response missing')
  if finish=='limit':
   if ev.get('fully_correct') is not None or any(v is False for v in (ev.get('fields') or {}).values()):problems.append(tag+'incomplete response incorrectly scored')
  else:
   if not r.get('final_response'):problems.append(tag+'final response missing')
   if r.get('reasoning_separation') in ('unclosed_reasoning','unclosed_nemotron_thought'):problems.append(tag+'reasoning boundary unclosed')
   if r.get('reasoning_separation')=='no_visible_markers' and not ev.get('strict_json'):problems.append(tag+'reasoning/final boundary not verified')
  if r.get('preflight_input_tokens')!=m.get('input_tokens'):problems.append(tag+'input-token mismatch')
  if r['preflight_input_tokens']+p['n_predict']>cfg['context']:problems.append(tag+'context insufficient')
  if any(m.get(k) is None for k in ('elapsed_s','input_tokens','output_tokens','tokens_per_s','device_vram_peak_gib','server_ram_peak_gib','device_power_average_w','device_energy_est_wh')):problems.append(tag+'missing metric')
  for k in ('temperature','top_k','top_p','min_p','repeat_penalty','repeat_last_n','seed','n_predict'):
   if k not in g or abs(float(g[k])-float(p[k]))>1e-5:problems.append(tag+'parameter mismatch: '+k)
  if not isinstance(r.get('evaluation'),dict) or 'evaluable' not in r['evaluation']:problems.append(tag+'evaluation missing')
 return {'status':'passed' if not problems else 'failed','remaining':0,'problems':problems,'checked':len(checks),'truncated_responses':sum(json.loads(rows[key][1]).get('finish_reason')=='limit' for key in checks),'note':'Model correctness and correctly recorded output-limit terminations are outcomes; incomplete responses must not be assigned content errors.'}
