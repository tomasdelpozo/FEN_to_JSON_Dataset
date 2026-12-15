"""Export real results and a descriptive English report; safe for partial studies."""
import argparse,collections,csv,json,math,sqlite3,statistics
from pathlib import Path
from xml.sax.saxutils import escape
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet

def final_verbatim(raw):
 if raw.startswith('<|channel>thought'):
  tail=raw[len('<|channel>thought'):]
  return tail.split('<channel|>',1)[1] if '<channel|>' in tail else None
 for left,right in (('<think>','</think>'),('<|think|>','<|/think|>')):
  if left in raw:
   before,tail=raw.split(left,1)
   return before+tail.split(right,1)[1] if right in tail else None
 return raw

def export(out):
 out=Path(out);cfg=json.loads((out/'config.json').read_text());db=sqlite3.connect(out/'study.sqlite3')
 jobs=[{'id':x[0],'position_id':x[1],'temperature':x[2],'shots':x[3],'instruction':x[4],'repetition':x[5],'seed':x[6],'status':x[7],'data':json.loads(x[8]) if x[8] else None} for x in db.execute('select id,position_id,temperature,shots,instruction,repetition,seed,status,data from runs order by rowid')];db.close()
 done=[x['data'] for x in jobs if x['status']=='completed' and x['data']];counts=collections.Counter(x['status'] for x in jobs)
 groups=collections.defaultdict(list)
 for r in done:groups[(r['position_id'],r['temperature'],r['shots'],r['instruction'])].append(r)
 pairs=[]
 for key,rs in groups.items():
  if len(rs)>=2:
   a,b=rs[:2];ca=a.get('evaluation',{}).get('canonical');cb=b.get('evaluation',{}).get('canonical')
   va,vb=final_verbatim(a.get('raw_response','')),final_verbatim(b.get('raw_response',''))
   pairs.append({'condition':key,'same_final_text':va is not None and va==vb,'same_structure':None if ca is None or cb is None else ca==cb,'both_correct':bool(a.get('evaluation',{}).get('fully_correct') and b.get('evaluation',{}).get('fully_correct'))})
 result={'config':cfg,'counts':dict(counts),'results':jobs,'consistency_pairs':pairs,'initial_check':json.loads((out/'initial_check.json').read_text()) if (out/'initial_check.json').exists() else None}
 (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
 (out/'pending.json').write_text(json.dumps([x for x in jobs if x['status']!='completed'],ensure_ascii=False,indent=2),encoding='utf8')
 columns=['id','position_id','temperature','shots','instruction','repetition','seed','status','finish_reason','error','strict_json','schema_correct','semantic_correct','fully_correct','input_tokens','output_tokens','elapsed_s','tokens_per_s','device_vram_peak_gib','server_ram_peak_gib','device_power_average_w','device_energy_est_wh','reasoning_separation','raw_response','reasoning','final_response','user_prompt','evaluation','server_generation_settings']
 with (out/'results.csv').open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=columns);w.writeheader()
  for job in jobs:
   r=job['data'] or {};ev=r.get('evaluation',{});met=r.get('metrics',{});row={k:job.get(k) for k in columns};row.update({k:r.get(k) for k in ('finish_reason','error','reasoning_separation','raw_response','reasoning','final_response','user_prompt','server_generation_settings')});row.update({k:ev.get(k) for k in ('strict_json','schema_correct','semantic_correct','fully_correct')});row.update({k:met.get(k) for k in ('input_tokens','output_tokens','elapsed_s','tokens_per_s','device_vram_peak_gib','server_ram_peak_gib','device_power_average_w','device_energy_est_wh')});row['evaluation']=ev
   w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})
 def summary(key):
  result=[]
  for val in sorted({r[key] for r in done},key=str):
   rr=[r for r in done if r[key]==val];result.append([str(val),len(rr),sum(r.get('evaluation',{}).get('fully_correct') is True for r in rr),sum(r.get('evaluation',{}).get('strict_json') is True for r in rr),sum(r.get('finish_reason')=='limit' for r in rr)])
  return result
 times=[r['metrics']['elapsed_s'] for r in done if r.get('metrics',{}).get('elapsed_s') is not None];energy=[r['metrics']['device_energy_est_wh'] for r in done if r.get('metrics',{}).get('device_energy_est_wh') is not None]
 fig,axes=plt.subplots(2,2,figsize=(10,6.8));axes=axes.ravel()
 for ax,(field,title) in zip(axes,[('temperature','Temperature'),('shots','Examples'),('instruction','Instruction'),('difficulty','Position difficulty')]):
  vals=summary(field);ax.bar([v[0] for v in vals],[100*v[2]/v[1] if v[1] else 0 for v in vals],color='#32689c');ax.set_title(title);ax.set_ylabel('Fully correct (%)');ax.set_ylim(0,100)
  for i,v in enumerate(vals):ax.text(i,2,f'{v[2]}/{v[1]}',ha='center',fontsize=8)
 fig.suptitle('Descriptive results: different cells share the same three positions');fig.tight_layout();chart=out/'overview.png';fig.savefig(chart,dpi=140);plt.close(fig)
 style=getSampleStyleSheet();body=style['BodyText']
 def para(x):return Paragraph(escape(str(x)).replace('\n','<br/>'),body)
 def title(x):return Paragraph(escape(str(x)),style['Heading2'])
 def table(values,widths):
  x=Table([[para(z) for z in row] for row in values],colWidths=widths,repeatRows=1,hAlign='LEFT');x.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.lightblue),('GRID',(0,0),(-1,-1),.3,colors.grey),('VALIGN',(0,0),(-1,-1),'TOP')]));return x
 fully=sum(r.get('evaluation',{}).get('fully_correct') is True for r in done)
 story=[Paragraph('Nemotron 3.5 Bolt E4B — Exploratory FEN-to-JSON Study',style['Title']),para(f"Status: {counts.get('completed',0)} of {len(jobs)} completed; counts: {dict(counts)}. Phase: {cfg['phase']}.")]
 environment=json.loads((out/'environment.json').read_text()) if (out/'environment.json').exists() else {}
 story.append(para('Hardware and runtime: '+str(environment.get('gpu_name_total_mib_driver','not recorded'))+'; '+str(environment.get('platform','not recorded'))+'.'))
 story.extend([title('Executive summary'),para(f'{fully} fully correct strict JSON responses out of {len(done)} completed ({100*fully/len(done):.1f}%). A response cut by the token limit is a non-success but is not attributed field errors. Missing and interrupted runs are not included in this denominator.' if done else 'No completed responses yet.'),title('Design and reproducibility'),para(cfg['design']),para(f"Dataset commit {cfg['dataset_commit']}; model {cfg['model']['repo']} revision {cfg['model']['revision']}, {cfg['model']['filename']}, {cfg['model']['quant']}; llama-server {cfg['model']['server_version']}; seed {cfg['seed']}; context {cfg['context']}; max output {cfg['max_output_tokens']}."),para('The three evaluated positions are from validation; the five fixed demonstrations are from train. No test split was read in preparing this exploratory experiment. The first 16 checks are stratified and the rest are shuffled. Each job has its own deterministic derived sampling seed; seeds are not paired across prompt conditions, so differences can include sampling-seed variation.'),para('Full per-request parameters, actual server generation settings, prompts, raw responses, separate reasoning, references, seeds, timings and hashes are recorded in results.json.'),title('Descriptive results'),Image(str(chart),width=470,height=320)])
 for field,label in [('temperature','Temperature'),('shots','Few-shot examples'),('instruction','Instruction style'),('difficulty','Difficulty')]:
  vals=summary(field);story.extend([title(label),table([['Condition','Runs','Fully correct','Strict JSON','Token limit']]+vals,[155,64,90,90,75])])
 story.append(title('Exploratory configuration ranking'))
 configs=collections.defaultdict(list)
 for r in done:configs[(r['temperature'],r['shots'],r['instruction'])].append(r)
 ranked=sorted(configs.items(),key=lambda item:(-sum(x.get('evaluation',{}).get('fully_correct') is True for x in item[1])/len(item[1]),-len(item[1]),str(item[0])))
 if ranked:
  tabledata=[['Temperature','Shots','Instruction','Correct / observed']]
  for (temp,shots,instruction),rr in ranked[:10]:tabledata.append([str(temp),str(shots),instruction,f"{sum(x.get('evaluation',{}).get('fully_correct') is True for x in rr)}/{len(rr)}"])
  story.append(table(tabledata,[100,80,150,140]))
  story.append(para('Exploratory ranking only: cells share three positions and contain at most six responses. Partial cells have different sample sizes; a higher fraction is not evidence of a definitive winner.'))
 else:story.append(para('No completed configurations.'))
 story.append(title('Consistency'))
 n=len(pairs);same=sum(p['same_final_text'] for p in pairs);comparable=[p for p in pairs if p['same_structure'] is not None];struct=sum(p['same_structure'] for p in comparable);both=sum(p['both_correct'] for p in pairs)
 story.append(para(f'{n} completed pairs; identical final text {same}/{n}; structurally identical JSON {struct}/{len(comparable)} comparable pairs; both completely correct {both}/{n}. Identical errors are not successes. Two repeats per cell are insufficient for a precise consistency estimate.'))
 by_temp=[]
 for temp in sorted({p['condition'][1] for p in pairs}):
  pp=[p for p in pairs if p['condition'][1]==temp];valid=[p for p in pp if p['same_structure'] is not None]
  by_temp.append([str(temp),len(pp),sum(p['same_final_text'] for p in pp),f"{sum(p['same_structure'] for p in valid)}/{len(valid)}",sum(p['both_correct'] for p in pp)])
 if by_temp:story.append(table([['Temperature','Pairs','Identical text','Same JSON','Both correct']]+by_temp,[100,70,100,105,100]))
 if (out/'timeline.json').exists():
  timeline=json.loads((out/'timeline.json').read_text())
  story.append(title('Execution timeline'))
  for event in timeline.get('events',[]):story.append(para('Last completion before pause: '+event['last_completed_before_pause_utc']+'; reloaded: '+event['resumed_load_utc']+'; gap: '+str(event['gap_hours'])+' hours. '+event['reason']))
  story.append(para(timeline.get('note','')))
 story.append(title('Cost and response length'))
 story.append(para('Output-token counts include both reasoning and final answer. Timings include prompt processing and generation; sampling-based device energy includes idle baseline and may undercount intervals between samples.'))
 if times:story.append(para(f'Mean inference wall time {statistics.mean(times):.1f} s across {len(times)} completed runs; projected inference-only time for 192 is {statistics.mean(times)*192/3600:.2f} h. Loading, interruptions, contention, response-length distribution and generation conditions can change actual time substantially.'))
 if energy:story.append(para(f'Mean sampled device energy {statistics.mean(energy):.4f} Wh per completed inference; 192-run projection {statistics.mean(energy)*192/1000:.3f} kWh. Device-wide power includes baseline and other GPU activity and is not a direct process-level measurement.'))
 for label,flag in [('correct',True),('not fully correct',False)]:
  v=[r.get('metrics',{}).get('output_tokens') for r in done if (r.get('evaluation',{}).get('fully_correct') is True)==flag and r.get('metrics',{}).get('output_tokens') is not None]
  if v:story.append(para(f'Mean output length, {label}: {statistics.mean(v):.1f} tokens over {len(v)} responses.'))
 story.append(title('Field-level accuracy'))
 field_rows=[]
 for field in ('board','turn','castling','en_passant','halfmove_clock','fullmove_number'):
  values=[(r.get('evaluation',{}).get('fields') or {}).get(field) for r in done]
  known=[v for v in values if v is True or v is False];correct=sum(v is True for v in known)
  field_rows.append([field,len(known),correct,f'{100*correct/len(known):.1f}%' if known else 'N/A'])
 story.append(table([['Field','Evaluable','Correct','Accuracy']]+field_rows,[165,90,90,100]))
 story.append(para('Field denominators exclude responses whose respective field could not be evaluated, including incomplete and unparseable outputs; they differ from the global completion denominator.'))
 story.append(title('Error analysis'))
 field_errors=collections.Counter(k for r in done for k,v in (r.get('evaluation',{}).get('fields') or {}).items() if v is False)
 syntax=sum(r.get('evaluation',{}).get('strict_json') is False for r in done);limits=sum(r.get('finish_reason')=='limit' for r in done)
 story.append(para(f'Invalid strict JSON: {syntax}; token-limit terminations: {limits}. Evaluated field mismatches: {dict(field_errors)}. Uninterpretable and incomplete fields are not counted as field errors.'))
 bm=[r['evaluation']['board_metrics'] for r in done if r.get('evaluation',{}).get('board_metrics')]
 if bm:story.append(para('Total evaluated board errors: missing pieces '+str(sum(len(x['missing']) for x in bm))+', extra pieces '+str(sum(len(x['extra']) for x in bm))+', wrong piece on occupied square '+str(sum(len(x['wrong_piece']) for x in bm))+', opposite color '+str(sum(x['opposite_color_same_square'] for x in bm))+', possible displaced same-symbol pieces '+str(sum(x['possible_misplaced_same_symbol'] for x in bm))+'. The last count is a heuristic, not proof of a coordinate transformation.'))
 if bm:
  recurring=collections.Counter('missing '+k+'='+str(v) for x in bm for k,v in x['missing'].items())
  recurring.update('extra '+k+'='+str(v) for x in bm for k,v in x['extra'].items())
  recurring.update('wrong '+k+': '+str(v['actual'])+' instead of '+str(v['expected']) for x in bm for k,v in x['wrong_piece'].items())
  story.append(para('Most recurrent board errors (dependent observations): '+str(recurring.most_common(8))))
 story.append(title('Illustrative responses'))
 for flag,label in [(True,'Correct'),(False,'Incorrect or non-evaluable')]:
  matches=[r for r in done if (r.get('evaluation',{}).get('fully_correct') is True)==flag]
  if matches:
   r=matches[0];story.append(para(f"{label} example: {r['position_id']}; temperature {r['temperature']}; {r['shots']}-shot; {r['instruction']}; FEN {r['fen']}; status {r['evaluation'].get('status')}."))
   story.append(para('Reference JSON: '+json.dumps(r['reference'],ensure_ascii=False)))
   story.append(para('Final answer: '+str(r.get('final_response'))))
  else:story.append(para(label+': no example observed.'))
 story.extend([title('Interpretation and limitations'),para('This is an exploratory configuration study on only three validation positions and two repeats. Observations share positions and prompts, so they are not independent position samples. These descriptive results cannot support reliable generalization, definitive prompt selection, or claims of statistical significance. The initial 16 checks are deliberately stratified; temporal and shared-resource effects may remain. An independent larger test-set evaluation should use the configuration chosen without looking at test results.'),para('See pending.json for unfinished or interrupted jobs. Never infer results for jobs without a completed record.')])
 SimpleDocTemplate(str(out/'report.pdf'),leftMargin=45,rightMargin=45).build(story)
 print('Exported',len(done),'responses to',out,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('directory');a=p.parse_args();export(a.directory)
