"""Exploratory descriptive report. Values are derived exclusively from ledger rows."""
import json,statistics
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.graphics.shapes import Drawing
from reportlab.graphics.charts.barcharts import VerticalBarChart

def generate(db,root,synthetic=False):
 rows=db.execute("SELECT model,condition,position,state,request_json,result_json FROM jobs ORDER BY model,condition,position").fetchall(); rows=[(m,c,p,s,json.loads(q) if q else {},json.loads(r) if r else {}) for m,c,p,s,q,r in rows]
 name='SYNTHETIC_TEST_REPORT.pdf' if synthetic else 'FEN_JSON_RAG_Phoenix_Preliminary_Report.pdf';path=Path(root)/name
 style=getSampleStyleSheet(); body=style['BodyText']; body.leading=14
 def para(x):return Paragraph(escape(str(x)),body)
 story=[Paragraph(('SYNTHETIC TEST - ' if synthetic else '')+'FEN to JSON: Retrieval-Augmented Generation',style['Title']),Spacer(1,6*mm),para('Preliminary exploratory report. Online-model responses are not included and will be integrated in a later phase.'),Spacer(1,5*mm)]
 def section(title,text):story.extend([Paragraph(title,style['Heading2']),para(text),Spacer(1,3*mm)])
 section('Objective and hypothesis','Test whether train-only structural retrieval improves exact FEN-to-JSON conversion by a small language model relative to zero-shot and fixed two-example prompting. A stronger-model zero-shot condition is contextual, not a controlled estimate of model size alone.')
 section('Dataset and benchmark','Twenty test positions, enriched for en passant and balanced across piece-count ranges, derive from the game-separated Lichess dataset. Test board placements present in training were excluded. Ground truth was generated with python-chess and checked against dataset targets. This deliberately selected set is not population-representative.')
 section('Design and environment','Qwen2.5 1.5B Instruct FP16: zero-shot, fixed and retrieved examples at two and four shots. Nemotron 3.5 Bolt E4B Q4 GGUF: zero-shot, fixed two and retrieved two examples. Paired positions and deterministic temperature zero are used. Hardware: NVIDIA TITAN Xp 12 GiB; Python 3.10 environment. Backend and quantization differ between models. See ledger and manifest for exact configuration and revisions.')
 section('Retrieval method','Training-only full scan; distance is occupied-square symbol mismatches plus 0.5 times piece-count L1 distance, plus 2 for each mismatch in turn, castling, and en passant presence. Exact board-placement matches are excluded; ties use training line numbers. Retrieval is precomputed; measured query times exclude the one-time index preparation, which is recorded separately in demonstrations_v3.json.')
 section('Evaluation','Strict JSON parse rejects duplicate keys and non-finite numbers. Schema and exact object equality are checked against deterministic references. Board and field errors are reported. Missing, failed and interrupted requests remain in the denominator of the planned 20 per condition; no response is silently retried.')
 groups=sorted(set((x[0],x[1]) for x in rows));table=[['Model / condition','Responses','Valid JSON','Schema','Exact','Board','Mean s']]
 summaries=[]
 for model,cond in groups:
  z=[r for r in rows if r[0]==model and r[1]==cond];done=[r for r in z if r[3]=='completed']; results=[r[5] for r in done]; metrics=[r.get('metrics',{}).get('elapsed_s') for r in results];metrics=[x for x in metrics if isinstance(x,(int,float))]
  summary={'model':model,'condition':cond,'planned':len(z),'completed':len(done),'valid_json':sum(bool(r.get('json_parse_success')) for r in results),'schema':sum(bool(r.get('evaluation',{}).get('schema_valid')) for r in results),'exact':sum(bool(r.get('evaluation',{}).get('exact_match')) for r in results),'board':sum(bool(r.get('evaluation',{}).get('board_match')) for r in results),'mean_generation_seconds':statistics.mean(metrics) if metrics else None}
  summaries.append(summary);table.append([model+' / '+cond,f"{len(done)}/{len(z)}",str(summary['valid_json']),str(summary['schema']),str(summary['exact']),str(summary['board']),f"{summary['mean_generation_seconds']:.1f}" if metrics else 'n/a'])
 t=Table(table,colWidths=[195,62,58,50,42,42,45],repeatRows=1);t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#dfeaf1')),('GRID',(0,0),(-1,-1),.3,colors.grey),('FONTSIZE',(0,0),(-1,-1),7),('VALIGN',(0,0),(-1,-1),'TOP'),('BOTTOMPADDING',(0,0),(-1,-1),6)]));story.extend([Paragraph('Results',style['Heading2']),t,Spacer(1,4*mm)])
 errors={}
 for _,cond,_,state,_,r in rows:
  if state=='completed':
   for field in r.get('evaluation',{}).get('incorrect_fields',[]):errors[field]=errors.get(field,0)+1
 chart=Drawing(460,180);bars=VerticalBarChart();bars.x=45;bars.y=35;bars.width=390;bars.height=120;bars.data=[[x['exact'] for x in summaries]];bars.categoryAxis.categoryNames=[str(i+1) for i in range(len(summaries))];bars.valueAxis.valueMin=0;bars.valueAxis.valueMax=20;bars.valueAxis.valueStep=5;bars.bars[0].fillColor=colors.HexColor('#266a8d');chart.add(bars);story.extend([Paragraph('Exact matches out of 20 (condition order follows table)',style['Heading2']),chart])
 paired=[]
 for other in ('fixed2','retrieved2','fixed4','retrieved4'):
  z={r[2]:r[5].get('evaluation',{}).get('exact_match',False) for r in rows if r[0]=='Qwen2.5 1.5B' and r[1]=='zero' and r[3]=='completed'};o={r[2]:r[5].get('evaluation',{}).get('exact_match',False) for r in rows if r[0]=='Qwen2.5 1.5B' and r[1]==other and r[3]=='completed'};ids=z.keys() & o.keys();paired.append(f'{other}: {len(ids)} complete pairs, {sum(o[i] and not z[i] for i in ids)} improved, {sum(z[i] and not o[i] for i in ids)} worsened')
 section('Paired comparisons','; '.join(paired)+'. Descriptive counts only.')
 retrieval=[r[4].get('retrieval_seconds') for r in rows if r[1].startswith('retrieved') and r[4].get('retrieval_seconds') is not None];
 section('Retrieval and generation latency',('Mean measured retrieval query time: %.3f seconds; excludes shared index preparation. ' % statistics.mean(retrieval) if retrieval else 'Retrieval timings not yet available. ')+ 'The table reports mean model generation time per completed response; load time is separately stored in each request record. Individual timings and failed calls are preserved in the ledger.')
 section('Error analysis','Incorrect-field counts across completed responses: '+json.dumps(errors,sort_keys=True)+'. An invalid response is counted as incorrect for every field. See the ledger for per-position raw outputs, square errors, and condition-specific comparisons.')
 section('Discussion and limitations','The comparison is exploratory, with only 20 selected positions and no confidence or significance claim. Different model backends, quantization, output limits and prompt lengths affect comparisons; pretraining contamination cannot be ruled out. The strong-model arm does not isolate model capability from these factors. RAG introduces context and preprocessing costs; no parameter updates are made.')
 section('Preliminary interpretation','The table describes observed counts only. It does not establish an effect beyond this benchmark. A future independent benchmark and repetitions are needed before generalizing; compare paired per-position outcomes in the saved ledger.')
 section('Reproducibility','The experiment directory contains benchmark, targets, train-only example IDs, exact prompts, model metadata, raw outputs and SQLite ledger. Run the documented commands in README after checking the existing status. Recover uncertain in-flight jobs only after manual inspection; reserved requests count against the budget.')
 section('References','Dataset: project FEN_to_JSON_Dataset, based on Lichess Open Database, January 2013. FEN ground truth: python-chess. Model identifiers and revisions: experiment manifest and saved request records. Online-model comparison is deferred.')
 SimpleDocTemplate(str(path),pagesize=A4,rightMargin=15*mm,leftMargin=15*mm,topMargin=16*mm,bottomMargin=16*mm,title='FEN JSON RAG preliminary report').build(story)
 if path.stat().st_size<1000:raise RuntimeError('PDF unexpectedly small')
 if not synthetic:(Path(root)/'summary.json').write_text(json.dumps({'groups':summaries,'field_errors':errors},indent=2)+'\n',encoding='utf8')
 return path
