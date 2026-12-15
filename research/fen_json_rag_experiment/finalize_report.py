"""Phase 2: score online responses and combine them with an existing local ledger; no inference."""
import argparse,hashlib,json,sqlite3,statistics
from pathlib import Path
from xml.sax.saxutils import escape
from evaluation import parse,score
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.graphics.shapes import Drawing
from reportlab.graphics.charts.barcharts import VerticalBarChart

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--online-results',required=True);ap.add_argument('--ledger',default='results.sqlite3');ap.add_argument('--output',required=True);a=ap.parse_args();root=Path(__file__).resolve().parent;truth=json.loads((root/'benchmark_ground_truth.json').read_text(encoding='utf8'));source=Path(a.online_results);out=Path(a.output)
 if out.exists():raise SystemExit('Choose a new output directory: existing output must not be overwritten')
 folders=sorted(x for x in source.iterdir() if x.is_dir())
 if not folders:raise SystemExit('No model subdirectories found')
 online=[]
 for folder in folders:
  meta=json.loads((folder/'metadata.json').read_text(encoding='utf-8-sig'))
  if not all(type(meta.get(k))==str and meta[k].strip() for k in ('provider','model','version')):raise ValueError('Metadata requires provider, model, version: '+str(folder))
  responses=sorted(folder.glob('response*.json'))
  if not responses:raise ValueError('No response*.json in '+str(folder))
  item={'metadata':meta,'condition':'online_zero_shot','source':str(folder),'raw_files':[],'errors':[],'positions':[]}; byid={};seen=set();duplicates=set()
  for path in responses:
   raw=path.read_text(encoding='utf-8-sig');item['raw_files'].append({'name':path.name,'sha256':hashlib.sha256(raw.encode()).hexdigest(),'raw':raw})
   try:
    obj=parse(raw)
    if type(obj)!=dict or set(obj)!={'results'} or type(obj['results'])!=list:raise ValueError('expected object containing only results array')
    for row in obj['results']:
     if type(row)!=dict or set(row)!={'id','json'} or type(row['id'])!=str:item['errors'].append(path.name+': invalid entry');continue
     id=row['id']
     if id in seen:duplicates.add(id);item['errors'].append('duplicate ID: '+id)
     seen.add(id);byid[id]=row['json']
   except (ValueError,TypeError) as e:item['errors'].append(path.name+': '+str(e))
  item['errors'] += ['unknown ID: '+x for x in sorted(seen-set(truth))]
  for id,ref in truth.items():
   good=id in byid and id not in duplicates;v=byid.get(id) if good else None
   item['positions'].append({'id':id,'status':'received' if good else ('duplicate' if id in duplicates else 'missing'),'parsed_json':v,**score(v,ref)})
  item['summary']={'planned':len(truth),'received':sum(x['status']=='received' for x in item['positions']),'schema':sum(x['schema_valid'] for x in item['positions']),'exact':sum(x['exact_match'] for x in item['positions']),'board':sum(x['board_match'] for x in item['positions'])};online.append(item)
 dbpath=Path(a.ledger)
 if not dbpath.is_file():raise FileNotFoundError('Local Phoenix ledger required: '+str(dbpath))
 db=sqlite3.connect(f'file:{dbpath.resolve().as_posix()}?mode=ro',uri=True);rows=db.execute('select model,condition,state,result_json from jobs').fetchall();db.close();groups={}
 for model,cond,state,result in rows:
  k=(model,cond);z=groups.setdefault(k,{'planned':0,'received':0,'schema':0,'exact':0,'board':0});z['planned']+=1
  if state=='completed' and result:
   ev=json.loads(result).get('evaluation',{});z['received']+=1
   for dest,src in [('schema','schema_valid'),('exact','exact_match'),('board','board_match')]:z[dest]+=bool(ev.get(src))
 out.mkdir(parents=True);(out/'online_evaluation.json').write_text(json.dumps(online,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
 sty=getSampleStyleSheet();story=[Paragraph('FEN to JSON: local and online exploratory comparison',sty['Title']),Spacer(1,12),Paragraph('Online responses are manually obtained zero-shot; local conditions include prompting or retrieval. These conditions and model interfaces differ. Twenty selected positions do not establish generalization or statistical significance.',sty['BodyText']),Spacer(1,12)];data=[['Model / condition','Received','Schema','Exact','Board']]
 for (model,cond),s in sorted(groups.items()):data.append([model+' / '+cond,f"{s['received']}/{s['planned']}",str(s['schema']),str(s['exact']),str(s['board'])])
 for x in online:
  s=x['summary'];data.append([x['metadata']['provider']+' '+x['metadata']['model']+' / online zero-shot',f"{s['received']}/{s['planned']}",str(s['schema']),str(s['exact']),str(s['board'])])
 data=[[Paragraph(escape(str(c)),sty['BodyText']) for c in row] for row in data];t=Table(data,colWidths=[260,65,50,50,50],repeatRows=1);t.setStyle(TableStyle([('GRID',(0,0),(-1,-1),.4,colors.grey),('BACKGROUND',(0,0),(-1,0),colors.lightblue),('VALIGN',(0,0),(-1,-1),'TOP')]));story.append(t);chart=Drawing(460,180);bars=VerticalBarChart();bars.x=45;bars.y=35;bars.width=390;bars.height=120;vals=[x['exact'] for _,x in sorted(groups.items())]+[x['summary']['exact'] for x in online];bars.data=[vals];bars.valueAxis.valueMin=0;bars.valueAxis.valueMax=20;bars.valueAxis.valueStep=5;bars.categoryAxis.categoryNames=[str(i+1) for i in range(len(vals))];chart.add(bars);story.extend([Spacer(1,12),Paragraph('Exact matches out of 20 (order as in table)',sty['Heading2']),chart]);story.extend([Spacer(1,12),Paragraph('Raw online responses, metadata, validation errors and per-position scores are saved in online_evaluation.json. The local SQLite ledger preserves prompts, retrieved IDs, outputs and timings. Missing and duplicate IDs count as incorrect in the denominator.',sty['BodyText'])]);SimpleDocTemplate(str(out/'FEN_JSON_RAG_Final_Report.pdf'),pagesize=A4).build(story);print('Saved',out)
if __name__=='__main__':main()
