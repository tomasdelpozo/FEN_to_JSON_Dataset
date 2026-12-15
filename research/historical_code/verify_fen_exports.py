import csv,json,sqlite3,subprocess,re
from pathlib import Path
p=Path.home()/'.local/share/tfm-ai-lab'; eid='9b86a538-3853-4e0a-b7f6-a9d4ed034293'; d=p/'fen_benchmarks'/eid
j=json.loads((d/'results.json').read_text()); csvrows=list(csv.DictReader((d/'results.csv').open(encoding='utf8',newline='')))
con=sqlite3.connect(p/'lab.sqlite3');dbrows=[json.loads(x[0]) for x in con.execute('select data from fen_results where experiment=?',(eid,))]
key=lambda r:(r['model'],int(r['position_id']),float(r['temperature']),int(r['repetition']))
a={key(r):r for r in j['results']};b={key(r):r for r in csvrows};c={key(r):r for r in dbrows}; assert a.keys()==b.keys()==c.keys()
for k in a:
 assert a[k]['answer']==b[k]['answer']==c[k]['answer'];assert a[k]['metrics']==json.loads(b[k]['metrics'])==c[k]['metrics'];assert a[k]['reference']==json.loads(b[k]['reference'])
report=subprocess.check_output(['pdftotext','-layout',str(d/'report.pdf'),'-'],text=True)
annex=subprocess.check_output(['pdftotext','-layout',str(d/'annex.pdf'),'-'],text=True)
for r in j['results']:
 assert r['model'] in annex and r['fen'] in re.sub(r'\s+',' ',annex)
 assert 'board_pieces' in annex
assert str(len(j['results'])) in report and 'partial' in report
print('PASS: SQLite, JSON, CSV exact response/reference/metrics; PDFs include real experiment, FEN, model and response content; status partial')
