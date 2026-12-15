"""Non-inference checks. All synthetic records are confined to a temporary directory."""
import json,sqlite3,tempfile
from pathlib import Path
import runner
from preliminary_report import generate
from evaluation import parse,score
b=sqlite3.connect(':memory:');runner.init(b); rows=b.execute('select id from jobs').fetchall();assert len(rows)==160
runner.reserve(b,rows[0][0],{'synthetic':True})
try:runner.reserve(b,rows[0][0],{})
except RuntimeError:pass
else:raise AssertionError('duplicate reservation accepted')
assert b.execute("select count(*) from jobs where state='reserved'").fetchone()[0]==1
for n in range(199): b.execute('insert into jobs(id,model,condition,position,state) values(?,?,?,?,?)',(f'synthetic-{n}','synthetic','x','x','completed'))
b.commit()
try:runner.reserve(b,rows[1][0],{})
except RuntimeError:pass
else:raise AssertionError('budget exceeded')
assert b.execute('select state from jobs where id=?',(rows[1][0],)).fetchone()[0]=='pending'
try:parse('{"x":1,"x":2}')
except ValueError:pass
else:raise AssertionError('duplicate keys accepted')
# A separate isolated database and clearly marked synthetic report.
c=sqlite3.connect(':memory:');runner.init(c)
with tempfile.TemporaryDirectory() as d:
 path=generate(c,Path(d),synthetic=True); assert path.exists() and path.stat().st_size>1000; print('SYNTHETIC_REPORT_BYTES',path.stat().st_size)
print('PASS 160-job plan, atomic duplicate reservation, 200 ceiling, recovery state, strict JSON, synthetic PDF')
