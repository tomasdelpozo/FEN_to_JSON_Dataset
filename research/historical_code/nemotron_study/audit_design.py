import collections,datetime,json,sqlite3
from pathlib import Path
p=Path('study');cfg=json.loads((p/'config.json').read_text());db=sqlite3.connect(p/'study.sqlite3');rows=db.execute('select position_id,temperature,shots,instruction,repetition,seed from runs').fetchall();db.close()
cells=collections.Counter(tuple(x[:4]) for x in rows)
assert len(rows)==192 and len(cells)==96 and set(cells.values())=={2}
assert len(set(tuple(x[:5]) for x in rows))==192
assert all(x['id'].startswith('train:') for x in cfg['examples']) and all(x['id'].startswith('validation:') for x in cfg['positions'])
assert not ({x['fen'] for x in cfg['examples']} & {x['fen'] for x in cfg['positions']})
a={'checked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'jobs':len(rows),'unique_cells':len(cells),'replicates_per_cell':2,'unique_condition_repetition_keys':len(set(tuple(x[:5]) for x in rows)),'distinct_job_seeds':len(set(x[5] for x in rows)),'examples_split':'train','positions_split':'validation','example_evaluation_overlap':False,'test_split_accessed_by_design':False}
(p/'design_audit.json').write_text(json.dumps(a,indent=2),encoding='utf8');print(a)
