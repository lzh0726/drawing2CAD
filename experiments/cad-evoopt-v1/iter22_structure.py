"""Retrospective program-structure audit, Dev-Mine and the original public train pool only.
No programs are executed, selected or exported. Never used as a lookup at inference.
"""
import ast,hashlib,os,fcntl,time
from pathlib import Path
from collections import Counter
import numpy as np
import pyarrow.parquet as pq
from bench_manifest import SIM,read,lines,digest,publish
from iter2_joint import pin,NORM
import iter21_gap as g

ix=g.ix
OUT=g.OUT.parent/'structure_gap_mine'
KINDS=('exact_ast','structure','sequence')
STAGES=('original','admitted','shortlist','bank')


def state(phase,**kw):
    publish(OUT/'state.json',dict(pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],
        phase=phase,at=time.time(),**kw))


def signature(code):
    # Keep operation order, plane names, argument links and booleans. Normalize only numeric constants and their signs.
    try:tree=ast.parse(code)
    except (SyntaxError,ValueError,TypeError,RecursionError):return
    calls=[]
    class Visit(ast.NodeTransformer):
        def visit_Call(self,t):
            self.generic_visit(t)
            if isinstance(t.func,ast.Attribute):calls.append(t.func.attr)
            elif isinstance(t.func,ast.Name):calls.append(t.func.id)
            return t
        def visit_UnaryOp(self,t):
            if isinstance(t.op,(ast.UAdd,ast.USub)) and isinstance(t.operand,ast.Constant) and type(t.operand.value) in (int,float):
                return self.visit_Constant(t.operand)
            return self.generic_visit(t)
        def visit_Constant(self,t):
            if type(t.value) in (float,int):t.value=0
            return t
    def h(t):return hashlib.sha256(t.encode()).digest()
    exact=h(ast.dump(tree))
    Visit().visit(tree)
    if not calls:return
    return (exact,h(ast.dump(tree)),h(repr(calls)))


def check():
    a=signature('x=cq.Workplane("XY").box(3.,-5,8,centered=True)')
    b=signature('x=cq.Workplane("XY").box(3,9,8,centered=True)')
    c=signature('x=cq.Workplane("XZ").box(3,9,8,centered=True)')
    d=signature('x=cq.Workplane("XY").box(3,9,8,centered=False)')
    assert a[0]!=b[0] and a[1:]==b[1:] and a[1]!=c[1] and a[2]==c[2] and d[1]!=b[1]
    assert not signature('x(') and signature('x=cq.Workplane("XY").rect(2,3).extrude(8)')[2]!=a[2]


def collect(parents,dev):
    train={r['id']:(r['shard'],r['row']) for r in parents}
    files={r['rfilename']:r for r in read(ix.TRAIN/'source_index.json')['files']
           if r['rfilename'].startswith('data/train/') and r['rfilename'].endswith('.parquet')}
    assert len(train)==80698 and len(files)==162 and not set(train).intersection(dev)
    assert set(files)=={r['shard'] for r in parents}
    tree={}
    for n,name in enumerate(sorted(files),1):
        path=(ix.TRAIN/name).resolve()
        assert path.is_relative_to(ix.TRAIN/'data/train') and digest(path)==files[name]['lfs']['sha256']
        tbl=pq.read_table(path,columns=['uuid','cadquery_file'],use_threads=False)
        for j,i in enumerate(tbl.column(0).to_pylist()):
            if i not in train and i not in dev:continue
            assert i not in tree
            if i in train:assert train[i]==(name,j)
            tree[i]=signature(tbl.column(1)[j].as_py())
        if n%8==0:state('read_train',n=n)
    assert set(tree)==set(dev)|set(train)
    return tree


def main():
    check()
    state('check')
    split=read(SIM/'split_audit.json')
    assert digest(ix.TRAIN/'source_index.json')==split['source_index_sha256']
    assert digest(g.OUT/'report.json')=='f9cac1d5d7dc8a336f9682ea02cc10330ddf36ba09e56f082916d73f685b4e55'
    rows=g.load()
    ids=[r['id'] for r in read(g.MINE/'sealed.json')['rows']]
    data={r['id']:r for r in lines(SIM/'phase1_cases.jsonl') if r['split']=='dev_mine'}
    assert len(ids)==len(rows)==len(data)==200 and set(ids)==set(data)
    parents=lines(ix.PARENT)
    pin(OUT/'protocol.json',dict(script=digest(Path(__file__)),base=digest(g.OUT/'report.json'),
        plan='Post hoc only. Numeric AST, constants-masked AST, ordered call names. No execution, predictions or per-item outputs.',
        question='How many of the 57 retrieval misses have a matching program structure among original/rotated/shortlisted/all training programs?',
        source=digest(ix.TRAIN/'source_index.json'),pool=digest(ix.PARENT),gallery=digest(ix.ROOT/'index.json'),
        candidates=[digest(p/f) for p in (g.ORIG,g.MINE) for f in ('admitted.json','shortlist.json')],
        exclusion='Exclude exact original ordered RGB shared with Dev-Mine. Shortlist and full bank are optimistic, unverified STEP.'))
    omitted={ix.query(v)[1] for v in data.values()}
    allowed=set()
    for part in read(ix.ROOT/'index.json'):
        file=ix.path(part['shard'])
        assert digest(file)==part['sha']
        with np.load(file,allow_pickle=False) as db:
            allowed.update(str(i) for i,k in zip(db['ids'],db['keys']) if k not in omitted)
    assert allowed<={r['id'] for r in parents}
    a,b=[read(p/'admitted.json')['neighbors'] for p in (g.ORIG,g.MINE)]
    c,d=[read(p/'shortlist.json') for p in (g.ORIG,g.MINE)]
    assert set(a)==set(b)==set(c)==set(d)==set(ids)
    tree=collect(parents,data)
    state('count')
    bank=[Counter(tree[i][k] for i in allowed if tree[i]) for k in range(3)]
    results=[]
    for i,r in zip(ids,rows):
        original={t['id'] for t in a[i]}
        admitted=original|{t['id'] for t in b[i]}
        shortlist={t['id'] for t in c[i]['options']+d[i]['options']}
        assert original<=admitted<=shortlist and admitted<=allowed
        v=tree[i]
        record=dict(low=r['oracle'][NORM]<.70,parsed=bool(v))
        for j,kind in enumerate(KINDS):
            matches=[bool(v and any(tree[t] and tree[t][j]==v[j] for t in group&allowed))
                     for group in (original,admitted,shortlist)]
            matches.append(bool(v and bank[j][v[j]]))
            assert matches==sorted(matches)
            record[kind]=matches
        results.append(record)
    def describe(entries):
        def stats(k):
            v=[sum(e[k][j] for e in entries) for j in range(4)]
            return dict(zip(STAGES,v))
        return dict(n=len(entries),parsed=sum(e['parsed'] for e in entries),**{k:stats(k) for k in KINDS})
    low=describe([v for v in results if v['low']])
    assert low['n']==57
    pin(OUT/'report.json',dict(protocol=digest(OUT/'protocol.json'),n=200,status='completed',below=low,
        remaining=describe([v for v in results if not v['low']]),total=describe(results),bank_n=len(allowed),
        parsed_bank=sum(bank[0].values()),excluded=len(parents)-len(allowed)))
    state('completed',n=200)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    os.umask(0o077)
    os.nice(14)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').is_file():
            try:main()
            except Exception:
                state('attention_required')
                raise
