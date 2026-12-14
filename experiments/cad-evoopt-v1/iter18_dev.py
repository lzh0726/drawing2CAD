"""Reproduce the predeclared pose-first and consensus rule on Dev60, with generated arms."""
from pathlib import Path
import fcntl, os, time
import numpy as np
from bench_manifest import digest,read,publish
from iter18_mine import OUT as MINE,MASK,summary,BASE,NORM,FIELDS,pin
from iter11_datum import OUT as DATUM
from iter11_occt import OUT as POSE
from iter9_neighbors import OUT as GEO, DEV
import iter16_transfer as estimate

OUT=MINE.parent/'pose_agreement_dev'


def state(phase):
    publish(OUT/'state.json',dict(phase=phase,pid=os.getpid(),at=time.time(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))


def select():
    prior=read(MINE/'protocol.json')
    assert digest(MINE/'protocol.json')=='79f659caae3d72bb76df8fbdade58462952bdacc16f3a56a81e1e35d51eb7d7a'
    for p in [GEO,DEV,POSE,DATUM]:
        assert digest(p/'sealed.json')==read(p/'report.json')['seal']
    assert read(DATUM/'protocol.json')['parent']==digest(POSE/'report.json')
    assert read(MASK/'dev_selected.json')['source']==digest(MASK.parent/'rank_all_dev/sealed.json')
    assert read(MASK/'report.json')['dev']['seal']==digest(MASK/'dev_selected.json')
    assert read(MASK/'dev_selected.json')['gate']==digest(MASK/'dev_gate.json')
    assert read(MASK/'protocol.json')['threshold']==.20
    pin(OUT/'protocol.json',dict(source=digest(MINE/'protocol.json'),rule=prior['rule'],gate=prior['gate'],
        population='Dev60 full original mixed system; geometry consensus applies only when winner is a neighbor.',
        scripts={p:digest(Path(p)) for p in ('iter18_dev.py','iter16_transfer.py','iter14_transfer.py','iter9_neighbors.py')},
        blind=[digest(p/'sealed.json') for p in (GEO,DEV,POSE,DATUM)],mask=digest(MASK/'dev_gate.json'),
        kernel=digest(estimate.k.OUT/'report.json'),seed=42,resamples=10000))
    choices=read(GEO/'sealed.json')
    gates=read(MASK/'dev_gate.json')
    positions={r['id']:r for r in read(DATUM/'sealed.json')['rows']}
    ids=set(choices)
    assert len(ids)==60 and ids==positions.keys()==gates.keys()
    folder=OUT/'kernel'
    if not (folder/'sealed.json').exists():
        estimate.select(DEV,GEO,folder,estimate.load(),None)
    kernel=read(folder/'sealed.json')
    assert kernel.keys()==ids
    picks={}
    for e in read(POSE/'sealed.json')['rows']:
        i=e['id']
        f=POSE/'blind'/(i+'.json')
        assert digest(f)==e['hash']
        b=read(f)
        original=choices[i]['original']
        matched=choices[i]['matched']
        assert original==b['prior']==kernel[i]['initial'] and kernel[i]['before']==matched
        pose=b['selected']!='prior'
        assert pose==('pose' in positions[i])
        if not original.startswith('neighbor'):assert original==matched==kernel[i]['after']
        approved=matched if gates[i] and kernel[i]['after']==matched else original
        picks[i]=dict(base=original,geometry=matched,guarded=approved,pose='rotated' if pose else original,
            combined='rotated' if pose else approved)
    assert len(picks)==60 and sum(r['pose']=='rotated' for r in picks.values())==11
    pin(OUT/'sealed.json',dict(protocol=digest(OUT/'protocol.json'),kernel=digest(folder/'sealed.json'),choices=picks))


def assess():
    seal=read(OUT/'sealed.json')
    assert seal['protocol']==digest(OUT/'protocol.json') and seal['kernel']==digest(OUT/'kernel/sealed.json')
    assert all(digest(Path(k))==v for k,v in read(OUT/'protocol.json')['scripts'].items())
    gp=read(GEO/'report.json')
    dp=read(DATUM/'report.json')
    fp=read(BASE/'metrics/C.json')['scoring_implementation']
    assert fp==gp['scorer']==dp['scoring']
    assert digest(DEV/'paired.json')==gp['pairs'] and digest(DATUM/'paired.json')==dp['pairs']
    assert gp['timeouts']==dp['timeout']==read(POSE/'report.json')['timeouts']==0
    old={r['id']:r for r in read(DEV/'paired.json')}
    datum=read(DATUM/'paired.json')
    picks=seal['choices']
    assert picks.keys()==old.keys()==datum.keys()
    rows={}
    for i,p in picks.items():
        assert p['base']==old[i]['arm']
        rows[i]={k:(datum[i] if v=='rotated' else old[i]['metrics'][v]) for k,v in p.items()}
    pin(OUT/'paired.json',rows)
    def value(k,f=NORM):return np.asarray([rows[i][k][f] for i in sorted(rows)],float)
    for f in FIELDS:
        assert abs(value('base',f).mean()-dp['metrics'][f]['old'])<1.e-9
        assert abs(value('pose',f).mean()-dp['metrics'][f]['new'])<1.e-9
        assert abs(value('geometry',f).mean()-gp['methods']['matched']['mean'][f])<1.e-9
    stats={k:{f:summary(value('base',f),value(k,f)) for f in FIELDS} for k in ('geometry','guarded','pose','combined')}
    vs={k:summary(value(k),value('combined')) for k in ('pose','guarded','geometry')}
    m=stats['combined']
    passed=m[NORM]['delta']>=.01 and m[NORM]['ci95'][0]>0 and all(vs[k]['delta']>0 for k in ('pose','guarded'))
    passed=passed and all(m[f]['delta']>=0 for f in ('iou_raw','valid_single','iou_scale_aligned'))
    changes={k:sum(p[k]!=p['base'] for p in picks.values()) for k in stats}
    changes['guarded_added']=changes['combined']-changes['pose']
    changes['both']=changes['guarded']-changes['guarded_added']
    pin(OUT/'report.json',dict(n=60,protocol=seal['protocol'],seal=digest(OUT/'sealed.json'),pairs=digest(OUT/'paired.json'),
        scoring=fp,methods=stats,combined_vs=vs,changes=changes,timeouts=0,passed=bool(passed)))


if __name__=='__main__':
    os.umask(0o077)
    os.nice(12)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:
                state('blind')
                if not (OUT/'sealed.json').exists():select()
                state('score')
                assess()
                state('completed')
            except Exception:
                state('attention_required')
                raise
