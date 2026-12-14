"""Development-only screen of reflected neighbors versus 24 proper rotations."""
import fcntl, os
from pathlib import Path
import cv2
import numpy as np
import iter11_pose as pose
import iter13_val as scan
from iter11_pose import MAN, SIM, lines, read, pin, digest, ix, CAMS, basis, OUT as BASE

OUT=BASE.parent/'reflection_dev'
X=np.diag([-1,1,1])


def check():
    pose.verify()
    # A world X reflection permutes the cameras and flips each camera's horizontal axis.
    order=[np.where((CAMS==X@d).all(1))[0].item() for d in CAMS]
    assert [order[i] for i in order]==list(range(8))
    points=np.random.default_rng(42).normal(size=(512,3))
    matrices=[]
    for k in range(24):
        R=X@pose.rotation(k)
        matrices.append(R.tobytes())
        assert round(np.linalg.det(R))==-1
        for d,(j,m) in zip(CAMS,pose.projections(k)):
            assert np.array_equal(R@d,CAMS[order[j]])
            a=points@basis(d).T@m.T@np.diag([-1,1])
            assert np.allclose(a,points@R.T@basis(CAMS[order[j]]).T,atol=1e-9,rtol=0)
    assert len(set(matrices))==24
    return order


def prepare(rows):
    n=len(rows)//2
    first=rows[:n]
    assert rows[n:]==[dict(id='M_'+r['id']) for r in first]
    order=check()
    images=[[cv2.imread(p,cv2.IMREAD_COLOR) for p in r['images']] for r in first]
    images+=[[np.ascontiguousarray(group[j][:,::-1]) for j in order] for group in images]
    desc=[]
    omitted=set()
    for k in range(24):
        views=pose.projections(k)
        for imgs in images:
            x,h=ix.describe(pose.inverse_view(imgs,views,k))
            desc.append(x)
            omitted.add(h)
    return np.stack(desc).astype('float32'),omitted


def main():
    rows=lines(MAN/'image_dev.jsonl')
    ids={r['id'] for r in rows}
    plan=read(BASE/'protocol.json')
    report=read(BASE/'report.json')
    assert digest(BASE/'protocol.json')==report['protocol'] and report['seal']==digest(BASE/'shortlist.json')
    assert digest(MAN/'image_dev.jsonl')==plan['images']
    assert digest(ix.ROOT/'index.json')==plan['gallery'] and digest(ix.PARENT)==plan['source']==read(SIM/'split_audit.json')['pool_candidates_sha256']
    assert len(rows)==len(ids)==60 and not ids.intersection(r['id'] for r in lines(ix.PARENT))
    assert digest(Path('iter11_pose.py'))==plan['script']
    old=read(BASE/'shortlist.json')
    assert set(old)==ids
    pin(OUT/'protocol.json',dict(input=plan['images'],parent=digest(BASE/'report.json'),
        scripts={k:digest(Path(k+'.py')) for k in ['iter23_mirror','iter13_val','iter11_pose','iter2_index']},
        claim='Improper axis permutations may recover missing handedness. No reference or score read.',
        comparison='60 Dev-Evolve cases, fixed gallery, same exclusion union over all 48 transformed pixel hashes.',
        advance='Same as round 11. At least 10/60 need a gain >=0.020 image similarity vs proper 24.'))
    # Adapt the existing 24-pose scorer within this one isolated process.
    pose.OUT=OUT
    scan.state=pose.state
    scan.prepare=prepare
    pose.state('project')
    hits,count=scan.retrieve(rows+[dict(id='M_'+x['id']) for x in rows],'search')
    s=np.array([[hits[i]['options'][0]['sim'], hits['M_'+i]['options'][0]['sim'],old[i]['options'][0]['sim']] for i in sorted(ids)])
    assert s.shape==(60,3) and np.isfinite(s).all()
    assert np.all(s[:,0]<=s[:,2]+1e-5)
    if not count:assert np.allclose(s[:,0],s[:,2],atol=1e-5,rtol=0)
    diff=np.maximum(0,s[:,1]-s[:,0])
    pin(OUT/'shortlist.json',hits)
    pin(OUT/'report.json',dict(n=60,bank=80698,excluded=count,original24=float(s[:,2].mean()),
        proper24=float(s[:,0].mean()),all48=float((s[:,0]+diff).mean()),delta=float(diff.mean()),
        wins=int(sum(diff>1e-6)),gain_ge_02=int(sum(diff>=.02)),gain_ge_05=int(sum(diff>=.05)),
        max_gain=float(diff.max()),advance=bool(sum(diff>=.02)>=10),metric='Image similarity only',
        seal=digest(OUT/'shortlist.json'),protocol=digest(OUT/'protocol.json')))
    pose.state('completed',n=60)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    os.umask(0o077)
    os.nice(13)
    cv2.setNumThreads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'report.json').exists():
            try:main()
            except Exception:
                pose.OUT=OUT
                pose.state('attention_required')
                raise
