"""Decompose the Dev60 mixed candidate gap after the fact, keeping all 60 cases."""
from pathlib import Path
from iter22_mix import verify_id,OUT as SOURCE,dev,mixed,value,read,digest,pin,np,os

OUT=SOURCE.parent/'family_gap_dev'


def main():
    report=read(SOURCE/'report.json')
    _,scorer=verify_id()
    assert report['scoring']==scorer and report['mixed']==mixed(scorer)
    picks=read(dev.OUT/'sealed.json')['choices']
    rows=read(dev.OUT/'paired.json')
    results=[]
    for item in read(dev.DEV/'paired.json'):
        i=item['id']
        options=item['metrics']
        chosen=picks[i]['combined']
        selected=value(rows[i]['combined'])
        if chosen=='rotated':
            assert rows[i]['combined']==rows[i]['pose']
        else:assert rows[i]['combined']==options[chosen]
        model=('base','joint')
        g=max(value(options[k]) for k in model)
        b=max(value(v) for k,v in options.items() if k.startswith('neighbor'))
        if rows[i]['pose']!=rows[i]['base']:b=max(b,value(rows[i]['pose']))
        incumbent=g if chosen in model else b
        within=incumbent-selected
        switch=max(g,b)-incumbent
        assert within>=0 and switch>=0
        results.append([float(chosen in model),selected,within,switch,max(g,b)])
    x=np.array(results)
    assert x.shape==(60,5) and np.allclose(x[:,1:4].sum(1),x[:,4])
    assert np.allclose(x.mean(0)[[1,4]],[report['mixed'][k] for k in ('selected','best')])
    def group(q):
        return dict(n=len(q),within_n=int((q[:,2]>1e-6).sum()),switch_n=int((q[:,3]>1e-6).sum()),
            within_to_mean=float(q[:,2].sum()/60),switch_to_mean=float(q[:,3].sum()/60),
            within_gt_010=int((q[:,2]>.10).sum()),switch_gt_010=int((q[:,3]>.10).sum()))
    pin(OUT/'report.json',dict(n=len(x),scope='Retrospective Dev60, first correct within type then compare type maxima',
        script=digest(Path(__file__)),source=digest(SOURCE/'report.json'),selected=float(x[:,1].mean()),
        oracle=float(x[:,4].mean()),all=group(x),generation=group(x[x[:,0]==1]),retrieval=group(x[x[:,0]==0])))


if __name__=='__main__':
    os.umask(0o077)
    main()
