"""CPU-only joint dimension probes for the development ablation, with frozen v2 acceptance."""
import numpy as np
from size_slots import dimensions, prescribe
from judge_v2 import matrix


def residual(record, weights):
    # Squared length is exactly 1 - J. This vector uses only the eight projected views.
    return np.sqrt(np.maximum(0.,1.-matrix(record['views']))*np.asarray(weights)/8).ravel()


def joint_step(r, slopes):
    g=np.column_stack(slopes)
    gram=g.T@g
    damping=.05*max(np.diag(gram))+1e-8
    d=-np.linalg.solve(gram+damping*np.eye(len(slopes)),g.T@r)
    return d/max(1.,float(np.max(np.abs(d)))/.15)


def tune(search,row,first,sil_floor):
    code=first['code']
    prefix=search.preamble+'\n\n' if search.preamble else ''
    helper=len(prefix.splitlines()) if code.startswith(prefix) else 0
    params=dimensions(code,helper)
    if not params: return first,[]
    x=np.array([p[1] for p in params])
    best,point=first,x.copy()
    trials=[]
    seen={tuple(x.round(8))}

    def probe(values,kind):
        nonlocal best,point
        key=tuple(values.round(8))
        if key in seen or len(trials)>=32:return None
        seen.add(key)
        changed={i:float(v) for i,v in enumerate(values) if abs(v-x[i])>1e-8}
        candidate=prescribe(code,changed,helper)
        target=search.inspect(row,{**first,'code':candidate},False)
        accept=(target['valid_single'] and target['judge_score']>best['judge_score']+.002
                and target['sil']>=max(sil_floor,first['sil']-.015,best['sil']-.015))
        trials.append(dict(kind=kind,changed=changed,score=target['judge_score'],sil=target.get('sil'),accepted=accept))
        if accept:best,point=target,values.copy()
        return target if target['valid_single'] else None

    # Common center for the +/- pair. A trial may be informative even if not accepted.
    r=residual(first,search.weights)
    slopes=[]
    for i in range(len(x)):
        num=np.zeros_like(r);den=0.
        for h in (-.12,.12):
            z=x.copy();z[i]*=np.exp(h)
            y=probe(z,'axis')
            if y is not None:
                num+=h*(residual(y,search.weights)-r)
                den+=h*h
        slopes.append(num/(den+1e-8))
    center=point.copy()
    delta=joint_step(residual(best,search.weights),slopes)
    for t in (1.,.5,1.6,.25):
        probe(center*np.exp(np.clip(t*delta,-.24,.24)),'joint')
    order=sorted(range(len(x)),key=lambda i:-np.linalg.norm(slopes[i]))
    for width in (.05,.26,.36):
        for i in order:
            if len(trials)>=32:break
            start=point.copy()
            for h in (-width,width):
                z=start.copy();z[i]*=np.exp(h)
                if abs(np.log(abs(z[i]/x[i])))<=.48:probe(z,'refine')
    return best,trials
