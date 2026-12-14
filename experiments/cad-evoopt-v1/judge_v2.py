"""VISTA v2 uses the original feature extraction and equal weights for all eight cameras."""
import numpy as np
from vista_judge import features, overlay

KEYS=('sil','aspect','edge','shade')

def matrix(views):
    a=np.array([[v[k] for k in KEYS] for v in views],dtype=float)
    if a.shape!=(8,4) or not np.isfinite(a).all():
        raise ValueError('Expected four finite signals on eight views')
    return a

def evaluate(targets,rendered,weights,physical_spans):
    views=features(targets,rendered,physical_spans)
    a=matrix(views)
    scores=a@weights
    return dict(score=float(a.mean(axis=0)@weights),sil=float(a[:,0].mean()),
                views=[dict(v,score=float(s)) for v,s in zip(views,scores)],
                worst_three=np.argsort(scores,kind='stable')[:3].tolist())
