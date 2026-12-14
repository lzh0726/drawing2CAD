"""Trusted diagnostics for official reference STEPs. Run only inside bwrap."""
import base64,json,sys
from pathlib import Path
sys.path.insert(0,'/runner')
import worker as w
import cadquery as cq

def props(s):
    b=s.BoundingBox()
    return {'valid':bool(s.isValid()),'volume':float(s.Volume()),'faces':len(s.Faces()),
            'bbox':[b.xmin,b.ymin,b.zmin,b.xmax,b.ymax,b.zmax]}

def check(row):
    path=Path('/work/input.step')
    path.write_bytes(base64.b64decode(row['step']))
    wp=cq.importers.importStep(str(path))
    solids=wp.solids().vals()
    out={'id':row['id'],'n_solids':len(solids)}
    try:
        shape,n=w.extract_shape(wp,cq)
        out.update(n_accepted=n,reference_usable=bool(w.describe(shape)['valid']))
        out['status']='valid' if out['reference_usable'] else 'invalid_normalized_reference'
    except ValueError as e:
        if str(e)!='no_valid_solid': raise
        out.update(n_accepted=0,reference_usable=False,status='no_valid_solid')
    if out['reference_usable'] and not row['detail']: return out
    out['top_level_types']=[s.ShapeType() for s in wp.vals()]
    out['solids']=[props(s) for s in solids]
    out['shells']=[]
    for shell in wp.shells().vals():
        ss={'closed':bool(shell.wrapped.Closed()),'valid':bool(shell.isValid()),'faces':len(shell.Faces())}
        if ss['closed'] and ss['valid']:
            try: ss['direct_makeSolid']=props(cq.Solid.makeSolid(shell))
            except Exception as e: ss['makeSolid_error']=type(e).__name__
        out['shells'].append(ss)
    out['solid_fix']=[]
    for solid in solids:
        if not solid.isValid():
            try: out['solid_fix'].append(props(solid.fix()))
            except Exception as e: out['solid_fix'].append({'error':type(e).__name__})
    return out

for row in json.loads(sys.stdin.buffer.read()):
    try: out=check(row)
    except Exception as e: out={'id':row['id'],'status':'probe_error','error':type(e).__name__+':'+str(e)[:120]}
    print(json.dumps(out),flush=True)
