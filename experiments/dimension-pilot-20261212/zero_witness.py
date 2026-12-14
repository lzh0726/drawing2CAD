def zero_witness(pred, truth, cq, pose_names, targets=None):
    """Confirm intersections with strictly interior points on the two original BReps."""
    import itertools
    import numpy as np
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_IN

    def frame(s):
        box=s.BoundingBox()
        corners=np.array(list(itertools.product((box.xmin,box.xmax),(box.ymin,box.ymax),(box.zmin,box.zmax))))
        values,axes=np.linalg.eigh(np.array(cq.Shape.matrixOfInertia(s)))
        scale=np.sqrt(np.abs(values).sum()/cq.Shape.computeMass(s))
        return corners,np.array(cq.Shape.centerOfMass(s).toTuple()),scale,axes
    pc,pm,ps,pa=frame(pred)
    tc,tm,ts,ta=frame(truth)
    z=np.zeros(3); eye=np.eye(3)
    plain=(z,1.,eye,z)
    def forward(x,transform):
        center,scale,rot,shift=transform
        return ((x-center)/scale)@rot.T+shift
    def inverse(x,transform):
        center,scale,rot,shift=transform
        return ((x-shift)@rot)*scale+center
    delta=np.asarray(describe(truth)['center'])-np.asarray(describe(pred)['center'])
    poses={'raw':(plain,plain),'translation':((z,1.,eye,delta),plain),
           'scale':((pm,ps,eye,z),(tm,ts,eye,z))}
    for n in range(4):
        j=n-1
        mat=ta@pa.T if n==0 else ta@((1.-2.*np.array([j>0,(j+1)%2,j%3<=1]))[None,:]*pa).T
        poses['axis'+str(n)]=((pm,ps,mat,z),(tm,ts,eye,z))
    pred_classifier=BRepClass3d_SolidClassifier(pred.wrapped)
    truth_classifier=BRepClass3d_SolidClassifier(truth.wrapped)
    out={}
    for index,name in enumerate(pose_names):
        p,t=poses[name]
        a,b=forward(pc,p),forward(tc,t)
        lo=np.maximum(a.min(0),b.min(0)); hi=np.minimum(a.max(0),b.max(0))
        if np.any(hi<=lo):
            out[name]={'status':'true_zero_disjoint_bounds','overlap_span':(hi-lo).tolist()}
            continue
        if targets is not None and name in ('raw','translation'):
            moved=pred if name=='raw' else pred.translate(tuple(delta))
            distance=BRepExtrema_DistShapeShape(moved.wrapped,truth.wrapped)
            if distance.IsDone() and distance.Value()>1e-5:
                out[name]={'status':'true_zero_positive_shape_distance','distance':distance.Value()}
                continue
        rng=np.random.default_rng(42+index)
        witnesses=[]
        xyz=rng.uniform(lo,hi,(2048,3)) if targets is None else np.asarray(targets.get(name,[]),dtype=float).reshape(-1,3)
        count=0
        for point,x,y in zip(xyz,inverse(xyz,p),inverse(xyz,t)):
            count+=1
            pred_classifier.Perform(gp_Pnt(*x.tolist()),1e-7)
            if pred_classifier.State()!=TopAbs_IN:
                continue
            truth_classifier.Perform(gp_Pnt(*y.tolist()),1e-7)
            if truth_classifier.State()==TopAbs_IN:
                witnesses.append({'world_in_evaluation_pose':point.tolist(),'pred_original':x.tolist(),
                                  'truth_original':y.tolist()})
                if len(witnesses)==2:
                    break
        out[name]={'status':'false_zero_interior_witness' if witnesses else 'unresolved_no_witness',
                   'tested':count,'witnesses':witnesses,'overlap_span':(hi-lo).tolist()}
    return out
