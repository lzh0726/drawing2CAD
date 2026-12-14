"""Blind reverse-projection checks for a proposed through-section, independent of CAD truth."""
import cv2
import numpy as np
from iter28_section import D, SCREEN, PALETTE, X, Y
from iter27_planes import _neighborhood


def verify(gray,candidate):
    h,axis=candidate['half_px'],candidate['axis']
    mask=candidate['mask']
    if mask.sum()<64 or mask[[0,-1],:].any() or mask[:,[0,-1]].any():return None
    mats=np.delete(SCREEN,axis,2)
    signs=np.delete(D,axis,1)
    n=int(np.ceil(h))  # Conservatively include the last partially sampled pixel at each end.
    if n<1:return None
    line=np.eye(2*n+1,dtype=np.uint8)
    swept=[cv2.dilate(mask,k) for k in (line,np.fliplr(line))]
    fg=gray<232
    edge=(gray<32)|(fg&~np.logical_and.reduce(_neighborhood(fg)))
    tol=np.stack([cv2.dilate(m.astype(np.uint8),np.ones((5,5),np.uint8)) for m in edge])
    contours,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
    cores=cv2.erode(mask,np.ones((5,5),np.uint8)).astype(bool)
    if cores.sum()<40:return None
    dense=np.stack([X[cores],Y[cores]],1)
    sil,paint,coverage=[],[],[]
    for i,(m,s) in enumerate(zip(mats,signs)):
        t=np.column_stack([m,127.5-m@np.array([192.,192.])])
        projected=cv2.warpAffine(swept[int(s[0]!=s[1])],t,(256,256),flags=cv2.INTER_NEAREST).astype(bool)
        sil.append(float((projected&fg[i]).sum()/(projected|fg[i]).sum()))
        def pixels(points):
            p=np.floor((points-h*s)@m.T+128.).astype(int)
            return p[:,1].clip(0,255),p[:,0].clip(0,255)
        values=gray[i][pixels(dense)].astype('int16')
        paint.append(float(np.mean(abs(values-int(PALETTE[axis,i]))<=3)))
        coverage.append([float(tol[i][pixels(c[:,0,:]-192)].mean()) for c in contours])
    # Check each contour from both ends. A blind pocket must not become a through hole.
    side=D[:,axis]>0
    scores=np.array(coverage)
    edge_min=min(scores[side].mean(0).min(),scores[~side].mean(0).min())
    return dict(sil=float(np.mean(sil)),worst=float(min(sil)),paint=float(np.mean(paint)),
                edge_min=float(edge_min),loops=len(contours))


def accept(q):
    return bool(q and q['sil']>=.95 and q['worst']>=.90 and q['paint']>=.965 and q['edge_min']>=.75)
