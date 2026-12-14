"""Eight registered Zero-To-CAD views -> one possible constant cross section.
Pixel-scale geometry only. The caller must check the re-rendered solid before using it.
"""
import cv2
import numpy as np
from iter27_planes import D, SCREEN, estimate, _neighborhood

PALETTE=np.array([[81,93,81,93,81,81,81,81],
                  [93,81,93,81,81,81,81,81],
                  [123,123,123,123,81,81,81,81]])
Y,X=np.mgrid[-192:193,-192:193].astype('float32')


def refine(gray,axis,h):
    """Maximize edge agreement of the near caps across distinct camera directions."""
    if h<1:return h,0.
    signs=np.delete(D,axis,1)
    proj=np.delete(SCREEN,axis,2)
    fg=gray<232
    edges=(gray<32)|(fg&~np.logical_and.reduce(_neighborhood(fg)))
    soft=[cv2.GaussianBlur(e.astype('float32'),(5,5),.85) for e in edges]
    sweep=h+np.arange(-6,7)*.25
    values=np.zeros(len(sweep))
    for i,e in enumerate(edges):
        xy=np.argwhere(e)[:,::-1]-127.5
        q=xy@np.linalg.inv(proj[i]).T
        for j in range(8):
            diff=signs[i]-signs[j]
            if not diff.any():continue
            base=q@proj[j].T+127.5
            uv=base[None,:,:]+(sweep[:,None]*(proj[j]@diff))[:,None,:]
            hit=cv2.remap(soft[j],uv.astype('float32'),None,cv2.INTER_LINEAR)
            values+=hit.mean(1)/48
    best=int(np.argmax(values))
    return float(sweep[best]),float(values[best])


def section(gray,axis,h):
    """End plane color, outline and opposing camera consistency in a shared 2D grid."""
    signs=np.delete(D,axis,1)
    proj=np.delete(SCREEN,axis,2)
    color=np.zeros(X.shape,np.uint8)
    top=color.copy()
    reject=color.copy()
    background=color.copy()
    for j,(m,s) in enumerate(zip(proj.astype('float32'),signs.astype('float32'))):
        x,y=X-float(s[0]*h),Y-float(s[1]*h)
        u=127.5+m[0,0]*x+m[0,1]*y
        v=127.5+m[1,0]*x+m[1,1]*y
        sample=cv2.remap(gray[j],u,v,cv2.INTER_NEAREST,borderValue=255)
        same=np.abs(sample.astype('int16')-int(PALETTE[axis,j]))<=2
        color+=same
        if j<4:top+=same
        reject+=(sample>=32)&~same
        background+=sample>=232
    # Treat ink as unknown. Interpolate only a narrow rim, no global hole filling.
    inside=(color>=5)&(top>=3)&(reject<=1)
    outside=(reject>=3)|(background>=2)
    def distance(mask):
        return cv2.distanceTransform((~mask).astype('uint8'),cv2.DIST_L2,5)
    din=distance(inside)
    mask=(din<=2.25)&(din<distance(outside))
    return mask.astype('uint8')


def extract(gray,p=None):
    if p is None:p=estimate(gray)
    if p['confidence']<.35:return None
    axis=p['axis']
    h,strength=refine(gray,axis,p['half_px'])
    if h<1.:return None
    return dict(axis=axis,half_px=h,agreement=strength,mask=section(gray,axis,h))
