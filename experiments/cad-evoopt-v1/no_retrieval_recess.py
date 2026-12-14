"""Estimate exposed blind recesses by rectifying the same face in four views."""
import cv2
import numpy as np
from iter27_planes import D,SCREEN,estimate

cv2.setNumThreads(1)
R=192


def rectify(gray,axis,sign,h):
    cameras=np.flatnonzero(D[:,axis]==sign)
    transforms=[]
    for i in cameras:
        m=np.delete(SCREEN[i],axis,1)
        t=127.5+SCREEN[i,:,axis]*(sign*h)-m.sum(1)*R
        transforms.append(np.column_stack((m,t)))
    rect=np.array([cv2.warpAffine(gray[i],m,(385,385),flags=cv2.WARP_INVERSE_MAP|cv2.INTER_NEAREST,
                    borderValue=255) for i,m in zip(cameras,transforms)])
    return rect,np.delete(D[cameras],axis,1)


def height(gray,axis,sign,h):
    # Candidate faces give a narrow search band, without assuming a mirror opening.
    rect,d=rectify(gray,axis,sign,h)
    ink=(rect<45).astype('float32')
    soft=np.array([cv2.GaussianBlur(r,(5,5),.95) for r in ink])
    peaks=[]
    for offset in range(-5,6):
        z=sum(np.roll(img,(offset*b,offset*a),axis=(0,1)) for img,(a,b) in zip(soft,d))
        peaks.append(np.maximum(z-1.25,0).sum())
    return h+float(np.argmax(peaks)-5)


def mouths(rect):
    ink=np.array([cv2.dilate((im<46).astype('uint8'),np.ones((3,3),np.uint8)) for im in rect])
    supported=(ink.sum(0)>=3).astype('uint8')
    fg=(rect<222).sum(0)
    free=(supported==0).astype('uint8')
    n,labels,stats,points=cv2.connectedComponentsWithStats(free,connectivity=4)
    for k in np.argsort(-stats[1:,4])+1:
        x,y,w,h,area=stats[k]
        if area<95:break
        if min(w,h)<10 or x<=3 or y<=3 or x+w>=382 or y+h>=382:continue
        region=(labels==k).astype('uint8')
        if (fg[region>0]>=3).mean()<.96:continue
        outside=cv2.dilate(region,np.ones((15,15),np.uint8))>0
        outside&=cv2.dilate(region,np.ones((9,9),np.uint8))==0
        if not outside.any() or np.mean(fg[outside]>=3)<.89:continue
        dist=cv2.distanceTransform(1-region,cv2.DIST_L2,5)
        mask=(dist<=2.05).astype('uint8')
        loops,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
        if len(loops)!=1:continue
        xy=loops[0][:,0,:]
        support=(ink[:,xy[:,1],xy[:,0]]>0).mean(1)
        if np.median(support)<.64:continue
        yield mask,xy


def bottom(rect,dirs,mask,xy,h):
    # A point p at depth t projects to p + t*(camera_x,camera_y) on the opening.
    # Only the part strictly visible through that opening counts toward the vote.
    margin=cv2.distanceTransform(mask,cv2.DIST_L2,5)
    dist=np.stack([cv2.distanceTransform((r>=46).astype('uint8'),cv2.DIST_L2,5) for r in rect])
    z=np.arange(4,int(min(2*h-1,np.ptp(xy,axis=0).max()+1)))
    if len(z)<3:return None
    scores=[]
    counts=[]
    for j,s in enumerate(dirs):
        x,y=(xy[None,:,:]+z[:,None,None]*s).clip(0,384).transpose(2,0,1)
        visible=margin[y,x]>=4
        num=visible.sum(1)
        match=np.exp(-.5*(dist[j,y,x]/1.6)**2)
        scores.append((match*visible).sum(1)/np.maximum(1,num))
        counts.append(num)
    a=np.array(scores)
    good=np.array(counts)>=max(9,.09*len(xy))
    value=np.where(good,a,0.)
    consensus=np.sort(value,axis=0)[-3:].mean(0)
    j=consensus.argmax()
    far=abs(z-z[j])>=4
    alt=float(consensus[far].max()) if far.any() else 0.
    if consensus[j]<.68 or (value[:,j]>.55).sum()<3 or alt>consensus[j]-.14:return None
    return dict(depth=int(z[j]),score=float(consensus[j]),margin=float(consensus[j]-alt))


def find(gray,half=None):
    assert gray.shape==(8,256,256) and gray.dtype==np.uint8
    proposals=[]
    for axis in range(3):
        extent=half[axis] if half is not None else estimate(gray,axis)['half_px']
        if extent<4:continue
        for sign in (-1,1):
            h=height(gray,axis,sign,extent)
            if h<4:continue
            rect,dirs=rectify(gray,axis,sign,h)
            for mask,xy in mouths(rect):
                rec=bottom(rect,dirs,mask,xy,h)
                if rec:
                    x,y,w,b=cv2.boundingRect(xy)
                    proposals.append(dict(axis=axis,sign=sign,h=h,box=[x-R,y-R,w,b],area=int(mask.sum()),mask=mask,**rec))
    return sorted(proposals,key=lambda q:-q['score']*np.sqrt(q['area']))
