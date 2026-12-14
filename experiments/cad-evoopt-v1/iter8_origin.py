import numpy as np
from iter8_material import I, TRI, AUX, population, read, digest, pin
OUT=I/'material_bank'
from iter3_fill_train import mesh
from iter5_voxel import meshes
items,train,held=population()
data=read(OUT/'gallery.json')
old=np.load(AUX/'labels.npy',allow_pickle=False)
diff=sorted([(abs(old[i]-data[items[i]['id']][0]),int(i)) for i in train if data[items[i]['id']] is not None],reverse=True)
groups={"unstable":[i for d,i in diff[:8]],"control":[i for d,i in diff if d<1.e-10][:8]}
rows={}
for j,b in meshes(items,sum(groups.values(),[])):
 p=np.frombuffer(b,dtype=TRI,offset=84)['points'].astype(float)
 p=(p-p.min((0,1)))/np.ptp(p,axis=(0,1))
 def vol(q):
  a,b,c=q.transpose(1,0,2)
  return np.einsum('ij,ij->',a,np.cross(b,c))/6
 a,b,c=p.transpose(1,0,2)
 area=np.cross(b-a,c-a).sum(0)*.5
 shift=vol(p)-vol(p-.5)
 assert abs(area.sum()/6-shift)<1.e-8
 _,idx=np.unique(p.reshape(-1,3),axis=0,return_inverse=True)
 tri=idx.reshape(-1,3)
 u=tri.ravel()
 v=np.roll(tri,1,axis=1).ravel()
 ok=u!=v
 edges=np.stack((np.minimum(u,v)[ok],np.maximum(u,v)[ok]),axis=1)
 _,inverse,count=np.unique(edges,axis=0,return_inverse=True,return_counts=True)
 signed=np.bincount(inverse.ravel(),weights=np.sign(u-v)[ok])
 rows[j]=dict(diff=abs(abs(vol(p))-abs(vol(p-.5))),area=float(np.linalg.norm(area)),exposed=int((count==1).sum()),
               multi=int((count>2).sum()),same=int(((signed!=0)&(count==2)).sum()))
summary={}
for k,s in groups.items():
    tab=[rows[i] for i in s]
    summary[k]=dict(n=len(tab),max_fill_drift=max(float(a['diff']) for a in tab),
        median_area_residual=float(np.median([a['area'] for a in tab])),
        exposed=sum(a['exposed']>0 for a in tab),multiple=sum(a['multi']>0 for a in tab),
        reversed=sum(a['same']>0 for a in tab))
pin(I/'mesh_origin_check/report.json',dict(n=len(train),unavailable=len(train)-len(diff),above_tolerance=int(sum(d>=1.e-5 for d,i in diff)),
    large=int(sum(d>.001 for d,i in diff)),groups=summary,source=digest(OUT/'gallery.json')))
