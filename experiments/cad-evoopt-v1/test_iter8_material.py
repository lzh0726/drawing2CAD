import numpy as np
from iter8_material import TRI, shape
box=np.array([[i,j,k] for i in (0.,1.) for j in (0.,1.) for k in (0.,1.)])
triangles=np.array([[0,1,3],[0,3,2],[4,6,7],[4,7,5],[0,4,5],[0,5,1],[2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]])
def blob(p):
 x=np.zeros(len(p),dtype=TRI)
 x['points']=p
 return b' '*80+len(x).to_bytes(4,'little')+x.tobytes()
a=box[triangles]
assert shape(b'broken') is None
assert np.allclose(shape(blob(a)),[1,1,1,1/3,1,1,1])
assert np.allclose(shape(blob(a*[1,2,4]+50)),[1,.25,.5,4/7,.25,.5,1])
hollow=shape(blob(np.concatenate([a,.1+.8*a[:,::-1]])))
assert abs(hollow[0]-.488)<1.e-6 and hollow[3]<.1
assert np.allclose(shape(blob(a[:,::-1])),shape(blob(a)))
assert shape(blob(a[:-1])) is None
print('geometry checks passed')
