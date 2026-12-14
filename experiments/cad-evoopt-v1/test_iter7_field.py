import numpy as np
import iter7_field as m
e=np.eye(4,dtype=np.float32)
assert np.allclose(m.step(e[:,0],e),[-.055/1.08,0,0,0],atol=1e-5)
assert np.max(abs(m.step(e[:,0],0.*e)))==0
t=np.full((8,256,256,3),255,np.uint8)
t[:,45:160,45:200]=100
t[:,75:145,83:101]=0
r=m.fields(t)
assert not m.residuals(r,r)[0].any()
a=t.copy()
a[[0,7],100:150,110:150]=0
res,metrics=m.residuals(m.fields(a),r)
assert not res.any() and metrics['check']>0
z=dict(fit=.02,check=.02,sil=.91,hold_sil=.91)
assert m.accept(z,dict(z,fit=.016)) and not m.accept(z,dict(z,fit=.016,check=.021))
assert not m.accept(z,dict(z,fit=.016,sil=.904))
print('7 field tests passed')
