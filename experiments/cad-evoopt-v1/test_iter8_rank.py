import numpy as np
import iter8_rank as m
rng=np.random.default_rng(42)
x=rng.integers(0,256,size=(48,3,8192),dtype=np.uint8)
v,a=m.extract(x,np.arange(48).reshape(-1,4))
g=rng.normal(size=(12,3,7))
control,real,shuffle=[m.design(v,g,a,k) for k in m.MODES]
assert control.shape==real.shape==shuffle.shape and control.shape[-1]==v.shape[-1]+28
assert not control[...,v.shape[-1]:].any()
assert np.array_equal(real[:,:,:v.shape[-1]],v)
assert np.array_equal(real[:,:,v.shape[-1]:v.shape[-1]+7],g)
assert (shuffle[:,:,v.shape[-1]]!=g[:,:,0]).all()
assert np.allclose(np.sort(shuffle[:,:,v.shape[-1]],axis=1),np.sort(g[:,:,0],axis=1))
assert np.array_equal(shuffle,m.design(v,g,a,'shuffled'))
assert np.allclose(real[:,:,v.shape[-1]+7:].reshape(12,3,7,3),g[...,None]*(1.-a[...,None,:]))
labels=np.broadcast_to([.1,.2,.6],(12,3))
indices={k:np.full(12,j) for j,k in enumerate(('shuffled','vision','matched'))}
assert m.summary(labels,indices)['passed']
assert not m.summary(labels,{k:indices['vision'] for k in indices})['passed']
print('controls, grouping and thresholds passed',real.shape)
