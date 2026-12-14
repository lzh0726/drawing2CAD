"""Run the axial shape checks in a private sandbox on the A6000 host."""
import numpy as np, os
import no_retrieval_revolve as r,no_retrieval_extrude as e
from no_retrieval_fork import cp
from bench_manifest import RUN
from iter2_joint import pin
from concurrent.futures import ThreadPoolExecutor
assert __name__=='__main__' and __debug__
os.umask(0o077)
cp.OUT=RUN/'no_retrieval/synthesis_checks_v1'
b=cp.sandbox()
cases=[]
x,y,z=np.indices((32,)*3)+.5-16
for axis in range(3):
 h,a,c=np.roll(np.array([x,y,z]),-axis,axis=0)
 radial=np.hypot(a,c)
 for rad in (0,9):
  grid=.1+.8*((radial<10)&(radial>=rad)&(h>=-7)&(h<9))
  q=r.propose(grid,2.)[0]
  cases.append(('spin',axis,q['code'],32.,np.pi*(400-(rad*2)**2)*32))
 for kind in ('step','plate'):
  g=(abs(a)<12)&(abs(c)<10)&(h>=-3)&(h<-1)
  if kind=='step':g|=(abs(a)<6)&(abs(c)<7)&(h>=-1)&(h<5)
  else:g&=(a-4)**2+(c+2)**2>=4**2
  q=e.propose(g.astype(float),2.)[0]
  cases.append((kind,axis,q['code'],16. if kind=='step' else 4.,8*(24*20*2+(12*14*6 if kind=='step' else -np.pi*16*2))))
def test(a):
 kind,axis,code,d,vol=a
 m=b.sandbox_run(dict(exec_render=True,code=code,cand_timeout=60,render_views=False),timeout=115)
 if not m.get('ok'):return dict(ok=False,kind=kind,axis=axis)
 t=m['report']
 ok=t['valid_single'] and abs(t['dimensions'][axis]-d)<.001 and abs(t['volume']/vol-1)<.03
 return dict(ok=bool(ok),kind=kind,axis=axis,volume_error=abs(t['volume']/vol-1),extent=t['dimensions'][axis])
with ThreadPoolExecutor(5) as pool:tests=list(pool.map(test,cases))
print('passed',sum(x['ok'] for x in tests),'of',len(tests),'failures',[i for i in tests if not i['ok']])
pin(cp.OUT/'summary.json',dict(n=len(tests),tests=tests))
assert all(i['ok'] for i in tests) and len(tests)==12
