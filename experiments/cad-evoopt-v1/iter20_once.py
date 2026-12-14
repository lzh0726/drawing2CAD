import os,psutil,subprocess,sys
from pathlib import Path
from bench_manifest import RUN,read,digest
I=RUN/'iteration2'
d=I/'confirm512'
def checked(k,pid,ticks):
 st=read(d/k/'state.json')
 assert st['pid']==pid and str(st['start_ticks'])==str(ticks)
 if st['phase']=='attention_required':return None
 p=psutil.Process(pid)
 assert p.status()!='zombie' and 'iter20_'+k+'.py' in p.cmdline()
 assert Path(p.cwd())==Path.cwd() and (Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()[19]==str(ticks)
 return p
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
assert digest(Path('iter20_recovery.py'))=='0384b2259205bbdaa7873056687ecc9fa4c00815018a3f82f50b6dfd679a716c'
assert digest(d/'finish/inputs_1432870.json')=='1393479083818a87a18baa9d8146c3eca6aacc0b38c56545e786841e8899c50f'
assert not (d/'measurement_recovery').exists() and not (d/'score').exists()
f=checked('finish',1432870,43618965)
s=checked('select',3718643,46377994)
print("watch",os.getpid(),Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],flush=True)
if s is not None:s.wait()
if read(d/'select/state.json')['phase']=='completed':sys.exit(0)
if f is not None:f.wait()
from iter20_recovery import verify_failure
assert verify_failure()
print("confirmed",flush=True)
with open(I/'iter20_recovery.log','xb') as rec:
 subprocess.run([sys.executable,'-Bu','iter20_recovery.py'],stdout=rec,stderr=rec,check=True)
assert (d/'measurement_recovery/done.json').is_file() and read(d/'select/state.json')['phase']=='completed'
print("recovered",flush=True)
with open(I/'iter20_finish_resumed.log','xb') as resume:
 os.dup2(resume.fileno(),1)
 os.dup2(resume.fileno(),2)
 os.execv(sys.executable,[sys.executable,'-Bu','iter20_finish.py'])
