from bench_manifest import RUN, SIM, lines, read, digest
import hashlib, numpy as np
from iter5_pairs import OUT, NFIT, BLOCK, AUX, features
from iter5_voxel import POOL, population
from iter2_index import ROOT, path
from iter2_joint import pin
source=read(OUT/'source.json')
assert digest(OUT/'neighbors.json')==source['neighbors'] and digest(OUT/'protocol.json')==source['protocol']
groups=np.array(read(OUT/'neighbors.json'))
items,train,held=population()
assert groups.shape==(10192,4) and np.array_equal(groups[NFIT:,0],held)
assert set(groups[:NFIT].ravel()).issubset(set(train))
assert not set(groups[NFIT:,0]).intersection(groups[:NFIT].ravel())
x=features()
hashes=[hashlib.sha256(v.tobytes()).hexdigest() for v in x]
keys={}
for part in read(ROOT/'index.json'):
 p=path(part['shard'])
 assert digest(p)==part['sha']
 with np.load(p,allow_pickle=False) as db:keys.update(zip(db['ids'].tolist(),db['keys'].tolist()))
rgb=[keys[v['id']] for v in items]
def overlap(z):
 a={z[j] for j in groups[:NFIT].ravel()}
 b={z[j] for j in groups[NFIT:,0]}
 c=sum(1 for q in groups if len({z[j] for j in q})<4)
 return dict(shared_keys=len(a & b),held_out_matching_train=sum(1 for j in held if z[j] in a),within_group_duplicates=c)
chunks={int(q.stem):q for q in AUX.glob('*.json')}
assert all(j%BLOCK==0 and [r['i'] for r in read(p)]==groups[j:j+BLOCK,0].tolist() for j,p in chunks.items())
assert all(q.stat().st_mtime>= (OUT/'source.json').stat().st_mtime for q in chunks.values())
report=dict(protocol=source['protocol'],groups=source['neighbors'],n=len(groups),fit=NFIT,held_out=len(held),gallery=len(train),rgb=overlap(rgb),desc=overlap(hashes),shared_ids=0)
print('checks',report['rgb'],report['desc'],'blocks',len(chunks))
pin(RUN/'iteration2/pair_overlap/report.json',report)
