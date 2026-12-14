"""Audit the split evidence via local public UUID columns, no geometry loaded."""
from bench_manifest import RUN, SIM, read, digest, lines
import pyarrow.parquet as pq
from iter2_library import ix
root=ix.TRAIN/'data'
fixed=RUN/'final500_abc/images.jsonl'
assert digest(fixed)==read(RUN/'final500_abc/protocol.json')['images_sha256']
cohort={r['id'] for r in lines(fixed)}
assert len(cohort)==500
official={}
for split in ('train','val'):
 entries=[v for f in sorted((root/split).glob('*.parquet')) for v in pq.read_table(f,columns=['uuid'],use_threads=False).column(0).to_pylist()]
 assert len(set(entries))==len(entries)
 official[split]=set(entries)
assert not official['val'] & official['train']
assert [len(official[k]) for k in ('train','val')]==[81015,9734]
assert digest(ix.PARENT)==read(SIM/'split_audit.json')['pool_candidates_sha256']
bank={r['id'] for r in lines(ix.PARENT)}
assert len(bank)==80698 and bank<=official['train']
report=dict(fixed=500,source=digest(fixed),retrieval_bank_sha=digest(ix.PARENT),full_train=len(official['train']),val=len(official['val']),
 retrieval=len(bank),train_intersection=len(official['train']&cohort),val_intersection=len(official['val']&cohort),
 retrieval_intersection=len(bank&cohort),method='uuid only, local train and val columns, 100k release')
from iter2_joint import pin
pin(RUN/'iteration2/official_100k_audit/report.json',report)
