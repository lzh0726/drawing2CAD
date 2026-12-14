"""Use the verified A_mtp command, and signal only the process owned by this run."""
import argparse
import fcntl
import json
import os
import sys
from pathlib import Path
from bench_manifest import RUN, read, publish
sys.path.append('/data/lzh/sim_sft_v1')
import sim_service as existing

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['base','stop','smoke','adapter'])
    parser.add_argument('--path',type=Path)
    a=parser.parse_args()
    if a.mode=='stop' and not hasattr(os,'pidfd_open'):
        os.execv('/usr/bin/python3',['/usr/bin/python3','-B',__file__,*sys.argv[1:]])
    existing.RUN=RUN
    existing.STATE=RUN/'service.json'
    receipt=read(existing.bench.REPORT)
    argv=receipt['service_receipts'][0]['args']
    flags={'--tensor-parallel-size':'4','--load-format':'safetensors','--dtype':'bfloat16',
           '--max-num-seqs':'24','--port':'18080','--served-model-name':'qwen4-35b'}
    if (argv[2]!='/data/models/Qwen4-35B-A3B' or not all(argv[argv.index(k)+1]==v for k,v in flags.items())
            or '--enable-prefix-caching' not in argv or '--enable-expert-parallel' not in argv
            or json.loads(argv[argv.index('--speculative-config')+1])['method']!='mtp'):
        raise RuntimeError('Unrecognized vLLM topology')
    with (RUN/'service-launch.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if a.mode=='stop':
            if existing.STATE.exists():
                existing.stop()
            return
        adapters={}
        if a.mode in ('smoke','adapter'):
            if a.path is None or not a.path.resolve().is_relative_to(RUN):
                raise ValueError('Expected adapter within this run')
            adapters={'adapter_evo_v2':a.path.resolve()}
        mode='smoke_evo' if a.mode=='smoke' else a.mode
        rec=existing.start(mode, adapters)
        if adapters:
            evidence=read(RUN/(mode+'_load.json'))['adapter_evo_v2']
            if (evidence['request']['served_model']!='adapter_evo_v2' or evidence['status']!='passed'
                    or evidence['service_pid']!=rec['pid']):
                raise RuntimeError('Adapter routing smoke mismatch')
            publish(RUN/('service_'+a.mode+'.json'),evidence)

if __name__=='__main__':
    os.umask(0o077)
    main()
