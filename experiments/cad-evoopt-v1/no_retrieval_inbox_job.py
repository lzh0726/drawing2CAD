"""Run the pinned eight-view job with state updates scoped to this batch."""
import os
from pathlib import Path
import runpy
import sys

from bench_manifest import RUN


def guard(out):
    root=RUN/'no_retrieval'
    def check(event,args):
        if event=='open':
            if not args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC):return
            names=args[:1]
        elif event=='os.rename':
            names=args[:2]
        else:return
        for name in names:
            if not isinstance(name,(str,bytes)):continue
            p=Path(os.fsdecode(name)).resolve()
            if p.is_relative_to(root) and not p.is_relative_to(out):
                raise PermissionError('Cross-batch state update refused')
    return check


def main():
    assert __debug__ and len(sys.argv) in (2,3)
    # Import the historical driver before configuring this job. It binds
    # run_final500.F on import. Later imports then return the cached module.
    import no_retrieval_prospective
    from no_retrieval_inbox import configure
    assert sys.argv[1] not in ('base','stop')
    out=configure(sys.argv[1])
    sys.addaudithook(guard(out))
    runpy.run_module('no_retrieval_inbox',run_name='__main__')


if __name__=='__main__':main()
