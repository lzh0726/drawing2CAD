"""CPU-only calibration from the sealed split receipt and two development generations."""
import base64
import fcntl
import hashlib
import importlib.util
import json
import os
import sys
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import vista_judge as judge

HERE = Path(__file__).resolve().parent
BASE = Path("/data/lzh")
OLD = BASE/"runs/sim_sft_v1"
CEIL = OLD/"diagnostics_1212/ceiling"
OUT = BASE/"runs/cad_evoopt_v1"
STAGE = OUT/"stage0"
POLICY = BASE/"rsi/readonly_eval/cad_runtime/policy.py"
HARNESS = BASE/"rsi/archive/gen_014/cad_harness.py"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def loadmod(name,path):
    spec = importlib.util.spec_from_file_location(name,path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def put(path,obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,allow_nan=False,sort_keys=True,ensure_ascii=False))
    os.replace(tmp,path)


def lines(path):
    with path.open() as f:
        return [json.loads(l) for l in f]


def inputs():
    receipt = json.loads((OLD/"split_audit.json").read_bytes())
    manifest = OLD/"phase1_cases.jsonl"
    if (receipt["status"]!="passed" or any(receipt["intersections"].values())
            or sha(manifest.read_bytes())!=receipt["phase1_cases_sha256"]):
        raise ValueError("development split receipt mismatch")
    rows = {r["id"]:r for r in lines(manifest)}
    if Counter(r["split"] for r in rows.values())!={"dev_evolve":60,"dev_mine":200}:
        raise ValueError("wrong split")
    for r in rows.values():
        root=(OLD/"assets/dev_evolve" if r["split"]=="dev_evolve" else BASE/"datasets/zero_to_cad/assets/train")
        if len(r["images"])!=8 or any(not Path(p).resolve().is_relative_to(root) for p in r["images"]):
            raise ValueError("Unexpected source or image count")
    pool = defaultdict(dict)
    allref = {(r["id"],r["key"]):r["metrics"] for r in lines(CEIL/"reference_scores.jsonl")}
    for c in lines(CEIL/"blind_candidates.jsonl"):
        name,key = c["id"],c["key"]
        metric = allref[name,key]
        if metric["valid_single"]:
            assert c["images"]==rows[name]["images"] and sha(c["code"].strip().encode())==key
            pool[name][key]=(c["code"],metric["iou_paper_normalized"])
    extract = loadmod("readonly_policy",POLICY).extract_code
    pins = {}
    for name in rows:
        for gen in ("gen_000","gen_014"):
            scored=json.loads((OLD/"phase1"/name/gen/"scored.json").read_bytes())
            assert scored["reference_status"]=="usable" and scored["id"]==name
            for stage,item in scored["stages"].items():
                if item["score"]["valid_single"]:
                    code=extract(item["text"]).strip()
                    key=sha(code.encode())
                    y=item["score"]["iou_paper_normalized"]
                    if key in pool[name] and abs(pool[name][key][1]-y)>1e-6:
                        raise ValueError("conflicting reference labels")
                    pool[name][key]=(code,y)
                    if stage=="final" and gen=="gen_014":
                        pins[name]=key
    return rows,pool,pins,receipt


def main():
    os.umask(0o077)
    STAGE.mkdir(parents=True,exist_ok=True)
    lock=(STAGE/"active.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    put(STAGE/"pid.json",dict(pid=os.getpid(),start_ticks=Path("/proc/self/stat").read_text().split()[21]))
    rows,pool,pins,receipt=inputs()
    mine=sorted(k for k,v in rows.items() if v["split"]=="dev_mine")
    # Split prior to inspecting candidates' label/ranking performance.
    mine=sorted(mine,key=lambda k: sha(("evoopt-v1-stage0-seed42:"+k).encode()))
    splits=dict(calibration=mine[:120],heldout=mine[120:],
                dev_evolve=sorted(k for k,v in rows.items() if v["split"]=="dev_evolve"))
    sources=[HERE/"vista_judge.py",Path(__file__),HERE/"stage0_stats.py",HARNESS,CEIL/"blind_eightview.py",
             HERE/"geometry_sandbox/cad_worker_bridge.py",HERE/"geometry_sandbox/cad_worker_a6000.py"]
    protocol=dict(splits=splits,source_hashes={str(p):sha(p.read_bytes()) for p in sources},
                  ids_sha256=receipt["ids_sha256"],receipt_sha256=sha((OLD/"split_audit.json").read_bytes()),
                  grid="simplex integer tenths, including vertices",
                  optimize="max mean top1, then mean within-case Spearman, then selected IoU; deterministic grid order",
                  definition="Top1 matches STEP best within 1e-6; equal visual scores use lexical code digest. Comparable cases have distinct scores in truth and at least 2 unique codes; invalid omitted equally.",
                  gate="Heldout paired bootstrap 10000 resamples by case seed 42; both 95% lower bounds positive vs production gen014 silhouette-ranked score; no retuning",
                  features="View silhouette, common relative projection spans + aspect, internal Sobel F1 Euclidean radius2, intersected interior gradient cosine. Aggregation 0.8 mean + 0.2 worst two.")
    protocol_sha=sha(json.dumps(protocol,sort_keys=True).encode())
    protocol["protocol_sha256"]=protocol_sha
    if (STAGE/"protocol.json").exists() and json.loads((STAGE/"protocol.json").read_bytes())!=protocol:
        raise RuntimeError("Previously frozen Stage 0 protocol differs")
    put(STAGE/"protocol.json",protocol)
    production=loadmod("legacy_gen014",HARNESS)
    sandbox=loadmod("stage0_isolated_cad",HERE/"geometry_sandbox/cad_worker_bridge.py")
    old=loadmod("prior_three_signals",CEIL/"blind_eightview.py")
    jobs=[(k,d) for k in sorted(rows) for d in sorted(pool[k])]
    def work(job):
        name,digest=job
        dest=STAGE/"features"/name/(digest+".json")
        dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            obj=json.loads(dest.read_bytes())
            if obj["protocol_sha256"]!=protocol_sha: raise ValueError("feature receipt changed")
            return job,obj
        code,y=pool[name][digest]
        out=sandbox.sandbox_run(dict(exec_render=True,render_views=True,code=code,cand_timeout=150),timeout=185)
        if not out.get("ok") or not out["report"]["valid_single"]:
            raise RuntimeError(f"Historical valid candidate re-render failed {name}/{digest} {out.get('failure_kind')}")
        png=[base64.b64decode(p,validate=True) for p in out["pngs_b64"]]
        images=rows[name]["images"]
        views=judge.features(images,png,out["report"]["projection_spans"])
        ref=list(map(judge.rgb,images)); render=list(map(judge.rgb,png))
        prior=np.mean([old.compare(old.describe(a),old.describe(b)) for a,b in zip(ref,render)],axis=0)
        legacy=production._norm_silhouette_iou(ref,render)
        obj=dict(protocol_sha256=protocol_sha,views=views,legacy=legacy,three=float(prior@[.7,.15,.15]),
                 norm_iou=y,key=digest,id=name)
        if legacy is None: raise ValueError("legacy silhouette returned null")
        put(dest,obj)
        return job,obj
    collected=defaultdict(list)
    def progress(n):
        put(STAGE/"progress.json",dict(stage="extracting",pid=os.getpid(),done=n,total=len(jobs)))
    progress(0)
    with ThreadPoolExecutor(max_workers=20) as executor:
        jobs_map=[executor.submit(work,j) for j in jobs]
        for i,f in enumerate(as_completed(jobs_map),1):
            (name,k),obj=f.result()
            collected[name].append(obj)
            if i%8==0: progress(i)
    progress(len(jobs))
    from stage0_stats import finish
    finish(OUT,collected,splits,pins,protocol_sha,receipt)


if __name__=="__main__":
    main()
