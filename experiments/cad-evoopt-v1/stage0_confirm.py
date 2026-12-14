"""Confirm the frozen visual ranking on the preregistered train-only RFT pilot."""
import ast
import base64
import fcntl
import json
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from stage0_calibrate import BASE, CEIL, HARNESS, HERE, OUT, POLICY, STAGE, judge, lines, loadmod, put, sha
from stage0_stats import group_stats

RFT = BASE / "runs/rft_iter1"
ROLL = RFT / "rollout"
CACHE = STAGE / "rft_confirmation"
REPORT = OUT / "stage0_rft_confirmation.json"
RECEIPT = STAGE / "rft_confirmation_protocol.json"
PRIMARY = OUT / "stage0_judge_calibration.json"
TRAIN = BASE / "datasets/zero_to_cad/assets/train"
METRICS = ("top1", "mean_case_spearman", "selected_mean_iou")
WEIGHTS = [0.1, 0.3, 0.5, 0.1]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(p):
    return json.loads(p.read_bytes())


def digest(obj):
    return sha(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def cached_record(path, pin):
    x = read(path)
    require(x["pin"] == pin and x["digest"] == digest(x["payload"]), f"Damaged RFT cache {path}")
    return x["payload"]


def ast_key(code):
    try:
        return sha(ast.dump(ast.parse(code), include_attributes=False).encode())
    except (ValueError, SyntaxError, RecursionError):
        return None


def collect():
    protocol = read(RECEIPT)
    ids = protocol["ids"]
    require(sha(RECEIPT.read_bytes()) == "23a676e055c94efd32f211d336d158d751b071bb2c6435f9755f475f17c9d1c9"
            and len(ids) == len(set(ids)) == protocol["n"] == 596, "Unrecognized independent cohort")
    require(all(re.fullmatch(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", x) for x in ids), "Unexpected ID")
    primary = read(PRIMARY)
    frozen = read(STAGE / "protocol.json")
    sig = frozen.pop("protocol_sha256")
    require(sha(json.dumps(frozen, sort_keys=True).encode()) == sig == primary["protocol_sha256"],
            "Primary protocol mismatch")
    require(primary["status"] == "completed" and primary["gate_passed"] is False
            and primary["weights"] == WEIGHTS and primary["weight_keys"] == ["sil","aspect","edge","shade"],
            "Primary gate or weights changed")
    require(set(ids).isdisjoint(n for part in frozen["splits"].values() for n in part), "Primary ID overlap")
    for f in (HERE/"vista_judge.py", HERE/"stage0_stats.py", HERE/"stage0_calibrate.py", HARNESS,
              CEIL/"blind_eightview.py", HERE/"geometry_sandbox/cad_worker_bridge.py",
              HERE/"geometry_sandbox/cad_worker_a6000.py"):
        require(sha(f.read_bytes()) == frozen["source_hashes"][str(f)], f"Primary source changed: {f}")
    pilot_manifest = RFT/"train_pilot_3k.jsonl"
    audit = read(RFT/"data_audit.json")
    rp = read(ROLL/"protocol.json")
    require(audit["status"] == "passed" and audit["train_test_overlap"] == audit["train_val_overlap"] == 0
            and sha(pilot_manifest.read_bytes()) == audit["train_manifest_sha256"] == rp["train"]
            and sha((RFT/"data_audit.json").read_bytes()) == rp["source_audit"]
            and (rp["k"],rp["generation"],rp["seed"]) == (4,"gen_014 B0",42), "Pilot provenance mismatch")
    pilot = {r["id"]:r for r in lines(pilot_manifest)}
    require(len(pilot) == audit["train_count"] == 3000 and set(ids) <= set(pilot), "Missing train source")
    signature = digest(rp)
    extract = loadmod("rft_confirm_policy", POLICY).extract_code
    jobs = []
    counts = Counter()
    case_counts = {}
    receipts = []
    for name in ids:
        r = pilot[name]
        folder = TRAIN / name[:2] / name
        images = [folder/f"{name}_{i}.png" for i in range(8)]
        step = folder/f"{name}.step"
        require(r["images"] == list(map(str,images)) and r["step_path"] == str(step) and
                all(p.resolve() == p for p in [step,*images]), f"Unexpected asset {name}")
        truth_hash = sha(step.read_bytes())
        image_hash = digest([sha(p.read_bytes()) for p in images])
        case = read(ROLL/"cases"/(name+".json"))
        require(case["id"] == name and case["pin"] == signature and len(case["candidates"]) == 4, name)
        receipts.append(digest(case))
        group = {}
        tally = Counter()
        seed = (int(sha(("42:"+name).encode())[:8], 16) % (2**29)) * 4
        for k in range(4):
            raw = cached_record(ROLL/"candidates"/name/f"{k}.json", digest([signature,name,k]))
            score = cached_record(ROLL/"scores"/name/f"{k}.json", digest([signature,digest(raw),truth_hash]))
            require(raw["id"] == score["id"] == name and raw["candidate_index"] == score["candidate_index"] == k
                    and raw["seed"] == seed+k and raw["finish_reason"] in ("length","stop")
                    and raw["truncated"] == (raw["finish_reason"] == "length") == score["truncated"]
                    and score == case["candidates"][k], f"Candidate provenance mismatch {name}/{k}")
            try:
                code = extract(raw["answer"])
            except (ValueError, SyntaxError):
                code = ""
            fingerprint = ast_key(code) if code else None
            require(score["ast"] == fingerprint, f"AST mismatch {name}/{k}")
            y = float(score["iou_paper_normalized"])
            require(0 <= y <= 1.000001, f"Invalid reference score {name}/{k}")
            tally["candidate_slots"] += 1
            tally["truncated"] += int(raw["truncated"])
            tally["historical_scoring_timeout"] += int(score.get("status") == "scoring_timeout")
            tally["raw_iou_zero"] += int(score["iou_raw"] == 0)
            tally["norm_iou_zero"] += int(y == 0)
            tally["valid_any_norm_iou_zero"] += int(score["valid_any"] and y == 0)
            tally["valid_single_norm_iou_zero"] += int(score["valid_single"] and y == 0)
            if not score["valid_single"]:
                tally["excluded_non_single"] += 1
                continue
            require(fingerprint is not None and score["valid_any"], f"Valid score with unusable code: {name}/{k}")
            key = sha(code.strip().encode())
            if fingerprint in group:
                tally["duplicate_valid_ast"] += 1
                require(abs(group[fingerprint][2]-y) <= 1e-6, f"Conflicting duplicate score {name}/{k}")
                if group[fingerprint][0] <= key:
                    continue
            group[fingerprint] = (key,code,y)
        tally["distinct_valid_codes"] = len(group)
        case_counts[name] = dict(tally)
        counts.update(tally)
        for key,code,y in group.values():
            jobs.append((name,key,code,y,r["images"],image_hash))
    source = dict(prereg_sha256=sha(RECEIPT.read_bytes()), primary_sha256=sha(PRIMARY.read_bytes()),
                  primary_protocol_sha256=sig, rft_protocol_sha256=signature, cohort_cases_sha256=digest(receipts),
                  train_manifest_sha256=rp["train"], data_audit_sha256=rp["source_audit"],
                  script_sha256=sha(Path(__file__).read_bytes()), extract_policy_sha256=sha(POLICY.read_bytes()))
    return ids,jobs,counts,case_counts,source


def paired_interval(delta):
    rng = np.random.default_rng(42)
    draws = rng.integers(0,len(delta),size=(10000,len(delta)))
    return np.quantile(delta[draws].mean(axis=1),[0.025,0.975],axis=0).T


def summarize(ids,rows,counts,case_counts,source):
    weights = np.array([WEIGHTS])
    detail = {}
    eligible = []
    all_iou = []
    for key in ids:
        records = rows[key]
        metrics = np.zeros((3,3))
        truth = [x["norm_iou"] for x in records]
        if records:
            metrics, _ = group_stats(records,weights,None)
        enough = len(truth) >= 2 and np.ptp(truth) > 1e-6
        if enough:
            eligible.append(metrics)
        all_iou.append(metrics[:,2])
        detail[key] = dict(counts=case_counts[key], eligible=bool(enough), oracle=max(truth,default=0.),
                           vista_iou=metrics[0,2], silhouette_iou=metrics[1,2], three_signal_iou=metrics[2,2])
    require(eligible, "No comparable cases")
    matrix = np.stack(eligible)
    all_iou = np.stack(all_iou)
    delta = matrix[:,0]-matrix[:,1]
    ci = paired_interval(delta)
    methods = ("vista","gen014_silhouette","prior_three_signal")
    return dict(status="completed", gate_passed=bool((ci[:2,0]>0).all()), ids=ids, total=len(ids),
                comparable=len(eligible), no_valid_code=sum(not v for v in rows.values()),
                one_valid_code=sum(len(v)==1 for v in rows.values()),
                tied_truth=sum(len(rows[k])>=2 and not v["eligible"] for k,v in detail.items()),
                counts=dict(counts), weights=WEIGHTS, weight_keys=["sil","aspect","edge","shade"], source=source,
                primary_sha256=source["primary_sha256"], preregistration_sha256=source["prereg_sha256"],
                metrics={k:dict(zip(METRICS,v)) for k,v in zip(methods,matrix.mean(axis=0))},
                delta_vista_minus_silhouette=dict(zip(METRICS,delta.mean(axis=0))),
                paired_bootstrap_95=dict(zip(METRICS,ci.tolist())),
                all_case_selected_iou=dict(zip(methods,all_iou.mean(axis=0))),
                all_case_selected_delta=float((all_iou[:,0]-all_iou[:,1]).mean()),
                all_case_selected_delta_95=paired_interval((all_iou[:,0]-all_iou[:,1])[:,None])[0].tolist(),
                all_case_oracle_mean=float(np.mean([v["oracle"] for v in detail.values()])),
                bootstrap={"resamples":10000,"seed":42,"unit":"case","interval":"percentile"},
                case_details=detail)


def main():
    os.umask(0o077)
    CACHE.mkdir(exist_ok=True)
    lock = (CACHE/"active.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    identity = {"pid":os.getpid(),"start_ticks":Path("/proc/self/stat").read_text().split()[21]}
    put(CACHE/"pid.json",identity)
    put(CACHE/"progress.json",{**identity,"stage":"verifying_historical_receipts"})
    ids,jobs,counts,case_counts,source = collect()
    tag = digest(source)
    if REPORT.exists():
        require(read(REPORT)["source"] == source and read(REPORT)["status"] == "completed", "Existing report differs")
        put(CACHE/"progress.json",{**identity,"stage":"completed","reused_report":True})
        return
    sandbox = loadmod("rft_confirmation_sandbox",HERE/"geometry_sandbox/cad_worker_bridge.py")
    prod = loadmod("rft_confirmation_production",HARNESS)
    old = loadmod("rft_confirmation_three",CEIL/"blind_eightview.py")
    def render(job):
        name,key,code,y,images,image_hash = job
        path = CACHE/name/(key+".json")
        path.parent.mkdir(exist_ok=True)
        pin = digest([tag,name,key,y,image_hash])
        if path.exists():
            return cached_record(path,pin)
        out = sandbox.sandbox_run(dict(exec_render=True,render_views=True,code=code,cand_timeout=150),timeout=185)
        require(out.get("ok") and out["report"]["valid_single"], f"Historical valid rerender failed {name}/{key}")
        png = [base64.b64decode(p,validate=True) for p in out["pngs_b64"]]
        views = judge.features(images,png,out["report"]["projection_spans"])
        a,b = list(map(judge.rgb,images)),list(map(judge.rgb,png))
        prior = np.mean([old.compare(old.describe(x),old.describe(z)) for x,z in zip(a,b)],axis=0)
        legacy = prod._norm_silhouette_iou(a,b)
        require(legacy is not None and np.isfinite(legacy), f"Missing silhouette {name}/{key}")
        row = dict(id=name,key=key,norm_iou=y,views=views,legacy=float(legacy),three=float(prior@[.7,.15,.15]))
        put(path,dict(pin=pin,payload=row,digest=digest(row)))
        return row
    def progress(n):
        put(CACHE/"progress.json",{**identity,"stage":"extracting","done":n,"total":len(jobs),"counts":dict(counts)})
    progress(0)
    rows = {key:[] for key in ids}
    with ThreadPoolExecutor(max_workers=20) as pool:
        futures = [pool.submit(render,job) for job in jobs]
        for i,future in enumerate(as_completed(futures),1):
            row = future.result()
            rows[row["id"]].append(row)
            if i%8 == 0: progress(i)
    require(sum(map(len,rows.values())) == counts["distinct_valid_codes"] == len(jobs), "Incomplete confirmation")
    report = summarize(ids,rows,counts,case_counts,source)
    put(REPORT,report)
    require(read(REPORT) == report, "Confirmation report readback mismatch")
    put(CACHE/"progress.json",{**identity,"stage":"completed","done":len(jobs),"total":len(jobs)})
    print(json.dumps({k:report[k] for k in ("status","gate_passed","total","comparable","weights","paired_bootstrap_95")}),flush=True)


if __name__ == "__main__":
    main()
