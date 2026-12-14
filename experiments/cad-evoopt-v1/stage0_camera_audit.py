"""Check the common-zoom assumption on calibration-only STEP, without reranking."""
import base64
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
from vista_judge import target_views


def main():
    os.umask(0o077)
    code=Path(__file__).resolve().parent
    run=Path("/data/lzh/runs/cad_evoopt_v1/stage0")
    prior=Path("/data/lzh/runs/sim_sft_v1/phase1_cases.jsonl")
    rows={r["id"]:r for r in map(json.loads,prior.read_text().splitlines())}
    calibration=json.loads((run/"protocol.json").read_bytes())["splits"]["calibration"]
    source=code/"geometry_sandbox"
    private=code/"stage0_camera_sandbox"
    private.mkdir(exist_ok=True)
    (private/"cad_worker_bridge.py").write_bytes((source/"cad_worker_bridge.py").read_bytes())
    txt=(source/"cad_worker_a6000.py").read_text()
    marker='        imported = cq.importers.importStep("/work/input.step")\n'
    assert txt.count(marker)==1
    inject="""        if request.get("audit_projection"):
            from render_8views import tessellate_shape, DEFAULT_CAM_DIRS, _camera_basis
            shape, _ = extract_shape(imported, cq)
            verts=tessellate_shape(shape)[0]
            print(json.dumps({"spans":[[float((verts @ a).max()-(verts @ a).min())
                             for a in _camera_basis(v)[:2]] for v in DEFAULT_CAM_DIRS]}))
            return
"""
    (private/"cad_worker_a6000.py").write_text(txt.replace(marker,marker+inject))
    spec=importlib.util.spec_from_file_location("audit_sandbox",private/"cad_worker_bridge.py")
    bridge=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    results=[]
    for k in calibration[:12]:
        r=rows[k]
        step=Path(r["step_path"]).resolve()
        assert r["split"]=="dev_mine" and step.is_relative_to("/data/lzh/datasets/zero_to_cad/assets/train")
        raw=step.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==r["step_sha256"]
        ret=bridge.sandbox_run(dict(step_b64=base64.b64encode(raw).decode(),audit_projection=True),timeout=90)
        phys=np.array(ret["spans"])
        view=target_views(tuple(r["images"]))
        pix=np.array([[w/cw,h/ch] for *_,(w,h),(cw,ch) in view])
        zoom=pix/phys
        residual=abs(np.log(zoom/np.median(zoom)))
        results.append(dict(id=k,median_abs_relative_log_zoom=float(np.median(residual)),
                            max_abs_relative_log_zoom=float(residual.max()),
                            max_to_min_scale=float(zoom.max()/zoom.min())))
    out=dict(n=len(results),independent_of_judge_tuning=True,population="first twelve frozen calibration-only IDs",
             median_of_median_absolute_log_errors=float(np.median([r["median_abs_relative_log_zoom"] for r in results])),
             cases_with_all_16_spans_within_5pct_of_common_scale=int(sum(r["max_abs_relative_log_zoom"]<=np.log(1.05) for r in results)),
             cases=results)
    p=run/"camera_zoom_check.json"
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(out,allow_nan=False,indent=2))
    os.replace(tmp,p)
    print({k:v for k,v in out.items() if k!="cases"})


if __name__=="__main__":
    main()
