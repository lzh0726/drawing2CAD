"""Isolated CadQuery execution and multi-metric IoU worker (run ONLY inside bwrap).

Supports:
  1) probe         : Sandbox security self-test.
  2) step_b64      : Validate/describe a ground-truth STEP file.
  3) code+truth    : Full evaluation (raw / trans / scale / paper_normalized IoU).
  4) verify_batch  : Fast Raw-IoU >= thresh top-down verification of ranked candidates for one part
                     (imports cadquery & truth STEP ONCE, uses exact volume/bbox upper-bound pre-reject).
"""
import base64
import contextlib
import io
import json
import math
import resource
import signal
import sys
import types
import zipfile
from pathlib import Path

resource.setrlimit(resource.RLIMIT_AS, (16 * 1024**3, 16 * 1024**3))
# Keep candidate CPU bounded; only the trusted comparison phase raises the soft limit.
resource.setrlimit(resource.RLIMIT_CPU, (90, 601))
signal.signal(signal.SIGXCPU, signal.SIG_DFL)
resource.setrlimit(resource.RLIMIT_FSIZE, (48 * 1024**2, 48 * 1024**2))
resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))


class _CandTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise _CandTimeout("candidate_timeout")

sys.path.insert(0, "/runner")
from policy import validate_code


def extract_shape(obj, cq):
    if isinstance(obj, cq.Assembly):
        obj = obj.toCompound()
    if isinstance(obj, cq.Workplane):
        solids = [s for s in obj.solids().vals() if s.isValid() and s.Volume() > 0]
    elif isinstance(obj, cq.Shape):
        solids = [s for s in obj.Solids() if s.isValid() and s.Volume() > 0]
    else:
        raise ValueError(f"result_wrong_type:{type(obj).__name__}")
    if not solids:
        raise ValueError("no_valid_solid")
    if len(solids) == 1:
        return solids[0], 1
    fused = solids[0]
    for s in solids[1:]:
        try:
            fused = fused.fuse(s)
        except Exception:
            fused = cq.Compound.makeCompound(solids)
            break
    return fused, len(solids)


def describe(shape):
    b = shape.BoundingBox()
    dims = [float(b.xlen), float(b.ylen), float(b.zlen)]
    center = [float((b.xmin + b.xmax) / 2.0), float((b.ymin + b.ymax) / 2.0), float((b.zmin + b.zmax) / 2.0)]
    vol = float(shape.Volume())
    return {
        "valid": bool(shape.isValid() and vol > 0),
        "dimensions": dims,
        "center": center,
        "volume": vol,
        "faces": len(shape.Faces()),
    }


def safe_iou(a, b):
    try:
        va = float(a.Volume())
        vb = float(b.Volume())
        if va <= 0 or vb <= 0:
            return 0.0
        inter = float(a.intersect(b).Volume())
        if not math.isfinite(inter) or inter < 0:
            inter = 0.0
        union = va + vb - inter
        if union <= 0 or not math.isfinite(union):
            return 0.0
        return max(0.0, min(1.0, inter / union))
    except Exception:
        return 0.0


def raw_iou_fast(pred, truth, truth_vol, truth_bb, thresh: float):
    """Exact Raw IoU with mathematically airtight upper-bound fast-reject."""
    if not pred.isValid():
        return 0.0
    vp = float(pred.Volume())
    if vp <= 0 or not math.isfinite(vp):
        return 0.0
    # Upper bound 1: IoU(A, B) <= min(|A|, |B|) / max(|A|, |B|)
    if min(vp, truth_vol) / max(vp, truth_vol) < thresh:
        return 0.0
    # Upper bound 2: |A intersect B| <= |BBox(A) intersect BBox(B)|
    pb = pred.BoundingBox()
    dx = max(0.0, min(pb.xmax, truth_bb.xmax) - max(pb.xmin, truth_bb.xmin))
    dy = max(0.0, min(pb.ymax, truth_bb.ymax) - max(pb.ymin, truth_bb.ymin))
    dz = max(0.0, min(pb.zmax, truth_bb.zmax) - max(pb.zmin, truth_bb.zmin))
    bb_inter = dx * dy * dz
    if bb_inter <= 0:
        return 0.0
    max_possible_inter = min(vp, truth_vol, bb_inter)
    max_possible_iou = max_possible_inter / (vp + truth_vol - max_possible_inter)
    if max_possible_iou < thresh:
        return 0.0
    return safe_iou(pred, truth)


def compare_shapes(pred, truth, cq):
    import numpy as np

    pg, tg = describe(pred), describe(truth)
    iou_raw = safe_iou(pred, truth)

    delta = tuple(t - p for p, t in zip(pg["center"], tg["center"]))
    try:
        pred_trans = pred.translate(delta)
        iou_trans = safe_iou(pred_trans, truth)
    except Exception:
        iou_trans = 0.0

    iou_scale = 0.0
    iou_paper = 0.0
    try:
        c_src = cq.Shape.centerOfMass(pred)
        c_tgt = cq.Shape.centerOfMass(truth)
        I_src = np.array(cq.Shape.matrixOfInertia(pred), dtype=np.float64)
        I_tgt = np.array(cq.Shape.matrixOfInertia(truth), dtype=np.float64)
        v_src = float(cq.Shape.computeMass(pred))
        v_tgt = float(cq.Shape.computeMass(truth))
        Ip_src, Iv_src = np.linalg.eigh(I_src)
        Ip_tgt, Iv_tgt = np.linalg.eigh(I_tgt)
        s_src = float(np.sqrt(np.abs(Ip_src).sum() / v_src)) if v_src > 0 else 0.0
        s_tgt = float(np.sqrt(np.abs(Ip_tgt).sum() / v_tgt)) if v_tgt > 0 else 0.0
        if s_src > 1e-12 and s_tgt > 1e-12:
            norm_src = pred.translate(-c_src).scale(1.0 / s_src)
            norm_tgt = truth.translate(-c_tgt).scale(1.0 / s_tgt)
            iou_scale = safe_iou(norm_src, norm_tgt)
            best = iou_scale
            Rs = np.zeros((4, 3, 3), dtype=np.float64)
            Rs[0] = Iv_tgt @ Iv_src.T
            for i in range(3):
                align = 1.0 - 2.0 * np.array([i > 0, (i + 1) % 2, i % 3 <= 1], dtype=np.float64)
                Rs[i + 1] = Iv_tgt @ (align[None, :] * Iv_src).T
            for i in range(4):
                T = np.eye(4, dtype=np.float64)
                T[:3, :3] = Rs[i]
                try:
                    aligned = norm_src.transformGeometry(cq.Matrix(T.tolist()))
                    val = safe_iou(aligned, norm_tgt)
                    if val > best:
                        best = val
                except Exception:
                    continue
            iou_paper = best
    except Exception:
        pass

    return {
        "iou_raw": iou_raw,
        "iou_translation_aligned": iou_trans,
        "iou_scale_aligned": iou_scale,
        "iou_paper_normalized": max(iou_paper, iou_scale, iou_trans, iou_raw),
        "pred_dims": pg["dimensions"],
        "truth_dims": tg["dimensions"],
        "pred_volume": pg["volume"],
        "truth_volume": tg["volume"],
    }


def make_exec_env(cq):
    safe_types_mod = types.ModuleType("types")
    safe_types_mod.SimpleNamespace = types.SimpleNamespace
    ALLOWED_STDLIB = {"math", "numpy", "copy", "dataclasses", "collections", "itertools", "functools", "typing"}

    def allowed_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "cadquery":
            return cq
        if name == "cadquery.selectors":
            return cq.selectors
        if name.startswith("cadquery."):
            return __import__(name, globals, locals, fromlist, level)
        if name == "types":
            return safe_types_mod
        if name in ALLOWED_STDLIB:
            return __import__(name, globals, locals, fromlist, level)
        raise ImportError(f"Import blocked: {name}")

    safe_builtins = {
        "__import__": allowed_import,
        "__build_class__": __build_class__,
        "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
        "divmod": divmod, "enumerate": enumerate, "filter": filter, "float": float,
        "frozenset": frozenset, "int": int, "isinstance": isinstance, "issubclass": issubclass,
        "iter": iter, "len": len, "list": list, "map": map, "max": max, "min": min,
        "next": next, "object": object, "pow": pow, "print": lambda *a, **k: None,
        "range": range, "reversed": reversed, "round": round, "set": set, "slice": slice,
        "sorted": sorted, "str": str, "sum": sum, "super": super, "tuple": tuple,
        "type": type, "zip": zip, "Exception": Exception, "ValueError": ValueError,
        "TypeError": TypeError, "RuntimeError": RuntimeError, "KeyError": KeyError,
        "IndexError": IndexError, "ZeroDivisionError": ZeroDivisionError,
        "NotImplementedError": NotImplementedError,
    }
    return {"__builtins__": safe_builtins, "__name__": "__main__", "cq": cq}


def run_code(code: str, cq):
    validate_code(code)
    ns = make_exec_env(cq)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        exec(compile(code, "<cadquery>", "exec"), ns, ns)
    if "result" not in ns:
        raise ValueError("Code did not assign result.")
    return extract_shape(ns["result"], cq)


def phase(name, report=None):
    state = {"phase": name, "cpu_limit": resource.getrlimit(resource.RLIMIT_CPU)[0]}
    if report is not None:
        state.update(valid_any=report["valid"], valid_single=report["valid_single"])
    print("CAD_WORKER_PHASE " + json.dumps(state), file=sys.stderr, flush=True)


def main():
    request = json.loads(sys.stdin.buffer.read(32 * 1024**2))
    scoring = "truth_b64" in request and ("code" in request or "prediction_b64" in request)
    if not scoring:
        resource.setrlimit(resource.RLIMIT_CPU, (90, 91))
    phase("bootstrap")
    if request.get("probe"):
        import os
        import socket
        denied = False
        try:
            Path("/usr/probe-file").write_text("x")
        except OSError:
            denied = True
        sock = socket.socket()
        sock.settimeout(0.2)
        try:
            sock.connect(("1.1.1.1", 443))
            net = False
        except OSError:
            net = True
        print(json.dumps({
            "root_readonly": denied,
            "network_blocked": net,
            "gpu_hidden": not Path("/dev/nvidia0").exists(),
            "env_cleared": "SSH_AUTH_SOCK" not in os.environ,
        }))
        return

    import cadquery as cq

    if request.get("exec_render"):
        import traceback
        cand_timeout = int(request.get("cand_timeout", 15))
        signal.signal(signal.SIGALRM, _alarm_handler)
        try:
            phase("candidate")
            signal.alarm(cand_timeout)
            shape, solid_count = run_code(request["code"], cq)
            report = describe(shape)
            report["solid_count"] = solid_count
            report["valid_single"] = bool(solid_count == 1 and report["valid"])
            pngs_b64 = None
            if request.get("render_views") and report["valid"]:
                from render_8views import render_8views_png_bytes
                phase("render")
                pngs = render_8views_png_bytes(shape)
                pngs_b64 = [base64.b64encode(b).decode("ascii") for b in pngs]
            signal.alarm(0)
            print(json.dumps({"ok": True, "report": report, "pngs_b64": pngs_b64}))
        except Exception as exc:
            signal.alarm(0)
            print(json.dumps({
                "ok": False,
                "error": "CAD_timeout" if isinstance(exc, _CandTimeout) else f"{type(exc).__name__}: {str(exc)[:300]}",
                "failure_kind": "candidate_timeout" if isinstance(exc, _CandTimeout) else "candidate_error",
                "traceback": traceback.format_exc()[-1200:],
            }))
        return

    if request.get("verify_batch"):
        Path("/work/truth.step").write_bytes(base64.b64decode(request["truth_b64"]))
        truth, _ = extract_shape(cq.importers.importStep("/work/truth.step"), cq)
        truth_vol = float(truth.Volume())
        truth_bb = truth.BoundingBox()
        thresh = float(request.get("iou_thresh", 0.98))
        cand_timeout = int(request.get("cand_timeout", 12))
        signal.signal(signal.SIGALRM, _alarm_handler)
        tested = 0
        for idx, code in enumerate(request["candidates"]):
            tested += 1
            try:
                signal.alarm(cand_timeout)
                pred, solid_count = run_code(code, cq)
                if not pred.isValid():
                    signal.alarm(0)
                    continue
                riou = raw_iou_fast(pred, truth, truth_vol, truth_bb, thresh)
                signal.alarm(0)
                if math.isfinite(riou) and riou >= thresh:
                    print(json.dumps({
                        "matched_idx": idx,
                        "iou_raw": riou,
                        "solid_count": solid_count,
                        "tested": tested,
                    }))
                    return
            except Exception:
                signal.alarm(0)
                continue
        print(json.dumps({"matched_idx": -1, "iou_raw": 0.0, "tested": tested}))
        return

    if request.get("gift_eval_batch"):
        from render_8views import render_8views_png_bytes
        Path("/work/truth.step").write_bytes(base64.b64decode(request["truth_b64"]))
        truth, _ = extract_shape(cq.importers.importStep("/work/truth.step"), cq)
        srs_thresh = float(request.get("srs_thresh", 0.90))
        fda_min = float(request.get("fda_min", 0.50))
        cand_timeout = int(request.get("cand_timeout", 12))
        gt_code_norm = (request.get("gt_code") or "").strip()
        signal.signal(signal.SIGALRM, _alarm_handler)

        best_srs = None
        best_fda = None
        best_fda_shape = None
        valid_cnt = 0
        max_iou_norm = 0.0
        cand_ious = []

        for idx, code in enumerate(request["candidates"]):
            try:
                signal.alarm(cand_timeout)
                pred, solid_count = run_code(code, cq)
                if not pred.isValid():
                    signal.alarm(0)
                    cand_ious.append(None)
                    continue
                m = compare_shapes(pred, truth, cq)
                signal.alarm(0)
                iou_norm = float(m["iou_paper_normalized"])
                iou_raw = float(m["iou_raw"])
                if not math.isfinite(iou_norm):
                    cand_ious.append(None)
                    continue
                valid_cnt += 1
                if iou_norm > max_iou_norm:
                    max_iou_norm = iou_norm
                cand_ious.append(round(iou_norm, 4))

                c_strip = code.strip()
                # SRS bucket: IoU_norm >= 0.90, valid solid, distinct from GT
                if iou_norm >= srs_thresh and c_strip != gt_code_norm:
                    # Prefer valid_single and highest IoU in [0.90, 0.995) (or highest >= 0.90)
                    key = (1 if solid_count == 1 else 0, 1 if iou_norm < 0.995 else 0, iou_norm)
                    if best_srs is None or key > best_srs[0]:
                        best_srs = (key, {"idx": idx, "iou_norm": iou_norm, "iou_raw": iou_raw, "solid_count": solid_count})
                # FDA bucket: 0.50 <= IoU_norm < 0.90, valid solid
                elif fda_min <= iou_norm < srs_thresh:
                    key = (1 if solid_count == 1 else 0, iou_norm)
                    if best_fda is None or key > best_fda[0]:
                        best_fda = (key, {"idx": idx, "iou_norm": iou_norm, "iou_raw": iou_raw, "solid_count": solid_count})
                        best_fda_shape = pred
            except Exception:
                signal.alarm(0)
                cand_ious.append(None)
                continue

        fda_out = None
        if best_fda is not None and best_fda_shape is not None:
            try:
                signal.alarm(15)
                pngs = render_8views_png_bytes(best_fda_shape)
                signal.alarm(0)
                fda_out = {
                    **best_fda[1],
                    "pngs_b64": [base64.b64encode(b).decode("ascii") for b in pngs],
                }
            except Exception:
                signal.alarm(0)
                fda_out = None

        print(json.dumps({
            "srs": best_srs[1] if best_srs is not None else None,
            "fda": fda_out,
            "valid_count": valid_cnt,
            "max_iou_norm": max_iou_norm,
            "cand_ious": cand_ious,
        }))
        return

    if "prediction_b64" in request and "truth_b64" in request:
        resource.setrlimit(resource.RLIMIT_CPU, (600,601))
        phase("step_import")
        shapes = []
        for key in ("prediction_b64", "truth_b64"):
            p = f"/work/{key}.step"
            Path(p).write_bytes(base64.b64decode(request[key]))
            imported = cq.importers.importStep(p)
            sh, _ = extract_shape(imported, cq)
            shapes.append(sh)
        phase("compare_shapes")
        print(json.dumps(compare_shapes(shapes[0], shapes[1], cq)))
        return

    if "step_b64" in request:
        Path("/work/input.step").write_bytes(base64.b64decode(request["step_b64"]))
        imported = cq.importers.importStep("/work/input.step")
        shape, solid_count = extract_shape(imported, cq)
        report = describe(shape)
        report["solid_count"] = solid_count
        report["valid_single"] = bool(solid_count == 1 and report["valid"])
        print(json.dumps(report))
        return

    phase("candidate")
    shape, solid_count = run_code(request["code"], cq)
    report = describe(shape)
    report["solid_count"] = solid_count
    report["valid_single"] = bool(solid_count == 1 and report["valid"])

    if "truth_b64" in request:
        resource.setrlimit(resource.RLIMIT_CPU, (600,601))
        phase("truth_import", report)
        Path("/work/truth.step").write_bytes(base64.b64decode(request["truth_b64"]))
        truth, _ = extract_shape(cq.importers.importStep("/work/truth.step"), cq)
        phase("compare_shapes", report)
        report["metrics"] = compare_shapes(shape, truth, cq)
        print(json.dumps(report))
        return

    cq.exporters.export(shape, "/work/model.step", exportType="STEP")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.write("/work/model.step", "model.step")
        z.writestr("geometry.json", json.dumps(report))
    sys.stdout.buffer.write(buf.getvalue())


if __name__ == "__main__":
    main()
