"""Gen-0 CAD Agent Harness + scale-normalized silhouette acceptance gate.

Keeps B0/B1 full 8-image fidelity, Inspector max_tokens=4096, Playbook/Skills/Failure-Bank
hooks, and the raw B0->B1(exec-fix)->B2(8-view critique) pipeline of gen_004.

ADDITION (anti-regression): a per-view bbox-cropped, scale-normalized silhouette-IoU gate
that reverts (and early-stops) any B2 candidate whose normalized silhouette IoU drops below
the incumbent beyond ACCEPT_TOL. This blocks aspect/proportion-drift regressions WITHOUT
suppressing improvements that raise or hold the normalized silhouette score. Uses ONLY
allowed imports and never touches raw un-cropped pixel IoU (avoids the refuted border-padding
failure mode).
"""
import base64
import io
import statistics

import numpy as np
from PIL import Image

MAX_FIX_ROUNDS = 3
MAX_VIS_ROUNDS = 2

# --- scale-normalized silhouette gate config ---
SIL_NORM_SIZE = 128      # common canvas after bbox-crop + max-dim normalization
FG_THRESH = 40           # color-distance threshold vs corner background
ACCEPT_TOL = 0.03        # allow tiny silhouette noise; revert only clear regressions

INSPECTOR_SYSTEM_PROMPT = (
    "You are a precision 3D CAD Visual Inspector. Compare the Target 8-view orthographic render "
    "against the Candidate 8-view render (views V0..V7 from identical cube-corner cameras).\n"
    "Inspect carefully: overall aspect ratio & proportions, orientation/symmetry, missing or extra holes/cuts/slots, "
    "flanges/bosses/ribs, and fillets/chamfers.\n"
    "Start your final line with either:\n"
    "VERDICT: MATCH   (if all major geometry, topology, and proportions match well)\n"
    "or\n"
    "VERDICT: REVISE  (followed by concise, actionable geometric fixes)."
)


def _load_pil(src, is_path: bool) -> Image.Image:
    """Load a PNG from a file path or base64 string, compositing alpha over white."""
    if is_path:
        im = Image.open(src)
    else:
        im = Image.open(io.BytesIO(base64.b64decode(src)))
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    return im.convert("RGB")


def _build_augmented_system(base_sys: str, ctx) -> str:
    """Inject active Playbook, Skill docs, and Failure-Bank reminders."""
    parts = [base_sys]
    pb = ctx.load_playbook()
    if pb:
        parts.append("\n\n## CAD Modeling Playbook (Verified Rules)\n" + pb)
    _, skills_txt = ctx.load_skills()
    if skills_txt:
        parts.append("\n\n## Available CAD Skills & Helpers\n" + skills_txt)
    fmem = ctx.load_failure_bank(max_items=4)
    if fmem:
        mem_lines = [f"- [{m.get('id', 'mem')}] {m.get('rule', '')}" for m in fmem if m.get("rule")]
        if mem_lines:
            parts.append("\n\n## Failure-Contrast Guardrails\n" + "\n".join(mem_lines))
    return "".join(parts)


def _build_augmented_inspector_system(base_insp_sys: str, ctx) -> str:
    """Inject VisualCritique playbook rules & failure guardrails."""
    pb = ctx.load_playbook()
    if not pb:
        return base_insp_sys
    vc_lines = [ln for ln in pb.splitlines() if "VisualCritique" in ln or ln.startswith("## VisualCritique")]
    extra = "\n".join(vc_lines) if vc_lines else pb[:1500]
    return base_insp_sys + "\n\n## Visual Inspection Playbook Rules\n" + extra


# ---------------- scale-normalized silhouette IoU gate ----------------

def _fg_mask(img: Image.Image) -> np.ndarray:
    """Binary foreground mask via color distance from corner background."""
    arr = np.asarray(img).astype(np.int16)
    h, w, _ = arr.shape
    k = 3
    corners = np.concatenate([
        arr[0:k, 0:k].reshape(-1, 3),
        arr[0:k, w - k:w].reshape(-1, 3),
        arr[h - k:h, 0:k].reshape(-1, 3),
        arr[h - k:h, w - k:w].reshape(-1, 3),
    ])
    bg = corners.mean(axis=0)
    dist = np.sqrt(((arr - bg) ** 2).sum(axis=2))
    return dist > FG_THRESH


def _norm_mask(mask: np.ndarray) -> np.ndarray:
    """Crop to bbox, scale so max dim = SIL_NORM_SIZE (aspect preserved), center on canvas."""
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return None
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    crop = mask[y0:y1 + 1, x0:x1 + 1]
    ch, cw = crop.shape
    scale = SIL_NORM_SIZE / float(max(ch, cw))
    nh = max(1, int(round(ch * scale)))
    nw = max(1, int(round(cw * scale)))
    pil = Image.fromarray((crop * 255).astype(np.uint8)).resize((nw, nh), Image.BILINEAR)
    arr = np.asarray(pil) > 127
    canvas = np.zeros((SIL_NORM_SIZE, SIL_NORM_SIZE), dtype=bool)
    oy = (SIL_NORM_SIZE - nh) // 2
    ox = (SIL_NORM_SIZE - nw) // 2
    canvas[oy:oy + nh, ox:ox + nw] = arr
    return canvas


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return inter / union if union > 0 else 0.0


def _norm_silhouette_iou(target_imgs, cand_imgs):
    """Mean per-view bbox-cropped, scale-normalized silhouette IoU. Returns None on failure."""
    try:
        vals = []
        for t, c in zip(target_imgs, cand_imgs):
            nt = _norm_mask(_fg_mask(t))
            nc = _norm_mask(_fg_mask(c))
            if nt is None or nc is None:
                continue
            vals.append(_iou(nt, nc))
        return statistics.mean(vals) if vals else None
    except Exception:
        return None


def _exec_fix_loop(item, sys_msg, target_imgs_msg, init_text, ctx, max_rounds, render_final=False):
    cur_text = init_text
    best_valid_text = None
    best_valid_res = None
    trace = []

    for r in range(max_rounds + 1):
        res = ctx.exec_cad(cur_text, render_views=render_final)
        is_ok = bool(res.get("ok") and res.get("report", {}).get("valid_single"))
        if res.get("ok") and res.get("report", {}).get("valid"):
            if best_valid_res is None or is_ok:
                best_valid_text = cur_text
                best_valid_res = res

        trace.append({
            "round": r,
            "ok": bool(res.get("ok")),
            "valid_single": bool(res.get("report", {}).get("valid_single")) if res.get("ok") else False,
            "solid_count": res.get("report", {}).get("solid_count") if res.get("ok") else 0,
            "error": res.get("error"),
        })
        if is_ok or r == max_rounds:
            break

        if not res.get("ok"):
            err_msg = f"Execution failed with error:\n{res.get('error')}\n{res.get('traceback', '')}"
        else:
            sc = res["report"]["solid_count"]
            err_msg = (
                f"Execution succeeded, but produced solid_count={sc} instead of a single valid solid (valid_single=False). "
                "Ensure all parts are properly connected/fused into one single valid solid assigned to `result`."
            )
        fix_prompt = (
            "Your previous CadQuery code failed validation.\n"
            f"Previous code:\n```python\n{res.get('code') or cur_text}\n```\n\n"
            f"{err_msg}\n\n"
            "Fix the code and return only one complete Python code block assigning the final CadQuery Workplane to `result`."
        )
        resp = ctx.chat([
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": target_imgs_msg + [{"type": "text", "text": fix_prompt}]},
        ])
        cur_text = resp["content"]

    final_text = best_valid_text if best_valid_text is not None else cur_text
    return final_text, best_valid_res, trace


def solve_case(item: dict, ctx) -> dict:
    base_sys = item["messages"][0]["content"]
    sys_msg = _build_augmented_system(base_sys, ctx)

    target_imgs_msg = [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{ctx.b64_file(p)}"}}
        for p in item["images"]
    ]

    # Stage B0: Zero-shot Pass@1 (full 8-image fidelity preserved)
    b0_resp = ctx.chat([
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": target_imgs_msg + [{"type": "text", "text": "Generate the CadQuery code that reproduces this 3D shape."}]},
    ])
    b0_text = b0_resp["content"]

    # Stage B1: Exec-Fix Loop, render 8 views on final valid solid
    b1_text, b1_res, b1_trace = _exec_fix_loop(
        item, sys_msg, target_imgs_msg, b0_text, ctx, max_rounds=MAX_FIX_ROUNDS, render_final=True
    )
    b1_code = b1_res.get("code") if b1_res else None
    b1_pngs_b64 = b1_res.get("pngs_b64") if b1_res else None

    # Stage B2: 8-View Visual Critique Loop + scale-normalized silhouette acceptance gate
    target_imgs = [_load_pil(p, True) for p in item["images"]]
    target_grid_b64 = ctx.make_8view_grid_b64(target_imgs, "TARGET 8 VIEWS (V0..V7)")

    cur_text = b1_text
    cur_res = b1_res
    cur_norm = None
    if b1_pngs_b64:
        try:
            b1_imgs = [_load_pil(b, False) for b in b1_pngs_b64]
            cur_norm = _norm_silhouette_iou(target_imgs, b1_imgs)
        except Exception:
            cur_norm = None

    vis_trace = []

    for vr in range(MAX_VIS_ROUNDS):
        if not (cur_res and cur_res.get("ok") and cur_res.get("pngs_b64")):
            vis_trace.append({"vis_round": vr, "status": "no_render", "error": cur_res.get("error") if cur_res else "none"})
            break

        cand_imgs = [_load_pil(b, False) for b in cur_res["pngs_b64"]]
        cand_grid_b64 = ctx.make_8view_grid_b64(cand_imgs, "CANDIDATE RENDERED 8 VIEWS (V0..V7)")
        rep = cur_res["report"]

        insp_prompt = (
            f"Geometry summary of candidate: valid_single={rep['valid_single']}, solid_count={rep['solid_count']}, "
            f"dims={[round(x, 2) for x in rep['dimensions']]}, faces={rep['faces']}.\n"
            f"Candidate CadQuery code:\n```python\n{cur_res['code']}\n```\n\n"
            "Image 1 is the TARGET 8-view grid; Image 2 is the CANDIDATE 8-view grid. "
            "Compare V0..V7 view-by-view and output your diagnosis ending with VERDICT: MATCH or VERDICT: REVISE."
        )
        insp_sys = _build_augmented_inspector_system(INSPECTOR_SYSTEM_PROMPT, ctx)
        insp_resp = ctx.chat([
            {"role": "system", "content": insp_sys},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{target_grid_b64}"}},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{cand_grid_b64}"}},
                {"type": "text", "text": insp_prompt},
            ]},
        ], max_tokens=4096)  # Inspector 4096 max_tokens preserved (no truncation)
        critique = insp_resp["content"].strip()
        matched = ("VERDICT: MATCH" in critique.upper()) and ("VERDICT: REVISE" not in critique.upper())
        vis_trace.append({"vis_round": vr, "matched": matched, "critique": critique[:1000]})
        if matched:
            break

        revise_prompt = (
            "Revise your CadQuery code based on the visual comparison between Image 1 (TARGET) and Image 2 (CURRENT CANDIDATE).\n\n"
            f"Previous code:\n```python\n{cur_res['code']}\n```\n\n"
            f"Visual Inspector Critique:\n{critique}\n\n"
            "Return only one complete Python code block assigning the final CadQuery Workplane to `result`."
        )
        coder_resp = ctx.chat([
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{target_grid_b64}"}},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{cand_grid_b64}"}},
                {"type": "text", "text": revise_prompt},
            ]},
        ])
        fixed_text, fixed_res, fix_tr = _exec_fix_loop(
            item, sys_msg, target_imgs_msg, coder_resp["content"], ctx, max_rounds=2, render_final=True
        )
        vis_trace[-1]["fix_trace"] = fix_tr

        # --- scale-normalized silhouette acceptance gate ---
        cand_norm = None
        if fixed_res is not None and fixed_res.get("ok") and fixed_res.get("pngs_b64"):
            try:
                fc_imgs = [_load_pil(b, False) for b in fixed_res["pngs_b64"]]
                cand_norm = _norm_silhouette_iou(target_imgs, fc_imgs)
            except Exception:
                cand_norm = None
        vis_trace[-1]["cand_norm_iou"] = round(cand_norm, 4) if cand_norm is not None else None
        vis_trace[-1]["prev_norm_iou"] = round(cur_norm, 4) if cur_norm is not None else None

        if fixed_res is not None and fixed_res.get("ok") and fixed_res.get("report", {}).get("valid"):
            if fixed_res["report"]["valid_single"] or not cur_res["report"]["valid_single"]:
                # Revert-only gate: block clear silhouette regressions, admit equal-or-better edits.
                if cand_norm is not None and cur_norm is not None and cand_norm < cur_norm - ACCEPT_TOL:
                    vis_trace[-1]["reverted_worse_silhouette"] = True
                    break
                cur_text = fixed_text
                cur_res = fixed_res
                if cand_norm is not None:
                    cur_norm = cand_norm
            else:
                vis_trace[-1]["reverted_multi_solid"] = True
                break
        else:
            vis_trace[-1]["reverted_invalid"] = True
            break

    return {
        "id": item["id"],
        "text": cur_text,
        "b1_text": b1_text,
        "b1_code": b1_code,
        "b1_pngs_b64": b1_pngs_b64,
        "final_code": cur_res.get("code") if cur_res else None,
        "final_pngs_b64": cur_res.get("pngs_b64") if cur_res else None,
        "trace": {"b1_trace": b1_trace, "vis_trace": vis_trace},
    }
