"""Run the frozen or 16 GiB CAD evaluator in a networkless, GPUless bwrap."""
import io
import itertools
import json
import os
from pathlib import Path
import signal
import subprocess
import zipfile

ROOT = Path("/data/lzh")
RO = ROOT / "rsi/readonly_eval/cad_runtime"
DEPS = ROOT / "p0/runtime/cad-deps"
BASE = Path("a1-deepcad-1k-r16-20261120/python311")
ENV = Path("a1-1k-sampling-sft-a100-20261120/cad-env")
# These are private mount points required by the relocated Python symlink.
MOUNTS = Path("/data01/lzh/experiments")


# The frozen evaluator pins each OCCT subprocess to a CPU. This bounds TBB
# parallelism independently of OpenMP and BLAS settings under 20-way execution.
CPU_SLOTS = itertools.cycle(sorted(os.sched_getaffinity(0)))


class OCCTInfrastructureError(RuntimeError):
    pass


class OCCTCandidateError(RuntimeError):
    pass


class OCCTScoringTimeout(RuntimeError):
    def __init__(self, state, reason):
        self.phase = state["phase"]
        self.geometry = {k:state[k] for k in ("valid_any","valid_single") if k in state}
        self.cpu_limit = state.get("cpu_limit")
        self.reason = reason
        super().__init__(f"{self.phase}: {reason} (CPU soft limit {self.cpu_limit}s)")


def oom_count():
    try:
        with open("/proc/vmstat") as f:
            return next(int(s.split()[1]) for s in f if s.startswith("oom_kill "))
    except (OSError,StopIteration,ValueError):
        return None


def last_phase(trace):
    for line in reversed(trace.splitlines()):
        if line.startswith("CAD_WORKER_PHASE "):
            try:
                return json.loads(line.removeprefix("CAD_WORKER_PHASE "))
            except ValueError:
                break
    return {"phase":"unknown"}


def failed_worker(request, state, rc, trace, wall_timeout, oom_before, oom_after):
    phase = state["phase"]
    sig = -rc if rc < 0 else rc - 128 if 128 < rc < 192 else 0
    tail = trace.strip().splitlines()[-1:] or [""]
    detail = f"CAD_exit_{rc} {phase} {tail[0][-300:]}"
    if ("MemoryError" in trace or "bad_alloc" in trace or "Cannot allocate memory" in trace
            or (oom_before is not None and oom_after is not None and oom_after > oom_before)):
        raise OCCTInfrastructureError(f"Memory failure during {phase}")
    if wall_timeout or sig == signal.SIGXCPU:
        why = "wall_timeout" if wall_timeout else "cpu_limit"
        if request.get("exec_render") and phase in ("candidate","render"):
            return {"ok":False,"error":"CAD_timeout","traceback":"","failure_kind":"candidate_timeout","phase":phase}
        if "truth_b64" in request and phase == "compare_shapes":
            raise OCCTScoringTimeout(state,why)
        if "code" in request and phase == "candidate":
            # A short first-pass wall budget is not the candidate's 90 CPU seconds.
            if wall_timeout and "truth_b64" in request:
                raise OCCTScoringTimeout(state,why)
            raise OCCTCandidateError(f"candidate_timeout:{why}")
        raise OCCTInfrastructureError(f"CAD_{why} during {phase}")
    if phase in ("candidate","render"):
        known_crash = sig in (signal.SIGSEGV,signal.SIGABRT,signal.SIGFPE,
                               signal.SIGBUS,signal.SIGXFSZ)
        code_error = rc == 1 and "Traceback (most recent call last):" in trace and (
            ", in run_code" in trace or ", in validate_code" in trace or 'File "<cadquery>"' in trace)
        if known_crash or code_error:
            if request.get("exec_render"):
                return {"ok":False,"error":f"CAD_candidate_exit_{rc}","traceback":"",
                        "failure_kind":"candidate_error","phase":phase}
            raise OCCTCandidateError(detail)
    # A bare SIGKILL / 137 has several causes. It is never evidence of a bad candidate.
    raise OCCTInfrastructureError(detail)


def sandbox_run(request, timeout=60, *, original=False):
    base = MOUNTS / BASE
    cad = MOUNTS / ENV
    cmd = ["/usr/bin/taskset", "-c", str(next(CPU_SLOTS)), "/usr/bin/bwrap", "--unshare-all", "--die-with-parent", "--new-session",
           "--clearenv", "--cap-drop", "ALL", "--ro-bind", "/usr", "/usr",
           "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
           "--symlink", "usr/lib64", "/lib64",
           "--ro-bind", DEPS / BASE, base, "--ro-bind", DEPS / ENV, cad,
           "--ro-bind", DEPS / ENV.parent / "system-libs", "/cad-libs",
           "--ro-bind", RO, "/runner", "--proc", "/proc", "--dev", "/dev",
           "--tmpfs", "/tmp", "--tmpfs", "/work", "--chdir", "/work",
           "--setenv", "HOME", "/work", "--setenv", "TMPDIR", "/tmp",
           "--setenv", "OMP_NUM_THREADS", "1", "--setenv", "OPENBLAS_NUM_THREADS", "1",
           "--setenv", "LD_LIBRARY_PATH", str(base / "lib")+":/cad-libs/usr/lib/x86_64-linux-gnu"]
    if not original:
        cmd.extend(["--ro-bind", Path(__file__).resolve().with_name("cad_worker_a6000.py"), "/runner/worker.py",
                    "--setenv", "MALLOC_ARENA_MAX", "2"])
    cmd.extend([cad / "bin/python", "-IB", "/runner/worker.py"])
    oom_before = oom_count()
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, start_new_session=True) as proc:
        wall_timeout = False
        try:
            out, err = proc.communicate(json.dumps(request).encode(), timeout=timeout)
        except subprocess.TimeoutExpired:
            wall_timeout = True
            try:
                os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:
                pass
            out,err = proc.communicate()
        trace = err.decode(errors="replace")
        state = last_phase(trace)
        if wall_timeout or proc.returncode:
            return failed_worker(request,state,proc.returncode,trace,wall_timeout,oom_before,oom_count())
    try:
        if any(k in request for k in ("probe","exec_render","step_b64","truth_b64","verify_batch","gift_eval_batch")):
            result = json.loads(out)
            err_msg = str(result.get("error", "")) if isinstance(result, dict) else ""
            if isinstance(result,dict) and result.get("failure_kind"):
                result["phase"] = state["phase"]
            if any(word in err_msg for word in ("MemoryError","bad_alloc","Cannot allocate memory")):
                raise OCCTInfrastructureError(err_msg)
            return result
        with zipfile.ZipFile(io.BytesIO(out)) as z:
            return z.read("model.step"), json.loads(z.read("geometry.json"))
    except (ValueError, KeyError, zipfile.BadZipFile) as exc:
        raise OCCTInfrastructureError("Malformed CAD worker output") from exc
