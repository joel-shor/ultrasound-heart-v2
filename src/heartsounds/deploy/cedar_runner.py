"""Cedar GPU batch job & wave scheduler with strict `<= 10` concurrent GPU enforcement.

Targets AWS H200 clusters (`octo.hub-usw2-aws-h200-usw2d`, `octo.hub-usw2-aws-h200`)
in workspace `aibdcomp` so `/workspace` (`mountpoint-s3`) is shared directly with the
orchestrating CPU session. Stages code, pre-built Python environment, checkpoints, and
`4,000 Hz` Parquet datasets onto worker `/scratch` NVMe, saves preemption checkpoints to
`$CEDAR_OUTPUTS_DIR` (`/output`), and uses `exec` so Python receives `SIGTERM` as PID 1.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import tarfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

MAX_CONCURRENT_CEDAR_GPUS = 10
DEFAULT_CEDAR_WORKSPACE = "aibdcomp"
DEFAULT_CEDAR_IMAGE = "aibd-dev:20261114-v5"
DEFAULT_CEDAR_IMAGE_FROM = "workspace"
DEFAULT_CEDAR_GPU_CLUSTERS: tuple[str, ...] = (
    "octo.hub-usw2-aws-h200-usw2d",
)

ACTIVE_JOB_STATUSES = {
    "created",
    "queued",
    "pending",
    "running",
    "JOB_STATUS_CREATED",
    "JOB_STATUS_QUEUED",
    "JOB_STATUS_PENDING",
    "JOB_STATUS_RUNNING",
}
TERMINAL_JOB_STATUSES = {
    "succeeded",
    "failed",
    "stopped",
    "timed_out",
    "JOB_STATUS_SUCCEEDED",
    "JOB_STATUS_FAILED",
    "JOB_STATUS_STOPPED",
    "JOB_STATUS_TIMED_OUT",
}
ACTIVE_SESSION_STATUSES = {
    "SESSION_STATUS_CREATED",
    "SESSION_STATUS_PENDING",
    "SESSION_STATUS_STARTING",
    "SESSION_STATUS_READY",
    "created",
    "pending",
    "starting",
    "ready",
}


class CedarBudgetError(RuntimeError):
    """Raised when a requested job would exceed `MAX_CONCURRENT_CEDAR_GPUS`."""


@dataclass(frozen=True)
class CedarJobSpec:
    """Specification of a single 1-GPU Cedar batch job."""

    exp_name: str
    job_name: str
    python_module: str
    module_args: tuple[str, ...]
    required_datasets: tuple[str, ...] = ("v2_curated",)
    required_weights: tuple[str, ...] = ()
    required_stage_a: tuple[str, ...] = ()
    gpus: int = 1
    cpu: str = "12"
    ram: str = "64Gi"
    shared_ram: str = "16Gi"
    priority: str = "normal"
    max_runtime: str = "5h"
    min_runtime: str = "1h"


def find_cedar_binary() -> str:
    """Locate the `cedar` CLI binary."""
    cand = shutil.which("cedar")
    if cand:
        return cand
    fallback = Path.home() / ".cedar" / "cedar"
    if fallback.is_file():
        return str(fallback)
    raise FileNotFoundError("Could not find `cedar` CLI in PATH or ~/.cedar/cedar")


def _cedar_subprocess_env() -> dict[str, str]:
    """Build subprocess env for `cedar`, loading `~/.config/cedar/hs2_token` if present."""
    env = dict(os.environ)
    if not env.get("CEDAR_TOKEN"):
        tok_file = Path.home() / ".config" / "cedar" / "hs2_token"
        if tok_file.is_file():
            tok = tok_file.read_text(encoding="utf-8").strip()
            if tok:
                env["CEDAR_TOKEN"] = tok
    return env


def _run_cedar_json(args: list[str], *, cedar_bin: str | None = None) -> dict[str, Any]:
    exe = cedar_bin or find_cedar_binary()
    proc = subprocess.run(
        [exe, *args, "--format", "json"],
        capture_output=True,
        text=True,
        check=False,
        env=_cedar_subprocess_env(),
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"cedar {' '.join(args)} failed (exit {proc.returncode}): {proc.stderr.strip()}"
        )
    out = proc.stdout.strip()
    return json.loads(out) if out else {}


def _extract_gpu_count(obj: dict[str, Any]) -> int:
    """Extract integer GPU count from a Cedar job or session JSON record."""
    for container_key in ("allocatedResources", "resolvedResources", "resources"):
        res = obj.get(container_key)
        if isinstance(res, dict) and "gpu" in res:
            try:
                return int(res["gpu"])
            except (TypeError, ValueError):
                pass
    cfg = obj.get("configuration")
    if isinstance(cfg, dict):
        for container_key in ("resolvedResources", "resources"):
            res = cfg.get(container_key)
            if isinstance(res, dict) and "gpu" in res:
                try:
                    return int(res["gpu"])
                except (TypeError, ValueError):
                    pass
    if "gpu" in obj:
        try:
            return int(obj["gpu"])
        except (TypeError, ValueError):
            pass
    return 0


def compute_active_gpus_from_payloads(
    jobs_payload: dict[str, Any],
    sessions_payload: dict[str, Any],
    *,
    default_job_gpus_if_unlisted: int = 1,
) -> int:
    """Pure helper summing active GPUs across Cedar jobs and sessions."""
    total = 0
    for job in jobs_payload.get("jobs", []) or []:
        st = str(job.get("status", ""))
        if st in ACTIVE_JOB_STATUSES:
            g = _extract_gpu_count(job)
            total += g if g > 0 else default_job_gpus_if_unlisted

    for sess in sessions_payload.get("sessions", []) or []:
        st = str(sess.get("status", ""))
        if st in ACTIVE_SESSION_STATUSES:
            total += _extract_gpu_count(sess)
    return total


def count_active_cedar_gpus(*, cedar_bin: str | None = None) -> int:
    """Query live active GPU count held by the current user across Cedar jobs & sessions."""
    exe = cedar_bin or find_cedar_binary()
    jobs_data = _run_cedar_json(["job", "list", "--only-mine"], cedar_bin=exe)
    sess_data = _run_cedar_json(["session", "list", "--only-mine"], cedar_bin=exe)

    # Enrich active jobs via `job get` if `job list` omits resource details
    enriched_jobs: list[dict[str, Any]] = []
    for jb in jobs_data.get("jobs", []) or []:
        st = str(jb.get("status", ""))
        if st in ACTIVE_JOB_STATUSES and _extract_gpu_count(jb) == 0:
            jname = jb.get("name")
            jws = jb.get("workspace") or DEFAULT_CEDAR_WORKSPACE
            if jname:
                try:
                    detail = _run_cedar_json(
                        ["job", "get", str(jname), "--workspace-name", str(jws)], cedar_bin=exe
                    )
                    jb = detail.get("job", detail)
                except Exception:
                    pass
        enriched_jobs.append(jb)

    return compute_active_gpus_from_payloads(
        {"jobs": enriched_jobs}, sess_data, default_job_gpus_if_unlisted=1
    )


def enforce_cedar_gpu_budget(
    requested_gpus: int,
    *,
    max_gpus: int = MAX_CONCURRENT_CEDAR_GPUS,
    cedar_bin: str | None = None,
) -> int:
    """Verify `active_gpus + requested_gpus <= min(max_gpus, MAX_CONCURRENT_CEDAR_GPUS)`."""
    cap = min(int(max_gpus), MAX_CONCURRENT_CEDAR_GPUS)
    if requested_gpus < 0 or requested_gpus > cap:
        raise CedarBudgetError(
            f"Requested {requested_gpus} GPUs exceeds allowed Cedar cap {cap}"
        )
    active = count_active_cedar_gpus(cedar_bin=cedar_bin)
    if active + requested_gpus > cap:
        raise CedarBudgetError(
            f"Cedar GPU budget exceeded: {active} active + {requested_gpus} requested > {cap}"
        )
    return active


def stage_repo_and_venv(
    repo_root: Path,
    *,
    workspace_root: Path = Path("/workspace/hs2_transfer"),
    scratch_tmp: Path = Path("/scratch/hs2_stage_tmp"),
    rebuild_venv_archive: bool = False,
) -> tuple[Path, Path]:
    """Package immutable repository source bundle & Python `.venv` tarball onto `/workspace`."""
    scratch_tmp.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(tz=UTC).strftime("%Y%m%d-%H%M%S")

    # 1. Code bundle (fast, <2 MB)
    code_tmp = scratch_tmp / f"repo_{stamp}.tar.gz"
    include_items = (
        "src",
        "scripts",
        "configs",
        "tests",
        "pyproject.toml",
        "uv.lock",
        "README.md",
        "AGENTS.md",
        "CLAUDE.md",
    )
    with tarfile.open(code_tmp, "w:gz") as tf:
        for rel in include_items:
            p = repo_root / rel
            if p.exists():
                tf.add(
                    p,
                    arcname=rel,
                    filter=lambda ti: None if "__pycache__" in ti.name else ti,
                )

    ws_code = workspace_root / "code_bundles" / code_tmp.name
    ws_code.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(code_tmp, ws_code)

    # 2. Pre-built Python 3.12 virtualenv archive (built on identical `aibd-dev:20261114-v5` image)
    ws_venv = workspace_root / "env" / "venv_py312_hs2.tar"
    if rebuild_venv_archive or not ws_venv.is_file():
        venv_src = repo_root / ".venv"
        if not venv_src.is_dir():
            raise FileNotFoundError(f"Expected virtualenv at {venv_src}")
        venv_tmp = scratch_tmp / "venv_py312_hs2.tar"
        print(f"[cedar-stage] Archiving {venv_src} -> {venv_tmp}...", flush=True)
        # Uncompressed tar streams at >1 GB/s onto NVMe and unpacks in ~4s on worker H200 nodes!
        subprocess.run(
            ["tar", "-cf", str(venv_tmp), "-C", str(venv_src), "."],
            check=True,
        )
        ws_venv.parent.mkdir(parents=True, exist_ok=True)
        if ws_venv.is_file():
            ws_venv.unlink()
        shutil.copyfile(venv_tmp, ws_venv)
        print(
            f"[cedar-stage] Staged venv archive ({ws_venv.stat().st_size / 1e9:.2f} GB) -> {ws_venv}",
            flush=True,
        )

    return ws_code, ws_venv


def build_worker_bootstrap_script(
    spec: CedarJobSpec,
    *,
    ws_code_tar: Path,
    ws_venv_tar: Path,
    workspace_root: Path = Path("/workspace/hs2_transfer"),
) -> str:
    """Build a POSIX shell command that stages from `/workspace` to `/scratch` and `exec`s Python.

    Ending with `exec` ensures Python becomes PID 1 in the container and receives `SIGTERM`
    directly when Cedar preempts or drains a node, allowing graceful checkpointing + exit `143`.
    """
    lines = [
        "set -euo pipefail",
        "echo \"[worker] Starting on $(hostname) at $(date -u +%Y-%m-%dT%H:%M:%SZ)\"",
        "mkdir -p /scratch/hs2_venv /scratch/hs2_repo /scratch/hs2_data /scratch/hs2_weights /scratch/hs2_stage_a",
        f"tar -xf {shlex.quote(str(ws_venv_tar))} -C /scratch/hs2_venv",
        f"tar -xzf {shlex.quote(str(ws_code_tar))} -C /scratch/hs2_repo",
    ]
    for ds in spec.required_datasets:
        src_ds = workspace_root / "datasets" / ds
        dst_ds = Path("/scratch/hs2_data") / ds
        lines.append(f"cp -r {shlex.quote(str(src_ds))} {shlex.quote(str(dst_ds))}")

    for wt in spec.required_weights:
        src_wt = workspace_root / "pretrained_weights" / wt
        dst_wt = Path("/scratch/hs2_weights") / wt
        lines.append(f"cp -r {shlex.quote(str(src_wt))} {shlex.quote(str(dst_wt))}")

    for sa in spec.required_stage_a:
        src_sa = workspace_root / "stage_a_checkpoints" / sa
        dst_sa = Path("/scratch/hs2_stage_a") / sa
        lines.append(f"cp -f {shlex.quote(str(src_sa))} {shlex.quote(str(dst_sa))}")

    lines.extend(
        [
            "cd /scratch/hs2_repo",
            "export PYTHONPATH=/scratch/hs2_repo/src",
            "export HF_HOME=/scratch/hf_cache",
            "export TORCH_HOME=/scratch/torch_cache",
            "export PYTHONUNBUFFERED=1",
            "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true",
            f"exec /scratch/hs2_venv/bin/python -m {shlex.quote(spec.python_module)} "
            + " ".join(shlex.quote(a) for a in spec.module_args),
        ]
    )
    return "\n".join(lines)


def build_cedar_job_create_argv(
    spec: CedarJobSpec,
    *,
    bootstrap_script: str,
    workspace: str = DEFAULT_CEDAR_WORKSPACE,
    clusters: tuple[str, ...] = DEFAULT_CEDAR_GPU_CLUSTERS,
    image: str = DEFAULT_CEDAR_IMAGE,
    image_from: str = DEFAULT_CEDAR_IMAGE_FROM,
    cedar_bin: str | None = None,
) -> list[str]:
    """Build exact `cedar job create` CLI argv."""
    exe = cedar_bin or find_cedar_binary()
    argv = [
        exe,
        "job",
        "create",
        spec.job_name,
        "--workspace-name",
        workspace,
        "--image",
        image,
        "--image-from",
        image_from,
        "--gpu",
        str(spec.gpus),
        "--cpu",
        spec.cpu,
        "--ram",
        spec.ram,
        "--shared-ram",
        spec.shared_ram,
        "--priority",
        spec.priority,
        "--max-runtime",
        spec.max_runtime,
        "--min-runtime",
        spec.min_runtime,
        "--workspace-data",
        "--outputs",
        "--scratch-space",
    ]
    for cl in clusters:
        argv.extend(["--cluster-name", cl])
    argv.extend(
        [
            "--command",
            "/bin/bash",
            "--arg=-lc",
            f"--arg={bootstrap_script}",
        ]
    )
    return argv


def submit_cedar_job(
    spec: CedarJobSpec,
    *,
    ws_code_tar: Path,
    ws_venv_tar: Path,
    workspace_root: Path = Path("/workspace/hs2_transfer"),
    workspace: str = DEFAULT_CEDAR_WORKSPACE,
    clusters: tuple[str, ...] = DEFAULT_CEDAR_GPU_CLUSTERS,
    max_gpus: int = MAX_CONCURRENT_CEDAR_GPUS,
    cedar_bin: str | None = None,
) -> dict[str, Any]:
    """Enforce `<= 10` GPU budget and submit a single 1-GPU Cedar batch job."""
    exe = cedar_bin or find_cedar_binary()
    active = enforce_cedar_gpu_budget(spec.gpus, max_gpus=max_gpus, cedar_bin=exe)
    script = build_worker_bootstrap_script(
        spec,
        ws_code_tar=ws_code_tar,
        ws_venv_tar=ws_venv_tar,
        workspace_root=workspace_root,
    )
    argv = build_cedar_job_create_argv(
        spec,
        bootstrap_script=script,
        workspace=workspace,
        clusters=clusters,
        cedar_bin=exe,
    )
    proc = subprocess.run(
        [*argv, "--format", "json"],
        capture_output=True,
        text=True,
        check=False,
        env=_cedar_subprocess_env(),
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"cedar job create {spec.job_name} failed (exit {proc.returncode}): {proc.stderr.strip()}"
        )
    payload = json.loads(proc.stdout) if proc.stdout.strip().startswith("{") else {"raw": proc.stdout}
    print(
        f"[cedar] Submitted {spec.job_name} (exp={spec.exp_name}, active_before={active}, "
        f"requested={spec.gpus}, cap={min(max_gpus, MAX_CONCURRENT_CEDAR_GPUS)})",
        flush=True,
    )
    return payload


def get_cedar_job_record(
    job_name: str,
    *,
    workspace: str = DEFAULT_CEDAR_WORKSPACE,
    cedar_bin: str | None = None,
) -> dict[str, Any]:
    data = _run_cedar_json(["job", "get", job_name, "--workspace-name", workspace], cedar_bin=cedar_bin)
    return data.get("job", data)


def harvest_job_outputs(
    job_record: dict[str, Any],
    exp_name: str,
    *,
    workspace_root: Path = Path("/workspace/hs2_transfer"),
    local_runs_dir: Path | None = None,
) -> Path:
    """Copy finished job artifacts from `/workspace/outputs/<job_id>/` into `runs/<exp_name>/`."""
    job_id = str(job_record.get("id", ""))
    job_out_dir = Path("/workspace/outputs") / job_id
    ws_exp_dir = workspace_root / "runs" / exp_name
    ws_exp_dir.mkdir(parents=True, exist_ok=True)

    if job_out_dir.is_dir():
        for f in sorted(job_out_dir.iterdir()):
            if f.is_file() and f.suffix in (".parquet", ".json", ".csv", ".pt"):
                # Keep fold checkpoints in job_out_dir; copy final evaluation parquets/json & stage_a .pt
                if f.name.startswith(
                    ("oof_", "test_", "quarantine_", "metrics", "stage_a_", "hello")
                ):
                    dst = ws_exp_dir / f.name
                    if dst.is_file():
                        dst.unlink()
                    shutil.copyfile(f, dst)
                    if f.name.startswith("stage_a_"):
                        sa_dst = workspace_root / "stage_a_checkpoints" / f.name
                        sa_dst.parent.mkdir(parents=True, exist_ok=True)
                        if sa_dst.is_file():
                            sa_dst.unlink()
                        shutil.copyfile(f, sa_dst)

    if local_runs_dir is not None:
        loc_exp = local_runs_dir / exp_name
        loc_exp.mkdir(parents=True, exist_ok=True)
        for f in sorted(ws_exp_dir.iterdir()):
            if f.is_file() and f.suffix in (".parquet", ".json", ".csv"):
                shutil.copyfile(f, loc_exp / f.name)
    return ws_exp_dir


def _job_prefix_for_spec(spec: CedarJobSpec) -> str:
    """Return deterministic prefix prior to `-MMDD-HHMMSS` timestamp suffix."""
    return re.sub(r"-\d{4}-\d{6}$", "-", spec.job_name)


def run_cedar_wave(
    specs: list[CedarJobSpec],
    *,
    ws_code_tar: Path,
    ws_venv_tar: Path,
    workspace_root: Path = Path("/workspace/hs2_transfer"),
    local_runs_dir: Path | None = None,
    workspace: str = DEFAULT_CEDAR_WORKSPACE,
    clusters: tuple[str, ...] = DEFAULT_CEDAR_GPU_CLUSTERS,
    max_gpus: int = MAX_CONCURRENT_CEDAR_GPUS,
    poll_interval_s: float = 25.0,
    cedar_bin: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Schedule and monitor a queue of 1-GPU Cedar jobs while strictly holding `<= max_gpus`."""
    exe = cedar_bin or find_cedar_binary()
    cap = min(int(max_gpus), MAX_CONCURRENT_CEDAR_GPUS)
    pending = list(specs)
    running: dict[str, CedarJobSpec] = {}
    results: dict[str, dict[str, Any]] = {}

    # Reconcile any already-active or already-succeeded Cedar jobs from an earlier wave monitor
    try:
        existing_payload = _run_cedar_json(
            ["job", "list", "--only-mine", "--include-ended"], cedar_bin=exe
        )
        existing_jobs = existing_payload.get("jobs", []) or []
    except Exception as exc:
        print(f"[cedar-wave] Could not list existing jobs for reconciliation: {exc}", flush=True)
        existing_jobs = []

    if existing_jobs:
        still_pending: list[CedarJobSpec] = []
        for spec in pending:
            pfx = _job_prefix_for_spec(spec)
            if pfx == spec.job_name:
                still_pending.append(spec)
                continue
            matches = [j for j in existing_jobs if str(j.get("name", "")).startswith(pfx)]
            active_matches = [j for j in matches if str(j.get("status", "")) in ACTIVE_JOB_STATUSES]
            if active_matches:
                aj = active_matches[0]
                aj_name = str(aj["name"])
                running[aj_name] = spec
                print(
                    f"[cedar-wave] Re-attached to active job {aj_name} "
                    f"({spec.exp_name}, status={aj.get('status')})",
                    flush=True,
                )
                continue
            succ_matches = [
                j
                for j in matches
                if str(j.get("status", "")) in {"succeeded", "JOB_STATUS_SUCCEEDED"}
            ]
            if succ_matches:
                sj = sorted(succ_matches, key=lambda x: str(x.get("id", "")))[-1]
                sj_name = str(sj["name"])
                rec = get_cedar_job_record(sj_name, workspace=workspace, cedar_bin=exe)
                out_dir = harvest_job_outputs(
                    rec,
                    spec.exp_name,
                    workspace_root=workspace_root,
                    local_runs_dir=local_runs_dir,
                )
                done_ok = (
                    (workspace_root / "stage_a_checkpoints" / f"{spec.exp_name}.pt").is_file()
                    if spec.exp_name.startswith("stage_a_")
                    else (out_dir / "metrics.json").is_file()
                )
                if done_ok:
                    results[spec.exp_name] = {
                        "job_name": sj_name,
                        "job_id": rec.get("id"),
                        "status": str(rec.get("status", "")),
                        "exit_code": rec.get("exitCode", rec.get("exit_code")),
                        "attempt": rec.get("attempt"),
                        "node_name": rec.get("nodeName", rec.get("node_name")),
                        "output_dir": str(out_dir),
                    }
                    print(
                        f"[cedar-wave] Auto-harvested already-succeeded job {sj_name} "
                        f"({spec.exp_name}, id={rec.get('id')})",
                        flush=True,
                    )
                    continue
            still_pending.append(spec)
        pending = still_pending

    while pending or running:
        # Check status of currently submitted jobs
        for jname in list(running.keys()):
            spec = running[jname]
            try:
                rec = get_cedar_job_record(jname, workspace=workspace, cedar_bin=exe)
            except Exception as exc:
                print(f"[cedar-wave] Transient poll error for {jname}: {exc}", flush=True)
                continue
            st = str(rec.get("status", ""))
            if st in TERMINAL_JOB_STATUSES:
                running.pop(jname)
                exit_code = rec.get("exitCode", rec.get("exit_code"))
                out_dir = harvest_job_outputs(
                    rec,
                    spec.exp_name,
                    workspace_root=workspace_root,
                    local_runs_dir=local_runs_dir,
                )
                results[spec.exp_name] = {
                    "job_name": jname,
                    "job_id": rec.get("id"),
                    "status": st,
                    "exit_code": exit_code,
                    "attempt": rec.get("attempt"),
                    "node_name": rec.get("nodeName", rec.get("node_name")),
                    "output_dir": str(out_dir),
                }
                print(
                    f"[cedar-wave] Finished {jname} ({spec.exp_name}): status={st} "
                    f"exit={exit_code} id={rec.get('id')}",
                    flush=True,
                )

        # Submit new jobs as long as we are strictly within the <= 10 GPU cap
        while pending:
            nxt = pending[0]
            try:
                active = count_active_cedar_gpus(cedar_bin=exe)
            except Exception as exc:
                print(f"[cedar-wave] Transient status check error: {exc}", flush=True)
                break
            if active + nxt.gpus > cap:
                break
            pending.pop(0)
            submit_cedar_job(
                nxt,
                ws_code_tar=ws_code_tar,
                ws_venv_tar=ws_venv_tar,
                workspace_root=workspace_root,
                workspace=workspace,
                clusters=clusters,
                max_gpus=cap,
                cedar_bin=exe,
            )
            running[nxt.job_name] = nxt
            time.sleep(1.0)

        if pending or running:
            statuses = []
            for jn in running:
                try:
                    r = get_cedar_job_record(jn, workspace=workspace, cedar_bin=exe)
                    statuses.append(f"{jn}:{r.get('status')}(att={r.get('attempt',1)})")
                except Exception:
                    statuses.append(f"{jn}:?")
            print(
                f"[cedar-wave] Active={len(running)} Pending={len(pending)} | "
                + ", ".join(statuses),
                flush=True,
            )
            time.sleep(poll_interval_s)

    return results
