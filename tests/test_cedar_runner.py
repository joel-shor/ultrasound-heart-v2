"""Unit tests for Cedar `<= 10` GPU runner, worker bootstrap script, and SIGTERM checkpointing."""

from __future__ import annotations

from pathlib import Path

import pytest

from heartsounds.deploy.cedar_runner import (
    MAX_CONCURRENT_CEDAR_GPUS,
    CedarBudgetError,
    CedarJobSpec,
    build_cedar_job_create_argv,
    build_worker_bootstrap_script,
    compute_active_gpus_from_payloads,
)


def test_cedar_gpu_budget_math() -> None:
    assert MAX_CONCURRENT_CEDAR_GPUS == 10
    jobs = {
        "jobs": [
            {"name": "j1", "status": "running", "allocatedResources": {"gpu": 1}},
            {"name": "j2", "status": "JOB_STATUS_QUEUED", "resources": {"gpu": 2}},
            {"name": "j3", "status": "succeeded", "allocatedResources": {"gpu": 4}},
            {"name": "j4", "status": "JOB_STATUS_FAILED", "allocatedResources": {"gpu": 1}},
        ]
    }
    sessions = {
        "sessions": [
            {"name": "cpu-sess", "status": "SESSION_STATUS_READY", "allocatedResources": {"cpu": "32"}},
            {"name": "gpu-sess", "status": "SESSION_STATUS_READY", "allocatedResources": {"gpu": "1"}},
            {"name": "old-sess", "status": "SESSION_STATUS_STOPPED", "allocatedResources": {"gpu": "8"}},
        ]
    }
    assert compute_active_gpus_from_payloads(jobs, sessions) == 4


def test_worker_bootstrap_uses_exec_for_pid1_sigterm() -> None:
    spec = CedarJobSpec(
        exp_name="p1_2d_convnext_vge_ssl",
        job_name="hs2-p1-2d-test",
        python_module="heartsounds.training.run_cv",
        module_args=("--config", "configs/p1_2d_convnext_vge_ssl.yaml", "--output-dir", "/output"),
        required_datasets=("v2_curated",),
        required_weights=("cardiophon_4khz.pth",),
        required_stage_a=("stage_a_2d_vge.pt",),
    )
    script = build_worker_bootstrap_script(
        spec,
        ws_code_tar=Path("/workspace/hs2_transfer/code_bundles/repo.tar.gz"),
        ws_venv_tar=Path("/workspace/hs2_transfer/env/venv.tar"),
    )
    last_line = script.strip().splitlines()[-1]
    assert last_line.startswith("exec /scratch/hs2_venv/bin/python -m heartsounds.training.run_cv")
    assert "/scratch/hs2_weights/cardiophon_4khz.pth" in script
    assert "/scratch/hs2_stage_a/stage_a_2d_vge.pt" in script

    argv = build_cedar_job_create_argv(
        spec,
        bootstrap_script=script,
        cedar_bin="/home/cedar/.cedar/cedar",
    )
    assert "--gpu" in argv
    assert argv[argv.index("--gpu") + 1] == "1"
    assert "--workspace-data" in argv
    assert "--outputs" in argv
    assert "--scratch-space" in argv


def test_cedar_budget_error_class() -> None:
    with pytest.raises(CedarBudgetError):
        raise CedarBudgetError("exceeded 10 GPUs")
