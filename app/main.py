"""FastAPI application exposing the local fine-tuning API.

Endpoints
---------
``POST /train``            submit one training step (features + labels)
``GET  /train/{job_id}``   poll a training step
``GET  /state``            weights version, frozen flag, freeze generation, ...
``GET  /weights``          current weights of both layers
``GET  /momentum``         current momentum (velocity) buffers
``POST /freeze``           freeze / unfreeze the feature layer (always immediate)
``GET  /freeze``           read the frozen flag
``POST /reset``            rebuild the initial model (test/demo convenience)

Interactive Swagger UI is served at ``/docs``.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from .config import load_settings
from .state import Job, JobStatus, TrainingManager
from .storage import CheckpointStore

settings = load_settings()
store = CheckpointStore(settings)
manager = TrainingManager(settings, store)


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    manager.shutdown()


app = FastAPI(
    title="本地微调 API / Local Fine-Tuning API",
    version="1.0.0",
    description=(
        "FastAPI + NumPy 实现的两层分类器微调服务。可冻结特征层只训练分类层，"
        "训练步异步执行，冻结/解冻即时生效，基于权重版本做乐观并发控制，"
        "状态持久化到检查点文件，重启后从最后提交的状态继续。"
    ),
    lifespan=lifespan,
)


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #
class TrainRequest(BaseModel):
    features: List[List[float]] = Field(
        ..., description=f"特征向量批次，形状为 [batch, {settings.input_dim}]"
    )
    labels: List[int] = Field(..., description="类别标签，长度与批次相同")
    compute_delay: float = Field(
        0.0, ge=0.0, le=30.0, description="演示用：模拟计算耗时（秒），不持锁、不阻塞冻结"
    )
    wait: bool = Field(True, description="是否等待该步结束再返回；false 时立即返回任务 ID")
    wait_timeout: Optional[float] = Field(
        None, ge=0.0, le=120.0, description="wait=true 时的最长等待秒数"
    )

    @field_validator("features")
    @classmethod
    def _check_features(cls, value: List[List[float]]) -> List[List[float]]:
        if not value:
            raise ValueError("features 不能为空批次")
        width = len(value[0])
        if width != settings.input_dim:
            raise ValueError(
                f"每个特征向量维度应为 {settings.input_dim}，实际为 {width}"
            )
        for row in value:
            if len(row) != width:
                raise ValueError("features 必须是矩形二维数组，各行长度需一致")
        return value

    @field_validator("labels")
    @classmethod
    def _check_labels(cls, value: List[int]) -> List[int]:
        if not value:
            raise ValueError("labels 不能为空")
        for label in value:
            if not 0 <= label < settings.num_classes:
                raise ValueError(
                    f"标签必须在 [0, {settings.num_classes - 1}] 范围内，发现 {label}"
                )
        return value


class FreezeRequest(BaseModel):
    frozen: bool = Field(..., description="true=冻结特征层；false=解冻")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _job_response(job: Job) -> dict:
    body = job.snapshot()
    body["committed"] = job.status == JobStatus.COMMITTED
    body["conflict"] = job.status == JobStatus.CONFLICT
    return body


def _raise_for_job(job: Job) -> None:
    if job.status == JobStatus.CONFLICT:
        raise HTTPException(
            status_code=409,
            detail={
                "message": (
                    f"该步基于权重版本 {job.base_version}，当前版本已为 "
                    f"{job.conflict_with_version}；先提交的步骤生效，本步冲突，"
                    "已提交的检查点保持不变"
                ),
                "job": _job_response(job),
            },
        )
    if job.status == JobStatus.FAILED:
        raise HTTPException(status_code=500, detail={"message": job.error, "job": _job_response(job)})


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/", tags=["meta"])
def root() -> dict:
    return {
        "service": "local-fine-tuning-api",
        "docs": "/docs",
        "endpoints": [
            "POST /train",
            "GET /train/{job_id}",
            "GET /state",
            "GET /weights",
            "GET /momentum",
            "POST /freeze",
            "GET /freeze",
            "POST /reset",
        ],
    }


@app.post("/train", tags=["training"])
def train(request: TrainRequest) -> dict:
    if len(request.features) != len(request.labels):
        raise HTTPException(
            status_code=422,
            detail=(
                f"features 批次大小 {len(request.features)} 与 labels 数量 "
                f"{len(request.labels)} 不一致"
            ),
        )

    x = np.asarray(request.features, dtype=np.float64)
    y = np.asarray(request.labels, dtype=np.int64)
    job = manager.submit_training(x, y, delay_seconds=request.compute_delay)

    if request.wait:
        finished = manager.wait_for_job(job.job_id, timeout=request.wait_timeout)
        if finished is None:  # pragma: no cover - job ids are server generated
            raise HTTPException(status_code=500, detail="任务丢失")
        job = finished
        if job.status in (JobStatus.CONFLICT, JobStatus.FAILED):
            _raise_for_job(job)
        if job.status in (JobStatus.PENDING, JobStatus.RUNNING):
            return {
                "message": "等待超时，任务仍在计算中，可通过任务 ID 继续查询",
                "job": _job_response(job),
            }
    return {"message": "训练步已完成并写入检查点" if job.status == JobStatus.COMMITTED else "任务已受理",
            "job": _job_response(job)}


@app.get("/train/{job_id}", tags=["training"])
def get_train_job(job_id: str) -> dict:
    job = manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"未找到任务 {job_id}")
    if job.status in (JobStatus.CONFLICT, JobStatus.FAILED):
        _raise_for_job(job)
    return {"job": _job_response(job)}


@app.get("/state", tags=["inspection"])
def get_state() -> dict:
    return manager.state_snapshot()


@app.get("/weights", tags=["inspection"])
def get_weights() -> dict:
    return manager.get_weights()


@app.get("/momentum", tags=["inspection"])
def get_momentum() -> dict:
    return manager.get_momentum()


@app.post("/freeze", tags=["freeze"])
def freeze(request: FreezeRequest) -> dict:
    # The call only takes the state lock for a few assignments: even if a
    # training step is mid-compute, this returns immediately.
    try:
        result = manager.set_frozen(request.frozen)
    except OSError as exc:
        # Checkpoint write failed: the in-memory frozen flag/generation were
        # never touched, so the service keeps the last successfully persisted
        # freeze state.  In-flight steps therefore follow the last successful
        # switch record when they commit.
        current = manager.state_snapshot()
        raise HTTPException(
            status_code=500,
            detail={
                "message": (
                    f"冻结状态写入检查点失败，本次{'冻结' if request.frozen else '解冻'}未生效，"
                    f"仍沿用上一次成功保存的冻结状态（frozen={current['frozen']}，"
                    f"freeze_generation={current['freeze_generation']}）: {exc}"
                ),
                "frozen": current["frozen"],
                "freeze_generation": current["freeze_generation"],
            },
        ) from exc
    result["message"] = (
        "特征层已冻结：后续训练步只更新分类层（W2/b2）"
        if request.frozen
        else "特征层已解冻：后续训练步将同时更新特征层，并沿用此前保留的动量"
    )
    return result


@app.get("/freeze", tags=["freeze"])
def get_freeze() -> dict:
    return {"frozen": manager.get_frozen()}


@app.post("/reset", tags=["demo"])
def reset_model() -> dict:
    try:
        manager.reset()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except OSError as exc:
        current = manager.state_snapshot()
        raise HTTPException(
            status_code=500,
            detail={
                "message": (
                    "重置状态写入检查点失败，当前模型与检查点保持不变，"
                    f"仍为 weights_version={current['weights_version']}、"
                    f"frozen={current['frozen']}: {exc}"
                ),
                "weights_version": current["weights_version"],
                "frozen": current["frozen"],
            },
        ) from exc
    return {"message": "模型已重置为初始权重，动量清零，版本归零，检查点已重写"}
