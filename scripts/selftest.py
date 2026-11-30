#!/usr/bin/env python3
"""Black-box self-test for the fine-tuning API.

Runs entirely against a live HTTP server (default http://127.0.0.1:8000) using
only the Python standard library, so it verifies both a local ``uvicorn``
process and the container brought up by docker compose.

Scenarios
---------
1. health and Swagger UI reachable
2. one normal (unfrozen) step updates every parameter and every velocity
3. frozen-at-start step updates only the classification head (W2/b2);
   feature weights AND velocities stay identical
4. **freeze then unfreeze during one computing step**: the step still performs
   a head-only update, feature weights and momentum are preserved; a later
   unfrozen step reuses the preserved momentum and moves the feature layer
5. optimistic concurrency: two steps based on the same weights -> first
   commits, second gets HTTP 409 and the committed checkpoint is untouched
6. freeze/unfreeze is answered while a step is still computing (responsiveness)

Restart persistence is checked by ``restart_check.py`` against the snapshot
written to ``FT_PERSIST_MARKER``.
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

BASE_URL = os.environ.get("FT_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
INPUT_DIM = int(os.environ.get("FT_INPUT_DIM", "20"))
NUM_CLASSES = int(os.environ.get("FT_NUM_CLASSES", "2"))
DEMO_DELAY = float(os.environ.get("FT_DEMO_DELAY", "0.8"))

PASS = "PASS"
FAIL = "FAIL"
results: List[Tuple[str, str, str]] = []


def check(name: str, condition: bool, detail: str = "") -> bool:
    results.append((name, PASS if condition else FAIL, detail))
    print(f"[{PASS if condition else FAIL}] {name}" + (f" -- {detail}" if detail else ""))
    return bool(condition)


def require(condition: bool, name: str, detail: str = "") -> None:
    if not check(name, condition, detail):
        raise AssertionError(f"{name}: {detail}")


def request(method: str, path: str, payload: Optional[Dict[str, Any]] = None,
            expect_status: Optional[int] = None) -> Tuple[int, Any]:
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(BASE_URL + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            status, body = resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        status, body = exc.code, exc.read().decode("utf-8")
    try:
        parsed: Any = json.loads(body)
    except json.JSONDecodeError:
        parsed = body
    if expect_status is not None and status != expect_status:
        raise AssertionError(f"{method} {path} expected {expect_status}, got {status}: {body}")
    return status, parsed


def make_batch(seed: int, n: int = 8) -> Dict[str, Any]:
    rng = random.Random(seed)
    return {
        "features": [[rng.uniform(-1.0, 1.0) for _ in range(INPUT_DIM)] for _ in range(n)],
        "labels": [rng.randrange(NUM_CLASSES) for _ in range(n)],
    }


def arrays() -> Tuple[Dict[str, List[Any]], Dict[str, List[Any]]]:
    _, w = request("GET", "/weights")
    _, m = request("GET", "/momentum")
    return w["params"], m["velocities"]


def freeze_now(frozen: bool) -> Dict[str, Any]:
    _, body = request("POST", "/freeze", {"frozen": frozen}, expect_status=200)
    return body


def train_async(batch: Dict[str, Any], delay: float) -> Dict[str, Any]:
    _, body = request("POST", "/train", {**batch, "compute_delay": delay, "wait": False},
                      expect_status=200)
    return body["job"]


def wait_job(job_id: str, timeout: float = 20.0) -> Dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status, body = request("GET", f"/train/{job_id}")
        # Conflict/failed jobs are reported with HTTP 409/500 and the job is
        # nested under "detail"; terminal either way.
        job = body["job"] if "job" in body else body["detail"]["job"]
        if job["status"] in ("committed", "conflict", "failed"):
            return job
        time.sleep(0.02)
    raise TimeoutError(f"job {job_id} did not finish within {timeout}s")


def train_sync(batch: Dict[str, Any], delay: float = 0.0) -> Dict[str, Any]:
    _, body = request("POST", "/train", {**batch, "compute_delay": delay}, expect_status=200)
    return body["job"]


def has_nonzero(values: Any) -> bool:
    if isinstance(values, list):
        return any(has_nonzero(v) for v in values)
    return abs(float(values)) > 0.0


def main() -> int:
    print(f"== self-test against {BASE_URL} ==")
    try:
        # 0. deterministic starting point ------------------------------------
        request("POST", "/reset", expect_status=200)

        # 1. health & docs ----------------------------------------------------
        status, _ = request("GET", "/state")
        require(status == 200, "服务可用 (GET /state 200)")
        with urllib.request.urlopen(urllib.request.Request(BASE_URL + "/docs"), timeout=10) as r:
            docs_ok = r.status == 200 and b"swagger" in r.read().lower()
        require(docs_ok, "Swagger 文档可在 /docs 打开")
        _, state = request("GET", "/state")
        require(state["weights_version"] == 0 and state["frozen"] is False,
                "初始权重版本为 0 且未冻结", json.dumps(state, ensure_ascii=False))

        # 2. normal unfrozen step moves everything ---------------------------
        w0, v0 = arrays()
        job = train_sync(make_batch(1))
        require(job["status"] == "committed" and job["feature_updated"] is True,
                "普通训练步提交成功且特征层被更新", json.dumps(job, ensure_ascii=False))
        w1, v1 = arrays()
        check("普通步：分类层 W2/b2 权重变化", all(w1[k] != w0[k] for k in ("W2", "b2")))
        check("普通步：特征层 W1/b1 权重变化", all(w1[k] != w0[k] for k in ("W1", "b1")))
        check("普通步：全部动量缓冲发生变化", all(v1[k] != v0[k] for k in ("W1", "b1", "W2", "b2")))

        # 3. frozen at start: head-only update --------------------------------
        freeze_now(True)
        w1f, v1f = arrays()
        job = train_sync(make_batch(2))
        require(job["status"] == "committed" and job["feature_updated"] is False
                and job["frozen_at_start"] is True,
                "冻结状态开算：该步只更新分类层", json.dumps(job, ensure_ascii=False))
        w2f, v2f = arrays()
        check("冻结步：W2/b2 权重更新", all(w2f[k] != w1f[k] for k in ("W2", "b2")))
        check("冻结步：W1/b1 权重保持原样", all(w2f[k] == w1f[k] for k in ("W1", "b1")))
        check("冻结步：W1/b1 动量保持原样", all(v2f[k] == v1f[k] for k in ("W1", "b1")))
        check("冻结步：W2/b2 动量正常更新", all(v2f[k] != v1f[k] for k in ("W2", "b2")))
        freeze_now(False)

        # 4. freeze THEN unfreeze while a step is computing -------------------
        w_before, v_before = arrays()
        job = train_async(make_batch(3), delay=DEMO_DELAY)
        time.sleep(DEMO_DELAY * 0.35)  # make sure compute has started
        t0 = time.monotonic()
        fr = freeze_now(True)
        freeze_latency = time.monotonic() - t0
        check("计算中冻结立即返回（不等待训练步）",
              freeze_latency < DEMO_DELAY * 0.5,
              f"冻结耗时 {freeze_latency:.3f}s，训练步计算约 {DEMO_DELAY}s；"
              f"in_flight={fr['in_flight_job_id']}")
        check("冻结时确实存在计算中的训练步", fr["in_flight_job_id"] == job["job_id"])
        time.sleep(DEMO_DELAY * 0.2)
        ur = freeze_now(False)
        check("计算中解冻同样立即返回", ur["frozen"] is False and ur["transitioned"] is True)
        finished = wait_job(job["job_id"])
        require(finished["status"] == "committed" and finished["feature_updated"] is False
                and finished["frozen_at_start"] is False,
                "训练中先冻结再解冻：该步仍只更新分类层",
                json.dumps(finished, ensure_ascii=False))
        w_during, v_during = arrays()
        check("该步：W1/b1 权重保持原样", all(w_during[k] == w_before[k] for k in ("W1", "b1")))
        check("该步：W1/b1 动量保持原样", all(v_during[k] == v_before[k] for k in ("W1", "b1")))
        check("该步：W2/b2 权重已更新", all(w_during[k] != w_before[k] for k in ("W2", "b2")))

        # unfrozen step afterwards reuses preserved momentum ------------------
        job2 = train_sync(make_batch(4))
        require(job2["status"] == "committed" and job2["feature_updated"] is True,
                "解冻后新一步恢复更新特征层", json.dumps(job2, ensure_ascii=False))
        w_after, v_after = arrays()
        check("解冻后：W1/b1 权重重新变化", all(w_after[k] != w_during[k] for k in ("W1", "b1")))
        check("解冻后：沿用保留的特征层动量（缓冲非零且继续变化，未被清零）",
              all(has_nonzero(v_during[k]) for k in ("W1", "b1"))
              and all(v_after[k] != v_during[k] for k in ("W1", "b1")))

        # 5. optimistic concurrency conflict ----------------------------------
        request("POST", "/reset", expect_status=200)
        job_a = train_async(make_batch(10), delay=DEMO_DELAY)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            _, st = request("GET", "/state")
            if st["in_flight"] and st["in_flight"]["job_id"] == job_a["job_id"]:
                break
            time.sleep(0.02)
        job_b = train_async(make_batch(11), delay=0.0)
        done_a = wait_job(job_a["job_id"])
        terminal = wait_job(job_b["job_id"])
        status_b, body_b = request("GET", f"/train/{job_b['job_id']}")
        check("同版本两步：先提交的生效",
              done_a["status"] == "committed" and done_a["committed_version"] == 1,
              json.dumps(done_a, ensure_ascii=False))
        check("同版本两步：后提交的返回 409 冲突",
              status_b == 409 and terminal["status"] == "conflict"
              and terminal["conflict_with_version"] == 1,
              json.dumps(terminal, ensure_ascii=False))
        _, st = request("GET", "/state")
        check("冲突后检查点保留已提交状态（版本仍为 1，未被冲突步覆盖）",
              st["weights_version"] == 1)
        retry = train_sync(make_batch(12))
        check("基于最新版本重新提交可成功（版本推进到 2）",
              retry["status"] == "committed" and retry["committed_version"] == 2)

        # 6. persistence snapshot for the restart check -----------------------
        _, pre_restart = request("GET", "/state")
        w_pre, v_pre = arrays()
        freeze_now(True)
        _, frozen_state = request("GET", "/state")
        check("重启前：冻结标记与版本已记录",
              frozen_state["frozen"] is True
              and frozen_state["weights_version"] == pre_restart["weights_version"])
        marker = os.environ.get("FT_PERSIST_MARKER")
        if marker:
            with open(marker, "w", encoding="utf-8") as handle:
                json.dump({
                    "weights_version": frozen_state["weights_version"],
                    "frozen": True,
                    "params": w_pre,
                    "velocities": v_pre,
                }, handle)
            print(f"persistence snapshot written to {marker}")

    except Exception as exc:  # noqa: BLE001 - test runner reports any failure
        results.append(("fatal", FAIL, repr(exc)))
        print(f"\n[FAIL] 自测中断: {exc!r}")
        _summary()
        return 1

    _summary()
    return 0 if all(s == PASS for _, s, _ in results) else 1


def _summary() -> None:
    total, passed = len(results), sum(1 for _, s, _ in results if s == PASS)
    print(f"\n== summary: {passed}/{total} checks passed ==")


if __name__ == "__main__":
    sys.exit(main())
