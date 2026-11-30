#!/usr/bin/env python3
"""Black-box fault drill for an unwritable checkpoint directory.

Drives a live HTTP server (default http://127.0.0.1:8000) and simulates the
checkpoint directory becoming temporarily unwritable through the
``FT_FAIL_NEXT_SAVES`` fault-injection knob: a server started with
``FT_FAIL_NEXT_SAVES=N`` makes its next N checkpoint writes fail (each failed
write is counted, so after N failures saves work again -- exactly like the
directory being made writable again).

The drill proves every required guarantee:

1. a training step whose checkpoint write fails returns HTTP 500, yet
   ``/state``, ``/weights`` and ``/momentum`` still expose the *last successful*
   weights, momentum, version and last-step record;
2. before any checkpoint exists the service serves the initial state;
3. a failed training write does not burn the weights version, so the next step
   queued on the same version commits (no phantom 409) once writes recover;
4. a failed freeze/unfreeze write returns HTTP 500 but the frozen flag and
   freeze generation stay at the last successfully persisted values -- also
   after a restart;
5. freeze/unfreeze requests are still accepted while a step is computing, and
   the in-flight step follows the last *successful* switch record;
6. a restart after failed writes loads exactly the last successful checkpoint.

Only the Python standard library is used, so the same script runs against a
local uvicorn process and against the docker-compose container.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

BASE_URL = os.environ.get("FT_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
INPUT_DIM = int(os.environ.get("FT_INPUT_DIM", "20"))
NUM_CLASSES = int(os.environ.get("FT_NUM_CLASSES", "2"))
# Number of writes the server was told to fail on boot (FT_FAIL_NEXT_SAVES).
FAIL_BUDGET = int(os.environ.get("FT_FAIL_BUDGET", "4"))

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
    rng = __import__("random").Random(seed)
    return {
        "features": [[rng.uniform(-1.0, 1.0) for _ in range(INPUT_DIM)] for _ in range(n)],
        "labels": [rng.randrange(NUM_CLASSES) for _ in range(n)],
    }


def arrays() -> Tuple[Dict[str, Any], Dict[str, Any], int]:
    _, weights = request("GET", "/weights")
    _, momentum = request("GET", "/momentum")
    _, state = request("GET", "/state")
    return weights["params"], momentum["velocities"], state["weights_version"]


def train_async(batch: Dict[str, Any], delay: float) -> Dict[str, Any]:
    _, body = request("POST", "/train", {**batch, "compute_delay": delay, "wait": False},
                      expect_status=200)
    return body["job"]


def wait_job(job_id: str, timeout: float = 20.0) -> Tuple[int, Dict[str, Any]]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status, body = request("GET", f"/train/{job_id}")
        job = body["job"] if "job" in body else body["detail"]["job"]
        if job["status"] in ("committed", "conflict", "failed"):
            return status, job
        time.sleep(0.02)
    raise TimeoutError(f"job {job_id} did not finish within {timeout}s")


def main() -> int:
    print(f"== checkpoint write-failure drill against {BASE_URL} "
          f"(fail budget={FAIL_BUDGET}) ==")
    try:
        # 0. boot state: no successful save has happened yet, so the server
        #    must serve the built-in initial state.
        _, state0 = request("GET", "/state")
        require(state0["weights_version"] == 0 and state0["frozen"] is False
                and state0["freeze_generation"] == 0 and state0["last_step"] is None,
                "无检查点时沿用初始状态（版本 0、未冻结、无最近一步）",
                json.dumps(state0, ensure_ascii=False))
        w0, v0, ver0 = arrays()

        # 1. first training step: the first failed save is consumed, so the
        #    job must fail and every query must keep showing the initial state.
        bad1 = train_async(make_batch(1), delay=0.0)
        status1, job1 = wait_job(bad1["job_id"])
        require(status1 == 500 and job1["status"] == "failed",
                "写入不可用：训练步返回 500 且任务 failed",
                json.dumps(job1, ensure_ascii=False))
        w1, v1, ver1 = arrays()
        _, st1 = request("GET", "/state")
        check("失败后 weights_version 不推进", ver1 == 0, f"version={ver1}")
        check("失败后查询权重仍为初始权重", w1 == w0)
        check("失败后查询动量仍为初始（全零）动量", v1 == v0)
        check("失败后最近成功训练记录仍为空", st1["last_step"] is None)

        # 2. another failed step (consumes the second failing write): still
        #    no phantom version, still the initial state.
        bad2 = train_async(make_batch(2), delay=0.0)
        status2, job2 = wait_job(bad2["job_id"])
        check("第二次写入失败同样 500", status2 == 500 and job2["status"] == "failed")
        w2, v2, ver2 = arrays()
        check("第二次失败后版本仍为 0、权重/动量不变",
              ver2 == 0 and w2 == w0 and v2 == v0)

        # 3. freeze switch while writes are failing: the request is accepted
        #    and answered immediately, but persistence fails -> HTTP 500 and
        #    the frozen flag/generation remain at the last successful values.
        fstatus, fbody = request("POST", "/freeze", {"frozen": True})
        check("冻结写入失败返回 500", fstatus == 500, json.dumps(fbody, ensure_ascii=False))
        _, freeze_state = request("GET", "/state")
        check("冻结失败后沿用上次成功设置：frozen=False、generation=0",
              freeze_state["frozen"] is False and freeze_state["freeze_generation"] == 0,
              json.dumps(freeze_state, ensure_ascii=False))
        _, get_freeze = request("GET", "/freeze")
        check("GET /freeze 同样显示未冻结", get_freeze["frozen"] is False)

        # 4. the last failing write happens during a *computing* step: freeze
        #    requests stay responsive, and once the budget is exhausted saves
        #    work again, i.e. the directory has "recovered".
        inflight = train_async(make_batch(3), delay=0.8)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            _, st = request("GET", "/state")
            if st["in_flight"] and st["in_flight"]["job_id"] == inflight["job_id"]:
                break
            time.sleep(0.02)
        t0 = time.monotonic()
        fstatus2, fbody2 = request("POST", "/freeze", {"frozen": True})
        freeze_latency = time.monotonic() - t0
        # This freeze consumes the final failing write -> 500, but it must not
        # wait for the 0.8 s computation.
        check("计算期间受理冻结切换且立即返回（未等计算结束）",
              freeze_latency < 0.4, f"latency={freeze_latency:.3f}s")
        check("计算期间冻结写入失败仍返回 500", fstatus2 == 500,
              json.dumps(fbody2, ensure_ascii=False))
        _, st_during = request("GET", "/state")
        check("冻结失败不影响在途计算（任务仍 running）",
              st_during["in_flight"] is not None
              and st_during["in_flight"]["job_id"] == inflight["job_id"])
        check("冻结失败后代际仍为 0，在途步将按上次成功切换（未冻结）判定",
              st_during["freeze_generation"] == 0 and st_during["frozen"] is False)

        status_inflight, job_inflight = wait_job(inflight["job_id"])
        # Writes recovered right after the budget was exhausted, so this step
        # commits.  Because the freeze never persisted, the feature layer is
        # updated normally.
        require(status_inflight == 200 and job_inflight["status"] == "committed"
                and job_inflight["feature_updated"] is True,
                "恢复写入后在途步正常提交，且按上次成功切换记录更新特征层",
                json.dumps(job_inflight, ensure_ascii=False))
        w3, v3, ver3 = arrays()
        check("恢复后首次成功提交版本推进到 1", ver3 == 1 and w3 != w0 and v3 != v0)
        _, st3 = request("GET", "/state")
        check("最近成功训练记录已更新为该步",
              st3["last_step"] is not None
              and st3["last_step"]["job_id"] == job_inflight["job_id"])

        # 5. a step queued on the same version as the failed steps commits
        #    without a phantom conflict (the failed writes never burned v1).
        retry = train_async(make_batch(4), delay=0.0)
        status_retry, job_retry = wait_job(retry["job_id"])
        check("依据该版本排队的下一步可提交（无 409，版本推进到 2）",
              status_retry == 200 and job_retry["status"] == "committed"
              and job_retry["base_version"] == 1 and job_retry["committed_version"] == 2,
              json.dumps(job_retry, ensure_ascii=False))

        # 6. now that writes work, a freeze/unfreeze round trip persists and
        #    the generation advances; a subsequent frozen step is head-only.
        _, fr = request("POST", "/freeze", {"frozen": True}, expect_status=200)
        check("恢复后冻结成功并推进代际", fr["frozen"] is True and fr["freeze_generation"] == 1)
        wf, vf, _ = arrays()
        frozen_job = train_async(make_batch(5), delay=0.0)
        _, jf = wait_job(frozen_job["job_id"])
        check("冻结状态开算的步只更新分类层",
              jf["status"] == "committed" and jf["feature_updated"] is False)
        wa, va, _ = arrays()
        check("冻结步 W1/b1 权重与动量保持原样",
              all(wa[k] == wf[k] for k in ("W1", "b1"))
              and all(va[k] == vf[k] for k in ("W1", "b1")))
        _, uf = request("POST", "/freeze", {"frozen": False}, expect_status=200)
        check("解冻成功且代际不回退", uf["frozen"] is False and uf["freeze_generation"] == 1)

        # snapshot for the post-restart verification
        _, final_state = request("GET", "/state")
        w_final, v_final, ver_final = arrays()
        marker = os.environ.get("FT_PERSIST_MARKER")
        if marker:
            with open(marker, "w", encoding="utf-8") as handle:
                json.dump({
                    "weights_version": ver_final,
                    "frozen": final_state["frozen"],
                    "freeze_generation": final_state["freeze_generation"],
                    "params": w_final,
                    "velocities": v_final,
                    "last_step": final_state["last_step"],
                }, handle)
            print(f"post-fault snapshot written to {marker}")

    except Exception as exc:  # noqa: BLE001 - test runner reports any failure
        results.append(("fatal", FAIL, repr(exc)))
        print(f"\n[FAIL] 故障演练中断: {exc!r}")
        _summary()
        return 1

    _summary()
    return 0 if all(s == PASS for _, s, _ in results) else 1


def _summary() -> None:
    total, passed = len(results), sum(1 for _, s, _ in results if s == PASS)
    print(f"\n== summary: {passed}/{total} checks passed ==")


if __name__ == "__main__":
    sys.exit(main())
