#!/usr/bin/env python3
"""Post-restart persistence check.

Reads the snapshot written by ``selftest.py`` (``FT_PERSIST_MARKER``) and
verifies that a freshly restarted server exposes exactly the last committed
weights, momentum buffers, weights version and frozen flag.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request

BASE_URL = os.environ.get("FT_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
MARKER = os.environ["FT_PERSIST_MARKER"]


def get_json(path: str):
    with urllib.request.urlopen(urllib.request.Request(BASE_URL + path), timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    with open(MARKER, encoding="utf-8") as handle:
        expected = json.load(handle)

    state = get_json("/state")
    weights = get_json("/weights")
    momentum = get_json("/momentum")

    failures = []
    if state["weights_version"] != expected["weights_version"]:
        failures.append(f"weights_version {state['weights_version']} != {expected['weights_version']}")
    if state["frozen"] != expected["frozen"]:
        failures.append(f"frozen {state['frozen']} != {expected['frozen']}")
    if weights["params"] != expected["params"]:
        failures.append("weights do not match the pre-restart checkpoint")
    if momentum["velocities"] != expected["velocities"]:
        failures.append("momentum buffers do not match the pre-restart checkpoint")

    if failures:
        for item in failures:
            print(f"[FAIL] {item}")
        print("\nrestart persistence check FAILED")
        return 1

    print("[PASS] 重启后权重与检查点完全一致")
    print("[PASS] 重启后动量缓冲与检查点完全一致")
    print(f"[PASS] 重启后 weights_version={state['weights_version']} 延续")
    print(f"[PASS] 重启后 frozen={state['frozen']} 延续")
    print("\nrestart persistence check PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
