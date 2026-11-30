#!/usr/bin/env bash
# 端到端冒烟脚本：对运行中的服务依次演示训练、冻结、查询、训练中冻结/解冻。
# 用法: BASE_URL=http://127.0.0.1:8000 scripts/demo.sh
set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
DIM="${FT_INPUT_DIM:-20}"

json_post() { # $1 path, $2 body
  curl -sS -X POST "${BASE_URL}$1" -H 'Content-Type: application/json' -d "$2"
}

BATCH="$(python3 - "$DIM" <<'PY'
import json, random, sys
dim = int(sys.argv[1]); rng = random.Random(42)
print(json.dumps({
    "features": [[rng.uniform(-1, 1) for _ in range(dim)] for _ in range(8)],
    "labels": [rng.randrange(2) for _ in range(8)],
}))
PY
)"

echo "== 1. 当前状态 =="
curl -sS "${BASE_URL}/state" | python3 -m json.tool

echo "== 2. 普通训练一步（特征层+分类层都更新）=="
json_post /train "${BATCH}" | python3 -m json.tool

echo "== 3. 冻结特征层后再训一步（只更新 W2/b2，W1/b1 及其动量不变）=="
json_post /freeze '{"frozen": true}' | python3 -m json.tool
json_post /train "${BATCH}" | python3 -m json.tool

echo "== 4. 计算中先冻结再解冻（compute_delay 模拟慢训练步，冻结立即返回）=="
json_post /freeze '{"frozen": false}' >/dev/null
BODY="$(python3 -c "import json,sys; b=json.loads(sys.argv[1]); b['compute_delay']=0.8; b['wait']=False; print(json.dumps(b))" "${BATCH}")"
JOB_ID="$(json_post /train "${BODY}" | python3 -c "import json,sys;print(json.load(sys.stdin)['job']['job_id'])")"
sleep 0.3
json_post /freeze '{"frozen": true}' | python3 -m json.tool
json_post /freeze '{"frozen": false}' | python3 -m json.tool
echo "等待任务 ${JOB_ID} ..."
sleep 0.8
curl -sS "${BASE_URL}/train/${JOB_ID}" | python3 -m json.tool

echo "== 5. 查看冻结状态 / 权重与动量的形状 =="
curl -sS "${BASE_URL}/freeze" | python3 -m json.tool
curl -sS "${BASE_URL}/weights" | python3 -c "import json,sys; d=json.load(sys.stdin); print({k: (len(v), len(v[0]) if isinstance(v[0], list) else 1) for k,v in d['params'].items()})"
curl -sS "${BASE_URL}/momentum" | python3 -c "import json,sys; d=json.load(sys.stdin); print({k: (len(v), len(v[0]) if isinstance(v[0], list) else 1) for k,v in d['velocities'].items()})"

echo
echo "演示完成。交互式文档: ${BASE_URL}/docs"
