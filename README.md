# 本地微调 API（FastAPI + NumPy 两层分类器）

面向“新产线缺陷样本少”的场景：先**冻结特征层、只调分类层**，样本积累后再解冻联合微调。
服务完全本地运行，仅依赖 FastAPI / Uvicorn / NumPy / Pydantic，提交特征向量和标签即可训练一步。

## 1. 模型与优化器

纯 NumPy 实现的两层分类器（`app/model.py`）：

| 层 | 参数 | 作用 | 可否冻结 |
|---|---|---|---|
| 特征层 layer1 | `W1`, `b1` | 全连接 + ReLU | 可冻结 |
| 分类层 layer2 | `W2`, `b2` | 全连接输出 logits，softmax 交叉熵 | 始终训练 |

- 损失：批次平均 softmax 交叉熵；优化器：带动量的 SGD，更新规则
  `v ← momentum·v + ∇`，`θ ← θ − lr·v`，四个参数张量各有独立动量缓冲。
- 拓扑/超参全部走环境变量：`FT_INPUT_DIM`（默认 20）、`FT_HIDDEN_DIM`（16）、
  `FT_NUM_CLASSES`（2）、`FT_LEARNING_RATE`（0.05）、`FT_MOMENTUM`（0.9）、`FT_SEED`（42）、
  `FT_DATA_DIR`（默认 `/data`）、`FT_CHECKPOINT_NAME`（`checkpoint.npz`）、
  `FT_MAX_JOB_HISTORY`（内存中保留的历史任务数，默认 1000，超限只淘汰已结束的旧任务）。

## 2. 冻结语义（核心规则）

训练一步被拆成“**开算（登记基线）→ 后台计算 → 提交（落检查点）**”三段，
冻结状态用两个量刻画：

- `frozen`：当前是否冻结；
- `freeze_generation`：**冻结代际**，每次“未冻结 → 冻结”翻转时 +1，解冻不增加。

某一步是否更新特征层，在**提交瞬间**判定：

```
update_feature = (开算时未冻结) 且 (提交时代际 == 开算时代际)
```

因此满足题目要求：

1. **开算时已冻结** → 该步只更新分类层；
2. **开算后到提交前发生过冻结**（哪怕随后又解冻）→ 代际已增加，该步仍只更新分类层；
3. 只更新分类层时，`W1/b1` 的权重**和动量缓冲都原样保留**（代码路径上根本不触碰）；
4. 解冻后的新一步恢复更新特征层，并**沿用冻结前积累的动量**；
5. 冻结/解冻只短暂持有状态锁，重活在单工作线程、锁外计算，
   因此**冻结/解冻请求不会等待正在计算的训练步**（实测毫秒级返回）。

## 3. 乐观并发（同版权重两步）

- 每步开算时记录 `base_version`（当前 `weights_version`）。
- 提交时若 `weights_version` 已变化 → 返回 **HTTP 409 冲突**，本步所有计算结果丢弃，
  **已提交的检查点保持不变**；冲突任务可通过 `GET /train/{job_id}` 复查。
- 版本号每次成功提交 +1，连续不回退；基于新版本重新提交即可成功。
- 单工作线程 + 条件变量串行化“提交”临界区，保证检查点与内存状态严格一致。

## 4. 持久化与重启

- 每次成功提交、每次冻结/解冻翻转、每次 reset 都把全部权重、动量、
  `weights_version`、`frozen`、`freeze_generation`、最后一步信息写入单个
  `checkpoint.npz`（`app/storage.py`）。
- 写入采用“同目录临时文件 + `os.replace` 原子改名 + fsync”，崩溃不会留下半文件。
- 重启时自动加载最后提交的状态，从该版本继续；`docker-compose.yml` 用命名卷
  `checkpoint-data` 挂到容器 `/data`，容器重建后检查点仍在。

## 5. HTTP 接口

| 方法/路径 | 说明 |
|---|---|
| `POST /train` | 提交一步训练。body：`features`（`[batch, input_dim]`）、`labels`、可选 `compute_delay`（演示慢步，秒）、`wait`（默认 true 等结果） |
| `GET /train/{job_id}` | 查询任务状态；冲突返回 409 并在 `detail.job` 中给出原因 |
| `GET /state` | 权重版本、冻结标记、冻结代际、进行中任务、队列长度、最后一步 |
| `GET /weights` | 两层全部权重 |
| `GET /momentum` | 四个动量缓冲 |
| `POST /freeze` | body `{"frozen": true/false}`，即时返回，含 `transitioned` 与当前 in-flight 任务 |
| `GET /freeze` | 查询冻结标记 |
| `POST /reset` | 恢复初始权重/零动量/版本 0（演示与测试用，有任务在途时返回 409） |

输入校验：维度不符、标签越界、空批次、特征/标签数量不一致均返回 422 并带中文说明。
交互式 Swagger 文档在 **`/docs`**，OpenAPI Schema 在 `/openapi.json`。

## 6. 启动方式

### Docker Compose（交付方式）

```bash
docker compose up --build -d
# 浏览器打开 http://localhost:8000/docs
docker compose logs -f
docker compose down          # 停止；命名卷中的检查点保留
```

### 本地直接运行（无 Docker 时）

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
FT_DATA_DIR=./data uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 一键演示与自测

```bash
scripts/demo.sh                                   # 手工演示各场景
FT_BASE_URL=http://127.0.0.1:8000 \
  FT_PERSIST_MARKER=/tmp/snap.json \
  python scripts/selftest.py                      # 27 项黑盒断言
# 重启进程后：
FT_BASE_URL=http://127.0.0.1:8000 \
  FT_PERSIST_MARKER=/tmp/snap.json \
  python scripts/restart_check.py                 # 重启持久化比对
pytest tests/ -q                                  # 7 项进程内单元测试
```

## 7. 目录结构

```
app/
  config.py    # 环境变量配置
  model.py     # 两层分类器、前向/反向、动量 SGD、冻结更新路径
  storage.py   # 原子 npz 检查点读写
  state.py     # 线程安全状态机：任务队列、冻结代际、版本冲突、持久化
  main.py      # FastAPI 路由与 Pydantic 校验
tests/         # pytest 单元测试（模型数学 + 状态机）
scripts/       # 黑盒自测、重启比对、演示脚本
docker-compose.yml / Dockerfile / requirements.txt
```

## 8. 实测结果摘要（详见交付说明）

- 单元测试 7/7 通过；黑盒 HTTP 自测 **27/27 通过**；重启持久化 4/4 通过。
- 重点场景“一步训练中先冻结再解冻”：冻结接口 8 ms 内返回（该步计算 0.8 s），
  任务最终 `feature_updated=false`，`W1/b1` 权重与动量逐元素不变，`W2/b2` 正常更新；
  解冻后下一步 `feature_updated=true`，特征层动量在保留值上继续累积。
- 并发：8 个同版本人工并发步 → 1 个提交、7 个 409，版本号连续为 1，检查点未被冲突步覆盖；
  期间连续冻结/解冻往返最大 33.7 ms。
