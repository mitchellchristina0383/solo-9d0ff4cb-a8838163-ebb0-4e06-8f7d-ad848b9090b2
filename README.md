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
  `FT_MAX_JOB_HISTORY`（内存中保留的历史任务数，默认 1000，超限只淘汰已结束的旧任务）、
  `FT_FAIL_NEXT_SAVES`（默认 0，仅测试用：让下 N 次检查点写入失败，见 4.1）。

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

### 4.1 检查点目录暂时不可写时的语义（先落盘、后改内存）

所有改变可持久化状态的操作（训练提交、冻结/解冻翻转、reset）统一遵循
**write-before-mutate**：先在与线上状态隔离的候选副本上生成新状态并原子写入检查点，
**写入成功后才替换内存中的权重、动量、版本、冻结标记/代际与最近一步记录**。
因此当 `/data` 暂时只读或写入抛 `OSError` 时：

- 训练步任务标记为 `failed` 并返回 **HTTP 500**（错误信封说明未生效），但
  `/state`、`/weights`、`/momentum` 查询以及**进程重启后**读到的都仍是
  **最后一次成功保存**的权重、动量、`weights_version` 与最近成功训练记录；
- 失败的提交不会推进版本号，所以依据同一版本排队的下一步在写入恢复后**照常提交成功**，
  不会被误判为 409 冲突（409 只留给真正基于过期版本的步骤）；
- 冻结/解冻写入失败同样返回 500，`frozen` 与 `freeze_generation` 保持上次成功设置；
  在途训练步提交时按**最近一次成功的切换记录**判定可更新的层；
- 计算期间冻结/解冻请求仍被即时受理（重计算在锁外），只是在写入不可用时收到 500；
- 还没有任何检查点时，服务沿用内置初始状态（版本 0、未冻结、零动量、无最近一步）；
- 失败写入产生的临时文件会被清理，数据目录里只保留正式 `checkpoint.npz`。

故障注入开关（仅用于测试/演示，生产不设置）：环境变量
`FT_FAIL_NEXT_SAVES=N` 让进程的下 N 次检查点写入以 `OSError` 失败，N 次后自动恢复，
等价于“目录只读 N 次后恢复可写”；`CheckpointStore.arm_failed_saves(n)` 提供进程内同款开关。
`scripts/fault_drill.py` 用它做全链路黑盒演练。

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
检查点写入失败（如数据目录只读）：训练步返回 500 且任务 `failed`，冻结/解冻与 reset
返回 500 并在 `detail` 中回显当前仍生效的状态；任何失败都不改变内存与磁盘上的已保存状态。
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
# 检查点目录不可写演练（服务以 FT_FAIL_NEXT_SAVES=4 启动，4 次失败后自动恢复）：
FT_BASE_URL=http://127.0.0.1:8000 FT_FAIL_BUDGET=4 \
  FT_PERSIST_MARKER=/tmp/fault-snap.json \
  python scripts/fault_drill.py                   # 23 项写入失败黑盒断言
# 重启进程后：
FT_BASE_URL=http://127.0.0.1:8000 \
  FT_PERSIST_MARKER=/tmp/snap.json \
  python scripts/restart_check.py                 # 重启持久化比对
pytest tests/ -q                                  # 15 项进程内单元测试
```

## 7. 目录结构

```
app/
  config.py    # 环境变量配置（含测试用故障注入开关 FT_FAIL_NEXT_SAVES）
  model.py     # 两层分类器、前向/反向、动量 SGD、冻结更新路径、clone()
  storage.py   # 原子 npz 检查点读写（save_arrays 全量快照、写入失败注入）
  state.py     # 线程安全状态机：任务队列、冻结代际、版本冲突、先落盘后改内存
  main.py      # FastAPI 路由与 Pydantic 校验
tests/         # pytest 单元测试（模型数学 + 状态机 + 写入失败语义，15 项）
scripts/       # 黑盒自测、写入失败演练、重启比对、演示脚本
docker-compose.yml / Dockerfile / requirements.txt
```

## 8. 实测结果摘要（详见交付说明）

- 单元测试 **15/15 通过**（原 8 项 + 写入失败语义 7 项）；黑盒 HTTP 自测 **27/27 通过**；
  写入失败故障演练 **23/23 通过**；重启持久化 4/4 通过；真实只读目录演练 8/8 通过、
  恢复后续训与重启比对 8/8 通过。
- 重点场景“一步训练中先冻结再解冻”：冻结接口毫秒级返回（该步计算 0.8 s），
  任务最终 `feature_updated=false`，`W1/b1` 权重与动量逐元素不变，`W2/b2` 正常更新；
  解冻后下一步 `feature_updated=true`，特征层动量在保留值上继续累积。
- 并发：同版本并发步 → 1 个提交、其余 409，版本号连续，检查点未被冲突步覆盖；
  写入失败的步骤不占版本号，恢复后同版本下一步可直接提交。
- 写入失败：训练/冻结/reset 在目录只读时返回 500 且内存零改动，查询与重启均读到
  最后一次成功保存的权重、动量、版本、冻结状态与最近成功训练记录。
