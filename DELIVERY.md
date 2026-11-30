# 交付说明

## 一、实现要点

### 1. 模块划分

| 文件 | 职责 |
|---|---|
| `app/model.py` | 纯 NumPy 两层分类器（W1/b1 ReLU 特征层 + W2/b2 softmax 分类层）、前向/反向、带动量 SGD；`apply_gradients(update_feature=...)` 一条代码路径保证冻结时完全不触碰特征层权重和动量；`clone()` 生成提交前的隔离候选副本 |
| `app/state.py` | 线程安全状态机：任务队列、单工作线程、冻结代际、权重版本、冲突判定；**训练提交/冻结/reset 全部先在候选状态上落盘、成功后才改内存（write-before-mutate）** |
| `app/storage.py` | 单个 `checkpoint.npz` 原子写（同目录临时文件 + `os.replace` + fsync），`save_arrays` 支持显式快照，重启加载；含 `FT_FAIL_NEXT_SAVES` 故障注入 |
| `app/main.py` | FastAPI 路由、Pydantic 中文校验、409/404/422/500 错误信封（写入失败 500 回显当前仍生效状态） |
| `app/config.py` | 全部环境变量配置与合法性校验（含测试开关 `FT_FAIL_NEXT_SAVES`） |

### 2. “冻结/解冻不等计算中训练步”如何实现

- 训练步拆三段：**开算**（持锁登记 `base_version`、`frozen_at_start`、`freeze_generation_at_start`）
  → 工作线程锁外做 NumPy 重计算（可用 `compute_delay` 人为拉长）→ **提交**（再次持锁）。
- `/freeze` 只在持锁期间做几个赋值（翻转时顺带原子重写检查点），不等待任何计算，实测毫秒级。

### 3. “开算时已冻结，或开算后到提交前冻结过”如何判定

- 引入**冻结代际** `freeze_generation`：仅在“未冻结→冻结”翻转时 +1，解冻不增加。
- 提交瞬间判定：
  `update_feature = (not frozen_at_start) and (freeze_generation_now == freeze_generation_at_start)`
- 为 false 时只对 W2/b2 走动量更新；W1/b1 的参数与速度张量在该步中不被引用，逐元素保持原样。
- 解冻后的新一步正常走特征层更新，速度缓冲沿用冻结前的累计值（单测与黑盒均验证非零且继续累积）。

### 4. 同版权重两步的乐观并发

- 开算登记 `base_version`；提交时若 `weights_version` 已推进 → 抛冲突，任务标记 `conflict`，
  API 返回 **HTTP 409**，模型与检查点零改动；先提交者版本 +1 并落盘。
- 单工作线程串行化所有提交临界区，不存在两个提交同时落盘的窗口。

### 5. 可查询与重启续训

- `GET /weights`、`GET /momentum`、`GET /freeze`、`GET /state`（含 in-flight 任务、队列长度、最后一步）。
- 每次成功提交、每次冻结翻转、每次 reset 都落检查点；重启自动加载最后状态（权重、动量、版本、冻结标记、代际）。
- Docker Compose 用命名卷 `checkpoint-data` 持久化 `/data/checkpoint.npz`。

### 6. 检查点目录暂时不可写：先落盘、后改内存（本轮修复）

**修复前缺陷**：训练提交与冻结切换都是“先改内存、后写检查点”。一旦 `/data`
暂时不可写（`OSError`），任务虽报失败，内存里的权重/动量/版本号/冻结标记却已经变更，
导致：查询显示了从未落盘的“新权重”、`weights_version` 被空推进、同版本排队的下一步被误判
409、冻结报错却实际生效；重启后又回到旧检查点，内存与磁盘长期不一致。

**修复方案（统一 write-before-mutate 事务）**：

| 操作 | 修复后的顺序（`app/state.py`） |
|---|---|
| 训练提交 `_commit` | 冲突校验 → 在 `model.clone()` 隔离副本上套梯度生成候选状态 → `save_arrays` 原子落盘 → **成功后**才替换线上 model、版本号 +1、写 `last_step` |
| 冻结/解冻 `set_frozen` | 先算出候选 `frozen/freeze_generation` 并落盘 → **成功后**才改内存标记与代际；无翻转不触发写入 |
| reset | 先把全新初始模型与零号元数据落盘 → **成功后**才替换线上状态 |

- 写入抛 `OSError` 时候选对象被直接丢弃，线上状态一行未改；`storage.save_arrays`
  在 `os.replace` 前失败，磁盘上正式检查点字节不变，临时文件在 `except` 中清理。
- 工作线程把 `OSError` 单独映射为中文失败原因（任务 `failed`、HTTP 500）；
  `/freeze`、`/reset` 捕获 `OSError` 返回 500 并在 `detail` 回显当前仍生效的状态。
- 失败提交不占用版本号 → 同版本排队步骤在写入恢复后正常提交，409 仍只表示真实的过期版本。
- 在途训练步提交时读取的冻结标记/代际始终是“最近一次成功切换”的值；
  计算在锁外，冻结请求依旧毫秒级受理，写不进去就回 500 且不影响在途计算。
- 无检查点时不触发任何加载，服务沿用内置初始状态（版本 0、未冻结、零动量、`last_step=None`）。
- 新增测试/演示故障注入：环境变量 `FT_FAIL_NEXT_SAVES=N`（`config.py`/`storage.py`）
  与 `CheckpointStore.arm_failed_saves(n)`，让下 N 次写入确定性失败、之后自动恢复；
  生产环境不设置即完全关闭。另新增 `model.clone()` 与 `storage.save_arrays()` 支撑候选快照。

## 二、实测结果

环境：Python 3.11.2 / NumPy 2.4.6 / FastAPI 0.165.0 / Uvicorn 0.55.0 / Pydantic 2.14.4
（本机无 Docker 命令，Dockerfile 与 compose 已做静态结构校验，未实机构建，见余项）。

### 1. 单元测试 `pytest tests/`：15/15 通过

原 8 项（损失下降、冻结步特征层不变、计算中冻结只更头、冲突保留首检查点、冻结不被计算阻塞、
重启恢复、解冻沿用动量、历史有界）全部保持通过；新增 7 项写入失败语义：

1. 训练写入失败：版本/权重/动量/最近一步全部保持上次成功状态，重启后一致，无临时文件残留；
2. 连续失败不烧版本：恢复后同版本下一步直接提交成功（无幻影 409）；
3. 冻结写入失败：`frozen/freeze_generation` 不变，重启后仍是旧值，恢复后冻结可正常持久化；
4. 解冻写入失败：保持冻结与原代际，重启后新步按冻结只更新分类头；
5. 计算中切换失败：在途步按最近一次**成功**切换记录提交（头更新），特征层权重/动量不变；
6. reset 写入失败：线上模型与检查点都不变；
7. 无检查点：提供初始状态，首次成功保存后重启可恢复版本 1。

### 2. 黑盒 HTTP 自测 `scripts/selftest.py`：27/27 通过

重点场景实测数据（一步 `compute_delay=0.8s`，计算开始后先冻结再解冻）：

- 冻结请求 **0.005 s** 内返回（未等 0.8 s 计算），返回体带 `in_flight_job_id` 指向在算任务；
- 任务最终 `status=committed`、`frozen_at_start=false`、`feature_updated=false`；
- W1/b1 权重与动量与开算前**逐元素相等**，W2/b2 权重已更新；
- 解冻后下一步 `feature_updated=true`，W1/b1 权重重新变化，特征层动量在保留的非零缓冲上继续累积。

### 3. 写入失败故障演练 `scripts/fault_drill.py`（FT_FAIL_NEXT_SAVES=4）：23/23 通过

- 无检查点启动即查询：版本 0、未冻结、零动量、`last_step=null`（沿用初始状态）；
- 前两次训练写入失败均回 **HTTP 500 / failed**，期间 `/state`、`/weights`、`/momentum`
  持续返回初始状态，版本始终 0，最近成功记录始终为空；
- 冻结写入失败回 500，错误信封回显 `frozen=false、generation=0`，`GET /freeze` 一致；
- 计算期间发起冻结：**0.001 s** 返回 500，在途任务不受影响；失败预算耗尽（目录“恢复”）后
  该在途步正常提交且 `feature_updated=true`（按最近成功切换=未冻结判定），版本推进到 1；
- 依据版本 1 排队的下一步直接提交成功（base 1 → 2，无 409）；恢复后冻结/解冻往返持久化正常，
  冻结步仍只更新 W2/b2 且特征层权重/动量逐元素不变。

### 4. 真实只读目录演练（chmod 555 /data，不使用注入开关）：8/8 + 恢复 8/8 通过

- 已有一次成功保存（版本 1）后把数据目录改为只读：训练步返回
  `500 ... [Errno 13] Permission denied`，版本仍为 1，权重/动量/最近一步与成功保存完全一致；
- 同版本下一步仍是 500 而非 409（base_version=1）；冻结返回 500 且 `frozen=false/gen=0`；
  目录内无 `.checkpoint-*.tmp` 残留；
- `chmod 755` 恢复后：同版本下一步提交成功（1 → 2）、冻结成功（gen=1）；
  重启进程后版本、冻结标记、代际、权重、动量、最近一步与恢复后快照**逐项一致**，并可再训一步续训。

### 5. 重启持久化 `scripts/restart_check.py`：4/4 通过

杀掉进程、同一 `FT_DATA_DIR` 重启后：权重、动量与重启前快照完全一致，
`weights_version`、`frozen` 延续；重启后再训一步成功，证明可从最后提交状态继续。
数据目录仅保留正式 `checkpoint.npz`，无临时文件残留。

### 6. 其他

- 输入校验：维度不符、标签越界、空批次、特征/标签数量不一致均 422 且带中文说明；未知任务 404。
- `/docs` Swagger UI 与 `/openapi.json` 正常（8 个路径全部注册）。
- `scripts/demo.sh` 端到端演示通过。

## 三、余项与限制

1. **未做 Docker 实机构建**：当前沙箱没有 docker/docker-compose 命令，仅完成 Dockerfile/compose
   静态结构校验；所有黑盒结论用同一套脚本对本机 uvicorn 实测得到（含真实 `chmod 555` 只读目录）。
   交付后请在有 Docker 的环境执行 `docker compose up --build -d` 从 `/docs` 冒烟，并可按需用
   `FT_FAIL_NEXT_SAVES` 在容器内复现写入失败演练，例如：
   `docker compose run --rm -e FT_FAIL_NEXT_SAVES=4 -p 8000:8000 fine-tuning-api`
   （或在 compose 的 `environment` 中临时加入该变量），随后运行 `scripts/fault_drill.py`。
2. 训练设计为**单工作线程串行提交**，刻意保证检查点一致性与冲突语义简单可靠；
   吞吐按“一步一提交”计。修复后每步提交多一次模型 `clone()`（四个小张量的内存复制，
   与一次 NumPy 前向反向同量级、微秒级），换取“写入失败零副作用”；若未来要高并发样本吞吐，
   可引入多版本并行计算+单提交队列，接口无需变化。
3. 任务历史只在内存保留（默认 1000，`FT_MAX_JOB_HISTORY` 可调），重启后历史任务不可查，
   但模型状态与最后一步信息在检查点中完整保留；失败任务的 `error` 字段保留中文失败原因。
4. 当前为单机本地 API、无鉴权；按需求定位为内网/本地微调工具，如需上多用户环境应补认证与配额。
5. 依赖版本在 `requirements.txt` 中用下限+上限区间约束，未锁死到具体补丁版本；
   生产部署建议改用 `pip-compile` 生成完全锁定的锁文件。
6. `FT_FAIL_NEXT_SAVES` 是显式的测试/演示故障注入开关，默认 0（关闭）；生产配置不要设置该变量。
