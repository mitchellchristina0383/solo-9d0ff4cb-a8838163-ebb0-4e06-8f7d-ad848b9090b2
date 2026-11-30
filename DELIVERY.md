# 交付说明

## 一、实现要点

### 1. 模块划分

| 文件 | 职责 |
|---|---|
| `app/model.py` | 纯 NumPy 两层分类器（W1/b1 ReLU 特征层 + W2/b2 softmax 分类层）、前向/反向、带动量 SGD；`apply_gradients(update_feature=...)` 一条代码路径保证冻结时完全不触碰特征层权重和动量 |
| `app/state.py` | 线程安全状态机：任务队列、单工作线程、冻结代际、权重版本、冲突判定、检查点落盘 |
| `app/storage.py` | 单个 `checkpoint.npz` 原子写（同目录临时文件 + `os.replace` + fsync），重启加载 |
| `app/main.py` | FastAPI 路由、Pydantic 中文校验、409/404/422 错误信封 |
| `app/config.py` | 全部环境变量配置与合法性校验 |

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

## 二、实测结果

环境：Python 3.11.2 / NumPy 2.4.6 / FastAPI 0.165.0 / Uvicorn 0.55.0 / Pydantic 2.14.4（本机无 Docker，
Dockerfile 与 compose 已做静态校验，未实机构建，见余项）。

### 1. 单元测试 `pytest tests/`：8/8 通过

含：重复批次损失下降、冻结步特征层权重/动量逐元素不变、计算中冻结只更分类头、
冲突保留首检查点、冻结接口不被计算阻塞、重启恢复（含冻结标记与代际）、解冻后沿用动量、历史任务有界淘汰。

### 2. 黑盒 HTTP 自测 `scripts/selftest.py`：27/27 通过

重点场景实测数据（一步 `compute_delay=0.8s`，计算开始后先冻结再解冻）：

- 冻结请求耗时 **0.008 s** 返回（未等 0.8 s 计算），返回体带 `in_flight_job_id` 指向在算任务；
- 任务最终 `status=committed`、`frozen_at_start=false`、`feature_updated=false`；
- W1/b1 权重与动量与开算前**逐元素相等**，W2/b2 权重已更新；
- 解冻后下一步 `feature_updated=true`，W1/b1 权重重新变化，特征层动量在保留的非零缓冲上继续累积。

### 3. 并发压力 `scripts/stress.py`：通过

8 个线程基于同一版本同时开算 → **1 个提交（版本 1）+ 7 个 HTTP 409 冲突，0 错误**，
版本号连续无空洞；期间 6 轮冻结/解冻翻转，单轮最大往返 **33.7 ms**。

### 4. 重启持久化 `scripts/restart_check.py`：4/4 通过

杀掉进程、同一 `FT_DATA_DIR` 重启后：权重、动量与重启前快照完全一致，
`weights_version=2`、`frozen=true` 延续；重启后再训一步成功（`base_version=2 → committed_version=3`），
证明可从最后提交状态继续。数据目录仅保留正式 `checkpoint.npz`，无临时文件残留。

### 5. 其他

- 输入校验：维度不符、标签越界、空批次、特征/标签数量不一致均 422 且带中文说明；未知任务 404。
- `/docs` Swagger UI 与 `/openapi.json` 正常（8 个路径全部注册）。
- `scripts/demo.sh` 端到端演示通过。

## 三、余项与限制

1. **未做 Docker 实机构建**：当前沙箱没有 docker/docker-compose 命令，仅完成 Dockerfile/compose 静态校验；
   交付后请在有 Docker 的环境执行 `docker compose up --build` 做一次冒烟（compose 已配健康检查与命名卷）。
2. 训练设计为**单工作线程串行提交**，刻意保证检查点一致性与冲突语义简单可靠；
   吞吐按“一步一提交”计，若未来要高并发样本吞吐，可引入多版本并行计算+单提交队列，接口无需变化。
3. 任务历史只在内存保留（默认 1000，`FT_MAX_JOB_HISTORY` 可调），重启后历史任务不可查，
   但模型状态与最后一步信息在检查点中完整保留。
4. 当前为单机本地 API、无鉴权；按需求定位为内网/本地微调工具，如需上多用户环境应补认证与配额。
5. 依赖版本在 `requirements.txt` 中用下限+上限区间约束，未锁死到具体补丁版本；
   生产部署建议改用 `pip-compile` 生成完全锁定的锁文件。
