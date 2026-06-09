# GEAK 架构与代码导览(新手中文版)

一页看懂 **GEAK 是什么、一次运行端到端怎么流转、每个模块各管什么**。先读这篇,
再去看文末的深挖文档。英文版见
[geak_architecture_for_newcomers.md](geak_architecture_for_newcomers.md)。

> GEAK 是一个 **agent 驱动的 GPU kernel 优化框架**。你给它「仓库 + kernel + 目标
> 指标」,它会自动发现/生成测试 harness、测出基线,然后跑一个 LLM 引导的闭环
> (**profile → 优化 → 验证**),产出**可复现、带真实正确性与基准结果**的补丁。
> 支持 **HIP / Triton / FlyDSL**。

---

## 1. 全景:三阶段

每次运行都有三个阶段。同一套 **preprocess** 与 **finalize** 包裹两种不同的
**optimize** 策略(标准轮次循环 vs AVO 进化)。

```mermaid
flowchart LR
    U[用户: 仓库 + 任务 + 指标] --> PP[1 预处理: harness + 基线 + profile -> COMMANDMENT.md]
    PP --> OPT[2 优化: 改 kernel -> save_and_test -> 验证 -> 留最优]
    OPT --> FIN[3 收尾: 应用最优补丁 -> final_report.json]
```

**两种运行模式,同一套脚手架:**

| 模式 | CLI | 优化策略 | 适用 |
|------|-----|----------|------|
| **标准** | `geak` | **轮次循环**:规划 → N 个并行 worker → 评最优 → 下一轮(`max_rounds`) | 多数 kernel;并行探索 |
| **AVO** | `geak-avo` | **单血缘持续进化**:逐步变异、commit gate、反停滞 supervisor,可跑数小时/数天 | 长周期、增量爬坡 |

---

## 2. 核心产物(理解这些=理解大半代码)

这些文件都在运行目录 `optimization_logs/<kernel>_<时间戳>/` 下,是各组件共享的状态。

| 产物 | 由谁写 | 含义 |
|------|--------|------|
| **`COMMANDMENT.md`** | 预处理 | **唯一事实来源**:如何 SETUP / 测 CORRECTNESS / 跑 BENCHMARK / PROFILE。后续每步都**逐字执行**它的各段。 |
| **harness**(`*_harness.py`) | 预处理(发现/生成/合成) | 暴露 `--correctness`/`--benchmark`/`--profile`/`--full-benchmark` 的可运行契约。 |
| **`baseline_metrics.json`** + **`benchmark_baseline.txt`** | 预处理(`collect_baseline`) | 未修改 kernel 的延迟(`median_ms`)——每个加速比的分母。 |
| **`profile.json`** | 预处理(`collect_profile`) | 硬件瓶颈分析(带宽/占用/bank conflict 等)。 |
| **`patch_*.patch`** + **`patch_*_test.txt`** | 优化(`save_and_test`) | 一个候选 diff 及其测试输出。 |
| **`best_results.json`** | 选择步骤 | 该轮/该 worker 选出的最优补丁 + 验证加速比。 |
| **`round_N_evaluation.json`** | 后处理 | 该轮的验证后每-shape 几何平均加速比。 |
| **`.optimization_strategies.md`** | `strategy_manager` 工具 | agent 的运行计划:试过/失败/成功的策略。 |
| **`final_report.json`** | 收尾 | 整次运行的最终获胜结果。 |
| **(AVO) `avo_repo/` + `avo-v{N}` 标签** | AVO 血缘 | 持有已提交进化血缘的隔离克隆。 |

### 数据流:谁读/写每个产物

```mermaid
flowchart TB
    subgraph PRE[预处理]
        PPV3[preprocess_v3 编排器]
        CB[collect_baseline]
        CP[collect_profile]
    end
    PPV3 -->|写| CMD[(COMMANDMENT.md)]
    PPV3 -->|写| HARN[(harness .py)]
    CB -->|写| BM[(baseline_metrics.json + benchmark_baseline.txt)]
    CP -->|写| PROF[(profile.json)]

    subgraph OPT[优化]
        AG[OptimizationAgent]
        SAT[save_and_test 工具]
        SEL[选择 + rewrite_best_results]
        EVAL[postprocess 评估]
    end
    CMD -->|读| SAT
    BM -->|读| SAT
    AG --> SAT
    SAT -->|写| PATCH[(patch_N.patch + patch_N_test.txt)]
    PATCH --> SEL
    BM -->|读| SEL
    SEL -->|写| BR[(best_results.json)]
    BR --> EVAL
    CMD -->|读| EVAL
    EVAL -->|写| RND[(round_N_evaluation.json)]
    AG <-->|读/写| STRAT[(.optimization_strategies.md)]

    subgraph FINF[收尾]
        FIN[finalize]
    end
    BR --> FIN
    RND --> FIN
    FIN -->|写| REP[(final_report.json)]

    subgraph AVOX[仅 AVO]
        LIN[lineage_store + commit gate]
    end
    BR -->|读已验证| LIN
    BM -->|读| LIN
    LIN -->|打标签| TAGS[(avo_repo 里的 avo-v N 提交/标签)]
```

> 调试小贴士:GEAK 的大量 bug 本质是「**某模块读了某产物的错误字段**」。排查时先问
> **哪个产物为空/错了、是哪个模块写的**——这张图把答案映射到代码。

---

## 3. 代码地图(`src/minisweagent/`)

GEAK 建立在 **mini-SWE-agent**(基础 agent 循环 + 执行环境)之上。顶层包:

| 包 | 内容 | 入口文件 |
|----|------|----------|
| `run/` | **入口与编排** | `run/mini.py`(`geak`) |
| `run/avo/` | **AVO** 持续进化引擎(`geak-avo`) | `run/avo/controller.py` |
| `run/preprocess_v3/` | **v3 预处理**——LLM 编排 harness/baseline/profile/COMMANDMENT | `run/preprocess_v3/orchestrator.py` |
| `run/preprocess/` | 预处理积木(baseline、commandment、harness 工具、解析) | `run/preprocess/baseline.py` |
| `run/postprocess/` | 评估 + 收尾(preflight、跑 correctness/benchmark/profile、选最优) | `run/postprocess/evaluation.py` |
| `run/planner/`、`run/dispatcher/`、`run/dispatch.py` | 任务规划 + 并行 worker 派发(轮次循环) | `run/dispatch.py` |
| `agents/` | **agent 类**(LLM 循环封装) | `agents/default.py`、`agents/optimization_agent.py` |
| `tools/` | **原生 agent 工具**(LLM 可调用) | `tools/save_and_test.py`、`tools/strategy_manager.py` |
| `models/` | **LLM 后端** + 模型选择 | `models/__init__.py`(`get_model`) |
| `kernel_languages/` | 各语言包(Triton/HIP/FlyDSL):prompt、COMMANDMENT 模板、contract | `kernel_languages/contract.py` |
| `subagents/`(仓库根) | 专家子 agent 定义(`SUBAGENT.yaml`/`SYSTEM_PROMPT.md`) | `subagents/<name>/` |
| `skills/`(仓库根) | 注入 prompt 的领域知识包(`SKILL.md`) | `skills/<name>/` |
| `memory/` | 会话内 notebook + 跨会话知识库 | `memory/working_notebook.py` |
| `environments/` | 执行环境(local、docker、bubblewrap) | `environments/__init__.py` |
| `config/` | YAML 配置(`geak.yaml`、`geak_avo.yaml`、策略模板) | `config/geak.yaml` |
| `pipeline_workers/` | 可复用的预处理/翻译/记忆 worker | `pipeline_workers/` |

**横切基础设施**(各阶段通用):

| 模块 | 职责 |
|------|------|
| `run/budget.py` | `RunBudget`/`BudgetSpec`——**墙钟上限** + 软/硬停止看门狗(`--mode quick/full`)。 |
| `run/state.py` | `PreprocessState`、`ProcessRegistry`(杀子进程组)、软/硬停止处理器。 |
| `tools/tools_runtime.py` | `ToolRuntime`——组装 agent 可调用的工具表。 |
| `run/utils/`、`run/compose.py` | 辅助(worktree、gitignore 引导、prompt 组合)。 |

---

## 4. 流程 A — 标准 `geak`(轮次循环)

```mermaid
sequenceDiagram
    participant CLI as geak (run/mini.py)
    participant PP as preprocess_v3
    participant UP as run/unified.py
    participant PL as 规划器 + 派发器
    participant W as N 个并行 worker (OptimizationAgent)
    participant EV as postprocess 评估

    CLI->>PP: 预处理(一次)
    PP-->>CLI: COMMANDMENT.md、基线、profile
    CLI->>UP: run_pipeline(mode=mixed)
    UP->>EV: preflight COMMANDMENT(冒烟测试)
    loop 每轮 (max_rounds)
        UP->>PL: 规划策略 -> 任务文件
        PL->>W: 派发任务(隔离 git worktree)
        W->>W: 改 kernel -> save_and_test -> 选最优
        W-->>UP: 补丁 + best_results.json
        UP->>EV: 验证该轮最优(每-shape 几何平均)
        EV-->>UP: round_N_evaluation.json(把最优带入下一轮)
    end
    UP-->>CLI: final_report.json
    CLI->>CLI: 应用最优补丁 + 清理
```

要点:**预处理一次,然后并行探索**;每个 worker 隔离在自己的 git worktree;只有
**验证过的**加速才会带入下一轮。

---

## 5. 流程 B — `geak-avo`(持续进化)

```mermaid
flowchart TB
    S[seed v0 = 基线] --> L{预算还有?}
    L -- 无 --> FIN[收尾 -> final_report.json]
    L -- 有 --> STEP

    subgraph STEP[一个变异步骤]
        direction TB
        A[worktree 重置到当前最优] --> B[在临时 worktree 跑 OptimizationAgent]
        B --> C[save_and_test: 正确性 + 基准]
        C --> D[选最优补丁 -> best_results.json]
        D --> E[对基线验证加速比]
    end

    STEP --> G{commit gate:<br/>正确 且 比当前最优快?}
    G -- 是 --> CMT[提交 avo-v N+1, 推进最优]
    G -- 否 --> SUP
    CMT --> SUP[停滞检测 + supervisor]
    SUP -->|NUDGE / REDIRECT / ESCALATE| L
```

AVO 专属文件(`run/avo/`):

| 文件 | 职责 |
|------|------|
| `controller.py` | 外层循环 + `geak-avo` CLI。不会因为 agent 停了就停;只有墙钟预算能停它。 |
| `variation_step.py` | 跑单步:临时 worktree、agent 环境(`GEAK_WORK_DIR`/`GEAK_REPO_ROOT`/GPU)、补丁捕获。 |
| `lineage_store.py` | `avo-v{N}` 血缘 + **commit gate**(正确 且 ≥ best×(1−ε));从基线 seed v0。 |
| `stagnation.py` | 确定性**反停滞检测** → NUDGE/REDIRECT/ESCALATE 信号。 |
| `supervisor.py` | LLM **重规划器**(读血缘/策略状态 → JSON 指令);失败时回退到确定性 taxonomy。 |

---

## 6. 术语表(动词与关键概念)

- **COMMANDMENT** —— 运行契约(SETUP/CORRECTNESS/BENCHMARK/PROFILE)。预处理产出,其它地方逐字执行。
- **Harness** —— 暴露 4 种模式的可运行测试文件。来源:用户给(`--test-command`)、发现、生成(`harness-generator` 子 agent)、或从无 flag 复合命令(`correctness.sh && perf.sh`)**合成**。
- **Baseline** —— 未修改 kernel 的测量延迟(`median_ms`);加速比分母。
- **Commit gate**(AVO) —— 只有**正确**且超过当前最优(含 epsilon)的候选才进血缘。
- **Budget** —— 绝对墙钟上限(`--mode quick/full`、`--total-budget-s`);硬杀看门狗强制执行。
- **Subagents** —— 有独立系统提示的专家(如 `harness-generator`、`avo-supervisor`),定义在 `subagents/`。
- **Skills** —— 注入 prompt 的领域知识包(`skills/<name>/SKILL.md`),按语言/任务选择。
- **`strategy_manager`** —— agent 调用的工具,把计划(试过/失败/成功)记到 `.optimization_strategies.md`。
- **RAG / Memory** —— 可选的 GPU 知识检索 + 跨会话经验复用(用 `GEAK_*` 环境变量开关)。

---

## 7. 新手阅读路径(推荐顺序)

1. **跑一个 example**(README → *Runnable examples*,如 `examples/knn`),然后翻 `optimization_logs/<run>/` 目录,把每个产物对到 §2。
2. **`run/mini.py`** —— `geak` 入口:配置分层、预算、调用预处理、`run_pipeline`、收尾。
3. **`run/preprocess_v3/orchestrator.py`** + **`run/preprocess_v3/tools.py`** —— COMMANDMENT/baseline/profile 怎么产出。
4. **`tools/save_and_test.py`** —— 候选怎么被测试、补丁怎么捕获(内层循环核心)。
5. **`run/postprocess/evaluation.py`** —— preflight + 验证打分 + 选最优补丁。
6. 长周期进化:**`run/avo/controller.py`** → `variation_step.py` → `lineage_store.py`。

---

## 8. 如何扩展 GEAK

| 目标 | 改动点 |
|------|--------|
| 新增 kernel 语言 | `kernel_languages/<lang>/`(prompt、`commandment.j2`、contract)+ `skills/<lang>/` 包 |
| 新增专家子 agent | `subagents/<name>/SUBAGENT.yaml`(+ `SYSTEM_PROMPT.md`);由 registry 发现 |
| 新增 LLM 后端 | `models/<backend>.py` + 在 `models/__init__._MODEL_CLASS_MAPPING` 注册 |
| 新增 agent 工具 | `tools/<tool>.py` + 接入 `tools/tools_runtime.ToolRuntime` |
| 调预算/预设 | `config/geak.yaml`(`run.budgets`)与 `config/geak_avo.yaml` |

---

## 9. 深挖文档

- [AVO 设计](avo_design.md) —— 最小侵入的进化层
- [AVO 控制流](avo_control_flow_design.md) —— 两级循环、每步生命周期、commit gate
- [AVO supervisor](avo_supervisor_design.md) —— 两层反停滞模型
- [AVO 记忆](avo_memory_design.md) —— 三层有界跨步记忆
- [AVO 评估](avo_evaluation_design.md) —— 验证打分、profiling、成本守卫
- [AVO 使用说明](../../src/minisweagent/run/avo/README.md) —— 运行 `geak-avo`
- [系统/实例 prompt](prompts.md) · [MCP 工具](mcp-tools.md) · [子 agent 指南](../subagent_guide.md)
- [快速开始](../quick_start.md) · [配置](../configuration.md) · [模型配置](../model_config.md)
```
