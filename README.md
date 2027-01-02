# RepoSage

> 面向代码仓库与技术文档排障的 **Agentic RAG** 后端与全栈演示系统（FastAPI + 原生 Function Calling / 3 节点 LangGraph + Qdrant/BM25/BGE-Rerank 混合检索 + 后置行号真实性审计 + 28 题 4 组消融评测）。

内置目标分析仓库为 [`encode/httpx`](https://github.com/encode/httpx)（源码 + 官方 `docs/`），同时支持通过 `TARGET_REPO_PATH` 指向任意本地 Python / Markdown 仓库。

---

## 核心特性

- **双引擎可切换编排（教学对比 + 生产落地）**：
  - **原生引擎**（`backend/app/agent/raw_loop.py`）：不依赖框架，手写 `AsyncOpenAI` 流式 `delta.tool_calls` 分片聚合、`reasoning_content` / `tool_call_id` 严格配对与 `max_steps` 无工具熔断收尾。
  - **LangGraph 引擎**（`backend/app/agent/graph.py`，默认）：极简 3 节点状态机 `agent ↔ tools → citation_audit`，结合 `AsyncSqliteSaver` 按 `session_id` 持久化多轮状态。
- **结构化混合检索（RAG）**：
  - `chunker.py`：Markdown 跟踪围栏代码块并按 `#/##/###` 保留面包屑上下文（不劈断代码块）；Python 使用 `ast` 提取函数、模块常量与类，对 `>80` 行大类拆出概览块与带 `# class ClassName(...):` 上下文签名的独立方法块。
  - `tokenizer.py`：代码标识符（驼峰/下划线拆分）+ 中文单字/Bigram 混合分词器。
  - `retriever.py`：支持 `vector_only` 与 `hybrid_rerank`（`asyncio.gather` 并行召回 Qdrant Top-20 + BM25 Top-20 → RRF 融合 → SiliconFlow `BAAI/bge-reranker-v2-m3` 全量精排 + 单文件最多 2 条多样性筛选 + 超时自动降级 RRF），输出区分 `[Context]` 前缀与真实源码逐行行号。
- **安全沙箱与后置引用审计**：
  - `sandbox.py` 强制 `.resolve()` + `.is_relative_to(root)` 拦截目录穿越与绝对路径越权；`read_file_lines` 单次硬限 120 行；`execute_tool` 异步分流与超时熔断。
  - `citation.py` 在流结束后置核验模型回答中的所有 `file:line[-end]` 引用（含全局唯一裸文件名消歧），附带最多 5 行真实代码片段 `snippet`，通过 `citation_audit` SSE 事件推至前端角标预览（零 TTFT 拖累）。
- **工程防刷与流式稳定性**：
  - 基于内存滑动窗口的每小时单 IP 限流（429）+ 基于 SQLite `traces` 表统计当日 UTC Token 的重启持久化日预算熔断（429）。
  - 同源单页 Web UI（`backend/static/index.html`），支持工具调用轨迹卡片、Markdown 渲染、点击引用角标查看源码与客户端断连实时停止生成。

---

## 系统架构

```mermaid
flowchart TD
    UI["单页 Web UI (backend/static/index.html)"] -->|"同源 POST /api/v1/chat/stream (SSE)"| GW["FastAPI 网关 (IP 限流 / 日 Token 熔断 / 断连中止)"]
    GW -->|"engine=langgraph (默认)\n或 engine=raw"| AG["Agent 编排层 (agent ↔ tools → citation_audit)"]
    AG <-->|"会话 / Trace (SQLite WAL) + Checkpointer"| DB[("data/reposage.db & langgraph_checkpoints.db")]
    AG -->|"进程内直接调用 (消除跨进程文件锁)"| TL["只读沙箱工具集 (app/tools/)"]
    TL --> T1["search_docs (Qdrant + BM25 + RRF + Rerank)"]
    TL --> T2["grep_code (正则搜索)"]
    TL --> T3["read_file_lines (120 行分页)"]
    TL --> T4["list_dir (目录浏览)"]
    T1 --> QD[("单实例本地 Qdrant (data/qdrant_data)")]
    T1 --> BM[("BM25 JSON 语料 (data/bm25_corpus.json)")]
    AG -->|"流末尾后置核验"| AU["citation_audit 事件 (真伪行号 + 5 行真实源码)"]
    MCP["scratch/mcp_server_demo.py (独立 stdio FastMCP)"] -.->|"复用只读代码工具 (无 Qdrant 锁)"| TL
```

### 关键架构取舍（防锁与性能）

1. **进程内工具直连 vs 跨进程 MCP**：本地文件型 `Qdrant`（`portalocker`）同一时间仅允许单进程写入/锁定。主链路采用进程内单例 `AsyncQdrantClient`（由 `FastAPI lifespan` 退出时调用 `close_retriever()` 统一释放），同时提供独立的 [`scratch/mcp_server_demo.py`](scratch/mcp_server_demo.py) 演示基于官方 `mcp` SDK 暴露无锁的只读代码工具。
2. **SQLite WAL 与预算账本持久化**：`init_db()` 启用 `PRAGMA journal_mode=WAL;` 提升并发读写表现；每日 Token 预算直接聚合 SQLite `traces` 表当日记录，服务重启后依然准确熔断。

---

## 28 题 4 组消融对照评测与调优复盘

在 [`eval/dataset.jsonl`](eval/dataset.jsonl) 的 28 道人工核实题目（涵盖 `doc_concept`、`code_symbol`、`error_troubleshoot`、`cross_file_chain` 与 `out_of_repo` 五大场景）上，使用 `deepseek-flash` + `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3` 跑通 4 组对照实验（详细分项与案例见 [`eval/REPORT.md`](eval/REPORT.md)）。

### Round 2（优化后）总体指标总表

| Mode | File Hit Rate | Keypoint Accuracy | Out-of-Repo Refusal | Citation Hallucination | Avg Latency (ms) | Avg Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `vector_only` | 100.0% | 92.2% | 100.0% | **0.0%** (0/279) | 3729.5 | 2832 |
| `hybrid_rerank` | 100.0% | 90.7% | 100.0% | **0.0%** (0/321) | 5372.1 | 3481 |
| `agent_grep_only` | 100.0% | **100.0%** | **100.0%** | **0.0%** (0/480) | 7441.3 | 18605 |
| `agent_hybrid_full` | 100.0% | **100.0%** | **100.0%** | **0.0%** (0/454) | 9124.3 | 21930 |

### Round 1 (Baseline) → Round 2 (Optimized) 核心提分对比

| Mode | Keypoint Accuracy (R1 → R2) | Out-of-Repo Refusal (R1 → R2) | Citation Hallucination (R1 → R2) | Avg Latency ms (R1 → R2) |
| :--- | :---: | :---: | :---: | :---: |
| `vector_only` | 92.2% → 92.2% (0.0pp) | 100.0% → 100.0% (0.0pp) | 0.0% → 0.0% (0.0pp) | 4936.9 → 3729.5 |
| `hybrid_rerank` | 89.3% → **90.7% (+1.4pp)** | 100.0% → 100.0% (0.0pp) | 7.0% → **0.0% (-7.0pp)** | 7315.4 → **5372.1** |
| `agent_grep_only` | 100.0% → 100.0% (0.0pp) | 100.0% → 100.0% (0.0pp) | 3.5% → **0.0% (-3.5pp)** | 7676.7 → **7441.3** |
| `agent_hybrid_full` | 100.0% → 100.0% (0.0pp) | 80.0% → **100.0% (+20.0pp)** | 6.8% → **0.0% (-6.8pp)** | 8584.6 → 9124.3 |

**3 个真实 Bad Case 修复复盘**：
1. **裸文件名引用消歧（`q21`/`q22`/`q27`）**：Round 1 中模型偶发简写 `default.py:98`、`_client.py:1654` 导致被误判为 `File not found` 并连带影响 `q27` 拒答评分；在 3 处 System Prompt 强约束完整相对路径的同时，在 `citation.py` 对仓库内全局唯一裸文件名自动消歧并去重，使 Agent 两组引用幻觉率降为 `0.0%`、拒答率恢复 `100.0%`。
2. **RAG 上下文注入真实行号（`q08`）**：Round 1 中切片顶部拼接的面包屑标题占用了 2 行，单轮模型手数行号把 13 行的 `docs/advanced/resource-limits.md` 误引为 `15-17` 行；通过 `format_chunk_with_lines()` 明确区分 `[Context]` 前缀与真实 `行号 | 内容`，彻底消除越界幻觉。
3. **Rerank 单文件多样性配额（`q02`/`q13`）**：Round 1 中单一文件的局部片段霸占 Top-5 挤掉了跨文件异常父类（如 `httpx/_exceptions.py` 中的 `RequestError`）；扩大 RRF 候选池至 Top-20 做全量精排后限制单文件最多占 2 个名额，提升跨文件知识点覆盖并消除 `hybrid_rerank` 全部幻觉引用。

---

## 本地快速开始

### 1. 环境准备与索引构建

```bash
# 安装依赖并注册 editable 包
uv sync

# 复制环境变量模板并填入 LLM / Embedding / Rerank API Key
cp .env.example .env

# 拉取目标分析仓库（若 workspace/httpx 尚未存在）
git clone --depth 1 https://github.com/encode/httpx.git workspace/httpx

# 构建本地 Qdrant 向量库与 BM25 JSON 语料（约 9s 完成 47 文件 / 679 切片）
uv run python -m app.rag.indexer
```

### 2. 启动 Web 服务与演示页面

```bash
uv run uvicorn app.main:app --app-dir backend --reload --port 8000
```

启动后在浏览器访问 `http://127.0.0.1:8000` 即可使用内置流式对话界面（支持查看工具调用轨迹、点击行号角标预览真实代码与随时停止生成）。

### 3. 运行测试、Lint 与离线评测

```bash
# 单元测试与 API 回归测试
uv run pytest -v

# Ruff 静态检查
uv run ruff check backend tests eval scratch/mcp_server_demo.py
uv run ruff check --select E,F,I,UP backend tests eval scratch/mcp_server_demo.py

# 复现 4 组消融评测（支持 --limit N 冒烟与 --modes 指定子集）
uv run python -m eval.run_eval --limit 3 --concurrency 2
uv run python -m eval.run_eval --concurrency 3
```

### 4. 运行独立 MCP Server 演示（stdio）

```bash
uv run python scratch/mcp_server_demo.py
```

---

## Docker 与 PaaS 一键部署（Zeabur / Railway）

仓库已内置生产级 [`Dockerfile`](Dockerfile) 与 [`scripts/start_prod.py`](scripts/start_prod.py)：

- 容器构建时自动拉取 `encode/httpx`（移除 `.git` 减小体积）。
- 启动脚本 `scripts/start_prod.py` 会自动检查 `data/bm25_corpus.json` 与 `data/qdrant_data`：若首次冷启动未建库且配置了 `EMBEDDING_API_KEY`，则自动执行全量建库后监听 `$PORT`（默认 `8000`）；未配置 Embedding Key 时自动优雅降级为代码工具模式。
- SSE 响应头已默认携带 `X-Accel-Buffering: no` 与 `Cache-Control: no-cache`，防止 Nginx / PaaS 网关缓冲流式帧。

```bash
# 本地构建并运行生产容器
docker build -t reposage .
docker run --rm -p 8000:8000 --env-file .env reposage
```

---

## 项目结构

```text
reposage/
├── Dockerfile                  # 生产镜像（uv + python:3.11-slim + 自动预置 httpx 仓库）
├── pyproject.toml              # 依赖、pytest 与 Ruff 配置
├── scripts/start_prod.py       # 容器入口（冷启动自动检测并按需构建 RAG 索引）
├── backend/
│   ├── static/index.html       # FastAPI 同端口托管单页流式 Web UI
│   └── app/
│       ├── main.py             # FastAPI 应用入口与 lifespan 资源启停
│       ├── api/chat.py         # SSE 流式对话（支持 langgraph / raw 切换）与 Trace 查询路由
│       ├── core/               # config.py / db.py (WAL) / rate_limit.py (IP + 日预算熔断)
│       ├── tools/              # sandbox.py / code_tools.py / registry.py
│       ├── rag/                # tokenizer.py / chunker.py / indexer.py / retriever.py
│       └── agent/              # raw_loop.py (原生) / graph.py (LangGraph) / citation.py (审计)
├── eval/
│   ├── dataset.jsonl           # 28 道人工核实 5 类工程排障评测集
│   ├── run_eval.py             # 4 组消融对照评测与 Round 1/2 报告生成器
│   ├── results_round1.json     # Round 1 基线原始跑分数据
│   ├── results.json            # Round 2 优化后最新跑分数据
│   └── REPORT.md               # 含总表、提分对比、分场景表与 Bad Case 复盘的评测报告
├── scratch/mcp_server_demo.py  # 基于官方 mcp SDK FastMCP 的独立 stdio MCP Server 演示
└── tests/                      # 32 项 pytest 单元测试与接口集成测试
```
