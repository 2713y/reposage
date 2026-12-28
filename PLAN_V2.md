# RepoSage 18 天实战与实习投递作战表（V2 减负深挖版）

## 1. 核心定位与战略原则

- **真实起点与预算**：大二软件工程、单项目最大 100+ 行刷题基础、零 Docker 运维经验；每日稳定净投入 **6 小时**（18 天共 **108 小时**）。
- **求职靶心**：接受**线下坐班**、放宽薪资与大厂光环门槛，瞄准一线/新一线城市 **20~150 人规模的 AI 应用团队、ToB 大模型落地企业**，目标是拿到第一份真实一线开发实习。
- **工程铁律（拒绝虚胖与 AI 代写空壳）**：
  1. 核心后端总代码量控制在 **800 ~ 1,200 行精悍代码**，确保每一行核心逻辑均由自己亲手敲通、可现场修改（Live Coding 不露怯）。
  2. **三深挖**：大模型原生协议（`AsyncOpenAI` Function Calling & 流式）→ Python 异步 Web 基本功（`FastAPI` + `SSE` + `SQLite` + `pytest`）→ 混合检索与 4 组对照 `Eval` 调优。
  3. **三速通**：`LangGraph`（仅用 3 节点极简 `StateGraph`）、单文件 `static/index.html` 同端口前端（零 Node/CORS 包袱）、PaaS 云端一键 HTTPS 部署（免本地折腾 Windows Docker Desktop 与域名备案）。
  4. **两剥离**：主链路剥离跨进程 `MCP Server`（彻底消除本地 Qdrant `portalocker` 文件排他锁崩溃，后期仅留 50 行独立 `mcp_demo.py`）；剥离过度复杂的全语法树极端边缘解析。

---

## 2. 修正后的无锁冲突工程架构

```mermaid
flowchart TD
    UI["单页 Web Demo (backend/static/index.html)"] -->|"同源 POST + SSE"| GW["FastAPI 异步网关 (IP 限流 / 日预算熔断 / trace_id)"]
    GW -->|"阶段一: 原生 AsyncOpenAI\n阶段三: 3 节点 LangGraph"| AG["Agent 编排层 (max_steps 熔断 + 客户端断连停止)"]
    AG <-->|"会话历史 / Checkpointer / Trace"| DB[("SQLite / aiosqlite")]
    AG -->|"进程内直接异步调用 (零文件锁冲突)"| TL["只读沙箱工具集 (app/tools/)"]
    TL --> T1["search_docs (文档+Issues+源码混合检索)"]
    TL --> T2["grep_code (精确符号/报错正则搜索)"]
    TL --> T3["read_file_lines (分页按行读取 + 路径防穿越)"]
    TL --> T4["list_dir (仓库目录结构浏览)"]
    T1 --> QD[("单实例本地 Qdrant 向量库")]
    T1 --> BM["代码+中文分词 BM25 + RRF + BGE-Rerank"]
    AG -->|"流结束后置校验"| AU["citation_audit 事件 (校验 file:line 真实性)"]
    EV["eval/ 离线评测 (25~30 题 4 组对照)"] -.->|"批量跑分与 Bad Case 归因"| AG
```

### 为什么这套架构在面试中更有说服力？
1. **数据源对齐真实痛点**：同时覆盖 `httpx` 的 **`docs/` 官方文档 + 核心源码 + 精选 GitHub Issues**——概念与历史报错靠混合 RAG，精确调用链靠 `grep_code` + `read_file_lines`，直面面试官“为什么不直接用 grep”的灵魂拷问。
2. **4 组对照实验闭环**：
   - `Mode 1`: 纯向量 RAG (`Vector-Only`)
   - `Mode 2`: 混合检索 + 精排 (`Hybrid BM25+Vector+Rerank`)
   - `Mode 3`: 纯代码搜索 Agent (`Agent Grep/Read Only`，无向量库对照基准)
   - `Mode 4`: 完整混合 Agent (`Agent Hybrid RAG + Grep/Read`)
3. **流式引用审计逻辑自洽**：首轮对话零开销直通 Agent（不串行浪费 TTFT 做无意义改写）；流式正文吐完后发送 `citation_audit` 事件核验行号真伪，绝不搞“流都发完了还假装能撤回”的伪闭环。

---

## 3. 18 天（108h）实战与提前投递排期（12.21 – 01.07）

| 阶段 | 日期 | 每日 6h 核心任务（你亲手写的部分） | 当日可验证交付物 | 面试必考底层自检 |
| :--- | :--- | :--- | :--- | :--- |
| **阶段一**<br>跨越百行脚本<br>（后端+原生LLM） | **Day 2 (12/21)** | 跑通 `.env` 与 `httpx` 仓库拉取；手敲完 `mini_sse_todo.py`；落地 `core/db.py`（`sessions`、`messages`、`traces` 三张表基础 SQL） | `curl` 调通异步 SSE 流；SQLite 表读写单测通过 | `async def` 里误用同步 `time.sleep` 或 `requests` 会怎样？ |
| | **Day 3 (12/22)** | 手写 `tools/sandbox.py`（路径防穿越 `safe_resolve_path`）及 3 个基础文件工具：`list_dir`、`read_file_lines`、`grep_code` + 安全单测 | 工具函数能精准按行号读 `httpx` 源码并拦截 `../` 越权 | 如何防止大模型传入 `../../.env` 偷读服务器密钥？ |
| | **Day 4 (12/23)** | **核心深挖**：不依赖 LangChain，用原生 `AsyncOpenAI` 手写 `agent/raw_loop.py`（80 行实现多轮 Function Calling 循环 + 流式输出）并接入 `/api/v1/chat/stream` | **里程碑 1**：300 行纯手写后端已能边查 `httpx` 源码边流式回答问题！ | 原生 API 中 `assistant` 的 `tool_calls` 与 `tool` 消息靠什么字段配对？ |
| **阶段二**<br>深挖混合检索<br>（RAG 核心功底） | **Day 5 (12/24)** | 抓取/整理 `httpx` 文档与 50~100 条典型 Issues；手写 `rag/chunker.py`（Markdown 按标题切 + Python `ast` 提取函数与类方法并拼接类名上下文） | 切片单测通过，每个 Chunk 携带精确 `file_path` 与 `start_line-end_line` | 切 Python 大类时为什么必须给方法块拼上所属 `class` 签名？ |
| | **Day 6 (12/25)** | 手写 25 行**代码标识符（驼峰/下划线）+ 中文 Bigram 混合分词器**；落地 `rag/indexer.py`（Hash 增量入单实例本地 Qdrant + 本地持久化 BM25） | 完成 `httpx` 源码+文档+Issues 索引构建脚本 | 为什么代码检索直接按空格分词会让 BM25 彻底失效？ |
| | **Day 7 (12/26)** | 落地 `rag/retriever.py`（`asyncio.gather` 并行召回 Qdrant + BM25 → RRF 融合 → SiliconFlow BGE-Rerank 精排 → 阈值过滤） | 封装为第 4 个工具 `search_docs`，直观对比纯向量与混合召回结果 | 双塔 Embedding 和交叉编码器 Reranker 的速度与精度取舍？ |
| | **Day 8 (12/27)** | 阶段缓冲与测试巩固：把 `search_docs` 接入原生循环，补齐切片/检索/工具 `pytest` 测试，修掉第一批顺手发现的检索问题 | `uv run pytest` 核心检索与工具测试全绿 | 什么问题适合调 `search_docs`，什么问题适合调 `grep_code`？ |
| **阶段三**<br>极简 LangGraph<br>+ 提前上线试水 | **Day 9 (12/28)** | 速通 `LangGraph StateGraph`：用 3 个节点（`agent` ↔ `tools` → `citation_audit`）重构 Day 4 原生循环，接入 `AsyncSqliteSaver` 多轮会话与 `max_steps=6` 熔断 | 对比原生手写版与 LangGraph 版代码，实现标准 SSE 事件流 + 后置行号核验 | 既然原生 80 行能写完循环，引入 `StateGraph` 真正省了什么？ |
| | **Day 10 (12/29)** | 落地 `core/rate_limit.py`（单 IP 限流 + 日 300 万 Token 熔断 + 客户端断连停止生成）；由 AI 辅助生成单页 `backend/static/index.html` 并联调流式卡片 | 浏览器打开 `http://127.0.0.1:8000` 即可完整体验流式工具轨迹与源码行号高亮 | 前端用户点击“停止生成”时，后端如何立刻停止烧 Token？ |
| | **Day 11 (12/30)** | 编写 20 行干净 `Dockerfile`，推送 GitHub 并用 PaaS（Zeabur / Railway）一键部署出公网 HTTPS 链接；提炼 **V1 简历** | **🔥 里程碑 2**：公网 Demo 上线！当晚向 **第一批 8~10 个线下中小团队岗** 发出试水简历！ | SSE 部署在反向代理后面为什么会出现“攒到最后一次性吐出”，怎么关缓冲？ |
| **阶段四**<br>打造核心王牌<br>（4组Eval与调优） | **Day 12 (12/31)** | 亲手挑选并核对 **25~30 道高含金量评测题** `eval/dataset.jsonl`（概念文档、报错 Issue 归因、精确源码调用链、跨文件定位、库外拒答 5 类） | 每道题都有你亲手核实过的标准文件路径与得分要点 | 评测集如果全让大模型自动瞎编题目，会有什么致命偏差？ |
| | **Day 13 (01/01)** | 编写并运行 `eval/run_eval.py`，跑完 **4 组对照实验**，统计 `Hit@5`、回答准确率、幻觉引用率、平均延迟 `TTFT/Total` 与单题 Token 成本 | 自动产出首版真实量化对比表 | 加入 Rerank 和多步 Agent 后延迟涨了多少？在什么场景下值得？ |
| | **Day 14 (01/02)** | **核心深挖**：挑出 3~5 个真实答错或超时的 Bad Case，针对性优化（调工具描述 Prompt、调切片上下文、加高频检索缓存），重跑验证提升幅度 | 撰写硬核复盘报告 `eval/REPORT.md`（面试最有聊头的弹药库） | 详细讲一个你靠评测数据定位并修复、让准确率提升的具体案例？ |
| | **Day 15 (01/03)** | 花 1.5h 写 50 行独立扩展 `scratch/mcp_server_demo.py`（了解 MCP 暴露流程）；补齐全链路接口回归 `pytest`；把 Eval 真实提分数据更新进 **V2 终版简历** | 测试全绿，V2 量化简历定稿 | MCP 和进程内 Function Calling 的适用边界分别是什么？ |
| **阶段五**<br>密集投递与<br>Live Coding 演练 | **Day 16 (01/04)** | 打磨 GitHub `README.md`（架构图、20 秒录屏 GIF、4 组 Eval 对比表、3 个 Bad Case 摘要）；大规模投递目标城市线下坐班实习岗 | 累计精准投递 30~50 家中小 AI 应用/后端团队 | 1 分钟电梯演讲：你的项目和网上烂大街的 RAG 教程有什么本质区别？ |
| | **Day 17 (01/05)** | **Live Coding 实战演练**：在不看提示的情况下，现场给项目新增一个小工具、修改限流阈值、手写 SQL 查最慢的 5 条 Trace | 彻底消除“写了忘、改不动”的面试紧张感 | 现场写 SQL：查过去 24 小时工具调用超过 3 次且耗时最长的请求 |
| | **Day 18 (01/06–07)** | 根据已约面试企业的具体 JD 微调话术，复盘全部面试自检题，进入密集一面/二面节奏 | 稳步推进技术面，拿下寒假一线开发实习 Offer | — |

---

## 4. 协作分工约定（防“AI 代写穿帮”红线）

1. **你必须亲手敲的模块**（我负责讲透原理、给函数签名契约、逐行 Review 你的代码并追问）：
   - `core/db.py`（SQL 建表与读写）
   - `tools/` 下的路径安全校验与文件搜索/读取逻辑
   - `agent/raw_loop.py`（原生 `AsyncOpenAI` 循环）与 `agent/graph.py`（3 节点 `LangGraph`）
   - `rag/chunker.py`、混合分词器与 `rag/retriever.py`（RRF 融合与重排调用）
2. **允许我直接生成帮你省时间的模块**：
   - `backend/static/index.html` 前端样式与交互界面
   - `Issues` 批量拉取辅助脚本、评测打分汇总排版模板、`Dockerfile` 样板
