# RepoSage

> 面向代码仓库、技术文档与历史 Issues 的 Agentic RAG 排查后端（FastAPI + 原生 Tool-Calling / LangGraph + Hybrid RAG + 4 组对照 Eval）

## 快速启动

```bash
# 1. 安装依赖
uv sync

# 2. 复制并配置环境变量
cp .env.example .env

# 3. 启动后端服务（内置单页前端 Demo）
uv run uvicorn app.main:app --app-dir backend --reload

# 4. 运行自动化测试
uv run pytest
```

## 目录结构

```text
reposage/
├── PLAN_V2.md        # 重构版 18 天实战与求职推进作战表
├── backend/
│   ├── static/       # FastAPI 同端口托管的极简流式演示单页 (index.html)
│   └── app/
│       ├── api/      # FastAPI 路由与 SSE 多事件流接口
│       ├── core/     # 配置、SQLite 异步持久化、IP 限流与 Trace 日志
│       ├── rag/      # Markdown/AST 函数切片、代码+中文分词、Qdrant + BM25 + Rerank
│       ├── tools/    # 单进程只读安全工具集（search_docs / grep_code / read_file / list_dir）
│       └── agent/    # 原生 AsyncOpenAI 循环 → 极简 3 节点 LangGraph StateGraph 编排
├── eval/             # 25~30 题 4 组对照评测引擎与量化分析报告 (REPORT.md)
├── tests/            # pytest 单元测试与接口回归测试
├── scratch/          # 每日核心机制手敲最小 Demo 练习区
└── workspace/        # 内置分析的目标开源仓库（httpx 源码 + docs + 精选 Issues）
```
