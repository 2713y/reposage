# Day 1 最小补课学习单（预计 2~3 小时）

> 目标：不刷冗长视频，只吃透 **FastAPI + Pydantic + async/await + SSE 流式输出** 4 个核心概念，亲手敲通 `scratch/mini_sse_todo.py`，并验证你的大模型 API 连通。

---

## 一、必读一手资料（总计 ≤ 60 分钟）

1. **Anthropic《Building Effective Agents》**（30 分钟，建立正确的 Agent 工程观）
   - 链接：https://www.anthropic.com/research/building-effective-agents
   - 带着问题看：**Workflow（固定工作流）** 和 **Agent（自主循环调用工具）** 的根本区别是什么？为什么大厂工程师不建议一上来就堆复杂 Multi-Agent？
2. **FastAPI 官方文档精选 3 页**（30 分钟）
   - Async / Concurrency: https://fastapi.tiangolo.com/async/
   - Request Body (Pydantic): https://fastapi.tiangolo.com/tutorial/body/
   - StreamingResponse: https://fastapi.tiangolo.com/advanced/custom-response/#streamingresponse

---

## 二、4 个必须秒懂的核心概念（结合你已会的 C++/Java/Python 理解）

1. **Pydantic `BaseModel`**：把请求体 JSON 自动做类型校验和解析。传错类型时 FastAPI 自动返回 `422 Unprocessable Entity`，省去手写一堆 `if isinstance(...)`。
2. **`async / await`（单线程事件循环）**：
   - Python 的 `asyncio` 在单线程上跑协程，遇到 **网络/磁盘 IO**（如调大模型 API、查数据库）时用 `await` 让出 CPU 去处理别的请求；
   - **致命红线**：在 `async def` 里调用同步阻塞代码（如 `time.sleep(2)` 或同步 `requests.get()`）会**卡死整个服务器线程**，所有其他用户都得干等！正确写法是 `await asyncio.sleep(2)` 或 `httpx.AsyncClient`。
3. **SSE（Server-Sent Events）**：
   - 本质就是普通的 HTTP 响应，只是响应头为 `Content-Type: text/event-stream`，服务端不断往连接里推送文本块；
   - 标准帧格式（注意末尾必须是**两个换行符 `\n\n`**）：
     ```text
     event: token
     data: {"content": "你好"}

     ```
4. **为什么 AI 对话用 SSE 而非 WebSocket？**
   - AI 对话主要是“客户端发一次问句 → 服务端单向流式吐字”，SSE 基于标准 HTTP/1.1 或 HTTP/2，天然支持断线重连、网关代理和 Nginx 透传，运维与开发成本远低于双向全双工的 WebSocket。

---

## 三、动手练习（请暂时关闭 AI 自动补全，独立完成）

### 练习 1：手敲 `scratch/mini_sse_todo.py`（约 60 行）
打开 `scratch/mini_sse_todo.py`，按文件内的 `TODO 1 ~ TODO 4` 补全代码，完成后运行：

```bash
uv run uvicorn mini_sse_todo:app --app-dir scratch --reload --port 8001
```

在另一个终端用 PowerShell / curl 验证流式逐字输出：

```powershell
curl.exe -N -X POST "http://127.0.0.1:8001/mini-chat" `
  -H "Content-Type: application/json" `
  -d '{\"question\": \"为什么 FastAPI 要用 async?\"}'
```

**验收标准**：
- 终端里能看到事件**每隔 0.2 秒逐条吐出**（不是卡住 2 秒后一次性全部弹出）；
- 包含 `event: status`、`event: token`、`event: done` 三种事件，且带有 `trace_id` 和 `elapsed_ms`；
- 把 `question` 留空提交时，FastAPI 自动返回 `422` 校验错误。

### 练习 2：配置 `.env` 并跑通真实大模型 API
1. 复制 `.env.example` 为 `.env`，填入你的 DeepSeek / 阿里云百炼 / 硅基流动 API Key；
2. 运行连通性测试脚本：
   ```bash
   uv run python scratch/test_llm_ping.py
   ```

---

## 四、Day 1 结束前自测（面试必问）

试着脱离文档，用自己的话回答下面 3 个问题：
1. 如果我在 FastAPI 的 `async def chat()` 里写了 `requests.post(...)` 调大模型，并发 10 个请求时会发生什么？怎么改？
2. SSE 协议每条消息为什么要以 `\n\n` 结尾？如何同时区分“工具调用状态”和“最终回复文字”？
3. `asyncio.gather(task1, task2)` 在我们后面的混合检索 RAG（同时查 Qdrant 和 BM25）中能带来什么收益？
