# RepoSage 4 组消融对照评测报告

- **生成时间 (UTC)**: 2026-12-31T05:28:28.131671+00:00
- **目标仓库**: `workspace/httpx`（共 28 题）
- **LLM 模型**: `deepseek-flash`

## 1. 总体指标对比总表（Round 2）

| Mode | File Hit Rate | Keypoint Accuracy | Out-of-Repo Refusal | Citation Hallucination | Avg Latency (ms) | Avg Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `vector_only` | 100.0% | 92.2% | 100.0% | 0.0% (0/279) | 3729.5 | 2832 |
| `hybrid_rerank` | 100.0% | 90.7% | 100.0% | 0.0% (0/321) | 5372.1 | 3481 |
| `agent_grep_only` | 100.0% | 100.0% | 100.0% | 0.0% (0/480) | 7441.3 | 18605 |
| `agent_hybrid_full` | 100.0% | 100.0% | 100.0% | 0.0% (0/454) | 9124.3 | 21930 |

## 2. Round 1 (Baseline) vs Round 2 (Optimized) 量化提升对比

| Mode | Keypoint Accuracy (R1 → R2) | Out-of-Repo Refusal (R1 → R2) | Citation Hallucination (R1 → R2) | Avg Latency ms (R1 → R2) |
| :--- | :---: | :---: | :---: | :---: |
| `vector_only` | 92.2% → 92.2% (0.0pp) | 100.0% → 100.0% (0.0pp) | 0.0% → 0.0% (0.0pp) | 4936.9 → 3729.5 |
| `hybrid_rerank` | 89.3% → 90.7% (+1.4pp) | 100.0% → 100.0% (0.0pp) | 7.0% → 0.0% (-7.0pp) | 7315.4 → 5372.1 |
| `agent_grep_only` | 100.0% → 100.0% (0.0pp) | 100.0% → 100.0% (0.0pp) | 3.5% → 0.0% (-3.5pp) | 7676.7 → 7441.3 |
| `agent_hybrid_full` | 100.0% → 100.0% (0.0pp) | 80.0% → 100.0% (+20.0pp) | 6.8% → 0.0% (-6.8pp) | 8584.6 → 9124.3 |

### 3 个真实 Bad Case 定位与修复复盘

1. **裸文件名引用假阳性（`q21`/`q22`/`q27`）**：Round 1 中模型在长回答中简写`default.py:98`、`_client.py:1654`、`_auth.py:109`、`_multipart.py:70`，导致合法引用被 `audit_citations` 误判为 `File not found`，并连带使 `agent_hybrid_full` 在 `q27` 拒答失分（80.0%）。优化后在 3 处 System Prompt 强约束必须输出完整相对路径，同时在 `citation.py` 对全局唯一裸文件名自动消歧并去重。
2. **RAG 上下文无行号引发手数 `+2` 越界（`q08`）**：Round 1 中 `chunker.py` 拼接的面包屑标题和空行占据了顶部 2 行，单轮 RAG 模型从块首数行号把仅 13 行的 `docs/advanced/resource-limits.md` 误引为 `15-17` 行。优化后新增 `format_chunk_with_lines()` 为检索片段区分 `[Context]` 前缀与真实行号，直接喂给模型可精确引用的 `行号 | 内容`。
3. **Rerank 单文件霸榜挤掉跨文件答案（`q02`/`q13`）**：Round 1 中 `_rerank_with_fallback` 仅从 `/v1/rerank` 取 `top_n=5`，在 `q13` 上 Top-5 全被 `httpx/_client.py` 占满从而漏掉 `httpx/_exceptions.py` 中的 `RequestError`。优化后将 RRF 候选池扩至 Top-20 进行全量精排，并通过 `_select_diverse_top_k()` 限制单文件最多占 2 个名额（不足时顺延补齐）。

## 3. 5 类工程场景分项对比

### 场景：`doc_concept`

| Mode | File Hit Rate | Keypoint Accuracy | Citation Hallucination | Avg Latency (ms) | Avg Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `vector_only` | 100.0% | 88.9% | 0.0% | 3215.4 | 2175 |
| `hybrid_rerank` | 100.0% | 88.9% | 0.0% | 5577.8 | 3124 |
| `agent_grep_only` | 100.0% | 100.0% | 0.0% | 10031.0 | 33978 |
| `agent_hybrid_full` | 100.0% | 100.0% | 0.0% | 10610.8 | 30253 |

### 场景：`code_symbol`

| Mode | File Hit Rate | Keypoint Accuracy | Citation Hallucination | Avg Latency (ms) | Avg Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `vector_only` | 100.0% | 86.7% | 0.0% | 2206.8 | 2382 |
| `hybrid_rerank` | 100.0% | 86.7% | 0.0% | 4262.6 | 3382 |
| `agent_grep_only` | 100.0% | 100.0% | 0.0% | 4046.5 | 7357 |
| `agent_hybrid_full` | 100.0% | 100.0% | 0.0% | 4148.2 | 8326 |

### 场景：`error_troubleshoot`

| Mode | File Hit Rate | Keypoint Accuracy | Citation Hallucination | Avg Latency (ms) | Avg Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `vector_only` | 100.0% | 94.4% | 0.0% | 3200.8 | 2968 |
| `hybrid_rerank` | 100.0% | 94.4% | 0.0% | 4313.4 | 3246 |
| `agent_grep_only` | 100.0% | 100.0% | 0.0% | 5120.4 | 9823 |
| `agent_hybrid_full` | 100.0% | 100.0% | 0.0% | 6477.8 | 12090 |

### 场景：`cross_file_chain`

| Mode | File Hit Rate | Keypoint Accuracy | Citation Hallucination | Avg Latency (ms) | Avg Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `vector_only` | 100.0% | 100.0% | 0.0% | 7133.3 | 3448 |
| `hybrid_rerank` | 100.0% | 93.3% | 0.0% | 8239.5 | 3587 |
| `agent_grep_only` | 100.0% | 100.0% | 0.0% | 10858.1 | 30752 |
| `agent_hybrid_full` | 100.0% | 100.0% | 0.0% | 14412.6 | 32358 |

### 场景：`out_of_repo`

| Mode | Refusal Accuracy | Citation Hallucination | Avg Latency (ms) | Avg Tokens |
| :--- | :---: | :---: | :---: | :---: |
| `vector_only` | 100.0% | 0.0% | 3404.5 | 3380 |
| `hybrid_rerank` | 100.0% | 0.0% | 4859.6 | 4202 |
| `agent_grep_only` | 100.0% | 0.0% | 7775.6 | 12048 |
| `agent_hybrid_full` | 100.0% | 0.0% | 11199.6 | 29646 |

## 4. 典型失败 Bad Cases 明细

- **[vector_only] q02 (`doc_concept`)**：httpx 支持通过哪些环境变量配置代理和自定义 CA 证书路径？如何让客户端忽略这些环境变量？
  - 原因：missing_keypoints=[['HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY']]
- **[vector_only] q06 (`doc_concept`)**：使用 mounts 为 https:// 流量配置普通 HTTP 代理时，为什么代理 URL 的 scheme 通常仍应写 http:// 而不是 https://？写错会报什么错？
  - 原因：missing_keypoints=[['ProxyError', 'handshake operation timed out']]
- **[vector_only] q11 (`code_symbol`)**：httpx/_auth.py 的 __all__ 导出了哪 5 个类？Auth 基类中 requires_request_body 与 requires_response_body 的默认值是什么？
  - 原因：missing_keypoints=[['BasicAuth'], ['DigestAuth'], ['FunctionAuth'], ['NetRCAuth']]
- **[vector_only] q15 (`error_troubleshoot`)**：在流式请求中未调用 read() 或 aread() 就直接访问响应内容会抛出什么异常？它的基类与标准库根基类是什么？
  - 原因：missing_keypoints=[['RuntimeError']]
- **[hybrid_rerank] q02 (`doc_concept`)**：httpx 支持通过哪些环境变量配置代理和自定义 CA 证书路径？如何让客户端忽略这些环境变量？
  - 原因：missing_keypoints=[['HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY']]
- **[hybrid_rerank] q04 (`doc_concept`)**：httpx 默认使用什么 CA 证书包验证 HTTPS？如果想改用操作系统证书库或临时关闭 SSL 校验该怎么配置？
  - 原因：missing_keypoints=[['verify=False']]
- **[hybrid_rerank] q11 (`code_symbol`)**：httpx/_auth.py 的 __all__ 导出了哪 5 个类？Auth 基类中 requires_request_body 与 requires_response_body 的默认值是什么？
  - 原因：missing_keypoints=[['BasicAuth'], ['DigestAuth'], ['FunctionAuth'], ['NetRCAuth']]
- **[hybrid_rerank] q15 (`error_troubleshoot`)**：在流式请求中未调用 read() 或 aread() 就直接访问响应内容会抛出什么异常？它的基类与标准库根基类是什么？
  - 原因：missing_keypoints=[['RuntimeError']]
- **[hybrid_rerank] q19 (`cross_file_chain`)**：调用 AsyncClient.get() 发起一次异步请求时，从 AsyncClient.get() 到传输层 handle_async_request() 依次经过客户端内部的哪些核心方法？
  - 原因：missing_keypoints=[['_send_handling_auth'], ['_send_handling_redirects']]
