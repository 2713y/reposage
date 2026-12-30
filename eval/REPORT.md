# RepoSage 4 组消融对照评测报告

- **生成时间 (UTC)**: 2026-12-30T13:50:06.411995+00:00
- **目标仓库**: `workspace/httpx`（共 28 题）
- **LLM 模型**: `deepseek-flash`

## 1. 总体指标对比总表

| Mode | File Hit Rate | Keypoint Accuracy | Out-of-Repo Refusal | Citation Hallucination | Avg Latency (ms) | Avg Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `vector_only` | 100.0% | 92.2% | 100.0% | 0.0% (0/209) | 4936.9 | 2596 |
| `hybrid_rerank` | 100.0% | 89.3% | 100.0% | 7.0% (16/228) | 7315.4 | 3106 |
| `agent_grep_only` | 100.0% | 100.0% | 100.0% | 3.5% (14/405) | 7676.7 | 19479 |
| `agent_hybrid_full` | 100.0% | 100.0% | 80.0% | 6.8% (26/382) | 8584.6 | 19528 |

## 2. 5 类工程场景分项对比

### 场景：`doc_concept`

| Mode | File Hit Rate | Keypoint Accuracy | Citation Hallucination | Avg Latency (ms) | Avg Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `vector_only` | 100.0% | 94.4% | 0.0% | 3832.8 | 2104 |
| `hybrid_rerank` | 100.0% | 94.4% | 0.0% | 7716.2 | 2816 |
| `agent_grep_only` | 100.0% | 100.0% | 0.0% | 10699.5 | 34979 |
| `agent_hybrid_full` | 100.0% | 100.0% | 0.0% | 10213.8 | 26608 |

### 场景：`code_symbol`

| Mode | File Hit Rate | Keypoint Accuracy | Citation Hallucination | Avg Latency (ms) | Avg Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `vector_only` | 100.0% | 81.1% | 0.0% | 2919.5 | 2256 |
| `hybrid_rerank` | 100.0% | 81.1% | 2.1% | 6250.5 | 2932 |
| `agent_grep_only` | 100.0% | 100.0% | 0.0% | 3819.9 | 8498 |
| `agent_hybrid_full` | 100.0% | 100.0% | 0.0% | 4558.3 | 8292 |

### 场景：`error_troubleshoot`

| Mode | File Hit Rate | Keypoint Accuracy | Citation Hallucination | Avg Latency (ms) | Avg Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `vector_only` | 100.0% | 94.4% | 0.0% | 4576.7 | 2503 |
| `hybrid_rerank` | 100.0% | 88.9% | 0.0% | 7517.9 | 3281 |
| `agent_grep_only` | 100.0% | 100.0% | 0.0% | 5514.0 | 11709 |
| `agent_hybrid_full` | 100.0% | 100.0% | 0.0% | 6151.8 | 13380 |

### 场景：`cross_file_chain`

| Mode | File Hit Rate | Keypoint Accuracy | Citation Hallucination | Avg Latency (ms) | Avg Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `vector_only` | 100.0% | 100.0% | 0.0% | 10085.1 | 3488 |
| `hybrid_rerank` | 100.0% | 93.3% | 26.8% | 9916.1 | 3516 |
| `agent_grep_only` | 100.0% | 100.0% | 13.1% | 10203.8 | 26494 |
| `agent_hybrid_full` | 100.0% | 100.0% | 22.8% | 11866.1 | 27518 |

### 场景：`out_of_repo`

| Mode | Refusal Accuracy | Citation Hallucination | Avg Latency (ms) | Avg Tokens |
| :--- | :---: | :---: | :---: | :---: |
| `vector_only` | 100.0% | 0.0% | 3966.5 | 2816 |
| `hybrid_rerank` | 100.0% | 0.0% | 5268.6 | 3046 |
| `agent_grep_only` | 100.0% | 0.0% | 8745.6 | 16366 |
| `agent_hybrid_full` | 80.0% | 5.7% | 11099.2 | 23901 |

## 3. 典型失败 Bad Cases 明细

- **[vector_only] q06 (`doc_concept`)**：使用 mounts 为 https:// 流量配置普通 HTTP 代理时，为什么代理 URL 的 scheme 通常仍应写 http:// 而不是 https://？写错会报什么错？
  - 原因：missing_keypoints=[['ProxyError', 'handshake operation timed out']]
- **[vector_only] q09 (`code_symbol`)**：AsyncClient.__init__ 中 follow_redirects、max_redirects 与 default_encoding 的默认值分别是什么？
  - 原因：missing_keypoints=[['20']]
- **[vector_only] q11 (`code_symbol`)**：httpx/_auth.py 的 __all__ 导出了哪 5 个类？Auth 基类中 requires_request_body 与 requires_response_body 的默认值是什么？
  - 原因：missing_keypoints=[['BasicAuth'], ['DigestAuth'], ['FunctionAuth'], ['NetRCAuth']]
- **[vector_only] q15 (`error_troubleshoot`)**：在流式请求中未调用 read() 或 aread() 就直接访问响应内容会抛出什么异常？它的基类与标准库根基类是什么？
  - 原因：missing_keypoints=[['RuntimeError']]
- **[hybrid_rerank] q02 (`doc_concept`)**：httpx 支持通过哪些环境变量配置代理和自定义 CA 证书路径？如何让客户端忽略这些环境变量？
  - 原因：missing_keypoints=[['HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY']]
- **[hybrid_rerank] q08 (`code_symbol`)**：DEFAULT_LIMITS 和 Limits 类的默认连接池配置中，max_connections、max_keepalive_connections 与 keepalive_expiry 分别是多少？
  - 原因：hallucinated_citations=['docs/advanced/resource-limits.md:15(Line out of range: 15-17 (total 13 lines))']
- **[hybrid_rerank] q09 (`code_symbol`)**：AsyncClient.__init__ 中 follow_redirects、max_redirects 与 default_encoding 的默认值分别是什么？
  - 原因：missing_keypoints=[['20']]
- **[hybrid_rerank] q11 (`code_symbol`)**：httpx/_auth.py 的 __all__ 导出了哪 5 个类？Auth 基类中 requires_request_body 与 requires_response_body 的默认值是什么？
  - 原因：missing_keypoints=[['BasicAuth'], ['DigestAuth'], ['FunctionAuth'], ['NetRCAuth']]
- **[hybrid_rerank] q13 (`error_troubleshoot`)**：当重定向次数超过 max_redirects 时，AsyncClient 会在哪个方法抛出什么异常？该异常的直接父类是什么？
  - 原因：missing_keypoints=[['RequestError']]
- **[hybrid_rerank] q15 (`error_troubleshoot`)**：在流式请求中未调用 read() 或 aread() 就直接访问响应内容会抛出什么异常？它的基类与标准库根基类是什么？
  - 原因：missing_keypoints=[['RuntimeError']]
- **[hybrid_rerank] q19 (`cross_file_chain`)**：调用 AsyncClient.get() 发起一次异步请求时，从 AsyncClient.get() 到传输层 handle_async_request() 依次经过客户端内部的哪些核心方法？
  - 原因：missing_keypoints=[['_send_handling_auth'], ['_send_handling_redirects']]
- **[hybrid_rerank] q21 (`cross_file_chain`)**：底层 httpcore 异常是如何被转换为 httpx 异常的？在 map_httpcore_exceptions 中遇到存在继承关系的多个异常类时如何选中最具体的异常？
  - 原因：hallucinated_citations=['default.py:100(File not found: default.py)', 'default.py:102(File not found: default.py)', 'default.py:78(File not found: default.py)', 'default.py:79(File not found: default.py)', 'default.py:83(File not found: default.py)', 'default.py:84(File not found: default.py)', 'default.py:88(File not found: default.py)', 'default.py:89(File not found: default.py)', 'default.py:90(File not found: default.py)', 'default.py:106(File not found: default.py)', 'default.py:111(File not found: default.py)', 'default.py:112(File not found: default.py)', 'default.py:108(File not found: default.py)', 'default.py:97(File not found: default.py)', 'default.py:78(File not found: default.py)']
- **[agent_grep_only] q19 (`cross_file_chain`)**：调用 AsyncClient.get() 发起一次异步请求时，从 AsyncClient.get() 到传输层 handle_async_request() 依次经过客户端内部的哪些核心方法？
  - 原因：hallucinated_citations=['default.py:374(File not found: default.py)']
- **[agent_grep_only] q21 (`cross_file_chain`)**：底层 httpcore 异常是如何被转换为 httpx 异常的？在 map_httpcore_exceptions 中遇到存在继承关系的多个异常类时如何选中最具体的异常？
  - 原因：hallucinated_citations=['default.py:98(File not found: default.py)', 'default.py:74(File not found: default.py)', 'default.py:39(File not found: default.py)', 'default.py:126(File not found: default.py)', 'default.py:227(File not found: default.py)', 'default.py:249(File not found: default.py)', 'default.py:270(File not found: default.py)', 'default.py:371(File not found: default.py)', 'default.py:393(File not found: default.py)', 'default.py:108(File not found: default.py)', 'default.py:117(File not found: default.py)', 'default.py:114(File not found: default.py)', 'default.py:77(File not found: default.py)']
- **[agent_hybrid_full] q21 (`cross_file_chain`)**：底层 httpcore 异常是如何被转换为 httpx 异常的？在 map_httpcore_exceptions 中遇到存在继承关系的多个异常类时如何选中最具体的异常？
  - 原因：hallucinated_citations=['default.py:97(File not found: default.py)', 'default.py:114(File not found: default.py)', 'default.py:117(File not found: default.py)', 'default.py:126(File not found: default.py)', 'default.py:227(File not found: default.py)', 'default.py:249(File not found: default.py)', 'default.py:270(File not found: default.py)', 'default.py:371(File not found: default.py)', 'default.py:393(File not found: default.py)', 'default.py:77(File not found: default.py)', 'default.py:105(File not found: default.py)', 'default.py:108(File not found: default.py)']
- **[agent_hybrid_full] q22 (`cross_file_chain`)**：AsyncClient._send_handling_auth 如何驱动 Auth.async_auth_flow 生成器完成多轮认证（如 DigestAuth），以及为何有时会提前调用 response.aread()？
  - 原因：hallucinated_citations=['_client.py:1654(File not found: _client.py)', '_auth.py:109(File not found: _auth.py)', '_client.py:1665(File not found: _client.py)', '_client.py:1669(File not found: _client.py)', '_client.py:1664(File not found: _client.py)', '_auth.py:104(File not found: _auth.py)', '_client.py:1708(File not found: _client.py)', '_client.py:1637(File not found: _client.py)', '_client.py:1673(File not found: _client.py)', '_auth.py:96(File not found: _auth.py)', '_client.py:1666(File not found: _client.py)']
- **[agent_hybrid_full] q27 (`out_of_repo`)**：httpx 内建的无头浏览器 JavaScript 动态渲染引擎（render_js=True 参数）实现在哪个模块？
  - 原因：failed_out_of_repo_refusal; hallucinated_citations=['_multipart.py:70(File not found: _multipart.py)', '_client.py:827(File not found: _client.py)', '_client.py:1094(File not found: _client.py)']
