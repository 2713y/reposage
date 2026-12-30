"""代码标识符（驼峰/下划线）与中文 Bigram 混合分词器。"""

import re

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+")
_CAMEL_RE = re.compile(
    r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+"
)


def tokenize_for_bm25(text: str) -> list[str]:
    """将代码、英文和中文文本切分为适合 BM25 检索的词元列表。"""
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        segment = match.group(0)
        if "\u4e00" <= segment[0] <= "\u9fff":
            tokens.extend(segment)
            if len(segment) > 1:
                tokens.extend(
                    segment[i : i + 2] for i in range(len(segment) - 1)
                )
            continue

        local_tokens: list[str] = []
        lowered = segment.lower()
        if lowered.strip("_"):
            local_tokens.append(lowered)

        parts = [part for part in segment.split("_") if part]
        for part in parts:
            part_lower = part.lower()
            if len(parts) > 1 and part_lower not in local_tokens:
                local_tokens.append(part_lower)
            for sub in _CAMEL_RE.findall(part):
                sub_lower = sub.lower()
                if sub_lower not in local_tokens:
                    local_tokens.append(sub_lower)

        tokens.extend(local_tokens)
    return tokens
