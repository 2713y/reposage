"""单 IP 滑动窗口限流与基于 SQLite traces 的每日 Token 预算熔断。"""

import time
from collections import deque
from pathlib import Path

from fastapi import HTTPException, Request

from app.core.config import get_settings
from app.core.db import get_daily_token_usage

_WINDOW_SECONDS = 3600.0
_ip_requests: dict[str, deque[float]] = {}


def reset_rate_limiter() -> None:
    """清空内存中的 IP 请求滑动窗口记录。"""
    _ip_requests.clear()


def get_client_ip(request: Request) -> str:
    """优先从反向代理头提取真实客户端 IP，回退到直连地址。"""
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        first_ip = forwarded.split(",")[0].strip()
        if first_ip:
            return first_ip
    real_ip = request.headers.get("x-real-ip")
    if real_ip and real_ip.strip():
        return real_ip.strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def check_ip_rate_limit(
    client_ip: str,
    limit_per_hour: int | None = None,
    now: float | None = None,
) -> None:
    """校验单 IP 在过去 3600 秒内的请求次数是否超限。"""
    settings = get_settings()
    max_requests = (
        limit_per_hour if limit_per_hour is not None else settings.rate_limit_per_hour
    )
    ts = now if now is not None else time.monotonic()
    window = _ip_requests.setdefault(client_ip, deque())

    cutoff = ts - _WINDOW_SECONDS
    while window and window[0] <= cutoff:
        window.popleft()

    if len(window) >= max_requests:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded: max {max_requests} requests per hour",
        )
    window.append(ts)


async def check_daily_token_budget(db_path: Path | None = None) -> int:
    """校验当日 UTC 累计消耗 Token 是否触及每日熔断上限。"""
    settings = get_settings()
    used = await get_daily_token_usage(db_path=db_path)
    if used >= settings.daily_token_budget:
        raise HTTPException(
            status_code=429,
            detail=(
                f"Daily token budget exhausted "
                f"({used}/{settings.daily_token_budget} tokens)"
            ),
        )
    return used


async def enforce_chat_limits(request: Request) -> None:
    """按顺序执行单 IP 限流与全局每日 Token 预算校验。"""
    check_ip_rate_limit(get_client_ip(request))
    await check_daily_token_budget()
