"""源码沙箱路径解析与防目录穿越校验。"""

from pathlib import Path

from app.core.config import get_settings


def resolve_repo_root(repo_root: Path | None = None) -> Path:
    """解析并返回目标代码仓库的绝对根目录。"""
    base = repo_root if repo_root is not None else get_settings().resolved_target_repo
    return base.resolve()


def safe_resolve_path(rel_path: str, repo_root: Path | None = None) -> Path:
    """将相对路径解析到仓库沙箱内；若越出仓库根目录则抛出 ValueError。"""
    root = resolve_repo_root(repo_root)
    try:
        target = (root / rel_path).resolve()
    except OSError as exc:
        raise ValueError(f"Invalid path: {rel_path}") from exc

    if not target.is_relative_to(root):
        raise ValueError(f"Access denied: {rel_path}")
    return target
