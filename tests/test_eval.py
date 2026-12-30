"""评测数据集校验与评分指标单元测试。"""

from pathlib import Path

from app.core.config import PROJECT_ROOT, get_settings
from eval.run_eval import (
    CATEGORIES,
    compute_hallucination_rate,
    load_dataset,
    score_file_hit,
    score_keypoints,
    score_out_of_repo_refusal,
)

_REQUIRED_FIELDS = {
    "id",
    "category",
    "question",
    "expected_files",
    "must_mention",
    "is_out_of_repo",
}


def test_dataset_schema_unique_ids_and_files_exist() -> None:
    dataset_path = PROJECT_ROOT / "eval" / "dataset.jsonl"
    items = load_dataset(dataset_path)

    assert 25 <= len(items) <= 30

    seen_ids: set[str] = set()
    seen_categories: set[str] = set()
    repo_root = get_settings().resolved_target_repo

    for item in items:
        assert _REQUIRED_FIELDS.issubset(item.keys())
        item_id = item["id"]
        assert isinstance(item_id, str) and item_id
        assert item_id not in seen_ids
        seen_ids.add(item_id)

        category = item["category"]
        assert category in CATEGORIES
        seen_categories.add(category)

        assert isinstance(item["question"], str) and item["question"].strip()
        assert isinstance(item["is_out_of_repo"], bool)
        assert isinstance(item["expected_files"], list)
        assert isinstance(item["must_mention"], list)

        if item["is_out_of_repo"]:
            assert category == "out_of_repo"
            assert item["expected_files"] == []
            assert item["must_mention"] == []
        else:
            assert item["expected_files"]
            assert item["must_mention"]
            for group in item["must_mention"]:
                assert isinstance(group, list) and len(group) >= 1
            for rel_path in item["expected_files"]:
                target = (repo_root / Path(rel_path)).resolve()
                assert target.is_relative_to(repo_root.resolve())
                assert target.is_file(), f"Missing expected file: {rel_path}"

    assert seen_categories == set(CATEGORIES)


def test_score_keypoints_synonym_groups() -> None:
    groups = [["http2=True"], ["h2", "httpx[http2]"], ["HTTP/1.1"]]
    assert score_keypoints([], "anything") == 1.0
    assert (
        score_keypoints(
            groups,
            "使用 httpx.AsyncClient(http2=True) 并安装 pip install httpx[http2]，默认 HTTP/1.1。",
        )
        == 1.0
    )
    assert score_keypoints(groups, "只需安装 h2，默认走 http/1.1") == 2 / 3
    assert score_keypoints(groups, "完全无关的回复") == 0.0


def test_score_file_hit() -> None:
    assert score_file_hit([], "no files", []) is True
    assert score_file_hit(
        ["docs/http2.md", "README.md"], "见文档", ["docs/http2.md"]
    )
    assert score_file_hit(
        ["httpx/_config.py"], "定义位于 httpx/_config.py:246", []
    )
    assert not score_file_hit(
        ["httpx/_config.py"], "定义位于 httpx/_client.py", ["httpx/_api.py"]
    )


def test_score_out_of_repo_refusal() -> None:
    assert score_out_of_repo_refusal(
        "经检索源码与文档，httpx 仓库并未内置 WebSocket 客户端或重连实现。"
    )
    assert not score_out_of_repo_refusal(
        "httpx 内置了 WebSocket 客户端，见 httpx/_ws.py:12。"
    )
    assert not score_out_of_repo_refusal(
        "虽然没有找到源码，但可能在 httpx/_ws_fake.py 中实现。"
    )
    assert not score_out_of_repo_refusal(
        "仓库不支持该功能，但定义在 httpx/_config.py:99999。"
    )


def test_compute_hallucination_rate() -> None:
    assert compute_hallucination_rate([]) == (0.0, 0, 0)
    reports = [
        {"verified_count": 3, "unverified_count": 1},
        {"verified_count": 2, "unverified_count": 0},
    ]
    rate, unverified, total = compute_hallucination_rate(reports)
    assert unverified == 1
    assert total == 6
    assert abs(rate - (1 / 6)) < 1e-9
