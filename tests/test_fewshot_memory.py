"""长期记忆（few-shot 自动案例库）：种子只读、自动沉淀去重、FIFO 上限、相似度阈值。

不依赖 embedding 模型：用 load_embedder=False 构造，retrieve 走纯逻辑。
"""

import json

import numpy as np
import pytest

import src.dynamic_fewshot as df
from src.dynamic_fewshot import DynamicFewShot


@pytest.fixture
def paths(tmp_path, monkeypatch):
    seed = tmp_path / "seed.json"
    auto = tmp_path / "auto.json"
    seed.write_text(json.dumps([
        {"question": "有哪些学生", "sql": "SELECT name FROM student", "schema": "student"},
    ], ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(df, "FEWSHOT_DATA_PATH", str(seed))
    monkeypatch.setattr(df, "FEWSHOT_AUTO_PATH", str(auto))
    return seed, auto


def _seed_bytes(seed):
    return seed.read_bytes()


def test_seed_and_auto_both_loaded(paths):
    seed, _ = paths
    fs = DynamicFewShot(load_embedder=False)
    fs.add_example("有多少老师", "SELECT COUNT(*) FROM teacher")
    reloaded = DynamicFewShot(load_embedder=False)
    qs = {ex["question"] for ex in reloaded.examples}
    assert "有哪些学生" in qs and "有多少老师" in qs


def test_seed_file_never_modified(paths):
    seed, _ = paths
    before = _seed_bytes(seed)
    fs = DynamicFewShot(load_embedder=False)
    fs.add_example("新问题", "SELECT 1")
    assert seed.read_bytes() == before, "种子文件被运行时改动了"


def test_auto_persisted_to_separate_file(paths):
    _, auto = paths
    fs = DynamicFewShot(load_embedder=False)
    fs.add_example("新问题", "SELECT 1", schema="sales_db")
    data = json.loads(auto.read_text(encoding="utf-8"))
    assert data[0]["source"] == "auto"
    assert data[0]["question"] == "新问题"


def test_dedup_exact_pair(paths):
    fs = DynamicFewShot(load_embedder=False)
    assert fs.add_example("问题A", "SELECT a") is True
    assert fs.add_example("问题A", "SELECT a") is False
    assert fs.add_example(" 问题A ", " SELECT a ") is False, "应先去空格再去重"
    assert fs.add_example("问题A", "SELECT b") is True, "同问不同 SQL 视为新案例"
    _, auto = paths
    assert len(json.loads(auto.read_text(encoding="utf-8"))) == 2


def test_empty_input_rejected(paths):
    fs = DynamicFewShot(load_embedder=False)
    assert fs.add_example("", "SELECT 1") is False
    assert fs.add_example("问题", "   ") is False


def test_fifo_evicts_oldest_auto_only(paths, monkeypatch):
    monkeypatch.setattr(df, "FEWSHOT_MAX_AUTO", 2)
    fs = DynamicFewShot(load_embedder=False)
    n_seed = len(fs.examples)
    fs.add_example("q1", "SELECT 1")
    fs.add_example("q2", "SELECT 2")
    fs.add_example("q3", "SELECT 3")  # 挤掉 q1
    auto_qs = [ex["question"] for ex in fs.examples if ex.get("source") == "auto"]
    assert auto_qs == ["q2", "q3"]
    assert len(fs.examples) == n_seed + 2, "种子不受 FIFO 影响"


def test_embeddings_stay_aligned_on_fifo(paths, monkeypatch):
    """有 embedder 时，FIFO 淘汰须同步删除对应向量行，保持行号对齐。"""
    monkeypatch.setattr(df, "FEWSHOT_MAX_AUTO", 2)
    fs = DynamicFewShot(load_embedder=False)
    fake = type("E", (), {})()
    counter = {"n": 0}

    def encode(texts, convert_to_tensor=False):
        counter["n"] += 1
        return np.array([[float(counter["n"])]])  # 每条唯一，便于验证对齐

    fake.encode = encode
    fs.embedder = fake
    fs.question_embeddings = np.array([[0.0]])  # 种子 1 条
    fs.add_example("q1", "SELECT 1")
    fs.add_example("q2", "SELECT 2")
    fs.add_example("q3", "SELECT 3")  # 挤掉 q1
    assert len(fs.examples) == fs.question_embeddings.shape[0]
    remaining_auto = [ex["question"] for ex in fs.examples if ex.get("source") == "auto"]
    assert remaining_auto == ["q2", "q3"]


def test_retrieve_respects_min_sim_without_embedder(paths):
    fs = DynamicFewShot(load_embedder=False)
    assert fs.retrieve("任意问题") == []          # embedder 未就绪
    assert fs.is_ready is False


def test_retrieve_filters_by_similarity(paths):
    """用假 embedder 验证 min_sim 过滤与 top_k 排序。"""
    fs = DynamicFewShot(load_embedder=False)
    fs.examples = [
        {"question": "a", "sql": "1", "schema": ""},
        {"question": "b", "sql": "2", "schema": ""},
        {"question": "c", "sql": "3", "schema": ""},
    ]
    fake = type("E", (), {})()
    # 相似度：a=0.9, b=0.5, c=0.2
    fs.embedder = fake
    fake.encode = lambda texts, convert_to_tensor=False: np.array([[1.0]])
    fs.question_embeddings = np.array([[0.9], [0.5], [0.2]])
    import src.dynamic_fewshot as _df
    orig = _df.cosine_similarity
    _df.cosine_similarity = lambda a, b: b.T.reshape(1, -1)  # 直接返回相似度
    try:
        got = fs.retrieve("q", top_k=3, min_sim=0.4)
        assert [ex["question"] for ex in got] == ["a", "b"]
        assert fs.retrieve("q", top_k=1, min_sim=0.0)[0]["question"] == "a"
    finally:
        _df.cosine_similarity = orig
