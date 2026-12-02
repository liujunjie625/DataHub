# -*- coding: utf-8 -*-
"""知识库索引持久化回归:向量缓存命中/失效重建/目录扫描去重。"""
import json

import numpy as np
import pytest

import src.knowledge_base as kb_mod
from src.knowledge_base import KnowledgeBase


class FakeEmbedder:
    """确定性假向量:记录调用次数,便于断言"有没有重算"。"""

    def __init__(self):
        self.encode_calls = 0

    def encode(self, texts, convert_to_tensor=False):
        self.encode_calls += 1
        return np.array(
            [[len(t) % 7, t.count("a"), t.count("b"), 1.0] for t in texts],
            dtype=np.float32,
        )


@pytest.fixture
def kb_paths(monkeypatch, tmp_path):
    monkeypatch.setattr(kb_mod, "INDEX_FILE", str(tmp_path / "_index.json"))
    monkeypatch.setattr(kb_mod, "EMB_FILE", str(tmp_path / "_index.npy"))
    return tmp_path


def _make_kb(embedder=None):
    kb = KnowledgeBase()
    kb.embedder = embedder or FakeEmbedder()  # _ensure_embedder 见 embedder 非空即放行
    return kb


def test_embeddings_restored_from_disk_without_recompute(kb_paths):
    fake = FakeEmbedder()  # 同一 embedder 跨实例共享,才能比较调用计数
    kb = _make_kb(fake)
    kb.add_document("guide", "aaa bbb\n\nccc ddd eee")
    kb._build_index()
    base_calls = fake.encode_calls
    assert kb.chunks and np.load(kb_paths / "_index.npy").shape[0] == len(kb.chunks)

    kb2 = _make_kb(fake)
    assert kb2._load_index() is True
    assert kb2.chunk_embeddings is not None
    # 关键:启动恢复走磁盘缓存,不再为 chunks 重新算 embedding
    assert fake.encode_calls == base_calls
    # 检索照常可用(仅查询向量需要现算一次)
    results = kb2.search("aaa b", top_k=2)
    assert results and results[0]["score"] > 0
    assert fake.encode_calls == base_calls + 1


def test_stale_fingerprint_triggers_rebuild(kb_paths):
    fake = FakeEmbedder()
    kb = _make_kb(fake)
    kb.add_document("guide", "aaa bbb")
    kb._build_index()
    base = fake.encode_calls

    # 篡改指纹 → 模拟分块内容与缓存不符
    idx = kb_paths / "_index.json"
    data = json.loads(idx.read_text(encoding="utf-8"))
    data["fingerprint"] = "stale"
    idx.write_text(json.dumps(data), encoding="utf-8")

    kb2 = _make_kb(fake)
    kb2._load_index()
    assert fake.encode_calls == base + 1  # 触发重算
    data = json.loads(idx.read_text(encoding="utf-8"))
    assert data["fingerprint"] != "stale"  # 并写回新指纹


def test_load_directory_skips_unchanged_and_replaces_changed(kb_paths):
    doc = kb_paths / "doc.md"
    doc.write_text("hello world\n\nsecond para", encoding="utf-8")

    kb = _make_kb()
    kb.load_directory(str(kb_paths))
    calls1, chunks1 = kb.embedder.encode_calls, len(kb.chunks)
    assert chunks1 > 0

    # 内容未变:不重复切块、不重算向量(修复的是重启即全量重算的浪费)
    assert kb.load_directory(str(kb_paths)) == 0
    assert len(kb.chunks) == chunks1
    assert kb.embedder.encode_calls == calls1

    # 内容变更:旧文档整组替换,不会出现新旧 chunk 混排
    doc.write_text("completely different content here", encoding="utf-8")
    assert kb.load_directory(str(kb_paths)) == 1
    assert len(kb.documents) == 1
    sources = {d["id"] for d in kb.documents}
    assert len(sources) == 1  # id 不撞车
