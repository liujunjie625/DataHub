# dynamic_fewshot.py
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

import json
import logging
import time
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from src.config import (
    EMBEDDING_MODEL,
    FEWSHOT_AUTO_PATH,
    FEWSHOT_DATA_PATH,
    FEWSHOT_MAX_AUTO,
)

logger = logging.getLogger(__name__)

_EMBEDDER = None
_EMBEDDER_ERROR = None


def _is_model_cached(model_name):
    """Check if model weight files exist in local HF cache."""
    cache_dir = os.environ.get(
        "HF_HUB_CACHE",
        os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
    )
    safe_name = "models--" + model_name.replace("/", "--")
    model_dir = os.path.join(cache_dir, safe_name)
    if os.path.isdir(model_dir):
        for root, dirs, files in os.walk(model_dir):
            for f in files:
                if f.endswith((".safetensors", ".bin", ".msgpack", ".h5", ".ot")):
                    return True
    return False


def get_embedder(model_name=None):
    """Load SentenceTransformer - local cache first, online as fallback."""
    global _EMBEDDER, _EMBEDDER_ERROR
    if _EMBEDDER is not None:
        return _EMBEDDER
    if _EMBEDDER_ERROR is not None:
        raise _EMBEDDER_ERROR

    if model_name is None:
        model_name = EMBEDDING_MODEL

    # Strategy 1: Local cache (force offline before import)
    if _is_model_cached(model_name):
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            from sentence_transformers import SentenceTransformer
            logger.info("Loading embedding model from local cache...")
            _EMBEDDER = SentenceTransformer(model_name, local_files_only=True)
            logger.info("Embedding model loaded (local).")
            return _EMBEDDER
        except Exception as e:
            logger.warning("Local cache load failed: %s", e)
        finally:
            os.environ.pop("TRANSFORMERS_OFFLINE", None)
            os.environ.pop("HF_HUB_OFFLINE", None)

    # Strategy 2: Online download
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    os.environ.pop("HF_HUB_OFFLINE", None)

    from sentence_transformers import SentenceTransformer

    for attempt in range(1, 4):
        try:
            logger.info(
                "Loading embedding model '%s' online (attempt %d/3)...",
                model_name, attempt
            )
            _EMBEDDER = SentenceTransformer(model_name)
            logger.info("Embedding model loaded (online).")
            return _EMBEDDER
        except Exception as e:
            err_msg = str(e).lower()
            is_network = any(
                kw in err_msg for kw in (
                    "10013", "access permissions", "closed",
                    "name or service not known", "getaddrinfo",
                    "name resolution", "connection", "timed out",
                    "nodename", "dns", "temporary failure",
                    "forbidden", "11004",
                )
            )
            if is_network and attempt < 3:
                time.sleep(2 ** attempt)
            elif attempt == 3:
                break

    _EMBEDDER_ERROR = RuntimeError(
        f"Failed to load '{model_name}'. "
        "Network blocked and model not cached."
    )
    raise _EMBEDDER_ERROR


class DynamicFewShot:
    def __init__(self, load_embedder=True):
        self.embedder = None
        self.embedder_error = None
        self.examples = []
        self.question_embeddings = np.array([])

        try:
            if load_embedder:
                self.load_embedder()
        except Exception as e:
            self.embedder_error = str(e)
            logger.warning("Embedding model unavailable, few-shot disabled: %s", e)

        self.examples = self._load_examples()

        if self.embedder is not None and self.examples:
            try:
                self.question_embeddings = self.embedder.encode(
                    [ex["question"] for ex in self.examples],
                    convert_to_tensor=False
                )
            except Exception as e:
                logger.warning("Failed to encode examples: %s", e)


    def load_embedder(self):
        """Load embedding model. Safe to call multiple times."""
        if self.embedder is not None:
            return  # already loaded
        try:
            self.embedder = get_embedder()
            if self.examples:
                self.question_embeddings = self.embedder.encode(
                    [ex["question"] for ex in self.examples],
                    convert_to_tensor=False
                )
            logger.info("Embedding model loaded via lazy init.")
        except Exception as e:
            self.embedder_error = str(e)
            logger.warning("Embedding model unavailable: %s", e)

    def _load_examples(self):
        """种子案例（Git 里的静态文件，只读） + 长期记忆案例（自动沉淀）。"""
        examples = []
        try:
            with open(FEWSHOT_DATA_PATH, "r", encoding="utf-8") as f:
                seed = json.load(f)
            if isinstance(seed, list):
                examples.extend(seed)
        except FileNotFoundError:
            logger.warning("Few-shot file not found: %s, using empty.", FEWSHOT_DATA_PATH)
        except json.JSONDecodeError:
            logger.error("Invalid JSON in few-shot file.")
        try:
            with open(FEWSHOT_AUTO_PATH, "r", encoding="utf-8") as f:
                auto = json.load(f)
            if isinstance(auto, list):
                for ex in auto:
                    if isinstance(ex, dict) and ex.get("question") and ex.get("sql"):
                        ex = {**ex, "source": "auto"}
                        examples.append(ex)
        except FileNotFoundError:
            pass
        except json.JSONDecodeError:
            logger.error("Invalid JSON in few-shot auto file: %s", FEWSHOT_AUTO_PATH)
        return examples

    def _persist_auto(self):
        """只写自动沉淀的文件；种子文件永远不被运行时改动。"""
        auto = [ex for ex in self.examples if ex.get("source") == "auto"]
        try:
            with open(FEWSHOT_AUTO_PATH, "w", encoding="utf-8") as f:
                json.dump(auto, f, ensure_ascii=False, indent=2)
        except OSError as e:
            logger.warning("Failed to write few-shot auto file: %s", e)

    def retrieve(self, question, top_k=3, min_sim=0.0, prompt_ver=None):
        """返回相似度 >= min_sim 的最多 top_k 条案例（按相似度降序）。

        prompt_ver 传入时启用版本门禁：自动沉淀的案例只保留盖了同版本章的。
        行为规则（SYSTEM_PROMPT）改版后，旧规则下学来的例子会和新规则互相
        矛盾——相似度高时模型抄例子而不是守规则，等于旧行为借记忆复活。
        手选的种子案例不受版本影响；未盖戳的历史自动案例一律视为过期。
        """
        if not self.examples or self.embedder is None:
            return []
        try:
            q_emb = self.embedder.encode([question], convert_to_tensor=False)
            similarities = cosine_similarity(q_emb, self.question_embeddings)[0]
            order = np.argsort(similarities)[::-1]
            out = []
            for i in order:
                if float(similarities[i]) < min_sim:
                    break
                ex = self.examples[i]
                # 先过滤再取 top_k：过期坏例子不许挤占名额
                if prompt_ver is not None and ex.get("source") == "auto" \
                        and ex.get("prompt_ver") != prompt_ver:
                    continue
                out.append(ex)
                if len(out) >= top_k:
                    break
            return out
        except Exception as e:
            logger.warning("Few-shot retrieval failed: %s", e)
            return []

    def add_example(self, question, sql, schema="", source="auto",
                    prompt_ver=None):
        """沉淀一条问答到长期记忆。返回 False 表示重复/空内容（未写入）。"""
        question = (question or "").strip()
        sql = (sql or "").strip()
        if not question or not sql:
            return False
        for ex in self.examples:
            if ex.get("question") == question and ex.get("sql") == sql:
                # 版本门禁会让未盖戳的旧例注入不了；如果旧例内容恰好与当前
                # 规则下的产出一致，就地补盖版本章，免得"正确答案也学不进去"。
                if prompt_ver is not None and ex.get("source") == "auto" \
                        and ex.get("prompt_ver") != prompt_ver:
                    ex["prompt_ver"] = prompt_ver
                    self._persist_auto()
                return False
        new_ex = {"question": question, "sql": sql,
                  "schema": schema, "source": source}
        if prompt_ver is not None:
            new_ex["prompt_ver"] = prompt_ver
        self.examples.append(new_ex)
        if self.embedder is not None:
            try:
                new_emb = self.embedder.encode([question], convert_to_tensor=False)
                if len(self.question_embeddings) == 0:
                    self.question_embeddings = new_emb
                else:
                    self.question_embeddings = np.vstack(
                        [self.question_embeddings, new_emb]
                    )
            except Exception as e:
                logger.warning("Failed to encode new example: %s", e)
        # FIFO：自动案例超过上限就挤掉最老的，防止无限膨胀；种子案例永不动
        auto_idx = [i for i, ex in enumerate(self.examples)
                    if ex.get("source") == "auto"]
        if len(auto_idx) > FEWSHOT_MAX_AUTO:
            drop = sorted(auto_idx[: len(auto_idx) - FEWSHOT_MAX_AUTO])
            old_len = len(self.examples)
            drop_set = set(drop)
            self.examples = [ex for i, ex in enumerate(self.examples)
                             if i not in drop_set]
            if (self.question_embeddings.size
                    and self.question_embeddings.shape[0] == old_len):
                self.question_embeddings = np.delete(
                    self.question_embeddings, drop, axis=0
                )
        self._persist_auto()
        return True

    @property
    def is_ready(self) -> bool:
        return self.embedder is not None