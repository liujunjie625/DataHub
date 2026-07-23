# dynamic_fewshot.py
import os
# HuggingFace 镜像（必须在 import sentence_transformers 之前设置）
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import json
import logging
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from config import EMBEDDING_MODEL, FEWSHOT_DATA_PATH
from sentence_transformers import SentenceTransformer  # 必须在 config 之后导入

logger = logging.getLogger(__name__)

class DynamicFewShot:
    def __init__(self):
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        self.examples = self._load_examples()
        if self.examples:
            self.question_embeddings = self.embedder.encode(
                [ex["question"] for ex in self.examples], convert_to_tensor=False
            )
        else:
            self.question_embeddings = np.array([])

    def _load_examples(self):
        try:
            with open(FEWSHOT_DATA_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            logger.warning(f"Few-shot file not found: {FEWSHOT_DATA_PATH}, using empty.")
            return []
        except json.JSONDecodeError:
            logger.error("Invalid JSON in few-shot file.")
            return []

    def retrieve(self, question, top_k=3):
        if not self.examples:
            return []
        q_emb = self.embedder.encode([question], convert_to_tensor=False)
        similarities = cosine_similarity(q_emb, self.question_embeddings)[0]
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        return [self.examples[i] for i in top_indices]

    def add_example(self, question, sql, schema=""):
        new_ex = {"question": question, "sql": sql, "schema": schema}
        self.examples.append(new_ex)
        new_emb = self.embedder.encode([question], convert_to_tensor=False)
        if len(self.question_embeddings) == 0:
            self.question_embeddings = new_emb
        else:
            self.question_embeddings = np.vstack([self.question_embeddings, new_emb])
        with open(FEWSHOT_DATA_PATH, "w", encoding="utf-8") as f:
            json.dump(self.examples, f, ensure_ascii=False, indent=2)