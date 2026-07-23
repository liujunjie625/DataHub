# schema_linker.py
import os
# HuggingFace 镜像（必须在 import sentence_transformers 之前设置）
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import logging
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from config import TOP_K_TABLES, TOP_K_COLUMNS, EMBEDDING_MODEL, SCHEMA_LINK_THRESHOLD
from sentence_transformers import SentenceTransformer  # 必须在 config 之后导入
from database import Database

logger = logging.getLogger(__name__)

class SchemaLinker:
    def __init__(self, db: Database):
        self.db = db
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        self.table_names = db.get_table_names()
        # 用"表名 + 列名"作为表的语义表示，比纯表名匹配更准确
        self.table_descriptions = []
        self.column_map = {}
        self.column_embeddings = {}
        for table in self.table_names:
            cols = [col["name"] for col in db.get_columns(table)]
            self.column_map[table] = cols
            desc = f"{table} {' '.join(cols)}"  # 例: "course id name teacher"
            self.table_descriptions.append(desc)
            if cols:
                self.column_embeddings[table] = self.embedder.encode(cols, convert_to_tensor=False)
        self.table_embeddings = self.embedder.encode(self.table_descriptions, convert_to_tensor=False)

    def link(self, question):
        q_emb = self.embedder.encode([question], convert_to_tensor=False)
        # 粗筛表：用"表名+列名"的描述做语义匹配
        table_sims = cosine_similarity(q_emb, self.table_embeddings)[0]
        top_table_indices = np.argsort(table_sims)[-TOP_K_TABLES:][::-1]
        selected_tables = [self.table_names[i] for i in top_table_indices if table_sims[i] > SCHEMA_LINK_THRESHOLD]
        # 如果全部低于阈值，至少保留相似度最高的表
        if not selected_tables:
            best_idx = int(np.argmax(table_sims))
            selected_tables = [self.table_names[best_idx]]
        # 细筛列
        linked_info = []
        for table in selected_tables:
            cols = self.column_map[table]
            if cols and table in self.column_embeddings:
                col_embs = self.column_embeddings[table]
                col_sims = cosine_similarity(q_emb, col_embs)[0]
                top_col_indices = np.argsort(col_sims)[-TOP_K_COLUMNS:][::-1]
                selected_cols = [cols[i] for i in top_col_indices if col_sims[i] > SCHEMA_LINK_THRESHOLD]
                if selected_cols:
                    linked_info.append(f"Table {table}: columns {', '.join(selected_cols)}")
                else:
                    linked_info.append(f"Table {table}: columns {', '.join(cols)}")
            else:
                linked_info.append(f"Table {table}: columns {', '.join(cols)}")
        return "\n".join(linked_info) if linked_info else "未找到相关表。"

    def filter_schema_text(self, question, full_schema_text):
        return self.link(question)