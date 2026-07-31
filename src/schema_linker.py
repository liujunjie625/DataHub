# schema_linker.py
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

import logging
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from src.config import TOP_K_TABLES, TOP_K_COLUMNS, SCHEMA_LINK_THRESHOLD
from src.dynamic_fewshot import get_embedder

logger = logging.getLogger(__name__)


class SchemaLinker:
    """Semantic schema linker that works with a single :class:`Database` or
    :class:`MultiDatabase`.  When multiple databases are present, table
    names are stored as ``db.table`` and the linker can match across all
    of them in one pass."""

    def __init__(self, db):
        self.db = db
        self.embedder = None
        self.embedder_error = None
        self.table_names = []
        self.table_descriptions = []
        self.column_map = {}
        self.column_embeddings = {}
        self.table_embeddings = None

        try:
            self.embedder = get_embedder()
        except Exception as e:
            self.embedder_error = str(e)
            logger.warning("Embedding model unavailable, schema linking degraded: %s", e)

        try:
            self.table_names = db.get_table_names()
        except Exception as e:
            logger.warning("Cannot fetch table names: %s", e)
            self.table_names = []

        for table in self.table_names:
            try:
                cols = [col["name"] for col in db.get_columns(table)]
            except Exception:
                cols = []
            self.column_map[table] = cols
            # description includes db-qualified table name so the embedder
            # can learn which database each table lives in
            desc = f"{table} {' '.join(cols)}" if cols else table
            self.table_descriptions.append(desc)

        if self.embedder is not None and self.table_descriptions:
            try:
                self.table_embeddings = self.embedder.encode(
                    self.table_descriptions, convert_to_tensor=False
                )
                for table in self.table_names:
                    cols = self.column_map.get(table, [])
                    if cols:
                        self.column_embeddings[table] = self.embedder.encode(
                            cols, convert_to_tensor=False
                        )
            except Exception as e:
                logger.warning("Failed to compute table embeddings: %s", e)
                self.table_embeddings = None

    @property
    def is_ready(self) -> bool:
        return self.embedder is not None and self.table_embeddings is not None

    def link(self, question):
        if self.embedder is None or self.table_embeddings is None:
            return self._fallback_link()

        try:
            q_emb = self.embedder.encode([question], convert_to_tensor=False)
            table_sims = cosine_similarity(q_emb, self.table_embeddings)[0]
            top_table_indices = np.argsort(table_sims)[-TOP_K_TABLES:][::-1]
            selected_tables = [
                self.table_names[i] for i in top_table_indices
                if table_sims[i] > SCHEMA_LINK_THRESHOLD
            ]
            if not selected_tables:
                best_idx = int(np.argmax(table_sims))
                selected_tables = [self.table_names[best_idx]]

            linked_info = []
            for table in selected_tables:
                cols = self.column_map.get(table, [])
                # table is already "db.table" when using MultiDatabase
                if cols and table in self.column_embeddings:
                    col_embs = self.column_embeddings[table]
                    col_sims = cosine_similarity(q_emb, col_embs)[0]
                    top_col_indices = np.argsort(col_sims)[-TOP_K_COLUMNS:][::-1]
                    selected_cols = [
                        cols[i] for i in top_col_indices
                        if col_sims[i] > SCHEMA_LINK_THRESHOLD
                    ]
                    if selected_cols:
                        linked_info.append(
                            f"Table {table}: columns {', '.join(selected_cols)}"
                        )
                    else:
                        linked_info.append(
                            f"Table {table}: columns {', '.join(cols)}"
                        )
                else:
                    linked_info.append(f"Table {table}: columns {', '.join(cols)}")
            return "\n".join(linked_info) if linked_info else "未找到相关表。"
        except Exception as e:
            logger.warning("Schema linking failed: %s", e)
            return self._fallback_link()

    def _fallback_link(self):
        if not self.table_names:
            return "数据库表结构不可用（请检查数据库连接）。"
        parts = []
        for table in self.table_names:
            cols = self.column_map.get(table, [])
            parts.append(f"Table {table}: columns {', '.join(cols)}")
        return "\n".join(parts)