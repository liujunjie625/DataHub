"""knowledge_base.py - RAG (Retrieval Augmented Generation) module.

Provides document indexing and semantic search using the same embedding
infrastructure as DynamicFewShot. Documents are stored in a /knowledge
directory and searched when the agent needs domain-specific information.
"""
import json
import logging
import os
import re
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)

KNOWLEDGE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "knowledge")
os.makedirs(KNOWLEDGE_DIR, exist_ok=True)

INDEX_FILE = os.path.join(KNOWLEDGE_DIR, "_index.json")


class KnowledgeBase:
    """Semantic search over domain documents using embeddings."""

    def __init__(self):
        self.documents = []          # list of {"id": str, "title": str, "content": str, "source": str}
        self.chunks = []             # list of {"doc_id": str, "text": str, "chunk_index": int}
        self.chunk_embeddings = None
        self.embedder = None         # lazy-loaded from DynamicFewShot
        self._loaded = False

    # ------------------------------------------------------------------
    # Embedding
    # ------------------------------------------------------------------

    def _ensure_embedder(self):
        """Lazy-load embedder, reusing the same model as DynamicFewShot."""
        if self.embedder is not None:
            return True
        try:
            from src.dynamic_fewshot import get_embedder
            self.embedder = get_embedder()
            return True
        except Exception as e:
            logger.warning("Embedder unavailable for knowledge base: %s", e)
            return False

    # ------------------------------------------------------------------
    # Document loading
    # ------------------------------------------------------------------

    def load_directory(self, directory=None):
        """Load all text/markdown files from the knowledge directory."""
        if directory is None:
            directory = KNOWLEDGE_DIR
        if not os.path.isdir(directory):
            logger.warning("Knowledge directory not found: %s", directory)
            return 0

        count = 0
        for root, dirs, files in os.walk(directory):
            for fname in files:
                if fname.startswith("_") or fname.startswith("."):
                    continue
                fpath = os.path.join(root, fname)
                ext = os.path.splitext(fname)[1].lower()
                if ext in (".txt", ".md", ".markdown", ".json", ".csv"):
                    try:
                        with open(fpath, "r", encoding="utf-8") as f:
                            text = f.read()
                        title = os.path.splitext(fname)[0]
                        self.add_document(title, text, source=fname)
                        count += 1
                    except Exception as e:
                        logger.warning("Failed to load %s: %s", fname, e)
        if count > 0:
            self._build_index()
        logger.info("Loaded %d documents from %s", count, directory)
        return count

    def add_document(self, title, content, source=""):
        """Add a single document, chunk it, and optionally rebuild index."""
        doc_id = f"doc_{len(self.documents)}"
        self.documents.append({
            "id": doc_id,
            "title": title,
            "content": content,
            "source": source,
        })
        # Chunk the document
        for i, chunk_text in enumerate(self._chunk_text(content)):
            self.chunks.append({
                "doc_id": doc_id,
                "text": chunk_text[:2000],  # max chunk size
                "chunk_index": i,
            })

    def _chunk_text(self, text, max_chunk_size=1500, overlap=150):
        """Split text into overlapping chunks by paragraph boundaries."""
        # First split by double newlines (paragraphs)
        paragraphs = re.split(r"\n\s*\n", text)
        chunks = []
        current = ""
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            if len(current) + len(para) < max_chunk_size:
                current += ("\n\n" + para) if current else para
            else:
                if current:
                    chunks.append(current)
                # If a single paragraph is too long, split by sentences
                if len(para) > max_chunk_size:
                    sentences = re.split(r"(?<=[.!?。！？])\s+", para)
                    sub_chunk = ""
                    for sent in sentences:
                        if len(sub_chunk) + len(sent) < max_chunk_size:
                            sub_chunk += sent
                        else:
                            if sub_chunk:
                                chunks.append(sub_chunk)
                            sub_chunk = sent
                    if sub_chunk:
                        chunks.append(sub_chunk)
                else:
                    current = para
        if current:
            chunks.append(current)
        return chunks

    def _build_index(self):
        """Build embedding index for all chunks."""
        if not self.chunks:
            return
        if not self._ensure_embedder():
            logger.warning("Cannot build index: embedder unavailable")
            return
        try:
            texts = [c["text"] for c in self.chunks]
            self.chunk_embeddings = self.embedder.encode(
                texts, convert_to_tensor=False
            )
            logger.info("Built index for %d chunks", len(self.chunks))
            self._save_index()
        except Exception as e:
            logger.warning("Failed to build index: %s", e)

    def _save_index(self):
        """Persist document metadata (embeddings are recomputed on load)."""
        data = {
            "documents": self.documents,
            "chunks": self.chunks,
        }
        try:
            with open(INDEX_FILE, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning("Failed to save index: %s", e)

    def _load_index(self):
        """Load previously saved document metadata."""
        if not os.path.exists(INDEX_FILE):
            return False
        try:
            with open(INDEX_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.documents = data.get("documents", [])
            self.chunks = data.get("chunks", [])
            if self.chunks and self._ensure_embedder():
                self._build_index()
            self._loaded = True
            logger.info("Loaded index: %d docs, %d chunks",
                        len(self.documents), len(self.chunks))
            return True
        except Exception as e:
            logger.warning("Failed to load index: %s", e)
            return False

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(self, query, top_k=5):
        """Semantic search: return top-k relevant chunks.

        Returns:
            list of {"doc_title": str, "text": str, "score": float, "source": str}
        """
        if not self._ensure_embedder():
            return self._keyword_search(query, top_k)

        if self.chunk_embeddings is None or len(self.chunk_embeddings) == 0:
            # Try to build or fall back
            if self.chunks:
                self._build_index()
            if self.chunk_embeddings is None or len(self.chunk_embeddings) == 0:
                return self._keyword_search(query, top_k)

        try:
            q_emb = self.embedder.encode([query], convert_to_tensor=False)
            similarities = cosine_similarity(q_emb, self.chunk_embeddings)[0]
            top_indices = np.argsort(similarities)[-top_k:][::-1]

            results = []
            for idx in top_indices:
                score = float(similarities[idx])
                if score < 0.1:  # too low relevance
                    continue
                chunk = self.chunks[idx]
                doc = next(
                    (d for d in self.documents if d["id"] == chunk["doc_id"]),
                    None
                )
                results.append({
                    "doc_title": doc["title"] if doc else "unknown",
                    "text": chunk["text"],
                    "score": round(score, 3),
                    "source": doc["source"] if doc else "",
                })
            return results
        except Exception as e:
            logger.warning("Semantic search failed: %s, falling back to keyword", e)
            return self._keyword_search(query, top_k)

    def _keyword_search(self, query, top_k=5):
        """Fallback keyword-based search."""
        keywords = set(query.lower().split())
        scored = []
        for chunk in self.chunks:
            text_lower = chunk["text"].lower()
            score = sum(1 for kw in keywords if kw in text_lower)
            if score > 0:
                scored.append((score, chunk))
        scored.sort(key=lambda x: x[0], reverse=True)
        results = []
        for score, chunk in scored[:top_k]:
            doc = next(
                (d for d in self.documents if d["id"] == chunk["doc_id"]),
                None
            )
            results.append({
                "doc_title": doc["title"] if doc else "unknown",
                "text": chunk["text"],
                "score": float(score),
                "source": doc["source"] if doc else "",
            })
        return results

    def search_formatted(self, query, top_k=5):
        """Search and return formatted context for LLM."""
        results = self.search(query, top_k=top_k)
        if not results:
            return ""
        parts = []
        for i, r in enumerate(results):
            parts.append(
                f"[Document {i+1}: {r['doc_title']} (relevance: {r['score']})]\n"
                f"{r['text'][:800]}\n"
            )
        return "\n".join(parts)

    @property
    def is_ready(self):
        return self.embedder is not None and len(self.chunks) > 0


# Singleton
_kb_instance = None


def get_knowledge_base():
    """Get or create the global knowledge base instance."""
    global _kb_instance
    if _kb_instance is None:
        _kb_instance = KnowledgeBase()
        _kb_instance._load_index()
        # Auto-load any files in the knowledge directory
        new_count = _kb_instance.load_directory()
        if new_count > 0 or not _kb_instance.is_ready:
            pass  # already loaded
    return _kb_instance


if __name__ == "__main__":
    # Quick test
    kb = get_knowledge_base()
    print(f"Documents: {len(kb.documents)}, Chunks: {len(kb.chunks)}")
    print(f"Ready: {kb.is_ready}")
    if kb.is_ready:
        results = kb.search("database schema", top_k=3)
        for r in results:
            print(f"  [{r['score']:.3f}] {r['doc_title']}: {r['text'][:100]}...")
