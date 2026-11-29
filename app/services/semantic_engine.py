import sqlite3
import numpy as np
from sentence_transformers import SentenceTransformer

from app.dsa.lru_cache import SemanticLRUCache
from app.dsa.bloom_filter import BloomFilter
from app.dsa.trie import PromptTrie


class SemanticCacheEngine:
    """
    Coordinates:
      1. Bloom Filter (O(1) exact miss check)
      2. Custom LRU Cache (O(1) exact hit + Semantic cosine similarity hit)
      3. Prompt Trie + Min-Heap (Predictive autocomplete)
      4. SQLite (Zero-cost durable storage across restarts)
    """

    def __init__(
        self,
        db_path: str = "cache.db",
        capacity: int = 500,
        similarity_threshold: float = 0.82,
    ):
        self.db_path = db_path
        self.similarity_threshold = similarity_threshold

        # Local CPU embedding model ($0 cost, ~80MB download once)
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")

        self.lru = SemanticLRUCache(capacity=capacity)
        self.bloom = BloomFilter(bit_size=100_000, hash_count=5)
        self.trie = PromptTrie()

        self._init_db()
        self._warm_cache_from_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS prompt_cache (
                    prompt TEXT PRIMARY KEY,
                    response TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.commit()

    def _warm_cache_from_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT prompt, response, embedding FROM prompt_cache ORDER BY created_at ASC"
            ).fetchall()

        for prompt, response, emb_blob in rows:
            emb = np.frombuffer(emb_blob, dtype=np.float32)
            self.lru.put(prompt, response, emb)
            self.bloom.add(prompt)
            self.trie.insert(prompt)

    def _embed(self, text: str) -> np.ndarray:
        vec = self.embedder.encode(text, normalize_embeddings=True)
        return np.asarray(vec, dtype=np.float32)

    def lookup(self, prompt: str):
        normalized = prompt.strip().lower()
        self.trie.insert(prompt)

        # Stage 1: O(1) Bloom Filter + O(1) LRU Hash Map Exact Check
        if self.bloom.might_contain(normalized):
            exact_hit = self.lru.get_exact(normalized)
            if exact_hit is not None:
                return {
                    "status": "EXACT_HIT",
                    "response": exact_hit,
                    "matched_prompt": normalized,
                    "similarity": 1.0,
                    "embedding": None,
                }

        # Stage 2: Semantic Similarity Search over LRU Cache
        query_emb = self._embed(normalized)
        semantic_hit = self.lru.find_semantic_match(
            query_emb, threshold=self.similarity_threshold
        )
        if semantic_hit is not None:
            matched_prompt, cached_resp, score = semantic_hit
            return {
                "status": "SEMANTIC_HIT",
                "response": cached_resp,
                "matched_prompt": matched_prompt,
                "similarity": score,
                "embedding": query_emb,
            }

        # Stage 3: Cache Miss
        return {
            "status": "MISS",
            "response": None,
            "matched_prompt": None,
            "similarity": 0.0,
            "embedding": query_emb,
        }

    def store(self, prompt: str, response: str, embedding: np.ndarray) -> None:
        normalized = prompt.strip().lower()
        self.lru.put(normalized, response, embedding)
        self.bloom.add(normalized)

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO prompt_cache (prompt, response, embedding)
                VALUES (?, ?, ?)
                """,
                (normalized, response, embedding.tobytes()),
            )
            conn.commit()
