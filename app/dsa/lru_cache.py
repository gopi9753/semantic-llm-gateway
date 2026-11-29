import threading
from typing import Optional, Tuple
import numpy as np


class Node:
    """Doubly Linked List node storing prompt, response, and normalized embedding."""
    __slots__ = ("key", "value", "embedding", "prev", "next")

    def __init__(self, key: str, value: str, embedding: Optional[np.ndarray] = None):
        self.key = key
        self.value = value
        self.embedding = embedding
        self.prev: Optional["Node"] = None
        self.next: Optional["Node"] = None


class SemanticLRUCache:
    """
    Custom LRU Cache using a Doubly Linked List + Hash Map.
    - Exact get/put: O(1) time
    - Semantic search: O(N) dot product over normalized cached embeddings
    """

    def __init__(self, capacity: int = 500):
        if capacity <= 0:
            raise ValueError("Capacity must be positive.")
        self.capacity = capacity
        self.map: dict[str, Node] = {}
        self.lock = threading.Lock()

        # Sentinel head (Most Recently Used) and tail (Least Recently Used)
        self.head = Node("", "")
        self.tail = Node("", "")
        self.head.next = self.tail
        self.tail.prev = self.head

    def _remove(self, node: Node) -> None:
        prev_node, next_node = node.prev, node.next
        if prev_node and next_node:
            prev_node.next = next_node
            next_node.prev = prev_node

    def _add_to_front(self, node: Node) -> None:
        first = self.head.next
        node.prev = self.head
        node.next = first
        self.head.next = node
        if first:
            first.prev = node

    def get_exact(self, key: str) -> Optional[str]:
        with self.lock:
            node = self.map.get(key)
            if not node:
                return None
            self._remove(node)
            self._add_to_front(node)
            return node.value

    def find_semantic_match(
        self, query_embedding: np.ndarray, threshold: float = 0.82
    ) -> Optional[Tuple[str, str, float]]:
        """
        Finds the closest semantically similar cached prompt using cosine similarity.
        Since embeddings are L2-normalized, cosine similarity == dot product.
        Returns (matched_prompt, cached_response, similarity_score) or None.
        """
        with self.lock:
            best_node: Optional[Node] = None
            best_score: float = -1.0

            curr = self.head.next
            while curr and curr != self.tail:
                if curr.embedding is not None:
                    score = float(np.dot(query_embedding, curr.embedding))
                    if score > best_score:
                        best_score = score
                        best_node = curr
                curr = curr.next

            if best_node and best_score >= threshold:
                self._remove(best_node)
                self._add_to_front(best_node)
                return best_node.key, best_node.value, round(best_score, 4)

            return None

    def put(self, key: str, value: str, embedding: Optional[np.ndarray] = None) -> None:
        with self.lock:
            if key in self.map:
                existing = self.map[key]
                existing.value = value
                existing.embedding = embedding
                self._remove(existing)
                self._add_to_front(existing)
                return

            new_node = Node(key, value, embedding)
            self.map[key] = new_node
            self._add_to_front(new_node)

            if len(self.map) > self.capacity:
                lru_node = self.tail.prev
                if lru_node and lru_node != self.head:
                    self._remove(lru_node)
                    del self.map[lru_node.key]

    def size(self) -> int:
        with self.lock:
            return len(self.map)
