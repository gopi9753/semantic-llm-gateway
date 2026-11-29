import heapq
import threading
from typing import List, Tuple


class TrieNode:
    __slots__ = ("children", "is_end", "freq", "prompt")

    def __init__(self):
        self.children: dict[str, "TrieNode"] = {}
        self.is_end: bool = False
        self.freq: int = 0
        self.prompt: str = ""


class PromptTrie:
    """
    Trie + Min-Heap for real-time predictive prompt autocomplete.
    - Insert: O(L) where L is prompt length
    - Top-K Autocomplete: O(P + M log K) using a bounded Min-Heap of size K
    """

    def __init__(self):
        self.root = TrieNode()
        self.lock = threading.Lock()

    def insert(self, prompt: str) -> None:
        normalized = prompt.strip().lower()
        if not normalized:
            return

        with self.lock:
            node = self.root
            for char in normalized:
                if char not in node.children:
                    node.children[char] = TrieNode()
                node = node.children[char]
            node.is_end = True
            node.freq += 1
            node.prompt = prompt.strip()

    def autocomplete(self, prefix: str, k: int = 5) -> List[dict]:
        normalized = prefix.strip().lower()
        if not normalized:
            return []

        with self.lock:
            node = self.root
            for char in normalized:
                if char not in node.children:
                    return []
                node = node.children[char]

            # Min-heap of size K: stores (frequency, prompt_text)
            min_heap: List[Tuple[int, str]] = []

            def dfs(curr: TrieNode):
                if curr.is_end:
                    entry = (curr.freq, curr.prompt)
                    if len(min_heap) < k:
                        heapq.heappush(min_heap, entry)
                    elif curr.freq > min_heap[0][0]:
                        heapq.heapreplace(min_heap, entry)
                for child in curr.children.values():
                    dfs(child)

            dfs(node)

            # Sort descending by frequency
            results = sorted(min_heap, key=lambda x: (-x[0], x[1]))
            return [{"prompt": text, "frequency": freq} for freq, text in results]
