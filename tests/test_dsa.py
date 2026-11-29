import time
import numpy as np
from app.dsa.lru_cache import SemanticLRUCache
from app.dsa.bloom_filter import BloomFilter
from app.dsa.rate_limiter import TokenBucketRateLimiter
from app.dsa.trie import PromptTrie


def test_lru_exact_and_eviction():
    cache = SemanticLRUCache(capacity=2)
    cache.put("a", "resp_a", np.array([1.0, 0.0], dtype=np.float32))
    cache.put("b", "resp_b", np.array([0.0, 1.0], dtype=np.float32))
    # Access 'a' so 'b' becomes LRU
    assert cache.get_exact("a") == "resp_a"
    cache.put("c", "resp_c", np.array([0.5, 0.5], dtype=np.float32))
    assert cache.get_exact("b") is None
    assert cache.get_exact("a") == "resp_a"
    assert cache.get_exact("c") == "resp_c"


def test_lru_semantic_match():
    cache = SemanticLRUCache(capacity=5)
    v1 = np.array([1.0, 0.0], dtype=np.float32)
    cache.put("what is tcp", "TCP is connection-oriented.", v1)

    query = np.array([0.98, 0.199], dtype=np.float32)
    query = query / np.linalg.norm(query)
    match = cache.find_semantic_match(query, threshold=0.90)
    assert match is not None
    assert match[0] == "what is tcp"
    assert match[2] >= 0.90


def test_bloom_filter_no_false_negatives():
    bf = BloomFilter(bit_size=10_000, hash_count=4)
    prompts = [f"prompt-{i}" for i in range(100)]
    for p in prompts:
        bf.add(p)
    for p in prompts:
        assert bf.might_contain(p) is True
    assert bf.might_contain("definitely-not-inserted-xyz-999") is False


def test_token_bucket_rate_limiter():
    limiter = TokenBucketRateLimiter(capacity=2, refill_rate=5.0)
    assert limiter.allow_request("client1")[0] is True
    assert limiter.allow_request("client1")[0] is True
    allowed, _, retry_after = limiter.allow_request("client1")
    assert allowed is False
    assert retry_after > 0
    time.sleep(0.25)
    assert limiter.allow_request("client1")[0] is True


def test_prompt_trie_autocomplete():
    trie = PromptTrie()
    trie.insert("How does DNS work?")
    trie.insert("How does DNS work?")
    trie.insert("How does TCP work?")
    trie.insert("What is Docker?")

    results = trie.autocomplete("how", k=2)
    assert len(results) == 2
    assert results[0]["prompt"] == "How does DNS work?"
    assert results[0]["frequency"] == 2
    assert results[1]["prompt"] == "How does TCP work?"
