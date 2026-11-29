import httpx

BASE_URL = "http://127.0.0.1:8000"

TEST_PROMPTS = [
    # 1. Initial unique prompts (Expected: MISS)
    "How does a Bloom Filter work in system design?",
    "Explain the difference between TCP and UDP.",
    "What is an LRU cache and its time complexity?",
    # 2. Exact duplicates (Expected: EXACT_HIT via Bloom + LRU HashMap)
    "How does a Bloom Filter work in system design?",
    "Explain the difference between TCP and UDP.",
    # 3. Semantically similar paraphrases (Expected: SEMANTIC_HIT via Cosine Similarity)
    "Can you explain how a bloom filter operates in distributed systems?",
    "Compare TCP vs UDP protocols.",
    "Explain LRU caching and its Big-O complexity.",
]


def run_benchmark():
    print("Running Semantic LLM Gateway Benchmark...\n")
    with httpx.Client(timeout=30.0) as client:
        for i, prompt in enumerate(TEST_PROMPTS, 1):
            r = client.post(f"{BASE_URL}/v1/chat", json={"prompt": prompt})
            data = r.json()
            print(
                f"[{i}] {data['cache_status']:12s} | "
                f"Sim: {data['similarity_score']:<6} | "
                f"Latency: {data['latency_ms']:>6.2f} ms | "
                f"Prompt: {prompt}"
            )

        print("\n--- Autocomplete Test (Prefix: 'how') ---")
        ac = client.get(f"{BASE_URL}/v1/autocomplete", params={"q": "how", "k": 3}).json()
        print(ac)

        print("\n--- Final Gateway Metrics ---")
        m = client.get(f"{BASE_URL}/v1/metrics").json()
        for k, v in m.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    run_benchmark()
