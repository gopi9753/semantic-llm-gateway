# Semantic LLM Cache & API Gateway

A zero-cost, high-performance AI proxy server built from scratch with core **Data Structures & Algorithms (DSA)** to slash LLM latency and eliminate redundant API token costs.

## Core DSA Implemented From Scratch
- **Doubly Linked List + Hash Map (`app/dsa/lru_cache.py`)**: $O(1)$ exact cache lookup/eviction + cosine similarity semantic search.
- **Bloom Filter (`app/dsa/bloom_filter.py`)**: Bit-array probabilistic structure with double hashing for $O(1)$ cache-miss checks.
- **Token Bucket (`app/dsa/rate_limiter.py`)**: $O(1)$ per-client API rate limiter with burst capacity and smooth refill.
- **Trie + Min-Heap (`app/dsa/trie.py`)**: Real-time Top-$K$ predictive prompt autocomplete.

## Quick Start ($0 Cost)
```bash
# 1. Create and activate virtual environment
python -m venv venv
# Windows PowerShell: .\venv\Scripts\Activate.ps1
# macOS/Linux:        source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Configure Gemini API Key
cp .env.example .env

# 4. Run DSA unit tests
pytest -v

# 5. Start the API Gateway & Live Dashboard
uvicorn app.main:app --reload
```

- **Live Dashboard:** `http://127.0.0.1:8000/`
- **Swagger API Docs:** `http://127.0.0.1:8000/docs`

## Run Benchmark
In a second terminal:
```bash
python benchmark.py
```

## Docker
```bash
docker build -t semantic-llm-gateway .
docker run -p 8000:8000 semantic-llm-gateway
```
