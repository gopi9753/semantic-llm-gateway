import os
import time
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.dsa.rate_limiter import TokenBucketRateLimiter
from app.services.semantic_engine import SemanticCacheEngine
from app.services.llm_client import LLMClient

load_dotenv()

app = FastAPI(
    title="Semantic LLM Cache & API Gateway",
    description="High-performance AI proxy powered by custom LRU, Bloom Filter, Token Bucket, and Trie.",
    version="1.0.0",
)

STATIC_DIR = Path(__file__).parent / "static"

# Initialize core components
cache_engine = SemanticCacheEngine(
    db_path=os.getenv("DB_PATH", "cache.db"),
    capacity=int(os.getenv("CACHE_CAPACITY", "500")),
    similarity_threshold=float(os.getenv("SIMILARITY_THRESHOLD", "0.82")),
)
rate_limiter = TokenBucketRateLimiter(
    capacity=int(os.getenv("RATE_LIMIT_CAPACITY", "20")),
    refill_rate=float(os.getenv("RATE_LIMIT_REFILL_PER_SEC", "2.0")),
)
llm_client = LLMClient()

# Runtime telemetry for resume & dashboard metrics
metrics = {
    "total_requests": 0,
    "exact_hits": 0,
    "semantic_hits": 0,
    "misses": 0,
    "rate_limited": 0,
    "hit_latencies_ms": [],
    "miss_latencies_ms": [],
    "estimated_cost_per_call_usd": 0.002,
}


class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=2, max_length=2000)


class ChatResponse(BaseModel):
    response: str
    cache_status: str
    similarity_score: float
    matched_prompt: str | None
    latency_ms: float


@app.get("/", include_in_schema=False)
def serve_dashboard():
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/v1/chat", response_model=ChatResponse)
async def chat_proxy(payload: ChatRequest, request: Request):
    client_ip = request.client.host if request.client else "anonymous"
    allowed, remaining, retry_after = rate_limiter.allow_request(client_ip)

    if not allowed:
        metrics["rate_limited"] += 1
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded. Retry after {retry_after}s.",
            headers={"Retry-After": str(retry_after)},
        )

    start = time.perf_counter()
    metrics["total_requests"] += 1

    lookup = cache_engine.lookup(payload.prompt)
    status = lookup["status"]

    if status in ("EXACT_HIT", "SEMANTIC_HIT"):
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        metrics["hit_latencies_ms"].append(latency_ms)
        if status == "EXACT_HIT":
            metrics["exact_hits"] += 1
        else:
            metrics["semantic_hits"] += 1

        return ChatResponse(
            response=lookup["response"],
            cache_status=status,
            similarity_score=lookup["similarity"],
            matched_prompt=lookup["matched_prompt"],
            latency_ms=latency_ms,
        )

    # Cache Miss -> Forward to upstream LLM
    llm_response = await llm_client.generate(payload.prompt)
    cache_engine.store(payload.prompt, llm_response, lookup["embedding"])

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    metrics["misses"] += 1
    metrics["miss_latencies_ms"].append(latency_ms)

    return ChatResponse(
        response=llm_response,
        cache_status="MISS",
        similarity_score=0.0,
        matched_prompt=None,
        latency_ms=latency_ms,
    )


@app.get("/v1/autocomplete")
def autocomplete_prompts(
    q: str = Query(..., min_length=1, description="Prompt prefix"),
    k: int = Query(5, ge=1, le=20),
):
    return {
        "prefix": q,
        "suggestions": cache_engine.trie.autocomplete(q, k=k),
    }


@app.get("/v1/metrics")
def get_metrics():
    total = metrics["total_requests"]
    hits = metrics["exact_hits"] + metrics["semantic_hits"]
    hit_rate = round((hits / total) * 100, 2) if total else 0.0

    avg_hit = (
        round(sum(metrics["hit_latencies_ms"]) / len(metrics["hit_latencies_ms"]), 2)
        if metrics["hit_latencies_ms"]
        else 0.0
    )
    avg_miss = (
        round(sum(metrics["miss_latencies_ms"]) / len(metrics["miss_latencies_ms"]), 2)
        if metrics["miss_latencies_ms"]
        else 0.0
    )

    return {
        "total_requests": total,
        "exact_hits": metrics["exact_hits"],
        "semantic_hits": metrics["semantic_hits"],
        "misses": metrics["misses"],
        "cache_hit_rate_percent": hit_rate,
        "avg_cache_hit_latency_ms": avg_hit,
        "avg_llm_miss_latency_ms": avg_miss,
        "estimated_api_cost_saved_usd": round(
            hits * metrics["estimated_cost_per_call_usd"], 4
        ),
        "rate_limited_requests": metrics["rate_limited"],
        "active_lru_entries": cache_engine.lru.size(),
    }


@app.get("/health")
def health():
    return {"status": "ok", "cached_entries": cache_engine.lru.size()}
