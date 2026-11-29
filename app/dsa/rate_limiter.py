import time
import threading
from typing import Tuple


class TokenBucketRateLimiter:
    """
    Per-client Token Bucket rate limiter.
    Allows bursts up to `capacity` and refills smoothly at `refill_rate` tokens/sec.
    """

    def __init__(self, capacity: int = 20, refill_rate: float = 2.0):
        self.capacity = float(capacity)
        self.refill_rate = float(refill_rate)
        self.buckets: dict[str, Tuple[float, float]] = {}  # client_id -> (tokens, last_ts)
        self.lock = threading.Lock()

    def allow_request(self, client_id: str) -> Tuple[bool, float, float]:
        """
        Returns (allowed, remaining_tokens, retry_after_seconds).
        """
        now = time.monotonic()
        with self.lock:
            tokens, last_ts = self.buckets.get(client_id, (self.capacity, now))
            elapsed = max(0.0, now - last_ts)
            tokens = min(self.capacity, tokens + elapsed * self.refill_rate)

            if tokens >= 1.0:
                tokens -= 1.0
                self.buckets[client_id] = (tokens, now)
                return True, round(tokens, 2), 0.0

            retry_after = (1.0 - tokens) / self.refill_rate
            self.buckets[client_id] = (tokens, now)
            return False, round(tokens, 2), round(retry_after, 2)
