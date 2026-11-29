import hashlib
import threading


class BloomFilter:
    """
    Space-efficient probabilistic data structure for O(1) cache-miss checks.
    - False negatives: IMPOSSIBLE (if False, item is definitely not in exact cache)
    - False positives: Possible at a very low rate
    """

    def __init__(self, bit_size: int = 100_000, hash_count: int = 5):
        self.bit_size = bit_size
        self.hash_count = hash_count
        self.bit_array = bytearray((bit_size + 7) // 8)
        self.lock = threading.Lock()

    def _hashes(self, item: str):
        encoded = item.encode("utf-8")
        h1 = int(hashlib.md5(encoded).hexdigest(), 16)
        h2 = int(hashlib.sha256(encoded).hexdigest(), 16)
        # Double hashing: (h1 + i * h2) % m
        for i in range(self.hash_count):
            yield (h1 + i * h2) % self.bit_size

    def add(self, item: str) -> None:
        with self.lock:
            for bit_index in self._hashes(item):
                byte_index = bit_index // 8
                bit_offset = bit_index % 8
                self.bit_array[byte_index] |= (1 << bit_offset)

    def might_contain(self, item: str) -> bool:
        with self.lock:
            for bit_index in self._hashes(item):
                byte_index = bit_index // 8
                bit_offset = bit_index % 8
                if not (self.bit_array[byte_index] & (1 << bit_offset)):
                    return False
            return True
