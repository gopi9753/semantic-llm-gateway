import os
import asyncio
import httpx


class LLMClient:
    """
    Upstream LLM client supporting Google Gemini API (Free Tier)
    with a zero-cost local mock fallback when no API key is configured.
    """

    def __init__(self):
        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
        self.endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )

    async def generate(self, prompt: str) -> str:
        # Free fallback mock mode if no API key is configured
        if not self.api_key:
            await asyncio.sleep(0.65)  # Simulate realistic 650ms LLM latency
            return (
                f"[Mock LLM Response] Concise answer for: '{prompt}'. "
                "Set GEMINI_API_KEY in .env to switch to live Gemini API responses."
            )

        payload = {
            "contents": [{"parts": [{"text": prompt}]}]
        }
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{self.endpoint}?key={self.api_key}",
                json=payload,
                headers={"Content-Type": "application/json"},
            )
            resp.raise_for_status()
            data = resp.json()
            return data["candidates"][0]["content"]["parts"][0]["text"]
