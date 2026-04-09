"""
Pattern 6 — Decorator Pattern
───────────────────────────────
Decorators wrap an object to add behaviour before/after its core method,
without modifying the object itself. They are stackable: each decorator
delegates to whatever it wraps, so you can combine them freely.

Decorators implemented here:
  LoggingDecorator   → prints request/response to stdout
  CachingDecorator   → memoises responses for identical prompts
  RetryDecorator     → retries on failure with exponential back-off
  TimingDecorator    → records and reports wall-clock latency

All four implement the same Agent interface, so they're transparent to callers.

Agentic angle: add cross-cutting concerns (observability, resilience, cost
control) to any agent without touching its class. Stack them in any order.
"""

import hashlib
import time
from framework import Agent, AgentResponse, banner


# ── Base agent being decorated ────────────────────────────────────────────────

class AssistantAgent(Agent):
    """A simple agent we'll wrap with decorators."""

    def __init__(self):
        super().__init__(
            name="Assistant",
            system_prompt="You are a concise, helpful assistant.",
        )


# ── Decorator base class ──────────────────────────────────────────────────────

class AgentDecorator(Agent):
    """
    Abstract base for all decorators.
    Holds a reference to the wrapped component (another Agent or decorator).
    Overrides run() to add behaviour, then calls self._wrapped.run().
    """

    def __init__(self, wrapped: Agent):
        # Pass the wrapped agent's name up so repr is meaningful
        super().__init__(
            name=wrapped.name,
            system_prompt=getattr(wrapped, "system_prompt", ""),
        )
        self._wrapped = wrapped         # the agent (or decorator) being wrapped

    def run(self, prompt: str, **kwargs) -> AgentResponse:
        # Default: simply delegate — subclasses override to add behaviour
        return self._wrapped.run(prompt, **kwargs)


# ── Concrete decorators ───────────────────────────────────────────────────────

class LoggingDecorator(AgentDecorator):
    """
    Logs every request and response to stdout.
    In production you'd swap print() for a structured logger.
    """

    def run(self, prompt: str, **kwargs) -> AgentResponse:
        print(f"  [LOG] → prompt : {prompt[:60]!r}")
        response = self._wrapped.run(prompt, **kwargs)
        print(f"  [LOG] ← response: {response.content[:60]!r}")
        return response


class CachingDecorator(AgentDecorator):
    """
    Memoises responses by prompt hash.
    Identical prompts are served from cache, saving latency and API cost.
    The cache key includes the system prompt so different agents don't collide.
    """

    def __init__(self, wrapped: Agent):
        super().__init__(wrapped)
        self._cache: dict[str, AgentResponse] = {}

    def _cache_key(self, prompt: str) -> str:
        key_material = f"{self.system_prompt}::{prompt}"
        return hashlib.sha256(key_material.encode()).hexdigest()[:16]

    def run(self, prompt: str, **kwargs) -> AgentResponse:
        key = self._cache_key(prompt)
        if key in self._cache:
            cached = self._cache[key]
            print(f"  [CACHE] HIT  key={key}")
            # Return a copy tagged as cached so callers can tell
            return AgentResponse(
                content=cached.content,
                agent_name=cached.agent_name,
                metadata={**cached.metadata, "from_cache": True},
            )
        print(f"  [CACHE] MISS key={key}")
        response = self._wrapped.run(prompt, **kwargs)
        self._cache[key] = response
        return response


class RetryDecorator(AgentDecorator):
    """
    Retries the wrapped agent on any exception with exponential back-off.
    After max_retries exhausted it re-raises the last exception.

    Useful when calling real LLM APIs that may hit rate limits or timeouts.
    """

    def __init__(self, wrapped: Agent, max_retries: int = 3, base_delay: float = 0.5):
        super().__init__(wrapped)
        self.max_retries = max_retries
        self.base_delay = base_delay    # seconds; doubles each attempt

    def run(self, prompt: str, **kwargs) -> AgentResponse:
        delay = self.base_delay
        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                return self._wrapped.run(prompt, **kwargs)
            except Exception as exc:
                last_error = exc
                print(f"  [RETRY] attempt {attempt} failed: {exc}. Retrying in {delay}s…")
                time.sleep(delay)
                delay *= 2              # exponential back-off

        raise RuntimeError(
            f"Agent failed after {self.max_retries} attempts"
        ) from last_error


class TimingDecorator(AgentDecorator):
    """
    Measures wall-clock latency for each run() call and stores it in metadata.
    Useful for profiling which agents are slow.
    """

    def __init__(self, wrapped: Agent):
        super().__init__(wrapped)
        self.latencies: list[float] = []

    def run(self, prompt: str, **kwargs) -> AgentResponse:
        start = time.perf_counter()
        response = self._wrapped.run(prompt, **kwargs)
        elapsed = time.perf_counter() - start

        self.latencies.append(elapsed)
        response.metadata["latency_ms"] = round(elapsed * 1000, 2)
        print(f"  [TIMING] {elapsed * 1000:.1f} ms")
        return response

    @property
    def avg_latency_ms(self) -> float:
        return round(sum(self.latencies) / len(self.latencies) * 1000, 2) if self.latencies else 0.0


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    banner("Pattern 6: Decorator Pattern")

    base_agent = AssistantAgent()

    # Stack decorators innermost → outermost:
    #   TimingDecorator
    #     └─ LoggingDecorator
    #          └─ CachingDecorator
    #               └─ RetryDecorator
    #                    └─ AssistantAgent
    #
    # Execution order on run(): Timing → Logging → Caching → Retry → Agent
    timed_agent = TimingDecorator(
        LoggingDecorator(
            CachingDecorator(
                RetryDecorator(base_agent, max_retries=2)
            )
        )
    )

    prompts = [
        "What is the capital of France?",
        "What is 2 + 2?",
        "What is the capital of France?",   # cache hit — no API call
    ]

    for i, prompt in enumerate(prompts, 1):
        print(f"\n--- Request {i}: {prompt!r} ---")
        response = timed_agent.run(prompt)
        print(f"  Response: {response}")
        print(f"  Metadata: {response.metadata}")

    print(f"\n  Average latency: {timed_agent.avg_latency_ms} ms")
