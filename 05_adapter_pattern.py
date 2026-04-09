"""
Pattern 5 — Adapter Pattern
─────────────────────────────
The Adapter converts an incompatible interface into one the client expects.
Here we have three "backends" that each expose a different call signature:
  - AnthropicBackend  → uses .messages.create(model, messages, max_tokens)
  - OpenAIBackend     → uses .chat.completions.create(model, messages)
  - LocalModelBackend → uses .generate(prompt, config)

All three are wrapped by adapters so they satisfy the single UnifiedLLM
interface. The rest of the application (AgentRunner) only ever calls
unified_llm.complete(prompt) — it never knows which backend is in use.

Agentic angle: swap or extend your model provider without touching agent
logic. Add a new provider by writing one adapter class, nothing else changes.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from framework import banner


# ── Target interface — what all agents expect ─────────────────────────────────

class UnifiedLLM(ABC):
    """
    The interface every adapter must implement.
    Agents depend only on this interface, never on a concrete backend.
    """

    @abstractmethod
    def complete(self, prompt: str, system: str = "") -> str:
        """Return a string response for the given prompt."""
        ...

    @abstractmethod
    def name(self) -> str:
        """Human-readable name of this backend."""
        ...


# ── Incompatible backends (simulate third-party clients) ──────────────────────

class AnthropicBackend:
    """
    Simulates the real Anthropic Python SDK interface.
    Real signature: client.messages.create(model, messages, max_tokens, system)
    """

    class _Messages:
        def create(self, *, model, messages, max_tokens, system=""):
            user_text = messages[0]["content"]
            return type("R", (), {
                "content": [type("C", (), {"text": f"[Anthropic/{model}] {user_text[:50]}..."})()]
            })()

    def __init__(self):
        self.messages = self._Messages()


class OpenAIBackend:
    """
    Simulates the OpenAI Python SDK interface.
    Real signature: client.chat.completions.create(model, messages)
    """

    class _Chat:
        class _Completions:
            def create(self, *, model, messages):
                user_text = messages[-1]["content"]
                return type("R", (), {
                    "choices": [type("C", (), {
                        "message": type("M", (), {
                            "content": f"[OpenAI/{model}] {user_text[:50]}..."
                        })()
                    })()]
                })()
        completions = _Completions()

    def __init__(self):
        self.chat = _Chat()


@dataclass
class LocalModelConfig:
    temperature: float = 0.7
    max_new_tokens: int = 128


class LocalModelBackend:
    """
    Simulates a locally hosted model (e.g. llama.cpp HTTP server).
    Exposes a completely different API: generate(prompt, config).
    """

    def generate(self, prompt: str, config: LocalModelConfig) -> dict:
        return {"response": f"[LocalModel] {prompt[:50]}...", "tokens": 42}


# ── Adapters — each wraps a backend and implements UnifiedLLM ─────────────────

class AnthropicAdapter(UnifiedLLM):
    """Adapts AnthropicBackend → UnifiedLLM."""

    def __init__(self, model: str = "claude-haiku-4-5-20251001"):
        self._client = AnthropicBackend()
        self._model = model

    def complete(self, prompt: str, system: str = "") -> str:
        # Translates unified interface call → Anthropic-specific call
        result = self._client.messages.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=256,
            system=system,
        )
        return result.content[0].text

    def name(self) -> str:
        return f"Anthropic({self._model})"


class OpenAIAdapter(UnifiedLLM):
    """Adapts OpenAIBackend → UnifiedLLM."""

    def __init__(self, model: str = "gpt-4o"):
        self._client = OpenAIBackend()
        self._model = model

    def complete(self, prompt: str, system: str = "") -> str:
        # Build the messages list OpenAI expects; system goes as a system message
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        result = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
        )
        return result.choices[0].message.content

    def name(self) -> str:
        return f"OpenAI({self._model})"


class LocalModelAdapter(UnifiedLLM):
    """Adapts LocalModelBackend → UnifiedLLM."""

    def __init__(self):
        self._client = LocalModelBackend()
        self._config = LocalModelConfig()

    def complete(self, prompt: str, system: str = "") -> str:
        # Local model doesn't have a system prompt concept — prepend it manually
        full_prompt = f"{system}\n\n{prompt}" if system else prompt
        result = self._client.generate(full_prompt, self._config)
        return result["response"]

    def name(self) -> str:
        return "LocalModel"


# ── Agent that uses the unified interface ─────────────────────────────────────

class AgentRunner:
    """
    Knows nothing about Anthropic, OpenAI, or LocalModel.
    Works exclusively against UnifiedLLM — swap backends transparently.
    """

    def __init__(self, llm: UnifiedLLM):
        self._llm = llm

    def run(self, task: str) -> str:
        system = "You are a helpful, concise assistant."
        print(f"  Using backend: {self._llm.name()}")
        return self._llm.complete(task, system=system)


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    banner("Pattern 5: Adapter Pattern")

    task = "Explain the adapter design pattern in one sentence."

    backends: list[UnifiedLLM] = [
        AnthropicAdapter(),
        OpenAIAdapter(),
        LocalModelAdapter(),
    ]

    for backend in backends:
        # AgentRunner is the same for every backend — only the adapter changes
        runner = AgentRunner(llm=backend)
        response = runner.run(task)
        print(f"  Response: {response}\n")
