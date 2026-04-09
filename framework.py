"""
Minimal agentic framework used across all pattern examples.

Set ANTHROPIC_API_KEY env var to use real Claude calls.
Without it, agents return deterministic mock responses so examples
still run and demonstrate the pattern clearly.
"""

import os
import textwrap
from dataclasses import dataclass, field
from typing import Any


# ── Response ──────────────────────────────────────────────────────────────────

@dataclass
class AgentResponse:
    content: str
    agent_name: str
    metadata: dict = field(default_factory=dict)

    def __str__(self):
        return f"[{self.agent_name}] {self.content}"


# ── Base Agent ────────────────────────────────────────────────────────────────

class Agent:
    """
    Minimal agent that sends a prompt to Claude (or returns a mock response).
    Subclasses override `system_prompt` to specialise behaviour.
    """

    model = "claude-haiku-4-5-20251001"

    def __init__(self, name: str, system_prompt: str = "You are a helpful assistant."):
        self.name = name
        self.system_prompt = system_prompt
        self._client = None

    # -- internal helpers -----------------------------------------------------

    def _get_client(self):
        if self._client is None:
            try:
                import anthropic  # noqa: PLC0415
                api_key = os.environ.get("ANTHROPIC_API_KEY")
                if not api_key:
                    raise ValueError("No API key")
                self._client = anthropic.Anthropic(api_key=api_key)
            except Exception:
                self._client = "mock"
        return self._client

    def _mock_response(self, prompt: str) -> str:
        """Lightweight deterministic mock so examples run without an API key."""
        return (
            f"<mock> {self.name} processed: "
            f'"{textwrap.shorten(prompt, width=60, placeholder="...")}"'
        )

    # -- public API -----------------------------------------------------------

    def run(self, prompt: str, **kwargs) -> AgentResponse:
        client = self._get_client()
        if client == "mock":
            content = self._mock_response(prompt)
        else:
            msg = client.messages.create(
                model=self.model,
                max_tokens=256,
                system=self.system_prompt,
                messages=[{"role": "user", "content": prompt}],
            )
            content = msg.content[0].text
        return AgentResponse(content=content, agent_name=self.name, metadata=kwargs)

    def __repr__(self):
        return f"{self.__class__.__name__}(name={self.name!r})"


# ── Helpers ───────────────────────────────────────────────────────────────────

def banner(title: str):
    width = 60
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)
