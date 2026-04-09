"""
Pattern 1 — Front Controller
─────────────────────────────
Problem it solves:
  Without this pattern, every caller must know which agent exists and pick
  the right one manually. This scatters routing logic everywhere and makes
  it hard to add new agents or change routing rules.

Solution:
  A single AgentController is the *only* entry point for all requests.
  It inspects each incoming request and dispatches it to the right
  specialist agent. Callers never reference specialist agents directly.

Agentic angle:
  In a multi-agent system, the Front Controller acts as the orchestrator.
  You can change routing rules (add agents, adjust regex keywords, add
  ML-based intent classification) in one place without touching callers.

Structure:
  Caller → AgentController.handle(request)
               ├── SummarizerAgent  (if "summarise", "tldr", …)
               ├── CoderAgent       (if "code", "function", …)
               ├── ResearchAgent    (if "research", "what is", …)
               └── GeneralAssistant (default fallback)
"""

import re
from framework import Agent, AgentResponse, banner


# ── Specialist agents ─────────────────────────────────────────────────────────
# Each agent has a focused system prompt that makes it better at its specific task.
# They are ordinary Agent subclasses — they know nothing about routing.

class SummarizerAgent(Agent):
    def __init__(self):
        super().__init__(
            name="Summarizer",
            system_prompt="You are an expert at summarising text concisely.",
        )


class CoderAgent(Agent):
    def __init__(self):
        super().__init__(
            name="Coder",
            system_prompt="You are an expert software engineer. Write clean Python.",
        )


class ResearchAgent(Agent):
    def __init__(self):
        super().__init__(
            name="Researcher",
            system_prompt="You are a thorough researcher. Provide factual answers.",
        )


# ── Front Controller ──────────────────────────────────────────────────────────

class AgentController:
    """
    The single entry point.

    How routing works:
      1. _register() associates a regex pattern with a specialist agent.
         Patterns are checked in registration order — first match wins.
      2. _route() scans the request text against registered patterns.
      3. handle() is the public API: it calls _route() then delegates to
         the matched agent. Callers only ever call this one method.

    To add a new agent type, call _register() with a new pattern — no other
    code needs to change.
    """

    def __init__(self):
        # List of (compiled_regex, agent) pairs checked in order
        self._routes: list[tuple[re.Pattern, Agent]] = []

        # Fallback agent when no pattern matches
        self._default_agent = Agent(name="GeneralAssistant")

        # Register routes in priority order (most specific first is a good convention)
        self._register(r"\b(summar|tldr|recap|shorten)\b", SummarizerAgent())
        self._register(r"\b(code|function|class|script|implement)\b", CoderAgent())
        self._register(r"\b(research|explain|what is|who is|history)\b", ResearchAgent())

    def _register(self, pattern: str, agent: Agent):
        """Add a new route. Compile the regex once at registration time."""
        self._routes.append((re.compile(pattern, re.IGNORECASE), agent))

    def _route(self, request: str) -> Agent:
        """
        Scan routes in order and return the first matching agent.
        Falls back to the default agent if nothing matches.
        This is the core dispatch logic — hidden from callers.
        """
        for pattern, agent in self._routes:
            if pattern.search(request):
                print(f"  → Routed to: {agent.name}")
                return agent
        print(f"  → Routed to: {self._default_agent.name} (default)")
        return self._default_agent

    def handle(self, request: str) -> AgentResponse:
        """
        The only public method. Callers send every request here.
        The caller doesn't know (and shouldn't know) which agent handles it.
        """
        print(f"\nRequest: {request!r}")
        agent = self._route(request)
        return agent.run(request)


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    banner("Pattern 1: Front Controller")

    # One controller, all requests go through it
    controller = AgentController()

    requests = [
        "Can you summarise this article for me?",      # → SummarizerAgent
        "Write a Python function that reverses a string.",  # → CoderAgent
        "What is the history of the Roman Empire?",    # → ResearchAgent
        "Help me with my task.",                       # → GeneralAssistant (default)
    ]

    for req in requests:
        response = controller.handle(req)
        print(f"  Response: {response}\n")
