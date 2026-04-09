"""
Pattern 3 — Factory Pattern
────────────────────────────
Problem it solves:
  When you need different object types based on runtime conditions,
  hardcoding if/elif chains to pick the right class leads to messy,
  hard-to-extend code. Every new agent type means editing the caller.

Solution:
  Centralise object creation in a Factory. Callers describe *what they need*
  (a TaskType enum value) and the factory decides *which class to build*.

Key property — Open/Closed Principle:
  To add a new agent type, you register one entry in _registry.
  Nothing else changes. Callers, tests, and existing agents are untouched.

Difference from Abstract Factory (Pattern 4):
  Factory creates ONE product (the right agent for a task).
  Abstract Factory creates a FAMILY of coordinated products.

Agentic angle:
  A task queue or API endpoint receives task_type at runtime.
  The factory lets you map those values to agents without a switch statement.
"""

from enum import Enum, auto
from framework import Agent, banner


# ── Task taxonomy ─────────────────────────────────────────────────────────────
# An Enum is safer than raw strings — typos become AttributeErrors at import time.

class TaskType(Enum):
    SUMMARISE  = auto()
    CODE       = auto()
    TRANSLATE  = auto()
    ANALYSE    = auto()


# ── Concrete agents ───────────────────────────────────────────────────────────
# Each agent subclass sets a focused system prompt.
# They do not know about the factory — they're just agents.

class SummaryAgent(Agent):
    def __init__(self):
        super().__init__("SummaryAgent", "Summarise the user's input concisely.")


class CodingAgent(Agent):
    def __init__(self):
        super().__init__("CodingAgent", "Write clean, well-commented Python code.")


class TranslationAgent(Agent):
    def __init__(self):
        super().__init__(
            "TranslationAgent",
            "Translate the user's text accurately, preserving tone.",
        )


class AnalysisAgent(Agent):
    def __init__(self):
        super().__init__(
            "AnalysisAgent",
            "Perform deep analysis and return structured insights.",
        )


# ── Factory ───────────────────────────────────────────────────────────────────

class AgentFactory:
    """
    Creates Agent instances by TaskType.

    _registry maps TaskType → Agent class (not an instance).
    create() instantiates the class fresh each time, so each caller gets
    its own agent with independent state.

    Design note: we store classes (type[Agent]), not instances, so the
    factory doesn't accidentally share state between calls. If you want
    pooled/reused agents, combine with the Object Pool pattern (file 02).
    """

    # Maps task type → agent class. This is the entire routing table.
    _registry: dict[TaskType, type[Agent]] = {
        TaskType.SUMMARISE : SummaryAgent,
        TaskType.CODE      : CodingAgent,
        TaskType.TRANSLATE : TranslationAgent,
        TaskType.ANALYSE   : AnalysisAgent,
    }

    @classmethod
    def create(cls, task_type: TaskType) -> Agent:
        """
        Instantiate and return the agent registered for task_type.
        Raises ValueError for unknown types (fail-fast: better than returning None).
        """
        agent_class = cls._registry.get(task_type)
        if agent_class is None:
            raise ValueError(f"No agent registered for task type: {task_type}")
        agent = agent_class()
        print(f"  Factory created → {agent!r}")
        return agent

    @classmethod
    def register(cls, task_type: TaskType, agent_class: type[Agent]):
        """
        Extension point: add (or replace) a mapping at runtime.
        Useful for plugins or feature-flagged agents loaded dynamically.
        """
        cls._registry[task_type] = agent_class
        print(f"  Registered new agent: {agent_class.__name__} for {task_type}")


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    banner("Pattern 3: Factory Pattern")

    # Each job specifies a TaskType; the factory decides which agent handles it.
    # The caller (this loop) never imports SummaryAgent, CodingAgent, etc.
    jobs = [
        (TaskType.SUMMARISE,  "Long article about climate change..."),
        (TaskType.CODE,       "Write a binary search function."),
        (TaskType.TRANSLATE,  "Translate 'Hello, world!' to French."),
        (TaskType.ANALYSE,    "Analyse the sentiment of these reviews."),
    ]

    for task_type, prompt in jobs:
        print(f"\nJob: {task_type.name}")
        agent = AgentFactory.create(task_type)  # factory decides the class
        response = agent.run(prompt)
        print(f"  Response: {response}")

    # ── Runtime registration demo ─────────────────────────────────────────────
    # Extend the factory with a new agent type without editing any of the code above.
    print("\n[Runtime registration]")

    class DataExtractionAgent(Agent):
        def __init__(self):
            super().__init__("DataExtractor", "Extract structured data from text.")

    # Register under an existing enum value for simplicity in this demo.
    # In a real system you'd add EXTRACT to the TaskType enum.
    AgentFactory.register(TaskType.ANALYSE, DataExtractionAgent)
    agent = AgentFactory.create(TaskType.ANALYSE)   # now returns DataExtractionAgent
    print(f"  Created on-the-fly: {agent!r}")
