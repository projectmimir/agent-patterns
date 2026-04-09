"""
Pattern 8 — Strategy Pattern
──────────────────────────────
The Strategy pattern defines a family of interchangeable algorithms and lets
you swap them at runtime without changing the code that uses them.

Reasoning strategies implemented here:
  DirectAnswerStrategy  → single-shot: just answer the question
  ChainOfThoughtStrategy → ask the model to reason step-by-step before answering
  ReActStrategy          → Reasoning + Acting: think → act → observe → repeat
  SelfConsistencyStrategy → run N parallel samples, return majority-vote answer

All strategies implement the same ReasoningStrategy interface.
The StrategicAgent holds a strategy and exposes set_strategy() to swap it.

Agentic angle: different questions benefit from different reasoning approaches.
A strategic agent can pick its strategy based on question complexity, cost
budget, or latency requirements — all without changing its interface.
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from framework import Agent, AgentResponse, banner


# ── Strategy interface ────────────────────────────────────────────────────────

class ReasoningStrategy(ABC):
    """
    Every strategy receives a prompt and an Agent and returns an AgentResponse.
    The strategy controls *how* the agent is prompted, not what the agent is.
    """

    @abstractmethod
    def execute(self, prompt: str, agent: Agent) -> AgentResponse:
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        ...


# ── Concrete strategies ───────────────────────────────────────────────────────

class DirectAnswerStrategy(ReasoningStrategy):
    """
    Simplest strategy: pass the prompt straight to the agent.
    Best for factual lookups and simple tasks where reasoning steps add noise.
    """

    @property
    def name(self) -> str:
        return "DirectAnswer"

    def execute(self, prompt: str, agent: Agent) -> AgentResponse:
        print(f"  [{self.name}] Sending prompt directly.")
        return agent.run(prompt)


class ChainOfThoughtStrategy(ReasoningStrategy):
    """
    Prepends a 'think step-by-step' instruction to the prompt.
    Proven to improve accuracy on multi-step reasoning and maths problems.
    The model reasons aloud before producing a final answer.
    """

    @property
    def name(self) -> str:
        return "ChainOfThought"

    def execute(self, prompt: str, agent: Agent) -> AgentResponse:
        # Augment the user's prompt with a CoT instruction
        cot_prompt = (
            "Think through this step by step, showing your reasoning, "
            "then provide your final answer on a new line prefixed with 'Answer:'.\n\n"
            f"Question: {prompt}"
        )
        print(f"  [{self.name}] Injecting step-by-step reasoning instruction.")
        return agent.run(cot_prompt)


class ReActStrategy(ReasoningStrategy):
    """
    Reason → Act → Observe loop (simplified single-turn version).
    In a full implementation each 'Act' step would invoke a real tool
    (web search, calculator, code execution). Here we simulate the structure.

    ReAct is well suited for tasks that require information gathering
    or tool use before a final answer can be given.
    """

    @property
    def name(self) -> str:
        return "ReAct"

    def execute(self, prompt: str, agent: Agent) -> AgentResponse:
        # Build a prompt that asks the model to emit Thought/Action/Observation
        # interleaved before giving the final answer
        react_prompt = (
            "Use the following format to answer:\n"
            "Thought: <your reasoning about what to do>\n"
            "Action: <an action you would take, e.g. search[query]>\n"
            "Observation: <what you would observe from that action>\n"
            "... (repeat Thought/Action/Observation as needed)\n"
            "Final Answer: <your answer>\n\n"
            f"Question: {prompt}"
        )
        print(f"  [{self.name}] Using Thought/Action/Observation loop.")
        return agent.run(react_prompt)


class SelfConsistencyStrategy(ReasoningStrategy):
    """
    Runs the same prompt N times and picks the most common answer (majority vote).
    Reduces variance on questions where the model can disagree with itself.
    Cost: N × single-call cost. Use when accuracy matters more than latency.
    """

    def __init__(self, samples: int = 3):
        self.samples = samples

    @property
    def name(self) -> str:
        return f"SelfConsistency(n={self.samples})"

    def _extract_answer(self, response: AgentResponse) -> str:
        """
        Heuristic: take the last non-empty line as the 'answer'.
        A real implementation would parse 'Answer:' prefixes or use structured output.
        """
        lines = [l.strip() for l in response.content.splitlines() if l.strip()]
        return lines[-1] if lines else response.content

    def execute(self, prompt: str, agent: Agent) -> AgentResponse:
        print(f"  [{self.name}] Running {self.samples} independent samples…")

        answers: list[str] = []
        responses: list[AgentResponse] = []

        for i in range(self.samples):
            resp = agent.run(prompt)
            answer = self._extract_answer(resp)
            answers.append(answer)
            responses.append(resp)
            print(f"    Sample {i+1}: {answer[:50]!r}")

        # Majority vote — count exact matches
        vote_counts: dict[str, int] = {}
        for ans in answers:
            vote_counts[ans] = vote_counts.get(ans, 0) + 1

        winner = max(vote_counts, key=lambda k: vote_counts[k])
        print(f"  [{self.name}] Majority answer: {winner[:50]!r}")

        # Return the response whose extracted answer matched the winner
        winning_response = next(
            r for r, a in zip(responses, answers) if a == winner
        )
        winning_response.metadata["vote_counts"] = vote_counts
        return winning_response


# ── Context: the agent that uses a strategy ───────────────────────────────────

class StrategicAgent:
    """
    Holds a ReasoningStrategy and delegates all prompting to it.
    The strategy can be swapped at any time via set_strategy().
    The agent itself (its system prompt, model) never changes.
    """

    def __init__(self, strategy: ReasoningStrategy):
        self._agent = Agent(
            name="StrategicAgent",
            system_prompt=(
                "You are a thoughtful assistant. Follow any reasoning "
                "instructions given in the prompt."
            ),
        )
        self._strategy = strategy

    def set_strategy(self, strategy: ReasoningStrategy):
        """Hot-swap the reasoning strategy without recreating the agent."""
        print(f"  Strategy changed: {self._strategy.name} → {strategy.name}")
        self._strategy = strategy

    def run(self, prompt: str) -> AgentResponse:
        print(f"\n  Strategy: {self._strategy.name}")
        return self._strategy.execute(prompt, self._agent)


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    banner("Pattern 8: Strategy Pattern")

    agent = StrategicAgent(strategy=DirectAnswerStrategy())

    questions = [
        ("What is 15% of 240?",                   DirectAnswerStrategy()),
        ("If all roses are flowers and some flowers fade quickly, do all roses fade quickly?",
                                                   ChainOfThoughtStrategy()),
        ("What is the current population of Tokyo?", ReActStrategy()),
        ("Is 17 a prime number?",                  SelfConsistencyStrategy(samples=3)),
    ]

    for question, strategy in questions:
        print(f"\nQuestion: {question!r}")
        agent.set_strategy(strategy)
        response = agent.run(question)
        print(f"  Final response : {response.content[:120]!r}")
        if response.metadata:
            print(f"  Metadata       : {response.metadata}")
