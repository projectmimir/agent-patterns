"""
Pattern 4 — Abstract Factory
──────────────────────────────
An Abstract Factory produces *families* of related objects without specifying
their concrete classes. Here each "suite" is a family of coordinated agents.

Concrete factories:
  ResearchSuite  → ResearchAgent  + CitationAgent
  CodingSuite    → CodeWriterAgent + CodeReviewerAgent

Agentic angle: swap the entire suite (e.g. switch from a research pipeline
to a coding pipeline) by changing a single factory reference — all the
orchestration code that calls suite.primary() / suite.secondary() stays the
same.

Key difference from Factory Pattern:
  Factory  → creates ONE product type
  Abstract Factory → creates a FAMILY of related products that are designed
                     to work together
"""

from abc import ABC, abstractmethod
from framework import Agent, AgentResponse, banner


# ── Abstract products — what every agent in a suite must support ──────────────

class PrimaryAgent(ABC):
    """The main worker agent in a suite."""

    @abstractmethod
    def run(self, prompt: str) -> AgentResponse: ...


class SupportAgent(ABC):
    """The secondary/support agent that enriches the primary output."""

    @abstractmethod
    def run(self, primary_output: AgentResponse) -> AgentResponse: ...


# ── Research Suite ────────────────────────────────────────────────────────────

class ResearchAgent(Agent, PrimaryAgent):
    """Primary: gathers factual information on a topic."""

    def __init__(self):
        super().__init__(
            name="ResearchAgent",
            system_prompt="You are a meticulous researcher. Provide accurate facts.",
        )


class CitationAgent(Agent, SupportAgent):
    """Support: takes research output and adds source citations."""

    def __init__(self):
        super().__init__(
            name="CitationAgent",
            system_prompt=(
                "You add citations and references to research text. "
                "Format as [Author, Year]."
            ),
        )

    def run(self, primary_output: AgentResponse) -> AgentResponse:
        # Pass the primary output as the prompt so citations are relevant
        prompt = f"Add citations to this research:\n{primary_output.content}"
        return super().run(prompt)


# ── Coding Suite ──────────────────────────────────────────────────────────────

class CodeWriterAgent(Agent, PrimaryAgent):
    """Primary: writes Python code for the requested feature."""

    def __init__(self):
        super().__init__(
            name="CodeWriterAgent",
            system_prompt="You write clean, idiomatic Python code.",
        )


class CodeReviewerAgent(Agent, SupportAgent):
    """Support: reviews code written by CodeWriterAgent and suggests improvements."""

    def __init__(self):
        super().__init__(
            name="CodeReviewerAgent",
            system_prompt=(
                "You are a senior engineer. Review the code snippet provided "
                "and give concise, constructive feedback."
            ),
        )

    def run(self, primary_output: AgentResponse) -> AgentResponse:
        prompt = f"Review this code:\n{primary_output.content}"
        return super().run(prompt)


# ── Abstract Factory interface ────────────────────────────────────────────────

class AgentSuiteFactory(ABC):
    """
    Abstract factory: defines the interface for building a coordinated pair of
    primary + support agents. Concrete subclasses return domain-specific agents.
    """

    @abstractmethod
    def create_primary(self) -> PrimaryAgent: ...

    @abstractmethod
    def create_support(self) -> SupportAgent: ...

    def run_pipeline(self, prompt: str) -> tuple[AgentResponse, AgentResponse]:
        """
        Convenience method: run the full two-step pipeline.
        The primary agent processes the raw prompt; the support agent enriches
        the primary output. The orchestration logic here never changes, only
        the concrete factory (and therefore the agents) changes.
        """
        primary = self.create_primary()
        support = self.create_support()

        print(f"  Step 1 — {primary.name}: processing prompt")
        primary_result = primary.run(prompt)

        print(f"  Step 2 — {support.name}: enriching output")
        support_result = support.run(primary_result)

        return primary_result, support_result


# ── Concrete factories ────────────────────────────────────────────────────────

class ResearchSuiteFactory(AgentSuiteFactory):
    """Produces agents suited for research tasks."""

    def create_primary(self) -> PrimaryAgent:
        return ResearchAgent()

    def create_support(self) -> SupportAgent:
        return CitationAgent()


class CodingSuiteFactory(AgentSuiteFactory):
    """Produces agents suited for software development tasks."""

    def create_primary(self) -> PrimaryAgent:
        return CodeWriterAgent()

    def create_support(self) -> SupportAgent:
        return CodeReviewerAgent()


# ── Client code — identical for both suites ───────────────────────────────────

def execute_task(factory: AgentSuiteFactory, prompt: str):
    """
    Client code only knows about AgentSuiteFactory, not concrete classes.
    Swap the factory → get completely different agent behaviour, same code.
    """
    primary_out, support_out = factory.run_pipeline(prompt)
    print(f"\n  Primary output  : {primary_out}")
    print(f"  Support output  : {support_out}")


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    banner("Pattern 4: Abstract Factory")

    print("\n[Research Suite]")
    execute_task(
        factory=ResearchSuiteFactory(),
        prompt="Explain how transformers work in machine learning.",
    )

    print("\n[Coding Suite]")
    execute_task(
        factory=CodingSuiteFactory(),
        prompt="Write a Python class that implements a thread-safe queue.",
    )

    # Notice: execute_task() was called twice with ZERO changes to its body.
    # The factory determined everything about which agents ran.
