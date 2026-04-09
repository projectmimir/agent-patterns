"""
Pattern 7 — State Pattern
───────────────────────────
The State pattern lets an object change its behaviour when its internal
state changes — it appears to change class. Each state is encapsulated in
its own class and handles transitions to the next valid state.

Agent lifecycle modelled here:
  Idle → Planning → Executing → Reviewing → Done
                          ↑          |
                          └──────────┘  (loop back if review finds issues)

Each state knows:
  • what work to do (handle)
  • which state to move to next (transition)

Agentic angle: complex agents (e.g. autonomous task solvers) go through
distinct phases with different prompts, tools, and decision logic.
State pattern keeps each phase self-contained and transition rules explicit.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from framework import Agent, AgentResponse, banner


# ── Context: the agent that holds state ──────────────────────────────────────

class TaskAgent:
    """
    The context object. Delegates work to whatever state it's currently in.
    External code calls agent.step(input) repeatedly until done.
    """

    def __init__(self, task: str):
        self.task = task
        self.history: list[AgentResponse] = []
        self.revision_count = 0

        # Start in Idle state; pass self so states can call self.transition()
        self._state: AgentState = IdleState(self)

    def transition(self, new_state: AgentState):
        print(f"  ── Transition: {type(self._state).__name__} → {type(new_state).__name__}")
        self._state = new_state

    def step(self) -> AgentResponse | None:
        """Advance one step in the lifecycle. Returns None when done."""
        return self._state.handle()

    @property
    def current_state(self) -> str:
        return type(self._state).__name__

    def run_to_completion(self):
        """Run all steps until Done state."""
        while not isinstance(self._state, DoneState):
            result = self.step()
            if result:
                self.history.append(result)
        # Run Done state's handle() to print the summary
        self.step()


# ── Abstract State ────────────────────────────────────────────────────────────

class AgentState(ABC):
    """
    Base class for all states.
    Every state holds a reference back to the TaskAgent (context) so it can
    read context data (the task, history) and trigger transitions.
    """

    # Each state gets its own specialised agent with an appropriate system prompt
    _agent: Agent | None = None

    def __init__(self, context: TaskAgent):
        self.context = context

    @abstractmethod
    def handle(self) -> AgentResponse | None:
        """Execute this state's logic and trigger the next transition."""
        ...

    def _run_prompt(self, prompt: str) -> AgentResponse:
        """Helper — run the state's agent and return the response."""
        if self._agent is None:
            raise RuntimeError(f"{type(self).__name__} has no _agent configured")
        return self._agent.run(prompt)


# ── Concrete States ───────────────────────────────────────────────────────────

class IdleState(AgentState):
    """
    Starting state. Validates the task and transitions to Planning.
    In a real system this might check permissions or load context.
    """

    def handle(self) -> AgentResponse | None:
        print(f"  [Idle] Received task: {self.context.task!r}")
        # Validation: refuse empty tasks
        if not self.context.task.strip():
            print("  [Idle] Empty task — staying idle.")
            return None
        # Transition to the next state
        self.context.transition(PlanningState(self.context))
        return None


class PlanningState(AgentState):
    """
    Breaks the task into a step-by-step plan before executing.
    Transitions to Executing once a plan is produced.
    """

    _agent = Agent(
        name="Planner",
        system_prompt=(
            "You are a planning agent. Break the user's task into 3-5 "
            "numbered steps. Be concise."
        ),
    )

    def handle(self) -> AgentResponse | None:
        print("  [Planning] Creating execution plan…")
        response = self._run_prompt(f"Plan this task: {self.context.task}")
        self.context.transition(ExecutingState(self.context))
        return response


class ExecutingState(AgentState):
    """
    Carries out the plan produced in the Planning phase.
    Uses history to pass the plan as context for execution.
    Transitions to Reviewing once work is complete.
    """

    _agent = Agent(
        name="Executor",
        system_prompt=(
            "You are an execution agent. Given a task and a plan, "
            "carry out the work and produce a concrete result."
        ),
    )

    def handle(self) -> AgentResponse | None:
        # Include the plan from history if available
        plan_content = self.context.history[-1].content if self.context.history else "No plan"
        prompt = (
            f"Task: {self.context.task}\n\n"
            f"Plan:\n{plan_content}\n\n"
            "Now execute the plan and produce the final result."
        )
        print("  [Executing] Carrying out the plan…")
        response = self._run_prompt(prompt)
        self.context.transition(ReviewingState(self.context))
        return response


class ReviewingState(AgentState):
    """
    Quality-checks the execution output.
    If issues are found and we haven't exceeded the revision limit,
    we loop back to Executing. Otherwise we proceed to Done.
    """

    MAX_REVISIONS = 1   # cap revision loops to avoid infinite cycles

    _agent = Agent(
        name="Reviewer",
        system_prompt=(
            "You are a strict quality reviewer. Assess the output. "
            "Reply with APPROVED if good, or REVISION NEEDED: <reason> if not."
        ),
    )

    def handle(self) -> AgentResponse | None:
        execution_output = self.context.history[-1].content if self.context.history else ""
        prompt = f"Review this output:\n{execution_output}"
        print("  [Reviewing] Checking quality of output…")
        response = self._run_prompt(prompt)

        # Decide next state based on review verdict
        # (mock responses always contain "mock" so we approve them in demo)
        verdict = response.content.upper()
        needs_revision = "REVISION NEEDED" in verdict

        if needs_revision and self.context.revision_count < self.MAX_REVISIONS:
            self.context.revision_count += 1
            print(f"  [Reviewing] Revision needed (attempt {self.context.revision_count})")
            self.context.transition(ExecutingState(self.context))
        else:
            if needs_revision:
                print("  [Reviewing] Max revisions reached — accepting output as-is.")
            self.context.transition(DoneState(self.context))

        return response


class DoneState(AgentState):
    """
    Terminal state. Prints a summary and does nothing further.
    Once here, run_to_completion() exits its loop.
    """

    def handle(self) -> AgentResponse | None:
        print(f"\n  [Done] Task complete after {len(self.context.history)} steps.")
        print(f"  [Done] Revisions: {self.context.revision_count}")
        return None


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    banner("Pattern 7: State Pattern")

    # Each call to run_to_completion() walks the full state machine
    for task in [
        "Write a blog post about the benefits of design patterns.",
        "",     # edge case: empty task stays in Idle
    ]:
        print(f"\nTask: {task!r}")
        agent = TaskAgent(task=task)
        agent.run_to_completion()

        print(f"  Final state    : {agent.current_state}")
        print(f"  Steps executed : {len(agent.history)}")
