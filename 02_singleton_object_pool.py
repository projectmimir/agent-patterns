"""
Pattern 2 — Singleton & Object Pool
─────────────────────────────────────
Two patterns that address resource management — covered together because
they often appear side-by-side in agent systems.

─────────────────────────────────────
SINGLETON
─────────────────────────────────────
Problem: You want exactly one instance of a class to exist.
  Typical use: shared configuration, logging, a connection registry.

Solution:
  Override __new__ to return the same instance on every call.
  Guard with a threading.Lock so two threads can't race to create it.

Why not just use a module-level global?
  A Singleton enforces the constraint in code — it's impossible to
  accidentally create a second instance. It's also lazy (created on first
  use) and still accessible via the constructor syntax.

Here: AgentConfig is a Singleton. All agents in a program share the same
model name, temperature, and token budget — set once, used everywhere.

─────────────────────────────────────
OBJECT POOL
─────────────────────────────────────
Problem: Creating objects is expensive, but you need many short-lived ones.
  Creating a new Agent might involve authenticating with an API, loading
  a system prompt, or allocating a context buffer.

Solution:
  Pre-create a fixed number of agent instances and recycle them.
  acquire() checks one out (blocking if all are busy).
  release() returns it so another caller can use it.

Agentic angle:
  In high-throughput systems (many parallel requests) you want to cap
  the number of concurrent agents to avoid rate limits or memory pressure.
  The pool enforces that cap automatically.
"""

import threading
import time
from framework import Agent, banner


# ── Singleton: AgentConfig ────────────────────────────────────────────────────

class AgentConfig:
    """
    Exactly one instance exists for the lifetime of the program.
    Thread-safe: a class-level Lock prevents a race between two threads
    both finding _instance is None and both trying to create it.
    """

    _instance: "AgentConfig | None" = None   # the one and only instance
    _lock = threading.Lock()                  # guards instance creation

    def __new__(cls, **kwargs):
        # Double-checked locking pattern:
        # Check outside the lock first (fast path), then inside (safe path)
        with cls._lock:
            if cls._instance is None:
                instance = super().__new__(cls)
                instance._initialised = False   # flag so __init__ runs once
                cls._instance = instance
        return cls._instance    # always return the same object

    def __init__(self, model: str = "claude-haiku-4-5-20251001", max_tokens: int = 256):
        # Guard against __init__ being called again on repeated instantiation.
        # Python calls __init__ every time you write AgentConfig(...) even
        # though __new__ returns the existing instance.
        if self._initialised:
            return
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = 0.7
        self._initialised = True
        print(f"  AgentConfig created (id={id(self)}) — model={self.model}")

    def __repr__(self):
        return f"AgentConfig(model={self.model!r}, max_tokens={self.max_tokens})"


# ── Object Pool: AgentPool ────────────────────────────────────────────────────

class PooledAgent(Agent):
    """
    An agent that is aware it belongs to a pool.
    Adds a release() convenience method so callers can return it easily,
    and a busy flag the pool uses to track availability.
    """

    def __init__(self, name: str, pool: "AgentPool"):
        # Pull shared settings from the Singleton — no need to pass config around
        config = AgentConfig()
        super().__init__(name=name, system_prompt="You are a helpful assistant.")
        self.model = config.model   # respect the shared model setting
        self._pool = pool           # back-reference so release() works
        self.busy = False           # True while a caller holds this agent

    def release(self):
        """Convenience: return this agent to its pool when done."""
        self._pool.release(self)


class AgentPool:
    """
    Fixed-size pool of reusable PooledAgents.

    Threading model:
      A threading.Condition wraps the lock so threads that can't acquire an
      agent can wait() efficiently instead of spinning. When an agent is
      released, notify_all() wakes waiting threads.
    """

    def __init__(self, size: int = 3):
        self._lock = threading.Lock()
        # Condition lets us wait for 'an agent becomes free' events
        self._condition = threading.Condition(self._lock)
        self._agents: list[PooledAgent] = [
            PooledAgent(name=f"Worker-{i}", pool=self) for i in range(size)
        ]
        print(f"  AgentPool created with {size} agents")

    def acquire(self, timeout: float = 5.0) -> PooledAgent:
        """
        Return a free agent, marking it busy. Block until one is available
        or timeout expires, then raise TimeoutError.
        """
        deadline = time.monotonic() + timeout
        with self._condition:       # acquires the lock
            while True:
                # Scan for a free agent
                for agent in self._agents:
                    if not agent.busy:
                        agent.busy = True
                        print(f"  Acquired {agent.name}")
                        return agent
                # No free agent — wait until notified by release()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("No agent available in pool")
                self._condition.wait(timeout=remaining)  # releases lock while waiting

    def release(self, agent: PooledAgent):
        """
        Mark an agent as free and wake any waiting threads.
        Always call this — best done in a try/finally block.
        """
        with self._condition:
            agent.busy = False
            print(f"  Released {agent.name}")
            self._condition.notify_all()    # wake threads blocked in acquire()

    @property
    def available(self) -> int:
        """Count of agents currently free (not busy)."""
        return sum(1 for a in self._agents if not a.busy)


# ── Demo helper ───────────────────────────────────────────────────────────────

def process_task(pool: AgentPool, task: str):
    """
    Acquire an agent, run a task, then release the agent back to the pool.
    The try/finally ensures release() always runs, even if run() raises.
    This is the standard acquire-use-release pattern (like a database connection).
    """
    agent = pool.acquire()
    try:
        response = agent.run(task)
        print(f"  {response}")
    finally:
        agent.release()     # always release, even on exception


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    banner("Pattern 2: Singleton (AgentConfig) + Object Pool (AgentPool)")

    # ── Singleton demo ────────────────────────────────────────────────────────
    print("\n[Singleton]")
    cfg1 = AgentConfig(model="claude-haiku-4-5-20251001")   # creates the instance
    cfg2 = AgentConfig(model="claude-opus-4-6")             # __new__ returns cfg1; __init__ is skipped
    print(f"  cfg1 is cfg2 : {cfg1 is cfg2}")   # True  — same object in memory
    print(f"  cfg2.model   : {cfg2.model}")      # haiku — first init wins, opus is ignored

    # ── Object Pool demo ──────────────────────────────────────────────────────
    print("\n[Object Pool]")
    pool = AgentPool(size=2)    # only 2 agents available at once

    # Launch 4 concurrent tasks against a pool of 2.
    # The 3rd and 4th threads will block in acquire() until a worker is released.
    tasks = [
        "Summarise the benefits of design patterns.",
        "List three uses of the Singleton pattern.",
        "What is an object pool used for?",
        "Explain thread safety in one sentence.",
    ]

    threads = [
        threading.Thread(target=process_task, args=(pool, t), daemon=True)
        for t in tasks
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    print(f"\n  Pool size still intact: {len(pool._agents)} agents")
    # Notice: no agents were created or destroyed during the run —
    # the same 2 agents handled all 4 tasks.
