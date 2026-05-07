"""
Pluggable agent registry for PettingLLMs.

Inspired by AgentDropout's AgentRegistry pattern. Agents register themselves
via decorator and can be looked up by name at runtime. This decouples config
from hardcoded agent class names, enabling users to define custom agents in
external files and register them before training.
"""

from typing import Dict, Type, Optional, List, Any
import importlib
import sys
import os


class AgentRegistry:
    """
    Global registry for pluggable agent classes.

    Usage:
        @AgentRegistry.register("MathSolver")
        class MathSolverAgent(Agent):
            ...

        # Later, in config or training code:
        agent_cls = AgentRegistry.get("MathSolver")
        agent = agent_cls(rollout_idx=0, role="Math Solver")
    """

    _registry: Dict[str, Type] = {}
    _role_to_class: Dict[str, str] = {}  # role_name -> registered_name

    @classmethod
    def register(cls, name: str, role: str = None):
        """
        Decorator to register an agent class.

        Args:
            name: Unique name for this agent class (used in configs)
            role: Optional default role name this agent implements.
                  If provided, enables lookup by role name as well.
        """
        def wrapper(agent_cls):
            cls._registry[name] = agent_cls
            if role:
                cls._role_to_class[role] = name
            return agent_cls
        return wrapper

    @classmethod
    def get(cls, name: str) -> Optional[Type]:
        """
        Look up an agent class by registered name.

        Returns None if not found, so callers can fall back to the hardcoded mapping.
        """
        return cls._registry.get(name)

    @classmethod
    def get_by_role(cls, role: str) -> Optional[Type]:
        """Look up an agent class by role name."""
        agent_name = cls._role_to_class.get(role)
        if agent_name:
            return cls._registry.get(agent_name)
        return None

    @classmethod
    def keys(cls) -> List[str]:
        """Return all registered agent names."""
        return list(cls._registry.keys())

    @classmethod
    def register_module(cls, module_path: str):
        """
        Import a Python module to trigger its @register decorators.

        Call this before creating agents if you have custom agent
        classes in external files.

        Args:
            module_path: Python import path, e.g. "my_project.custom_agents"
                         or a file path like "/path/to/custom_agents.py"

        Returns:
            List of newly registered agent names
        """
        before = set(cls._registry.keys())

        if module_path.endswith(".py"):
            # File path: load as module
            import importlib.util as iutil
            module_name = os.path.splitext(os.path.basename(module_path))[0]
            spec = iutil.spec_from_file_location(module_name, module_path)
            if spec and spec.loader:
                module = iutil.module_from_spec(spec)
                sys.modules[module_name] = module
                spec.loader.exec_module(module)
        else:
            # Python import path
            importlib.import_module(module_path)

        after = set(cls._registry.keys())
        return list(after - before)

    @classmethod
    def resolve_agent_list(cls, agent_specs: List[Dict[str, Any]]) -> List[Type]:
        """
        Resolve a list of agent specifications to agent classes.

        Each spec is a dict like:
            {"name": "MathSolver", "role": "Math Solver"}
        or:
            {"path": "/path/to/custom.py", "class_name": "MyAgent"}

        First checks the registry, then falls back to AGENT_CLASS_MAPPING.

        Returns a list of (agent_class, agent_name, role_name) tuples.
        """
        from pettingllms.trainer.multiagentssys_register import AGENT_CLASS_MAPPING

        results = []
        for spec in agent_specs:
            agent_name = spec.get("name", spec.get("agent_name", ""))
            role = spec.get("role", agent_name)

            # Priority 1: AgentRegistry
            agent_cls = cls.get(agent_name) or cls.get_by_role(role)

            # Priority 2: Hardcoded mapping (backward compat)
            if agent_cls is None:
                agent_cls = AGENT_CLASS_MAPPING.get(agent_name)

            # Priority 3: Dynamic import from file path
            if agent_cls is None and "path" in spec:
                module_path = spec["path"]
                cls.register_module(module_path)
                class_name = spec.get("class_name", agent_name)
                agent_cls = cls.get(class_name) or AGENT_CLASS_MAPPING.get(class_name)

            if agent_cls is None:
                raise ValueError(
                    f"Agent '{agent_name}' (role='{role}') not found in registry. "
                    f"Registered agents: {cls.keys()}. "
                    f"Make sure the agent module is imported before use."
                )

            results.append(agent_cls)

        return results
