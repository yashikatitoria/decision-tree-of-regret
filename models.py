"""
models.py
=========
Core data structures for the Decision Tree of Regret.

This module defines the building blocks of the simulation:
  - DecisionOption : a single choice a user can make at a given stage
  - Node           : one point in the tree (one "life moment")
  - DecisionTree   : the full branching structure

Design philosophy
-----------------
We keep data (models.py) strictly separate from logic (tree_engine.py,
scoring.py) and presentation (visualization.py).  Models are plain data
containers with no computation inside them — just typed fields and
simple helper methods for display.

Dependencies: stdlib only.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# DecisionOption
# ---------------------------------------------------------------------------


@dataclass
class DecisionOption:
    """
    A single choice available to the user at a given decision node.

    Attributes
    ----------
    label : str
        Short human-readable name for this choice.
        Example: "Take the internship" or "Freelance independently".

    skill_delta : float
        Estimated *immediate* skill gain from choosing this option.
        Range: -1.0 (skill loss) to +1.0 (large gain).
        Example: studying hard might be +0.8; coasting might be -0.1.

    risk_level : float
        How much uncertainty / volatility this choice introduces.
        Range: 0.0 (totally safe) to 1.0 (extremely risky).
        Example: starting a startup might be 0.9; keeping a stable job 0.2.

    opportunity_cost : float
        What you give up by choosing this option instead of alternatives.
        Range: 0.0 (nothing sacrificed) to 1.0 (massive sacrifice).
        Example: an all-consuming job might have opportunity_cost=0.85
        because you sacrifice relationships, hobbies, and health bandwidth.

    description : str
        Optional longer explanation shown when printing the tree.
    """

    label: str
    skill_delta: float        # immediate skill impact   ∈ [-1.0, +1.0]
    risk_level: float         # volatility introduced    ∈ [ 0.0, +1.0]
    opportunity_cost: float   # what is sacrificed       ∈ [ 0.0, +1.0]
    description: str = ""

    def __post_init__(self) -> None:
        """Validate that all numeric fields are within expected bounds."""
        if not -1.0 <= self.skill_delta <= 1.0:
            raise ValueError(
                f"skill_delta must be in [-1, 1], got {self.skill_delta}"
            )
        if not 0.0 <= self.risk_level <= 1.0:
            raise ValueError(
                f"risk_level must be in [0, 1], got {self.risk_level}"
            )
        if not 0.0 <= self.opportunity_cost <= 1.0:
            raise ValueError(
                f"opportunity_cost must be in [0, 1], got {self.opportunity_cost}"
            )

    def summary(self) -> str:
        """Return a one-line summary for CLI display."""
        return (
            f'[{self.label}]  '
            f'skill={self.skill_delta:+.2f}  '
            f'risk={self.risk_level:.2f}  '
            f'opp_cost={self.opportunity_cost:.2f}'
        )


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------


@dataclass
class Node:
    """
    A single point in the decision tree — one "life moment".

    Each node represents the *cumulative state* that results from all
    decisions made from the root down to this point in the tree.

    Attributes
    ----------
    node_id : str
        Unique identifier (auto-generated UUID4 by default).

    depth : int
        How many decisions deep this node sits.  Root is depth 0.

    label : str
        Short descriptive name for this node / stage.

    decision_taken : Optional[DecisionOption]
        The choice that *led to* this node (None for the root node).

    # ── Cumulative scores (set by scoring.py) ───────────────────────────────

    skill_score : float
        Accumulated skill level at this point in the tree.
        Starts at 1.0 (baseline) and grows/shrinks with each decision.

    cumulative_risk : float
        Total compounded risk up to this node.
        Starts at 0.0; each risky decision pushes it higher.

    opportunity_cost_total : float
        Sum of opportunity costs of all decisions made to reach this node.

    long_term_payoff : float
        Estimated long-term value of arriving at this node.
        Higher is better.  Computed by scoring.py using the other fields.

    # ── Tree structure ───────────────────────────────────────────────────────

    parent : Optional[Node]
        Reference to the parent node (None for root).

    children : list[Node]
        All child nodes branching from this one.

    path_label : str
        Human-readable sequence of decisions taken to arrive here,
        e.g.  "Stay in school → Take internship → Start startup".
    """

    node_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    depth: int = 0
    label: str = "Start"
    decision_taken: Optional[DecisionOption] = None

    # Cumulative numeric scores (populated by scoring.py)
    skill_score: float = 1.0
    cumulative_risk: float = 0.0
    opportunity_cost_total: float = 0.0
    long_term_payoff: float = 0.0

    # Tree structure
    parent: Optional["Node"] = field(default=None, repr=False, compare=False)
    children: list["Node"] = field(default_factory=list, repr=False, compare=False)
    path_label: str = ""

    # ── Convenience properties ───────────────────────────────────────────────

    @property
    def is_leaf(self) -> bool:
        """True when this node has no children (end of a simulation branch)."""
        return len(self.children) == 0

    @property
    def is_root(self) -> bool:
        """True when this node has no parent (the starting point)."""
        return self.parent is None

    # ── Display helpers ──────────────────────────────────────────────────────

    def short_label(self) -> str:
        """
        Return a compact display string used in the NetworkX graph.

        Example: "Take job\\n[D=2]\\nPayoff:7.43"
        """
        decision = self.decision_taken.label if self.decision_taken else "Start"
        return f"{decision}\n[D={self.depth}]\nPayoff:{self.long_term_payoff:.2f}"

    def full_summary(self) -> str:
        """Return a multi-line summary of all scores at this node."""
        lines = [
            f"Node ID       : {self.node_id}",
            f"Depth         : {self.depth}",
            f"Label         : {self.label}",
            f"Decision      : {self.decision_taken.label if self.decision_taken else 'ROOT'}",
            f"Skill Score   : {self.skill_score:.4f}",
            f"Cumul. Risk   : {self.cumulative_risk:.4f}",
            f"Opport. Cost  : {self.opportunity_cost_total:.4f}",
            f"LT Payoff     : {self.long_term_payoff:.4f}",
            f"Path          : {self.path_label}",
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# DecisionTree
# ---------------------------------------------------------------------------


class DecisionTree:
    """
    The full branching decision structure.

    The tree is built by :mod:`tree_engine` and visualised by
    :mod:`visualization`.  This class is a pure data container:
    it holds the root node and provides traversal helpers.

    Parameters
    ----------
    goal : str
        The long-term goal the user is trying to reach.
        Example: "Become a successful software entrepreneur".

    max_depth : int
        Maximum number of decision levels to simulate.
        Capped at 5 to keep the tree manageable.

    Attributes
    ----------
    root : Node
        The starting node (no parent, no decision).

    all_nodes : list[Node]
        Flat list of every node in the tree, populated during build.
    """

    MAX_ALLOWED_DEPTH: int = 5  # hard cap to prevent exponential blowup

    def __init__(self, goal: str, max_depth: int = 3) -> None:
        if max_depth < 1:
            raise ValueError("max_depth must be at least 1.")
        if max_depth > self.MAX_ALLOWED_DEPTH:
            raise ValueError(
                f"max_depth cannot exceed {self.MAX_ALLOWED_DEPTH} "
                f"(got {max_depth})."
            )

        self.goal: str = goal
        self.max_depth: int = max_depth
        self.root: Node = Node(label=f"Goal: {goal}", path_label=goal)
        self.all_nodes: list[Node] = [self.root]

    # ── Traversal helpers ────────────────────────────────────────────────────

    def get_leaves(self) -> list[Node]:
        """Return all leaf nodes (nodes at the end of a branch)."""
        return [n for n in self.all_nodes if n.is_leaf]

    def get_nodes_at_depth(self, depth: int) -> list[Node]:
        """Return all nodes at a given depth level."""
        return [n for n in self.all_nodes if n.depth == depth]

    def get_path_to_root(self, node: Node) -> list[Node]:
        """
        Return the ordered list of nodes from *node* up to (and including)
        the root.

        Parameters
        ----------
        node : Node
            Leaf or intermediate node to trace back from.

        Returns
        -------
        list[Node]
            ``[node, parent, grandparent, …, root]``.
        """
        path: list[Node] = []
        current: Optional[Node] = node
        while current is not None:
            path.append(current)
            current = current.parent
        return path

    def total_nodes(self) -> int:
        """Return the total number of nodes in the tree."""
        return len(self.all_nodes)

    def __repr__(self) -> str:
        return (
            f"DecisionTree(goal={self.goal!r}, "
            f"max_depth={self.max_depth}, "
            f"nodes={self.total_nodes()})"
        )
