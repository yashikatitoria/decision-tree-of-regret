"""
tree_engine.py
==============
Builds and analyses the Decision Tree of Regret.

This module is the "brain" of the simulation.  It takes the data structures
from :mod:`models`, scores every node using :mod:`scoring`, and exposes
analysis functions that identify the three key paths:

  * **Highest-payoff path** — the route that maximises long-term payoff.
  * **Most-stable path**    — the route with the best payoff-to-risk ratio.
  * **Highest-risk path**   — the route with the maximum compounded risk.

How the tree is built
---------------------
Starting from the root node, for each depth level 1 … max_depth we take
every *leaf* of the current tree and append one child node per decision
option.  Each child's scores are computed by :func:`scoring.score_node`.

This gives us a complete k-ary tree of depth ``max_depth`` where k is the
number of decision options at each stage (k can vary per level).

Dependencies: models.py, scoring.py.
"""

from __future__ import annotations

from typing import Optional

from models import DecisionOption, DecisionTree, Node
from scoring import compute_stability_score, score_node


# ---------------------------------------------------------------------------
# TreeEngine class
# ---------------------------------------------------------------------------


class TreeEngine:
    """
    Builds and queries a :class:`~models.DecisionTree`.

    Parameters
    ----------
    tree : DecisionTree
        The (initially empty) tree shell created in :mod:`main`.

    Attributes
    ----------
    tree : DecisionTree
        Reference to the tree being built.
    """

    def __init__(self, tree: DecisionTree) -> None:
        self.tree: DecisionTree = tree

    # ── Tree construction ────────────────────────────────────────────────────

    def build(
        self,
        decisions_per_level: list[list[DecisionOption]],
    ) -> None:
        """
        Populate the tree by expanding every leaf at each depth level.

        Parameters
        ----------
        decisions_per_level : list[list[DecisionOption]]
            Outer list: one inner list per depth level (1 … max_depth).
            Inner list: all decision options available at that level.
            ``len(decisions_per_level)`` must equal ``tree.max_depth``.

        Raises
        ------
        ValueError
            If the number of level lists doesn't match ``tree.max_depth``.

        Example
        -------
        For a depth-2 tree with 3 options at each level::

            engine.build([
                [optionA, optionB, optionC],   # depth 1 choices
                [optionX, optionY, optionZ],   # depth 2 choices
            ])
        """
        if len(decisions_per_level) != self.tree.max_depth:
            raise ValueError(
                f"Expected {self.tree.max_depth} level(s) of decisions, "
                f"got {len(decisions_per_level)}."
            )

        # Start from the root; expand level by level
        current_leaves = [self.tree.root]

        for depth_idx, options in enumerate(decisions_per_level):
            next_leaves: list[Node] = []

            for parent_node in current_leaves:
                for decision in options:
                    child = self._create_child(parent_node, decision)
                    next_leaves.append(child)

            current_leaves = next_leaves

    def _create_child(self, parent: Node, decision: DecisionOption) -> Node:
        """
        Create a single child node from *parent* via *decision*.

        Calls :func:`scoring.score_node` to compute all four metrics,
        builds the human-readable path label, links parent ↔ child, and
        registers the new node in ``tree.all_nodes``.

        Parameters
        ----------
        parent : Node
            The node being expanded.
        decision : DecisionOption
            The choice that leads to the new child.

        Returns
        -------
        Node
            The fully scored, linked child node.
        """
        skill, risk, opp_cost, payoff = score_node(parent, decision)

        # Build a readable breadcrumb trail of decisions
        if parent.path_label and parent.depth > 0:
            path_label = f"{parent.path_label} → {decision.label}"
        elif parent.depth == 0:
            path_label = decision.label
        else:
            path_label = decision.label

        child = Node(
            depth=parent.depth + 1,
            label=f"Stage {parent.depth + 1}: {decision.label}",
            decision_taken=decision,
            skill_score=skill,
            cumulative_risk=risk,
            opportunity_cost_total=opp_cost,
            long_term_payoff=payoff,
            parent=parent,
            path_label=path_label,
        )

        parent.children.append(child)
        self.tree.all_nodes.append(child)
        return child

    # ── Path analysis ────────────────────────────────────────────────────────

    def get_highest_payoff_path(self) -> list[Node]:
        """
        Return the root-to-leaf path with the maximum long-term payoff.

        We search only leaf nodes because payoff at a leaf already
        incorporates all compounding from the root.

        Returns
        -------
        list[Node]
            Ordered ``[root, …, best_leaf]``.  Empty if no leaves exist.
        """
        leaves = self.tree.get_leaves()
        if not leaves:
            return []
        best_leaf = max(leaves, key=lambda n: n.long_term_payoff)
        return self._path_from_root(best_leaf)

    def get_most_stable_path(self) -> list[Node]:
        """
        Return the root-to-leaf path with the highest **stability score**.

        Stability = payoff × (1 − risk).  A path that is high-payoff but
        extremely risky will score lower than a moderate-payoff, safe path.

        Returns
        -------
        list[Node]
            Ordered ``[root, …, most_stable_leaf]``.
        """
        leaves = self.tree.get_leaves()
        if not leaves:
            return []
        best_leaf = max(leaves, key=compute_stability_score)
        return self._path_from_root(best_leaf)

    def get_highest_risk_path(self) -> list[Node]:
        """
        Return the root-to-leaf path with the maximum cumulative risk.

        This path is highlighted in red in the visualisation as a warning —
        "if you always choose the riskiest option, here's where you end up."

        Returns
        -------
        list[Node]
            Ordered ``[root, …, riskiest_leaf]``.
        """
        leaves = self.tree.get_leaves()
        if not leaves:
            return []
        riskiest_leaf = max(leaves, key=lambda n: n.cumulative_risk)
        return self._path_from_root(riskiest_leaf)

    def get_path_summary(self, path: list[Node]) -> dict:
        """
        Summarise key metrics for a given root-to-leaf path.

        Parameters
        ----------
        path : list[Node]
            An ordered list of nodes from root to leaf (as returned by
            the ``get_*_path`` methods above).

        Returns
        -------
        dict
            Keys: ``decisions``, ``final_skill``, ``final_risk``,
            ``final_opp_cost``, ``final_payoff``, ``stability_score``.
        """
        if not path:
            return {}
        leaf = path[-1]
        decisions = [
            n.decision_taken.label
            for n in path
            if n.decision_taken is not None
        ]
        return {
            "decisions":        decisions,
            "final_skill":      leaf.skill_score,
            "final_risk":       leaf.cumulative_risk,
            "final_opp_cost":   leaf.opportunity_cost_total,
            "final_payoff":     leaf.long_term_payoff,
            "stability_score":  compute_stability_score(leaf),
        }

    def get_all_leaf_summaries(self) -> list[dict]:
        """
        Return a summary dict for every leaf in the tree, sorted by payoff.

        Useful for printing a ranked leaderboard of all possible paths.

        Returns
        -------
        list[dict]
            Each dict has the same keys as :meth:`get_path_summary` plus
            ``"path_label"`` (the human-readable breadcrumb string).
        """
        results = []
        for leaf in self.tree.get_leaves():
            path = self._path_from_root(leaf)
            summary = self.get_path_summary(path)
            summary["path_label"] = leaf.path_label
            results.append(summary)
        return sorted(results, key=lambda s: s["final_payoff"], reverse=True)

    def print_tree(self) -> None:
        """
        Pretty-print the entire tree to stdout using indentation.

        Example output::

            [ROOT] Goal: Become a software entrepreneur
              [D=1] Take internship  Payoff=3.84  Risk=0.32
                [D=2] Start own startup  Payoff=5.71  Risk=0.81
                [D=2] Join a big company  Payoff=4.22  Risk=0.38
              [D=1] Freelance immediately  Payoff=2.91  Risk=0.55
                ...
        """
        self._print_node(self.tree.root, indent=0)

    def _print_node(self, node: Node, indent: int) -> None:
        """Recursively print *node* and its children with *indent* spaces."""
        prefix = "  " * indent
        decision_name = node.decision_taken.label if node.decision_taken else "ROOT"
        marker = "🌿" if node.is_leaf else ("🌳" if node.is_root else "🌱")
        print(
            f"{prefix}{marker} [{decision_name}]"
            f"  Payoff={node.long_term_payoff:.3f}"
            f"  Skill={node.skill_score:.3f}"
            f"  Risk={node.cumulative_risk:.3f}"
            f"  OC={node.opportunity_cost_total:.3f}"
        )
        for child in node.children:
            self._print_node(child, indent + 1)

    # ── Private helpers ──────────────────────────────────────────────────────

    def _path_from_root(self, leaf: Node) -> list[Node]:
        """
        Return the ordered path from the root down to *leaf*.

        We climb from *leaf* to the root via parent pointers, then reverse.

        Parameters
        ----------
        leaf : Node
            Target node.

        Returns
        -------
        list[Node]
            ``[root, child, grandchild, …, leaf]``.
        """
        path = self.tree.get_path_to_root(leaf)
        path.reverse()   # get_path_to_root returns leaf-first; we want root-first
        return path
