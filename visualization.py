"""
visualization.py
================
Renders the Decision Tree of Regret as an annotated NetworkX graph.

Three special paths are highlighted in distinct colours:
  - 🟡 Gold   : Highest long-term payoff path
  - 🟢 Green  : Most stable path  (best payoff-to-risk ratio)
  - 🔴 Red    : Highest risk path  (worst-case trajectory)

Layout strategy
---------------
We use a **Reingold–Tilford** inspired top-down layout:
  - x-position is determined by the node's horizontal index among siblings
  - y-position is simply ``-depth`` (root at top, leaves at bottom)
  - We compute x-positions recursively to ensure siblings don't overlap

Dependencies: models.py, scoring.py, networkx, matplotlib.
"""

from __future__ import annotations

from typing import Optional

try:
    import networkx as nx
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False

from models import Node, DecisionTree
from scoring import compute_stability_score


# ---------------------------------------------------------------------------
# Colour constants
# ---------------------------------------------------------------------------

COLOUR_DEFAULT      = "#4a5568"   # dark slate  — non-highlighted nodes
COLOUR_ROOT         = "#2d3748"   # darker slate — root node
COLOUR_PAYOFF       = "#d69e2e"   # amber gold   — highest-payoff path
COLOUR_STABLE       = "#38a169"   # forest green — most stable path
COLOUR_RISK         = "#e53e3e"   # strong red   — highest-risk path
COLOUR_EDGE_DEFAULT = "#718096"   # mid-grey     — regular edges
COLOUR_LEAF         = "#553c9a"   # deep purple  — leaf nodes (no path)
COLOUR_BG           = "#1a202c"   # near-black   — figure background
COLOUR_TEXT_LIGHT   = "#e2e8f0"   # off-white    — node labels on dark bg
COLOUR_TEXT_DARK    = "#1a202c"   # near-black   — used on bright nodes


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def render_tree(
    tree: DecisionTree,
    highest_payoff_path: list[Node],
    most_stable_path: list[Node],
    highest_risk_path: list[Node],
    save_path: Optional[str] = None,
    show: bool = True,
) -> None:
    """
    Render the full decision tree with highlighted paths.

    Parameters
    ----------
    tree : DecisionTree
        The fully built tree (all nodes populated).
    highest_payoff_path : list[Node]
        Output of :meth:`~tree_engine.TreeEngine.get_highest_payoff_path`.
    most_stable_path : list[Node]
        Output of :meth:`~tree_engine.TreeEngine.get_most_stable_path`.
    highest_risk_path : list[Node]
        Output of :meth:`~tree_engine.TreeEngine.get_highest_risk_path`.
    save_path : str, optional
        If provided, the figure is saved to this file path (e.g. "tree.png").
    show : bool
        If ``True``, display the figure interactively.  Default ``True``.

    Raises
    ------
    ImportError
        If NetworkX or Matplotlib are not installed.
    """
    if not HAS_DEPS:
        print(
            "\n[visualization] Cannot render: "
            "install networkx and matplotlib first.\n"
            "  pip install networkx matplotlib\n"
        )
        return

    # ── 1. Build the NetworkX graph ──────────────────────────────────────────
    G = nx.DiGraph()
    for node in tree.all_nodes:
        G.add_node(node.node_id, node_obj=node)
    for node in tree.all_nodes:
        for child in node.children:
            G.add_edge(node.node_id, child.node_id)

    # ── 2. Compute positions ─────────────────────────────────────────────────
    pos = _compute_positions(tree.root)

    # ── 3. Build path edge sets for colouring ────────────────────────────────
    payoff_edges = _path_to_edge_set(highest_payoff_path)
    stable_edges = _path_to_edge_set(most_stable_path)
    risk_edges   = _path_to_edge_set(highest_risk_path)

    payoff_ids = {n.node_id for n in highest_payoff_path}
    stable_ids = {n.node_id for n in most_stable_path}
    risk_ids   = {n.node_id for n in highest_risk_path}

    # ── 4. Assign node colours ───────────────────────────────────────────────
    node_colours: list[str] = []
    node_sizes:   list[int] = []
    for nid in G.nodes():
        node_obj: Node = G.nodes[nid]["node_obj"]
        if node_obj.is_root:
            colour = COLOUR_ROOT
            size   = 2200
        elif nid in payoff_ids:
            colour = COLOUR_PAYOFF
            size   = 1800
        elif nid in stable_ids:
            colour = COLOUR_STABLE
            size   = 1800
        elif nid in risk_ids:
            colour = COLOUR_RISK
            size   = 1800
        elif node_obj.is_leaf:
            colour = COLOUR_LEAF
            size   = 1400
        else:
            colour = COLOUR_DEFAULT
            size   = 1400
        node_colours.append(colour)
        node_sizes.append(size)

    # ── 5. Assign edge colours and widths ────────────────────────────────────
    edge_colours: list[str] = []
    edge_widths:  list[float] = []
    for u, v in G.edges():
        edge = (u, v)
        if edge in payoff_edges:
            edge_colours.append(COLOUR_PAYOFF)
            edge_widths.append(3.5)
        elif edge in stable_edges:
            edge_colours.append(COLOUR_STABLE)
            edge_widths.append(3.0)
        elif edge in risk_edges:
            edge_colours.append(COLOUR_RISK)
            edge_widths.append(3.0)
        else:
            edge_colours.append(COLOUR_EDGE_DEFAULT)
            edge_widths.append(1.0)

    # ── 6. Build labels ───────────────────────────────────────────────────────
    labels: dict[str, str] = {}
    for nid in G.nodes():
        node_obj: Node = G.nodes[nid]["node_obj"]
        labels[nid] = node_obj.short_label()

    # ── 7. Draw ───────────────────────────────────────────────────────────────
    total_nodes = tree.total_nodes()
    # Scale figure dynamically with tree size
    fig_width  = max(14, tree.max_depth * 5)
    fig_height = max(10, tree.max_depth * 3.5)

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    fig.patch.set_facecolor(COLOUR_BG)
    ax.set_facecolor(COLOUR_BG)

    nx.draw_networkx_edges(
        G, pos, ax=ax,
        edge_color=edge_colours,
        width=edge_widths,
        arrows=True,
        arrowstyle="-|>",
        arrowsize=15,
        connectionstyle="arc3,rad=0.05",
        min_source_margin=20,
        min_target_margin=20,
    )

    nx.draw_networkx_nodes(
        G, pos, ax=ax,
        node_color=node_colours,
        node_size=node_sizes,
        alpha=0.92,
    )

    nx.draw_networkx_labels(
        G, pos, labels=labels, ax=ax,
        font_size=6.5,
        font_color=COLOUR_TEXT_LIGHT,
        font_family="monospace",
    )

    # ── 8. Annotate highlighted leaves with payoff badges ─────────────────────
    _annotate_leaf(ax, pos, highest_payoff_path[-1] if highest_payoff_path else None,
                   COLOUR_PAYOFF, "★ Best Payoff")
    _annotate_leaf(ax, pos, most_stable_path[-1]    if most_stable_path    else None,
                   COLOUR_STABLE, "⚓ Most Stable")
    _annotate_leaf(ax, pos, highest_risk_path[-1]   if highest_risk_path   else None,
                   COLOUR_RISK,   "⚠ Highest Risk")

    # ── 9. Legend and title ──────────────────────────────────────────────────
    legend_patches = [
        mpatches.Patch(color=COLOUR_PAYOFF, label="Highest Payoff Path"),
        mpatches.Patch(color=COLOUR_STABLE, label="Most Stable Path"),
        mpatches.Patch(color=COLOUR_RISK,   label="Highest Risk Path"),
        mpatches.Patch(color=COLOUR_LEAF,   label="Other Leaf Nodes"),
        mpatches.Patch(color=COLOUR_DEFAULT,label="Intermediate Nodes"),
    ]
    ax.legend(
        handles=legend_patches,
        loc="upper right",
        fontsize=9,
        framealpha=0.3,
        facecolor=COLOUR_BG,
        edgecolor="#718096",
        labelcolor=COLOUR_TEXT_LIGHT,
    )

    ax.set_title(
        f"Decision Tree of Regret\nGoal: {tree.goal}",
        color=COLOUR_TEXT_LIGHT,
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.axis("off")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=COLOUR_BG)
        print(f"[visualization] Tree saved to: {save_path}")

    if show:
        plt.show()

    plt.close(fig)


def render_score_comparison(
    leaf_summaries: list[dict],
    save_path: Optional[str] = None,
    show: bool = True,
) -> None:
    """
    Render a horizontal bar chart comparing payoff across all leaf paths.

    Parameters
    ----------
    leaf_summaries : list[dict]
        Output of :meth:`~tree_engine.TreeEngine.get_all_leaf_summaries`.
    save_path : str, optional
        Path to save the figure.
    show : bool
        Display interactively if ``True``.
    """
    if not HAS_DEPS:
        return
    if not leaf_summaries:
        return

    labels  = [s["path_label"][:55] + "…" if len(s["path_label"]) > 55
               else s["path_label"]
               for s in leaf_summaries]
    payoffs = [s["final_payoff"]     for s in leaf_summaries]
    risks   = [s["final_risk"]       for s in leaf_summaries]

    fig, axes = plt.subplots(1, 2, figsize=(15, max(5, len(labels) * 0.55 + 2)))
    fig.patch.set_facecolor(COLOUR_BG)

    # ── Payoff chart ─────────────────────────────────────────────────────────
    ax1 = axes[0]
    ax1.set_facecolor(COLOUR_BG)
    bar_colours_p = [COLOUR_PAYOFF if p == max(payoffs) else "#4a5568" for p in payoffs]
    bars = ax1.barh(labels, payoffs, color=bar_colours_p, edgecolor="#718096", linewidth=0.5)
    ax1.set_xlabel("Long-Term Payoff", color=COLOUR_TEXT_LIGHT, fontsize=10)
    ax1.set_title("Payoff by Path", color=COLOUR_TEXT_LIGHT, fontsize=11, fontweight="bold")
    ax1.tick_params(colors=COLOUR_TEXT_LIGHT, labelsize=8)
    ax1.spines[:].set_color("#718096")
    for val, bar in zip(payoffs, bars):
        ax1.text(val + 0.05, bar.get_y() + bar.get_height() / 2,
                 f"{val:.2f}", va="center", ha="left",
                 color=COLOUR_TEXT_LIGHT, fontsize=8)

    # ── Risk chart ───────────────────────────────────────────────────────────
    ax2 = axes[1]
    ax2.set_facecolor(COLOUR_BG)
    bar_colours_r = [COLOUR_RISK if r == max(risks) else "#4a5568" for r in risks]
    bars2 = ax2.barh(labels, risks, color=bar_colours_r, edgecolor="#718096", linewidth=0.5)
    ax2.set_xlabel("Cumulative Risk", color=COLOUR_TEXT_LIGHT, fontsize=10)
    ax2.set_title("Risk by Path", color=COLOUR_TEXT_LIGHT, fontsize=11, fontweight="bold")
    ax2.tick_params(colors=COLOUR_TEXT_LIGHT, labelsize=8)
    ax2.spines[:].set_color("#718096")
    for val, bar in zip(risks, bars2):
        ax2.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                 f"{val:.3f}", va="center", ha="left",
                 color=COLOUR_TEXT_LIGHT, fontsize=8)

    fig.suptitle("Path Comparison: Payoff vs Risk",
                 color=COLOUR_TEXT_LIGHT, fontsize=13, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=COLOUR_BG)
        print(f"[visualization] Comparison chart saved to: {save_path}")
    if show:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------


def _compute_positions(root: Node) -> dict[str, tuple[float, float]]:
    """
    Compute (x, y) positions for all nodes using a recursive subtree-width
    assignment so siblings never overlap.

    Parameters
    ----------
    root : Node
        The root of the tree.

    Returns
    -------
    dict[str, tuple[float, float]]
        ``{node_id: (x, y)}`` for every node.
    """
    pos: dict[str, tuple[float, float]] = {}
    _assign_x(root, pos, left_bound=0.0)
    return pos


def _subtree_width(node: Node) -> float:
    """
    Return the width (in abstract units) occupied by the subtree rooted at
    *node*.  Leaf nodes occupy 1 unit; inner nodes occupy the sum of their
    children's widths.
    """
    if not node.children:
        return 1.0
    return sum(_subtree_width(c) for c in node.children)


def _assign_x(
    node: Node,
    pos: dict[str, tuple[float, float]],
    left_bound: float,
) -> float:
    """
    Recursively assign x-positions.

    Returns the *right boundary* of the subtree rooted at *node* so the
    caller knows where to start the next sibling's subtree.
    """
    width = _subtree_width(node)
    x = left_bound + width / 2.0
    y = -node.depth * 2.2   # vertical spacing of 2.2 units per level
    pos[node.node_id] = (x, y)

    cursor = left_bound
    for child in node.children:
        cursor = _assign_x(child, pos, cursor)

    return left_bound + width


def _path_to_edge_set(path: list[Node]) -> set[tuple[str, str]]:
    """Convert an ordered node path to a set of (source_id, target_id) edges."""
    if len(path) < 2:
        return set()
    return {(path[i].node_id, path[i + 1].node_id) for i in range(len(path) - 1)}


def _annotate_leaf(
    ax,
    pos: dict[str, tuple[float, float]],
    leaf: Optional[Node],
    colour: str,
    label: str,
) -> None:
    """
    Place a text badge just below a highlighted leaf node.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    pos : dict[str, tuple[float, float]]
        Node position map.
    leaf : Node or None
        The leaf to annotate.  If ``None``, nothing is drawn.
    colour : str
        Background colour for the badge.
    label : str
        Badge text.
    """
    if leaf is None:
        return
    if leaf.node_id not in pos:
        return
    x, y = pos[leaf.node_id]
    ax.annotate(
        label,
        xy=(x, y),
        xytext=(x, y - 0.9),
        ha="center",
        fontsize=7.5,
        fontweight="bold",
        color=COLOUR_TEXT_DARK,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=colour, alpha=0.85, edgecolor="none"),
        arrowprops=dict(arrowstyle="-", color=colour, lw=1.2),
    )
