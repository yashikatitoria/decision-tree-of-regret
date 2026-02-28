"""
main.py
=======
Entry point for the Decision Tree of Regret.

Usage
-----
Run the interactive wizard::

    python main.py

Run the built-in demo (no input needed, great for testing)::

    python main.py --demo

Command-line flags
------------------
--demo      Skip all prompts; run a pre-built "career path" scenario.
--depth N   Set simulation depth (1–5). Default: 3.
--no-plot   Skip the Matplotlib visualisation window (useful in headless env).
--save      Save the tree image to ``decision_tree.png``.

Architecture
------------
main.py only deals with I/O and orchestration.  All computation is
delegated to tree_engine → scoring, and display to visualization.

Dependencies: all project modules + optional matplotlib/networkx.
"""

from __future__ import annotations

import argparse
import sys
from textwrap import dedent

from models import DecisionOption, DecisionTree
from scoring import compute_stability_score
from tree_engine import TreeEngine
from visualization import render_tree, render_score_comparison


# ---------------------------------------------------------------------------
# Built-in demo scenario
# ---------------------------------------------------------------------------

DEMO_GOAL = "Become a successful software entrepreneur"

#: Three levels of decisions for the demo.
#: Each inner list is the set of options available at that depth level.
DEMO_DECISIONS: list[list[DecisionOption]] = [
    # ── Depth 1: Right after university ──────────────────────────────────────
    [
        DecisionOption(
            label="Join Big Tech",
            skill_delta=0.6,
            risk_level=0.2,
            opportunity_cost=0.4,
            description="Take a well-paid stable job at a large tech firm.",
        ),
        DecisionOption(
            label="Start Startup Now",
            skill_delta=0.8,
            risk_level=0.9,
            opportunity_cost=0.7,
            description="Found a company immediately with limited resources.",
        ),
        DecisionOption(
            label="Freelance & Learn",
            skill_delta=0.5,
            risk_level=0.4,
            opportunity_cost=0.3,
            description="Build diverse client experience independently.",
        ),
    ],
    # ── Depth 2: Two years later ──────────────────────────────────────────────
    [
        DecisionOption(
            label="Stay the Course",
            skill_delta=0.3,
            risk_level=0.1,
            opportunity_cost=0.2,
            description="Continue on the same trajectory steadily.",
        ),
        DecisionOption(
            label="Pivot Dramatically",
            skill_delta=0.7,
            risk_level=0.8,
            opportunity_cost=0.6,
            description="Switch industry or role completely.",
        ),
        DecisionOption(
            label="Double Down",
            skill_delta=0.9,
            risk_level=0.6,
            opportunity_cost=0.8,
            description="Go all-in: more hours, more investment, higher stakes.",
        ),
    ],
    # ── Depth 3: Five years out ───────────────────────────────────────────────
    [
        DecisionOption(
            label="Build Passive Income",
            skill_delta=0.4,
            risk_level=0.3,
            opportunity_cost=0.2,
            description="Prioritise sustainable, recurring revenue.",
        ),
        DecisionOption(
            label="Raise VC Funding",
            skill_delta=0.7,
            risk_level=0.85,
            opportunity_cost=0.75,
            description="Seek venture capital; high ceiling, high dilution.",
        ),
        DecisionOption(
            label="Sell / Exit",
            skill_delta=0.2,
            risk_level=0.5,
            opportunity_cost=0.9,
            description="Sell the business or project and cash out.",
        ),
    ],
]


# ---------------------------------------------------------------------------
# Interactive wizard helpers
# ---------------------------------------------------------------------------


def _prompt_decision_option(level: int, option_num: int) -> DecisionOption:
    """
    Interactively prompt the user to define a single :class:`~models.DecisionOption`.

    Parameters
    ----------
    level : int
        1-indexed depth level this option belongs to.
    option_num : int
        1-indexed option number within the level.

    Returns
    -------
    DecisionOption
        A fully constructed, validated option.
    """
    print(f"\n  Option {option_num} at Level {level}:")
    label = input("    Label (e.g. 'Take the internship'): ").strip() or f"Option {option_num}"

    skill_delta = _prompt_float(
        "    Skill delta       [-1.0 to +1.0, e.g. 0.6 = good growth]: ",
        lo=-1.0, hi=1.0,
    )
    risk_level = _prompt_float(
        "    Risk level        [ 0.0 to  1.0, e.g. 0.8 = very risky  ]: ",
        lo=0.0, hi=1.0,
    )
    opportunity_cost = _prompt_float(
        "    Opportunity cost  [ 0.0 to  1.0, e.g. 0.5 = moderate    ]: ",
        lo=0.0, hi=1.0,
    )
    description = input("    Short description (optional): ").strip()

    return DecisionOption(
        label=label,
        skill_delta=skill_delta,
        risk_level=risk_level,
        opportunity_cost=opportunity_cost,
        description=description,
    )


def _prompt_float(prompt: str, lo: float, hi: float) -> float:
    """Repeatedly prompt until the user enters a float in ``[lo, hi]``."""
    while True:
        raw = input(prompt).strip()
        try:
            value = float(raw)
            if lo <= value <= hi:
                return value
            print(f"    ⚠  Please enter a value between {lo} and {hi}.")
        except ValueError:
            print("    ⚠  Invalid input — please enter a decimal number.")


def _prompt_int(prompt: str, lo: int, hi: int) -> int:
    """Repeatedly prompt until the user enters an int in ``[lo, hi]``."""
    while True:
        raw = input(prompt).strip()
        try:
            value = int(raw)
            if lo <= value <= hi:
                return value
            print(f"    ⚠  Please enter an integer between {lo} and {hi}.")
        except ValueError:
            print("    ⚠  Invalid input — please enter a whole number.")


def run_interactive_wizard() -> tuple[str, list[list[DecisionOption]], int]:
    """
    Run the full interactive CLI wizard.

    Returns
    -------
    tuple[str, list[list[DecisionOption]], int]
        ``(goal, decisions_per_level, depth)``
    """
    print("\n" + "═" * 60)
    print("  🌳  Decision Tree of Regret — Interactive Mode")
    print("═" * 60)

    goal = input("\n🎯 Enter your long-term goal:\n  > ").strip()
    if not goal:
        goal = "Reach my long-term potential"

    depth = _prompt_int(
        "\n📏 Simulation depth (1–5, recommended 3):\n  > ",
        lo=1, hi=5,
    )
    options_per_level = _prompt_int(
        "\n🔀 Number of decision options per level (2–4):\n  > ",
        lo=2, hi=4,
    )

    print(dedent(f"""
    ─────────────────────────────────────────────────────────
    Now define {options_per_level} decision option(s) for each of the
    {depth} depth level(s).  Tip:
      • skill_delta   : how much this decision grows your expertise
      • risk_level    : how uncertain / volatile this choice is
      • opp_cost      : what you sacrifice by choosing this option
    ─────────────────────────────────────────────────────────"""))

    decisions_per_level: list[list[DecisionOption]] = []
    for level in range(1, depth + 1):
        print(f"\n── Level {level} Decisions {'─' * 38}")
        level_options: list[DecisionOption] = []
        for opt_num in range(1, options_per_level + 1):
            option = _prompt_decision_option(level, opt_num)
            level_options.append(option)
        decisions_per_level.append(level_options)

    return goal, decisions_per_level, depth


# ---------------------------------------------------------------------------
# Results display
# ---------------------------------------------------------------------------


def print_path_report(
    engine: TreeEngine,
    name: str,
    path: list,
    emoji: str,
) -> None:
    """
    Print a formatted report for a single highlighted path.

    Parameters
    ----------
    engine : TreeEngine
        The built engine (for :meth:`~tree_engine.TreeEngine.get_path_summary`).
    name : str
        Human-readable path type (e.g. "Highest Payoff").
    path : list[Node]
        The ordered list of nodes.
    emoji : str
        Leading emoji for visual distinction.
    """
    summary = engine.get_path_summary(path)
    if not summary:
        return
    leaf = path[-1]
    stability = compute_stability_score(leaf)

    print(f"\n{emoji}  {name} Path")
    print(f"   Decisions   : {' → '.join(summary['decisions'])}")
    print(f"   Final Skill : {summary['final_skill']:.4f}")
    print(f"   Final Risk  : {summary['final_risk']:.4f}")
    print(f"   Opport.Cost : {summary['final_opp_cost']:.4f}")
    print(f"   LT Payoff   : {summary['final_payoff']:.4f}")
    print(f"   Stability   : {stability:.4f}")


def print_leaderboard(engine: TreeEngine, top_n: int = 8) -> None:
    """
    Print a ranked table of the top-*top_n* leaf paths by payoff.

    Parameters
    ----------
    engine : TreeEngine
        The built engine.
    top_n : int
        Number of top paths to display.
    """
    summaries = engine.get_all_leaf_summaries()
    print(f"\n{'─'*60}")
    print(f"  📊  All Paths Ranked by Payoff  (top {top_n})")
    print(f"{'─'*60}")
    for rank, s in enumerate(summaries[:top_n], start=1):
        path_display = s["path_label"][:50]
        print(
            f"  #{rank:<2}  Payoff={s['final_payoff']:.3f}  "
            f"Risk={s['final_risk']:.3f}  "
            f"Stability={s['stability_score']:.3f}\n"
            f"       {path_display}"
        )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """
    Parse arguments and orchestrate the simulation.

    Flow
    ----
    1. Collect goal + decisions (interactive or demo).
    2. Build the tree via :class:`~tree_engine.TreeEngine`.
    3. Extract the three highlighted paths.
    4. Print path reports and leaderboard to stdout.
    5. Render the NetworkX visualisation.
    """
    parser = argparse.ArgumentParser(
        description="Decision Tree of Regret — simulate how decisions compound."
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the built-in career-path demo without interactive input.",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=3,
        metavar="N",
        help="Simulation depth (1–5). Only used in --demo mode.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip the Matplotlib visualisation window.",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save tree image as decision_tree.png and comparison_chart.png.",
    )
    args = parser.parse_args()

    # ── 1. Collect inputs ────────────────────────────────────────────────────
    if args.demo:
        goal = DEMO_GOAL
        depth = min(args.depth, len(DEMO_DECISIONS))
        decisions_per_level = DEMO_DECISIONS[:depth]
        print(f"\n🚀  Running demo: '{goal}'  (depth={depth})")
    else:
        goal, decisions_per_level, depth = run_interactive_wizard()

    # ── 2. Build the tree ────────────────────────────────────────────────────
    tree = DecisionTree(goal=goal, max_depth=depth)
    engine = TreeEngine(tree)
    engine.build(decisions_per_level)

    print(f"\n✅  Tree built: {tree.total_nodes()} nodes across {depth} level(s).")

    # ── 3. Print the tree structure ──────────────────────────────────────────
    print(f"\n{'═'*60}")
    print("  🌳  Full Decision Tree")
    print(f"{'═'*60}")
    engine.print_tree()

    # ── 4. Extract highlighted paths ─────────────────────────────────────────
    payoff_path = engine.get_highest_payoff_path()
    stable_path = engine.get_most_stable_path()
    risk_path   = engine.get_highest_risk_path()

    print(f"\n{'═'*60}")
    print("  🏆  Path Analysis")
    print(f"{'═'*60}")
    print_path_report(engine, "Highest Payoff", payoff_path, "🥇")
    print_path_report(engine, "Most Stable",    stable_path, "⚓")
    print_path_report(engine, "Highest Risk",   risk_path,   "⚠️ ")

    # ── 5. Leaderboard ───────────────────────────────────────────────────────
    print_leaderboard(engine, top_n=min(10, tree.total_nodes()))

    # ── 6. Visualisation ─────────────────────────────────────────────────────
    show = not args.no_plot
    tree_save   = "decision_tree.png"        if args.save else None
    chart_save  = "comparison_chart.png"     if args.save else None

    print(f"\n{'═'*60}")
    print("  🎨  Rendering visualisation…")
    print(f"{'═'*60}")
    render_tree(
        tree=tree,
        highest_payoff_path=payoff_path,
        most_stable_path=stable_path,
        highest_risk_path=risk_path,
        save_path=tree_save,
        show=show,
    )
    render_score_comparison(
        leaf_summaries=engine.get_all_leaf_summaries(),
        save_path=chart_save,
        show=show,
    )

    print("\n✨  Simulation complete.\n")


if __name__ == "__main__":
    main()
