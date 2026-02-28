"""
scoring.py
==========
All scoring mathematics for the Decision Tree of Regret.

This module answers the question: **"Given the decisions made so far,
how valuable is this node?"**

Every formula is explicitly documented with:
  - the mathematical expression it implements
  - the intuition behind each term
  - the expected range of the output
  - an example showing the calculation

Design philosophy
-----------------
Scoring is intentionally kept *feature-based* (no ML, no hidden complexity).
A first-year CS student should be able to trace every number from input to
output.  All functions are pure (no side effects, no I/O).

Dependencies: models.py, stdlib only.
"""

from __future__ import annotations

import math
from typing import Optional

from models import DecisionOption, Node


# ---------------------------------------------------------------------------
# Weights  (adjust here to experiment with different scoring philosophies)
# ---------------------------------------------------------------------------

#: How much weight the payoff formula gives to accumulated skill.
#: Higher → skill matters more than stability.
SKILL_WEIGHT: float = 0.40

#: Penalty applied for compounded risk in the payoff formula.
RISK_PENALTY_WEIGHT: float = 0.30

#: How much opportunity cost drags down the final payoff.
OPPORTUNITY_COST_WEIGHT: float = 0.20

#: A small baseline payoff everyone starts with (avoids zero payoffs on leaf).
BASELINE_PAYOFF: float = 1.0

#: The growth factor applied to skill score with each level of depth.
#: Models the idea that compounding happens over time.
SKILL_COMPOUND_RATE: float = 0.15

#: How aggressively risk accumulates.  Higher → risky paths feel riskier faster.
RISK_COMPOUND_FACTOR: float = 0.25

#: Maximum possible long-term payoff score (for normalization reference).
MAX_PAYOFF: float = 10.0


# ---------------------------------------------------------------------------
# Skill accumulation
# ---------------------------------------------------------------------------


def compute_skill_score(
    parent_skill: float,
    decision: DecisionOption,
    depth: int,
) -> float:
    """
    Compute the **cumulative skill score** after taking *decision* at *depth*.

    Formula
    -------
    .. math::

        S_{\\text{new}} = S_{\\text{parent}}
                        \\cdot (1 + r_{\\text{compound}})^{\\text{depth}}
                        + \\Delta s

    where:
      - :math:`S_{\\text{parent}}` is the skill score of the parent node
      - :math:`r_{\\text{compound}}` is :data:`SKILL_COMPOUND_RATE` (0.15)
      - :math:`\\text{depth}` is the current tree depth (1-indexed for the child)
      - :math:`\\Delta s` is ``decision.skill_delta``

    Intuition
    ---------
    Skill compounds over time (like interest on savings).  Even a small
    positive decision early in the tree grows significantly by depth 5 due
    to compounding.  A negative ``skill_delta`` chips away at this base.

    Example
    -------
    Parent skill = 1.0, skill_delta = +0.5, depth = 2:
      compound = (1 + 0.15)^2 = 1.3225
      new_skill = 1.0 * 1.3225 + 0.5 = 1.8225

    Parameters
    ----------
    parent_skill : float
        Skill score at the parent node.
    decision : DecisionOption
        The decision being evaluated.
    depth : int
        The depth of the *child* node being created.

    Returns
    -------
    float
        New cumulative skill score (always ≥ 0; floored at 0).
    """
    compound_factor = (1.0 + SKILL_COMPOUND_RATE) ** depth
    new_skill = parent_skill * compound_factor + decision.skill_delta
    return max(0.0, round(new_skill, 6))


# ---------------------------------------------------------------------------
# Risk accumulation
# ---------------------------------------------------------------------------


def compute_cumulative_risk(
    parent_risk: float,
    decision: DecisionOption,
) -> float:
    """
    Compute the **compounded cumulative risk** after taking *decision*.

    Formula
    -------
    .. math::

        R_{\\text{new}} = R_{\\text{parent}}
                        + \\delta_r \\cdot (1 + R_{\\text{parent}} \\cdot f_r)

    where:
      - :math:`R_{\\text{parent}}` is the cumulative risk at the parent node
      - :math:`\\delta_r` is ``decision.risk_level``
      - :math:`f_r` is :data:`RISK_COMPOUND_FACTOR` (0.25)

    Intuition
    ---------
    Risk compounds: if you are already in a risky position, adding *more*
    risk is proportionally more dangerous.  The interaction term
    ``R_parent * f_r`` models this amplification.

    Example
    -------
    Parent risk = 0.3, new decision risk = 0.4:
      new_risk = 0.3 + 0.4 * (1 + 0.3 * 0.25)
               = 0.3 + 0.4 * 1.075
               = 0.3 + 0.43 = 0.73

    Parameters
    ----------
    parent_risk : float
        Cumulative risk at the parent node.
    decision : DecisionOption
        The decision being evaluated.

    Returns
    -------
    float
        New cumulative risk, clamped to [0.0, 1.0].
    """
    amplification = 1.0 + parent_risk * RISK_COMPOUND_FACTOR
    new_risk = parent_risk + decision.risk_level * amplification
    return round(min(1.0, max(0.0, new_risk)), 6)


# ---------------------------------------------------------------------------
# Opportunity cost accumulation
# ---------------------------------------------------------------------------


def compute_opportunity_cost(
    parent_opp_cost: float,
    decision: DecisionOption,
) -> float:
    """
    Compute the **total opportunity cost** after taking *decision*.

    Formula
    -------
    .. math::

        OC_{\\text{new}} = OC_{\\text{parent}}
                         + oc_{\\text{decision}} \\cdot (1 - OC_{\\text{parent}})

    Intuition
    ---------
    Opportunity cost has diminishing marginal impact.  When you have already
    given up a lot (high ``OC_parent``), each additional sacrifice feels less
    impactful at the aggregate level — you're already deep in trade-off
    territory.  The ``(1 - OC_parent)`` term models this tapering effect.

    Example
    -------
    Parent OC = 0.5, new decision OC = 0.6:
      new_oc = 0.5 + 0.6 * (1 - 0.5)
             = 0.5 + 0.6 * 0.5
             = 0.5 + 0.3 = 0.8

    Parameters
    ----------
    parent_opp_cost : float
        Cumulative opportunity cost at the parent node.
    decision : DecisionOption
        The decision being evaluated.

    Returns
    -------
    float
        New cumulative opportunity cost, clamped to [0.0, 1.0].
    """
    tapering = 1.0 - parent_opp_cost
    new_oc = parent_opp_cost + decision.opportunity_cost * tapering
    return round(min(1.0, max(0.0, new_oc)), 6)


# ---------------------------------------------------------------------------
# Long-term payoff estimate
# ---------------------------------------------------------------------------


def compute_long_term_payoff(
    skill_score: float,
    cumulative_risk: float,
    opportunity_cost: float,
    depth: int,
) -> float:
    """
    Estimate the **long-term payoff** for a node given its accumulated metrics.

    Formula
    -------
    .. math::

        P = \\left(
              w_s \\cdot S
              - w_r \\cdot R^{1.5}
              - w_{oc} \\cdot OC
            \\right) \\cdot d_{\\text{bonus}}
            + P_{\\text{base}}

    where:
      - :math:`S`            = ``skill_score``
      - :math:`R`            = ``cumulative_risk``
      - :math:`OC`           = ``opportunity_cost``
      - :math:`w_s`          = :data:`SKILL_WEIGHT` (0.40)
      - :math:`w_r`          = :data:`RISK_PENALTY_WEIGHT` (0.30)
      - :math:`w_{oc}`       = :data:`OPPORTUNITY_COST_WEIGHT` (0.20)
      - :math:`d_{\\text{bonus}}` = depth scaling (see below)
      - :math:`P_{\\text{base}}`  = :data:`BASELINE_PAYOFF` (1.0)

    Depth bonus
    -----------
    .. math::

        d_{\\text{bonus}} = 1 + \\frac{\\ln(\\text{depth} + 1)}{2}

    Deeper nodes model *longer* time horizons.  A longer horizon means more
    time for skill to compound — so payoff naturally scales with depth, but
    logarithmically (diminishing returns on extra time).

    Risk exponent (1.5)
    -------------------
    Risk is penalised with a super-linear exponent so very high-risk paths
    are strongly punished, even if they look good on skill and OC.

    Parameters
    ----------
    skill_score : float
        Cumulative skill at this node.
    cumulative_risk : float
        Compounded risk at this node.
    opportunity_cost : float
        Total opportunity cost at this node.
    depth : int
        Depth of the node in the tree.

    Returns
    -------
    float
        Estimated payoff ∈ [0, MAX_PAYOFF].  Higher is better.
    """
    depth_bonus = 1.0 + math.log(depth + 1) / 2.0  # logarithmic time bonus

    raw = (
        SKILL_WEIGHT          * skill_score
        - RISK_PENALTY_WEIGHT * (cumulative_risk ** 1.5)   # super-linear risk penalty
        - OPPORTUNITY_COST_WEIGHT * opportunity_cost
    ) * depth_bonus + BASELINE_PAYOFF

    return round(max(0.0, min(MAX_PAYOFF, raw)), 4)


# ---------------------------------------------------------------------------
# Stability score  (used to identify "most stable" path)
# ---------------------------------------------------------------------------


def compute_stability_score(node: Node) -> float:
    """
    Compute a **stability score** for *node*.

    A stable path is one with high payoff AND low risk.  We combine both
    into a single scalar so we can rank all leaf nodes by stability.

    Formula
    -------
    .. math::

        \\text{Stability} = P \\cdot (1 - R)

    where :math:`P` is the long-term payoff and :math:`R` is the cumulative
    risk.  Multiplying by ``(1 - R)`` means a high-payoff but extremely
    risky path is down-ranked relative to a slightly lower-payoff but much
    safer path.

    Parameters
    ----------
    node : Node
        Any node in the tree.

    Returns
    -------
    float
        Stability score ≥ 0.  Higher is more stable.
    """
    return round(node.long_term_payoff * (1.0 - node.cumulative_risk), 4)


# ---------------------------------------------------------------------------
# Full node scoring  (convenience function used by tree_engine.py)
# ---------------------------------------------------------------------------


def score_node(parent: Node, decision: DecisionOption) -> tuple[float, float, float, float]:
    """
    Compute all four scores for a *new* child node created by *decision*.

    This is the single call :mod:`tree_engine` makes when building the tree.
    It delegates to the four individual scoring functions above.

    Parameters
    ----------
    parent : Node
        The node that *decision* branches from.
    decision : DecisionOption
        The choice being evaluated.

    Returns
    -------
    tuple[float, float, float, float]
        ``(skill_score, cumulative_risk, opportunity_cost, long_term_payoff)``
        — ready to be assigned to the new child node.
    """
    child_depth = parent.depth + 1

    skill = compute_skill_score(
        parent_skill=parent.skill_score,
        decision=decision,
        depth=child_depth,
    )
    risk = compute_cumulative_risk(
        parent_risk=parent.cumulative_risk,
        decision=decision,
    )
    opp_cost = compute_opportunity_cost(
        parent_opp_cost=parent.opportunity_cost_total,
        decision=decision,
    )
    payoff = compute_long_term_payoff(
        skill_score=skill,
        cumulative_risk=risk,
        opportunity_cost=opp_cost,
        depth=child_depth,
    )
    return skill, risk, opp_cost, payoff
