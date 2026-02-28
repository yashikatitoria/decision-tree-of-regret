# 🌳 Decision Tree of Regret

> *Simulate how small decisions compound into vastly different futures.*

Decision Tree of Regret is a command-line Python simulation that models how a
sequence of decisions — each with trade-offs in skill, risk, and opportunity
cost — accumulates into divergent long-term outcomes.  It answers a deceptively
simple question:

> **"If I always choose the exciting path vs. the safe path, where do I
> actually end up?"**

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the built-in career-path demo  (no input needed)
python main.py --demo

# Run with deeper simulation (depth 4)
python main.py --demo --depth 4

# Save both charts to PNG
python main.py --demo --save

# Skip the visualisation window (headless / CI)
python main.py --demo --no-plot

# Interactive mode (define your own goal and decisions)
python main.py
```

---

## Architecture

```
decision_tree_of_regret/
├── main.py           ← CLI entry point: argument parsing, wizard, orchestration
├── models.py         ← Data structures: DecisionOption, Node, DecisionTree
├── scoring.py        ← All scoring formulas (skill, risk, OC, payoff)
├── tree_engine.py    ← Tree construction, traversal, path analysis
├── visualization.py  ← NetworkX graph rendering + bar chart comparison
└── requirements.txt
```

### Dependency graph

```
main.py
 ├── models.py          (no project-level imports — stdlib only)
 ├── scoring.py   ──→   models.py
 ├── tree_engine.py ──→ models.py + scoring.py
 └── visualization.py → models.py + scoring.py
```

### Module responsibilities

| Module | Owns | Never touches |
|---|---|---|
| `models.py` | TypedDicts, dataclasses, display helpers | Logic, I/O |
| `scoring.py` | Pure scoring functions | I/O, tree structure |
| `tree_engine.py` | Tree building, path extraction | I/O, rendering |
| `visualization.py` | NetworkX / Matplotlib figures | Scoring, I/O |
| `main.py` | Input, orchestration, output | Business logic |

---

## Decision Modeling Assumptions

### 1. Nodes represent cumulative life states

Each node in the tree does not represent an isolated event but the
**accumulated state** of all decisions made to reach that point.  Metrics
(skill, risk, opportunity cost) carry forward from parent to child — just
as real-world competencies, debts, and sacrifices compound over time.

### 2. Skill grows with compound interest

Skill does not simply add up — it multiplies via a compound growth factor
at each depth level.  Early high-skill decisions are worth more in the long
run than identical decisions made later, because they have more "time" to
compound.

### 3. Risk has nonlinear amplification

Being already in a risky position makes *adding more risk* disproportionately
dangerous.  The interaction term in the risk formula models this: the riskier
your current path, the larger the penalty for taking another risky step.

### 4. Opportunity cost has diminishing marginal impact

Sacrificing a great deal when you have already sacrificed a lot feels less
acute in aggregate.  The tapering formula ensures OC approaches — but never
exceeds — 1.0, modelling emotional and cognitive saturation.

### 5. Depth represents elapsed time

Depth 1 might represent "year 1 after graduation"; depth 5 might represent
"15 years into your career".  The logarithmic depth bonus in the payoff
formula captures the idea that more time on a productive path yields
compounding returns, but with diminishing marginal gains.

---

## Trade-off Logic

### The core tension: Payoff vs. Stability

The highest-payoff path is almost never the most stable one.  High-payoff
paths typically require high risk.  The system surfaces **both** and lets the
user decide which matters more for their specific goal.

```
Stability = Payoff × (1 − Risk)
```

A path with payoff 4.2 and risk 1.0 has stability **0.0** — it might
theoretically pay off hugely, but the compounded risk means real-world
variance makes it just as likely to collapse.

A path with payoff 3.5 and risk 0.63 has stability **1.30** — a meaningfully
better bet when you care about predictability.

### Why risk is penalised super-linearly (exponent 1.5)

```
payoff penalty = RISK_WEIGHT × risk^1.5
```

Linear risk penalties under-punish catastrophically risky paths.  The 1.5
exponent ensures that a risk of 0.9 costs nearly twice as much as a risk of
0.6, even though the raw difference is only 50%.  This mirrors how
practitioners model tail risk in financial and career decisions.

### Opportunity cost is a slow tax, not a cliff

High OC doesn't immediately destroy payoff — it is one of three terms in
the payoff formula and is weighted at 0.20 (lower than skill at 0.40 or
risk at 0.30).  This reflects the real-world observation that people often
accept large opportunity costs for paths that develop exceptional skill, and
that sacrifice alone doesn't prevent success.

---

## Mathematical Reference

### Skill Score

$$S_{\text{child}} = S_{\text{parent}} \cdot (1 + r_c)^{\text{depth}} + \Delta s$$

| Symbol | Meaning | Default |
|---|---|---|
| $r_c$ | Compound rate | 0.15 |
| $\Delta s$ | Decision's `skill_delta` | user-defined |

### Cumulative Risk

$$R_{\text{child}} = R_{\text{parent}} + \delta_r \cdot (1 + R_{\text{parent}} \cdot f_r)$$

| Symbol | Meaning | Default |
|---|---|---|
| $\delta_r$ | Decision's `risk_level` | user-defined |
| $f_r$ | Risk amplification factor | 0.25 |

### Opportunity Cost

$$OC_{\text{child}} = OC_{\text{parent}} + oc \cdot (1 - OC_{\text{parent}})$$

| Symbol | Meaning |
|---|---|
| $oc$ | Decision's `opportunity_cost` |

### Long-Term Payoff

$$P = \left( w_s \cdot S - w_r \cdot R^{1.5} - w_{oc} \cdot OC \right) \cdot d_{\text{bonus}} + P_{\text{base}}$$

$$d_{\text{bonus}} = 1 + \frac{\ln(\text{depth} + 1)}{2}$$

| Weight | Symbol | Default |
|---|---|---|
| Skill | $w_s$ | 0.40 |
| Risk penalty | $w_r$ | 0.30 |
| OC penalty | $w_{oc}$ | 0.20 |
| Baseline | $P_{\text{base}}$ | 1.0 |

### Stability Score

$$\text{Stability} = P \cdot (1 - R)$$

---

## Visualisation

Running the simulation produces two figures:

**1. Decision Tree Graph** (NetworkX + Matplotlib)

Nodes are arranged top-down by depth.  Three paths are highlighted:

| Colour | Path |
|---|---|
| 🟡 Gold | Highest long-term payoff |
| 🟢 Green | Most stable (payoff × safety) |
| 🔴 Red | Highest cumulative risk |

Each node's label shows: decision name · depth · payoff score.

**2. Path Comparison Bar Chart**

Horizontal bar charts showing payoff and risk for every leaf path,
sorted by payoff.  Makes it easy to visually compare the full trade-off
landscape at a glance.

---

## Limitations

| Limitation | Description |
|---|---|
| **No stochasticity** | All formulas are deterministic.  Real decisions have random outcomes; this model shows *expected* trajectories, not sampled ones. |
| **Homogeneous depth levels** | All nodes at a given depth receive the same set of decision options.  Real life offers different choices depending on your specific history. |
| **Subjective inputs** | `skill_delta`, `risk_level`, and `opportunity_cost` are user-estimated.  The model is only as good as these inputs. |
| **No interdependencies** | Taking "Start Startup Now" at level 1 doesn't unlock special options at level 2 in this version.  Path-conditional branching is not implemented. |
| **Linear time assumption** | Each depth level represents an equal unit of time.  In reality, some decisions unfold over months, others over decades. |
| **Single-objective payoff** | The model collapses all value into one scalar.  Multi-objective optimisation (e.g. health AND wealth AND relationships) is not modelled. |
| **No recovery paths** | Once risk accumulates, there is no "recovery" option that reduces it.  Real careers have pivots that de-risk a situation. |

---

## Possible Research Extensions

### Stochastic simulation (Monte Carlo)

Replace the deterministic payoff formula with a **probabilistic simulation**:
each leaf node is visited N=10,000 times with outcomes sampled from
distributions parameterised by risk level.  The result is a *distribution* of
outcomes per path, not a single expected value — far more realistic.

```python
# Sketch: sample payoff from a normal distribution
import random
sampled = [random.gauss(expected_payoff, risk * 2.0) for _ in range(10_000)]
```

### Path-dependent decision unlocking

Add a `preconditions: dict[str, float]` field to `DecisionOption` so options
only appear when the accumulated skill or risk meets a threshold.  This models
how high-skill paths unlock better opportunities over time.

### Multi-objective Pareto front

Instead of collapsing to one payoff scalar, track a vector of objectives
(financial security, personal growth, relationships, health) and compute the
**Pareto front** of leaf nodes — the set of paths where you can't improve one
objective without sacrificing another.

### Time-heterogeneous depth levels

Allow each depth level to carry a `time_span: float` (e.g. depth 1 = 1 year,
depth 2 = 5 years).  The compounding and depth bonus terms would then scale
with actual elapsed time rather than depth index.

### Regret minimisation framework

Add a `compute_regret(chosen_path, best_path)` function that quantifies
post-hoc regret as the difference in payoff between the chosen path and the
best available path *given the same first decision*.  This operationalises
Jeff Bezos's "regret minimisation framework" in a quantitative form.

### Interactive web UI

Wrap the CLI in a **Streamlit** frontend so users can drag sliders to adjust
`skill_delta`, `risk_level`, and `opportunity_cost` and watch the highlighted
paths update in real time — turning this into a genuine decision-support tool.

### Calibration from historical data

If a user logs real decisions over time (diary-style), their actual outcomes
could be used to *calibrate* the weights ($w_s$, $w_r$, $w_{oc}$) via a
simple least-squares fit — personalising the model to their life domain.

---

## Dependencies

| Package | Purpose | Required? |
|---|---|---|
| `networkx` | Tree graph construction and layout | ✅ Yes |
| `matplotlib` | Figure rendering | ✅ Yes |

Python ≥ 3.10 required (uses ``match``-free modern type hints with
`from __future__ import annotations`; compatible from 3.9+).

---

## License

MIT — use it, fork it, extend it.
