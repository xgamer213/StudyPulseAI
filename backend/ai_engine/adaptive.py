"""Adaptive Tutoring Engine: Bayesian Knowledge Tracing (BKT) + UCB1 Multi-Armed Bandit.

Implements two classic Intro-to-AI decision-making algorithms under uncertainty:
1. Bayesian Knowledge Tracing (BKT) — Probabilistic Graphical Model / HMM update
   for tracking student mastery probability P(L) per concept/topic.
2. UCB1 Multi-Armed Bandit — Exploration vs. Exploitation policy to choose the
   next optimal question that maximizes learning gain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class BKTParams:
    p_init: float = 0.25     # Prior P(L_0)
    p_transit: float = 0.20  # P(T): learning transition probability
    p_slip: float = 0.10     # P(S): mistake despite mastery
    p_guess: float = 0.25    # P(G): lucky guess on 4-choice MCQ


DEFAULT_BKT = BKTParams()


def update_bkt_mastery(
    prior_mastery: float,
    is_correct: bool,
    params: BKTParams = DEFAULT_BKT,
) -> dict[str, float]:
    """Update P(Mastery) using Bayes' rule + learning transition."""
    p_l = min(0.99, max(0.01, float(prior_mastery)))

    if is_correct:
        likelihood_mastered = p_l * (1.0 - params.p_slip)
        likelihood_unmastered = (1.0 - p_l) * params.p_guess
    else:
        likelihood_mastered = p_l * params.p_slip
        likelihood_unmastered = (1.0 - p_l) * (1.0 - params.p_guess)

    denom = likelihood_mastered + likelihood_unmastered
    posterior_obs = likelihood_mastered / denom if denom > 0 else p_l

    # Apply learning transition after practicing
    new_mastery = posterior_obs + (1.0 - posterior_obs) * params.p_transit
    new_mastery = round(min(0.99, max(0.01, new_mastery)), 4)

    return {
        "prior": round(p_l, 4),
        "posterior_given_obs": round(posterior_obs, 4),
        "updated_mastery": new_mastery,
    }


def compute_ucb1_scores(
    topic_states: list[dict[str, Any]],
    exploration_c: float = 0.85,
) -> list[dict[str, Any]]:
    """Compute UCB1 priority score for each topic arm.

    Exploitation term: (1 - mastery) -> prioritizes weak topics.
    Exploration term: c * sqrt(ln(N + 1) / (n_i + 1)) -> ensures untested topics get sampled.
    """
    total_attempts = sum(int(t.get("attempts", 0)) for t in topic_states)
    log_term = math.log(total_attempts + 2)  # +2 keeps log > 0 even at N=0

    scored: list[dict[str, Any]] = []
    for state in topic_states:
        mastery = float(state.get("mastery", DEFAULT_BKT.p_init))
        attempts = int(state.get("attempts", 0))
        exploitation = 1.0 - mastery
        exploration = exploration_c * math.sqrt(log_term / (attempts + 1.0))
        ucb_score = exploitation + exploration

        scored.append(
            {
                "topic": state["topic"],
                "mastery": round(mastery, 4),
                "mastery_pct": round(mastery * 100.0, 1),
                "attempts": attempts,
                "correct_count": int(state.get("correct_count", 0)),
                "exploitation": round(exploitation, 4),
                "exploration": round(exploration, 4),
                "ucb_score": round(ucb_score, 4),
            }
        )

    scored.sort(key=lambda s: s["ucb_score"], reverse=True)
    return scored


def select_next_question(
    mcqs: list[dict[str, Any]],
    topic_states: list[dict[str, Any]],
    answered_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Select the optimal next MCQ using UCB1 topic priority."""
    if not mcqs:
        return {"question": None, "ucb_ranking": [], "reason": "No questions available."}

    answered = set(answered_ids or [])
    unanswered = [q for q in mcqs if q["id"] not in answered]
    pool = unanswered if unanswered else mcqs

    # Build topic states for topics present in pool
    pool_topics = {q["topic"] for q in pool}
    relevant_states = [s for s in topic_states if s["topic"] in pool_topics]
    for topic in pool_topics:
        if not any(s["topic"] == topic for s in relevant_states):
            relevant_states.append(
                {
                    "topic": topic,
                    "mastery": DEFAULT_BKT.p_init,
                    "attempts": 0,
                    "correct_count": 0,
                }
            )

    ucb_ranking = compute_ucb1_scores(relevant_states)
    chosen_topic = ucb_ranking[0]["topic"] if ucb_ranking else pool[0]["topic"]
    chosen_question = next((q for q in pool if q["topic"] == chosen_topic), pool[0])
    top_arm = ucb_ranking[0] if ucb_ranking else {}

    reason = (
        f"UCB1 selected topic '{chosen_topic}' (UCB={top_arm.get('ucb_score', 0):.3f}: "
        f"weakness={top_arm.get('exploitation', 0):.2f} + exploration={top_arm.get('exploration', 0):.2f})."
    )
    if not unanswered:
        reason += " (All questions attempted once — reviewing lowest-mastery concepts.)"

    return {
        "question": chosen_question,
        "ucb_ranking": ucb_ranking,
        "reason": reason,
        "remaining_unseen": len(unanswered),
    }
