"""The plain-English layer: the pizza-shop example and the numbers behind it.

The dashboard and the README both explain the project to people who have never
run an experiment. Those explanations quote numbers, so the numbers are computed
here from `evals/*.json` and never typed in by hand.
"""

from __future__ import annotations

from typing import Any

PIZZA_TABLE = """
| | No coupon | With coupon | Send one? |
|---|---|---|---|
| **Maya** eats there every Friday | 🍕 comes in | 🍕 comes in | No. She was coming anyway, so you only lose the discount. |
| **Sam** comes in when there's a deal | 🏠 stays home | 🍕 comes in | **Yes. The coupon is why he came.** |
| **Leo** doesn't like pizza | 🏠 stays home | 🏠 stays home | No. It goes in the bin. |
"""

# (term, what it means). Order follows the tabs.
GLOSSARY: list[tuple[str, str]] = [
    ("Treated / treatment", "Picked for the campaign. In the pizza shop: on the coupon list."),
    ("Control", "Held back on purpose, so there is a fair group to compare with."),
    ("Exposed", "Actually shown an ad. The coupon reached the person's hand."),
    ("Visit / conversion", "A visit is walking in the door. A conversion is buying a pizza."),
    (
        "ATE (average treatment effect)",
        "Extra visits the campaign caused per person picked. 0.008 means 8 extra visits "
        "per 1,000 people.",
    ),
    (
        "95% CI, SE",
        "How much the number could move by luck alone. A narrow range means a surer answer.",
    ),
    (
        "SRM (sample ratio mismatch)",
        "A check that the 85/15 split came out as planned. 'None' is good news.",
    ),
    (
        "SMD",
        "How different the two groups looked before the campaign started. 0 means identical.",
    ),
    (
        "Adjusted (Lin, CUPAC)",
        "Corrected for the two groups not being perfectly alike to begin with.",
    ),
    (
        "Uplift, CATE",
        "How much more likely this kind of person is to visit because of the campaign.",
    ),
    (
        "Qini",
        "How well a model puts the Sams at the front of the line. 0 is no better than "
        "picking names from a hat.",
    ),
    ("Decile", "Everyone lined up by the model's score, then cut into ten equal groups."),
    ("Calibration slope", "Whether the model's promises match what happened. 1.0 is a match."),
    (
        "Off-policy value (DR, IPW)",
        "Two ways to work out what a targeting plan would have earned, using the "
        "experiment you already ran.",
    ),
    (
        "Propensity score",
        "The chance that a person gets picked. In this experiment it is known: 85%.",
    ),
    (
        "RCT / confounded",
        "RCT: a fair test, where chance decides who gets picked. Confounded: an unfair one.",
    ),
    (
        "ITT / CACE",
        "ITT is the effect across everyone picked. CACE is the effect on the few who "
        "were shown an ad.",
    ),
]


def share_of_visits_caused(experiment: dict[str, Any]) -> float:
    """Of all visits by targeted people, the share the campaign caused.

    Adjusted effect over the treated arm's visit rate. The denominator is EVERY
    visit by a targeted person, most of whom were never shown an ad, so this is
    not the share of ad-attributed visits that were real.
    """
    raw = experiment["ate"]["difference_in_means"]
    treated_visit_rate = raw["baseline_rate"] + raw["ate"]
    return float(experiment["ate"]["lin"]["ate"] / treated_visit_rate)


def share_of_extra_visits(policy: dict[str, Any]) -> dict[str, float]:
    """Each plan's EXTRA visits, as a share of what targeting everyone adds.

    The visits that happen with no campaign at all are subtracted from both
    sides. Dividing the raw values instead gives the model 97.5%, but a plan that
    targets nobody would then score 78%, which shows the ratio is mostly
    measuring people who were coming anyway.
    """
    value = {p["policy"]: p["value_dr"] for p in policy["policy_values"]}
    nobody = value["treat_nobody"]
    everybody = value["treat_everybody"] - nobody
    return {name: float((v - nobody) / everybody) for name, v in value.items()}
