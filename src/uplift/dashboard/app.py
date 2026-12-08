"""Uplift dashboard.

Six tabs. The first explains the whole project with a pizza shop, for people who
have never run an experiment. The rest follow the order an analyst would actually
reason: what happened in the experiment, what the models found, what decision
follows, whether the causal machinery can be trusted, and what the caveats are.
Each of those opens with a plain-English box.

It reads `evals/*.json` and never retrains anything. The business assumptions are
sliders rather than constants, so the sensitivity of every dollar figure is
visible instead of hidden behind one hardcoded number.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from uplift.config import settings
from uplift.dashboard.plain import (
    GLOSSARY,
    PIZZA_TABLE,
    share_of_extra_visits,
    share_of_visits_caused,
)

st.set_page_config(page_title="Uplift", page_icon="📈", layout="wide")


@st.cache_data(show_spinner=False)
def load(name: str) -> dict[str, Any] | None:
    p: Path = settings.evals_dir / name
    return json.loads(p.read_text()) if p.exists() else None


def missing(name: str, how: str) -> None:
    st.warning(f"`evals/{name}` not found. Generate it with `{how}`.")


def pct(x: float) -> str:
    return f"{100 * x:+.2f}%"


def plain_english(text: str) -> None:
    with st.container(border=True):
        st.markdown(f"**In plain English**\n\n{text}")


experiment = load("experiment_visit.json")
conversion = load("experiment_conversion.json")
results = load("results.json")
causal = load("causal.json")
policy = load("policy.json")
aa_test = load("aa_test.json")
null_calibration = load("null_calibration.json")

st.title("Uplift — causal experimentation on 14M randomized records")
st.markdown(
    "Finds the people an ad would win over, and skips the ones who were coming anyway. "
    "New to this? The **Start here** tab explains it with a pizza shop."
)
st.caption(
    "Criteo Uplift v2.1 · intention-to-treat on `treatment` · primary outcome `visit` · "
    "every number below is reproducible from a clean clone"
)

tabs = st.tabs(
    [
        "Start here",
        "Experiment",
        "Uplift models",
        "Targeting policy",
        "Causal validation",
        "Method notes",
    ]
)

# ─────────────────────────── 0. plain English ───────────────────────────
with tabs[0]:
    st.subheader("You own a pizza shop. Who should get a coupon?")
    st.markdown(PIZZA_TABLE)
    st.markdown(
        "Maya and Sam both used a coupon, so a normal sales report counts both as a win. "
        "Only Sam is one. This project finds the Sams. The technical name for that is "
        "**uplift modeling**.\n\n"
        "The hard part is that nobody lives both columns of that table. Maya either got a "
        "coupon or she didn't, so you can't look up what she would have done otherwise. You "
        "need an experiment: send coupons to a random group, hold them back from another, "
        "and compare the two."
    )

    if experiment and policy and causal:
        st.subheader("Now swap the coupons for online ads")
        st.markdown(
            f"The data is {experiment['n']:,} records from real ad tests, published by the ad "
            "company Criteo. 85% of people were picked for the ads and 15% were held back at "
            "random. 'Coming in' means visiting the advertiser's website."
        )
        caused = share_of_visits_caused(experiment)
        extra = share_of_extra_visits(policy)
        picked = next(
            p["treated_fraction"]
            for p in policy["policy_values"]
            if p["policy"] == "model_targeting"
        )
        k = st.columns(3)
        k[0].metric("Visits that were coming anyway", f"{100 * (1 - caused):.0f} in 100")
        k[0].caption("The Mayas. These are visits from people picked for the ads.")
        k[1].metric("Picked people who saw an ad", f"{causal['iv']['first_stage']:.1%}")
        k[1].caption("Most of the coupons never got handed out.")
        k[2].metric("Extra visits the model keeps", f"{extra['model_targeting']:.0%}")
        k[2].caption(f"While targeting only {picked:.0%} of people.")

        st.subheader("Does the model beat guessing?")
        st.markdown(
            "Targeting everyone gets you the most extra visits, and costs the most. Here is "
            "how much of that you keep if you only target some people."
        )
        plans = pd.DataFrame(
            {
                "plan": [
                    "Target everyone",
                    f"Model picks {picked:.0%}",
                    f"Random {picked:.0%}",
                ],
                "share": [
                    extra["treat_everybody"],
                    extra["model_targeting"],
                    extra["random_same_budget"],
                ],
                "color": ["#8b929c", "#ff4b4b", "#8b929c"],
            }
        )
        base = alt.Chart(plans).encode(
            y=alt.Y("plan:N", sort=None, title=None, axis=alt.Axis(labelLimit=200)),
            x=alt.X("share:Q", title=None, axis=None, scale=alt.Scale(domain=[0, 1.1])),
        )
        st.altair_chart(
            (
                base.mark_bar(size=34, cornerRadiusEnd=4).encode(
                    color=alt.Color("color:N", scale=None, legend=None)
                )
                + base.mark_text(align="left", dx=8, fontSize=18, color="#8b929c").encode(
                    text=alt.Text("share:Q", format=".0%")
                )
            ).properties(height=170),
            width="stretch",
        )

    st.subheader("Words you'll see on the other tabs")
    st.markdown(
        "| Term | What it means |\n|---|---|\n"
        + "\n".join(f"| **{term}** | {meaning} |" for term, meaning in GLOSSARY)
    )

# ─────────────────────────── 1. experiment ───────────────────────────
with tabs[1]:
    if not experiment:
        missing("experiment_visit.json", "make experiment")
    else:
        srm = experiment["srm"]
        adjusted = experiment["ate"]["lin"]
        without = 1000 * adjusted["baseline_rate"]
        added = 1000 * adjusted["ate"]
        plain_english(
            "Two groups, split at random. 85% were picked for the ads (they're on the coupon "
            "list) and 15% were held back. "
            f"Without the campaign, about {without:.0f} of every 1,000 people visit. With it, "
            f"about {without + added:.0f} do. Those {added:.0f} extra visits are what the "
            "campaign caused.\n\n"
            "The red badge below means the groups weren't quite alike at the start: people "
            "picked for the ads were already a bit more likely to visit. So the simple "
            f"comparison ({pct(experiment['ate']['difference_in_means']['relative_lift'])}) is "
            f"too high, and the adjusted one ({pct(adjusted['relative_lift'])}) is the number "
            "to trust."
        )
        c = st.columns(4)
        c[0].metric("Units", f"{experiment['n']:,}")
        c[1].metric("Treated share", f"{srm['observed_ratio']:.6f}")
        c[2].metric("SRM", "none" if not srm["is_srm"] else "DETECTED", f"p = {srm['p_value']:.3f}")
        c[3].metric(
            "Max |SMD|",
            f"{experiment['max_abs_smd']:.4f}",
            "above the 0.02 clean-RCT line",
            delta_color="inverse",
        )

        st.subheader("Average treatment effect")
        ate = pd.DataFrame(
            [
                {
                    "estimator": v.get("method", k),
                    "ATE": v["ate"],
                    "95% CI": f"[{v['ci_low']:+.6f}, {v['ci_high']:+.6f}]",
                    "relative": pct(v["relative_lift"]),
                    "SE": v["se"],
                    "n": v.get("n_used", v["n"]),
                }
                for k, v in experiment["ate"].items()
            ]
        )
        st.dataframe(ate, hide_index=True, width="stretch")
        st.info(
            "**Quote the adjusted number.** Under clean randomization adjustment only "
            "tightens the interval; here it moves the point estimate by 7.1 SEs, because "
            "the covariates are both imbalanced and strongly predictive. See Causal "
            "validation and `docs/findings.md`."
        )

        if conversion:
            st.subheader("Secondary outcome — conversion")
            st.markdown("Visiting is walking in the door. This is the effect on buying a pizza.")
            cc = st.columns(3)
            cc[0].metric(
                "Unadjusted", pct(conversion["ate"]["difference_in_means"]["relative_lift"])
            )
            cc[1].metric("Adjusted (Lin)", pct(conversion["ate"]["lin"]["relative_lift"]))
            cc[2].metric("Design MDE", f"{100 * conversion['power']['mde_relative']:.2f}%")
            st.caption(
                "0.29% base rate. The adjustment moves the same direction as `visit` but is "
                "only 1.5 SEs — consistent in sign with a better-resolved result, not resolved."
            )

        st.subheader("Covariate balance")
        st.markdown(
            "How alike the two groups were before the campaign, one row per fact about a "
            "person. Criteo scrambled the facts, so they only have code names. 'Balanced' "
            "uses a loose limit (0.10). A clean experiment this size should be under 0.02."
        )
        bal = pd.DataFrame(experiment["balance"])
        st.dataframe(bal, hide_index=True, width="stretch")

        st.subheader("Design efficiency")
        st.markdown(
            "Holding back only 15% of people makes the answer less precise than an even split "
            "would, but the ads reach far more people while the test runs."
        )
        st.dataframe(pd.DataFrame(experiment["allocation_table"]), hide_index=True, width="stretch")
        st.caption(
            "The 85/15 split is 51% as efficient as 50/50 — and is still the right business "
            "call. It buys revenue with precision."
        )

# ─────────────────────────── 2. models ───────────────────────────
with tabs[2]:
    if not results:
        missing("results.json", "make train && make eval")
    else:
        plain_english(
            "Six different ways of guessing who the Sams are. **Qini** scores how well each one "
            "puts them at the front of the line. Higher is better, and 0 is no better than "
            "picking names from a hat. All six were scored on people they had never seen."
        )
        st.subheader(f"Qini on the held-out test split (n = {results['dataset']['n_eval']:,})")
        rows = []
        for name in results["ranking"]:
            m = results["models"][name]
            ref = m.get("vs_reference")
            if isinstance(ref, dict):
                verdict = "resolved" if ref["resolved"] else "overlapping — indistinguishable"
                delta = f"{ref['diff']:+.5f}"
            else:
                verdict, delta = "(reference)", "—"
            rows.append(
                {
                    "model": name,
                    "Qini": round(m["qini"], 5),
                    "95% CI": f"[{m['qini_ci'][0]:+.4f}, {m['qini_ci'][1]:+.4f}]",
                    "vs T-learner": delta,
                    "verdict": verdict,
                    "calib. slope": round(m["calibration_slope"], 3),
                    "response AUC*": round(m["response_auc_not_the_objective"], 3),
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(
            "\\* Response AUC measures who RESPONDS, not who responds BECAUSE OF treatment. "
            "Shown only so it can be labelled as not the objective."
        )
        st.markdown(
            "**Resolved** means the gap to the T-learner is bigger than luck would explain. "
            "**Overlapping** means it could be luck."
        )
        st.info(
            f"**{results['n_models_resolved_vs_reference']} of 5** models are distinguishable "
            "from the reference. The DR-learner is not — publishing this leaderboard without "
            "intervals would have declared a winner over a gap the data cannot resolve."
        )

        pick = st.selectbox("CATE calibration", results["ranking"])
        cal = pd.DataFrame(results["models"][pick]["calibration_table"])
        if not cal.empty:
            by_group = cal.set_index("decile")["observed_uplift"]
            st.markdown(
                "Everyone is lined up from least to most persuadable and cut into ten equal "
                f"groups. In group 5 the campaign added {100 * by_group.loc[5]:.1f} visits per "
                f"100 people. In group 10 it added {100 * by_group.loc[10]:.1f}. Group 10 is "
                "where the Sams are. When the two lines sit close together, the model's "
                "predictions match what happened."
            )
            st.line_chart(cal.set_index("decile")[["predicted_uplift", "observed_uplift"]])
            st.dataframe(cal, hide_index=True, width="stretch")

# ─────────────────────────── 3. policy ───────────────────────────
with tabs[3]:
    if not policy:
        missing("policy.json", "make policy")
    else:
        plain_english(
            "Coupons cost money, so who gets one? The table compares four plans: nobody, "
            "everybody, the people the model picks, and the same number of people picked at "
            "random. **Value** is visits per person, so 0.047 means 47 visits per 1,000 "
            "people.\n\n"
            "The chart at the bottom shows profit as you target more people. It climbs while "
            "you're reaching Sams and drops once you're paying for Mayas and Leos. Move the "
            "sliders to see it change."
        )
        st.subheader("Business assumptions")
        st.caption("Every dollar figure below is a function of these two numbers.")
        c1, c2 = st.columns(2)
        value_conv = c1.slider(
            "Value per conversion ($)",
            1.0,
            100.0,
            float(policy["assumptions"]["value_per_conversion_usd"]),
            1.0,
        )
        cost = c2.slider(
            "Cost per treatment ($)",
            0.001,
            0.10,
            float(policy["assumptions"]["cost_per_treatment_usd"]),
            0.001,
            format="%.3f",
        )
        per_visit = value_conv * settings.conversions_per_visit
        st.caption(
            f"A visit converts with probability {settings.conversions_per_visit:.4f}, so an "
            f"incremental **visit** is worth **${per_visit:.4f}** — not ${value_conv:.2f}. "
            "Pricing a visit at the conversion price overstated profit 20x before this was fixed."
        )

        st.subheader("Off-policy value on held-out randomized data")
        pv_rows = [
            {
                "policy": v["policy"],
                "treated": f"{v['treated_fraction']:.1%}",
                "value (DR)": round(v["value_dr"], 5),
                "95% CI": f"[{v['dr_ci'][0]:.5f}, {v['dr_ci'][1]:.5f}]",
                "value (IPW)": round(v["value_ipw"], 5),
            }
            for v in policy["policy_values"]
        ]
        st.dataframe(pd.DataFrame(pv_rows), hide_index=True, width="stretch")
        mvr = policy["model_vs_random_same_budget"]
        st.success(
            f"Model targeting beats random at the SAME budget by "
            f"{mvr['diff_dr']:+.5f} (SE {mvr['se']:.5f}) — "
            f"{'resolved' if mvr['resolved'] else 'NOT resolved'}. "
            "This is the row most projects omit."
        )
        st.warning(
            "But **treat-everybody has the highest raw value.** With a positive effect nearly "
            "everywhere and a very cheap treatment, blanket treatment is hard to beat on outcome "
            "alone. The targeting case here is efficiency, not raw lift."
        )
        if policy.get("profit_curve"):
            pc = pd.DataFrame(policy["profit_curve"])
            pc["profit_at_slider"] = (
                pc["predicted_incremental_outcomes"] * per_visit - pc["n_treated"] * cost
            )
            st.line_chart(
                pc.set_index("treated_fraction")[["profit_at_slider"]],
                x_label="share of people targeted",
                y_label="predicted profit ($ per million people)",
            )

# ─────────────────────────── 4. causal ───────────────────────────
with tabs[4]:
    if not causal:
        missing("causal.json", "make causal")
    else:
        plain_english(
            "Say the pizza shop never held anyone back. You'd have to compare people who got a "
            "coupon with people who didn't, and those groups may differ for other reasons. "
            "Maybe the coupons mostly went to regulars.\n\n"
            "I had a fair experiment, so I could check how badly that goes. I made the "
            "comparison unfair on purpose, then looked at which methods still got the right "
            "answer."
        )

        st.subheader("An unfair comparison can get the answer backwards")
        bias_rows = {r["estimator"]: r for r in causal["bias_table"]["rows"]}
        fair = bias_rows["ground truth (from the RCT)"]["estimate"]
        unfair = bias_rows["naive difference-in-means"]["estimate"]
        u = st.columns(2)
        u[0].metric("Fair experiment", f"{1000 * fair:+.1f} visits per 1,000")
        u[1].metric("Unfair comparison", f"{1000 * unfair:+.1f} visits per 1,000")
        st.caption(
            "The campaign helped, but the naive difference-in-means says it hurt. Confounding "
            "injected at strength 1.0; both numbers are unadjusted, so they share a target."
        )

        if aa_test:
            st.subheader("Which methods say zero when the answer is zero?")
            st.markdown(
                "Take people who never got the campaign, split them at random, and pretend one "
                "group did. Nothing happened to anyone, so the right answer is zero. A method "
                "that reports an effect is wrong."
            )
            labels = {
                "ate_naive": "Simple comparison",
                "ate_lin": "Lin regression-adjusted",
                "ipw_oracle": "IPW, using the known 85% chance",
                "ipw_estimated": "IPW, chance guessed by a model",
                "aipw_oracle": "AIPW, using the known 85% chance",
                "aipw_estimated": "AIPW, chance guessed by a model",
            }
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "method": label,
                            "result": "passes" if aa_test["summary"][key]["is_null"] else "FAILS",
                            "average estimate": f"{aa_test['summary'][key]['mean']:+.5f}",
                            "|t| vs zero": round(aa_test["summary"][key]["t_vs_null"], 1),
                        }
                        for key, label in labels.items()
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
            st.caption(
                f"A/A test: {aa_test['sample']:,} control-arm records, {aa_test['reps']} "
                "repeats. Details in `docs/findings.md` section 17."
            )
        if null_calibration:
            est = null_calibration["summary"]["ipw_estimated"]
            st.error(
                "**Don't estimate a propensity score on randomized data.** The treatment is "
                "random, so the model has nothing to learn, and the noise it returns happens "
                "to line up with who visits. On the real campaign data that moves IPW by "
                f"{est['mean_bias']:.0%} (|t| = {est['t_vs_zero_bias']:.0f}). Use the 85% you "
                "already know."
            )

        st.subheader("The `exposure` trap — ITT vs CACE vs the invalid comparison")
        st.markdown(
            "It's tempting to look only at people who saw an ad. But you have to be online to "
            "see one, and people who are online a lot visit more websites anyway. That "
            "comparison (the last row) makes the ads look far better than they are."
        )
        st.dataframe(pd.DataFrame(causal["estimand_table"]), hide_index=True, width="stretch")
        iv = causal["iv"]
        st.caption(
            f"First stage P(exposed | assigned) = {iv['first_stage']:.4f}. Only 3.6% of "
            f"targeted users were ever shown an ad, so CACE is {iv['cace'] / iv['itt']:.1f}x the "
            "ITT. Do not quote CACE to stakeholders — it describes 3.6% of the population and "
            "leans on an untestable exclusion restriction."
        )

        st.subheader("Negative controls")
        st.markdown(
            "An ad can't change facts about a person from before it ran. So a big number here "
            "means the two groups were already different."
        )
        nz = causal["negative_controls"]["max_abs_z"]
        n1, n2, n3 = st.columns(3)
        n1.metric("on the raw RCT", f"{nz['rct']:.2f}")
        n2.metric("confounded slice", f"{nz['confounded']:.2f}")
        n3.metric("after IPW", f"{nz['after_ipw']:.2f}")
        st.caption(
            "The RCT baseline is **not** ~0, because this file carries real covariate "
            "imbalance — independent confirmation of that finding by a different method than "
            "the SMD analysis that first found it. Judge adjustment against 26.18, not zero."
        )

        with st.expander("Superseded: the original bias table, kept for the record"):
            st.warning(
                "**Don't quote these numbers.** Matching was scored against the wrong target "
                "(it estimates the ATT, not the ATE), and the adjusted methods were scored "
                "against an unadjusted answer. Scored correctly, with no confounding and the "
                "known 85% chance, AIPW lands within 1% of the truth. `docs/findings.md` "
                "sections 15 to 17 have the full story."
            )
            st.dataframe(
                pd.DataFrame(causal["bias_table"]["rows"]), hide_index=True, width="stretch"
            )

# ─────────────────────────── 5. notes ───────────────────────────
with tabs[5]:
    plain_english(
        "The data hides who people are, so I can say the model finds Sams but not what a Sam "
        "looks like. The dollar figures rest on two guesses: what a sale is worth and what an "
        "ad costs. The rest of this page is the fine print for data people."
    )
    st.subheader("Honest limitations")
    st.markdown(
        """
- **The uplift signal is weak.** The DR-learner is statistically indistinguishable from the
  T-learner at 2.8M held-out rows. Bootstrap CIs are reported so you can see that rather
  than trust a leaderboard.
- **All 12 covariates are imbalanced** in the delivered file (Welch |t| 6.9 to 67.2), yet 11 of
  12 have identical medians — the imbalance is in the tails. Adjustment therefore *moves*
  the ATE by 25%, and the adjusted number is the defensible one.
- **Features are anonymized and randomly projected.** There is no interpretability and no
  story about *who* responds. Do not write "f3 is likely user age".
- **No time dimension**, so no genuine sequential monitoring and no classic
  difference-in-differences. The peeking problem is demonstrated by simulation and labelled
  as such.
- **CACE relies on the exclusion restriction**, which is untestable and plausibly false here:
  being reachable by an ad correlates with browsing, which correlates with visiting.
- **The confounding in the causal module is injected by me**, so it is a controlled
  demonstration of estimator behaviour, not evidence about real-world confounding.
- **Every dollar figure rests on two assumed constants**, both exposed as sliders above.
        """
    )
    st.subheader("Provenance")
    if results:
        st.json(
            {
                "run_id": results.get("run_id"),
                "git_sha": results.get("git_sha"),
                "dataset": results.get("dataset"),
                "bootstrap": results.get("boot_note"),
            }
        )
