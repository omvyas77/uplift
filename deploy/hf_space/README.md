---
title: Uplift — Causal Experimentation Platform
emoji: 📈
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# Uplift — Causal Experimentation & Uplift-Modeling Platform

Live dashboard for a causal platform built on the **Criteo Uplift v2.1**
incrementality dataset — 13,979,592 randomized records, an 85/15 design.

**Source code:** https://github.com/omvyas77/uplift

## In plain English

You own a pizza shop and hand out coupons. Maya eats there every Friday, so her
coupon changes nothing. Sam only comes in because he got one. This project finds
the Sams, using about 14 million records from real online ad tests. The **Start
here** tab walks through it.

## What this shows

Of the 576,824 visits by people the campaign targeted, roughly **92,000 were
actually caused** by it. The other 84% would have happened anyway. The model
targets 18% of people and keeps 88% of the extra visits; a random 18% keeps 19%.

- **Start here**: the whole project explained with a pizza shop, and a glossary
- **Experiment** — SRM, covariate balance, ATE (adjusted and unadjusted), CUPAC
  variance reduction, design efficiency
- **Uplift models** — six learners ranked by Qini **with bootstrap confidence
  intervals**, plus CATE calibration. The DR-learner is *not* distinguishable
  from the T-learner even at 2.8M held-out rows.
- **Targeting policy** — doubly-robust off-policy evaluation against four
  baselines, with the business assumptions as sliders
- **Causal validation** — what happens without a fair experiment. The naive
  comparison comes out **sign-flipped**, and an A/A test shows which estimators
  return zero when the true effect is zero.
- **Method notes** — the honest limitations

This dashboard reads pre-computed results from `evals/*.json`. It never trains
anything.
