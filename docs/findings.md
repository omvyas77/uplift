# Findings

Empirical observations from the delivered Criteo Uplift v2.1 file. Each one was
found by running a check that was written to *discover* something rather than to
confirm it, and each is reported here rather than being tuned away.

Everything below is reproducible with `make ingest && make experiment`.

---

## 1. The structural checks both pass

| Check | Result |
|---|---|
| `exposure = 1 ⟹ treatment = 1` | **0 violations** in 13,979,592 rows |
| `conversion = 1 ⟹ visit = 1` | **0 violations** in 13,979,592 rows |
| Control-arm exposure rate | **exactly 0.000000** |

I checked funnel monotonicity empirically rather than assuming it. It
holds. The control arm is never exposed, which is what makes this
clean **one-sided non-compliance** and licenses `CACE = ITT / P(exposed | treated)`.

## 2. There is no SRM — and the interesting part is why the test could have found one

```
n_treatment = 11,882,655   n_control = 2,096,937   ratio = 0.8500001
chi2 = 0.000   p = 0.9989   ->  no SRM
```

The observed allocation deviates from the designed 0.85 by **1.3 × 10⁻⁷**. At
n = 14M this chi-square test detects deviations of 3.95 × 10⁻⁴ at 80% power —
roughly 3,000× larger than what is actually there.

This is worth stating precisely because the *opposite* is the usual outcome. The
standard large-sample failure mode is that a design ratio published to two
decimals ("0.85") gets rejected at n = 14M because the test resolves
thousandths. Here the delivered file is allocated to seven decimal places, so
the test has nothing to reject. The lesson is unchanged: **report the effect
size, not only the p-value** — it is just that here the effect size is what
exonerates the data rather than what indicts the test.

The SRM check is *validated*, not merely written: `simulate_srm_calibration`
rejects at 0.0020 (α = 0.001) and 0.0630 (α = 0.05) under the null, matching
the nominal rates to Monte-Carlo slack.

## 3. All 12 covariates are imbalanced — and the imbalance is entirely in the tails

This is the finding that changed how the rest of the repo is built.

| feature | SMD | Welch \|t\| | median difference | skew |
|---|---|---|---|---|
| f3 | −0.0488 | 67.2 | 0.0000 | −3.19 |
| f6 | −0.0404 | 54.7 | 0.0000 | −1.14 |
| f5 | −0.0306 | 42.3 | 0.0000 | −7.09 |
| f1 | +0.0240 | 33.7 | 0.0000 | +14.00 |
| f9 | +0.0240 | 32.5 | 0.0000 | +2.82 |
| … | … | … | … | … |
| f11 | −0.0052 | 6.9 | 0.0000 | −14.81 |

**All 12 of 12** features exceed a Bonferroni-corrected threshold of |t| > 3.93.
Yet **11 of 12 have exactly identical medians across arms**, and the features are
extremely skewed (|skew| up to 14.8).

So the arms differ in the *mean* of every feature while agreeing on the
*median* of almost all of them. The imbalance lives in the tails.

Candidate explanations, tested:

- **Duplicate rows? No — and my first reading of this was wrong.** The file has
  1,259,545 exact duplicate rows (9.0%), and the rate differs sharply by arm:
  10.3% of treated rows versus 2.3% of control. That asymmetry looked alarming
  until it was decomposed. Duplication is a function of how many rows land in
  each distinct feature cell, and the treated arm has 5.7× more rows in the same
  feature space:

  | arm | rows | distinct cells | rows per cell | duplicate fraction |
  |---|---|---|---|---|
  | control | 2,096,937 | 2,047,781 | 1.0240 | 2.3% |
  | treated | 11,882,655 | 10,661,560 | 1.1145 | 10.3% |

  Duplicate fraction tracks rows-per-cell exactly. The asymmetry is **arm size,
  not data quality** — a pigeonhole consequence of 8 of the 12 features being
  near-discrete (see below).

  This also **retracts** an earlier claim in this document. Deduplicating raises
  max |SMD| from 0.0488 to 0.0849, which was first read as "the duplicates were
  masking the imbalance". That inference is invalid: deduplication removes
  proportionally more treated rows, shifting the arm ratio from 0.8500 to
  0.8389. It is a *biased* operation on this file and cannot be used as a
  balance diagnostic at all.

- **Heavy tails?** Yes, and the structure is now explicit. Eight of the twelve
  features are effectively categorical — `f1` takes only **60 distinct values
  across 14M rows**, `f5` 132, `f11` 136, `f4` 260, `f3` 552 — and 98.77% of all
  rows share a single `f1` value. The remaining 1.2% form a long tail in which
  the visit rate climbs monotonically from 4.4% to 48%.

- **Strata with unequal treated shares? Yes — this is the mechanism.** Clustering
  the covariates (k-means, k=20, 2M rows) and recomputing balance *within*
  cluster halves the imbalance:

  ```
  pooled            max |SMD| = 0.0476
  within-cluster    max |SMD| = 0.0224   (size-weighted)
  ```

  And the treated share varies systematically across clusters in a specific
  direction — **corr(cluster visit rate, cluster treatment ratio) = +0.50
  Pearson (p = 0.026), +0.60 Spearman (p = 0.005)**. Cluster visit rates span
  0.11% to 61%, a 555× range, and the high-propensity strata carry treatment
  ratios up to 0.880 against 0.844 in the low-propensity ones.

  So users more likely to visit anyway are over-represented in the treated arm.
  That biases an unadjusted difference-in-means **upward**, which is exactly the
  direction and roughly the magnitude of the adjustment gap below.

### What this changes

The design is randomized by construction, so `treatment` remains a valid
instrument and the intention-to-treat contrast remains the headline. But the
delivered file is not the pristine RCT the modelling literature assumes, and
that shows up directly in the estimates:

```
difference-in-means      ATE = +0.010342   (unadjusted)
Lin regression-adjusted  ATE = +0.007760   (−25%)
CUPAC-adjusted           ATE = +0.007919   (−23%)
```

**The adjusted number is the one to quote: +20.2%, not +27.1%.** The two
covariate-adjusted estimators agree with each other and disagree with the raw
difference by about a quarter. Under clean randomization they should all
agree, and adjustment should only tighten the interval. They diverge here
because the covariates are both **imbalanced** (this section) and **strongly
predictive of the outcome** (section 4) — which is exactly the condition under
which adjustment moves a point estimate rather than merely sharpening it.

Subsampling is ruled out as the explanation: difference-in-means on the *same*
2M rows the adjusted estimators used gives +0.010204, essentially the full-data
+0.010342. Lin therefore sits **7.1 standard errors** below the unadjusted
estimate on identical data.

Consequences carried through the repo:

- The dbt balance test is split in two. A **WARN** at |SMD| < 0.02 (what a clean
  RCT should satisfy — this fails, deliberately, and stays failing) and an
  **ERROR** at |SMD| < 0.10 (the matching-literature rule of thumb) which is
  what actually blocks the pipeline and the Dagster asset check. Widening the
  tolerance to make the dashboard green would have destroyed the finding.
- Both the adjusted and unadjusted ATE are reported everywhere, never just one.

## 4. CUPAC delivers 31% variance reduction — far more than expected

```
theta = 1.0495   rho = 0.5563   variance reduction = 30.95%   ≈ 1.45× sample
```

I expected a few percent at best, on the grounds that 12
randomly-projected anonymized features should not predict a 4.7% binary outcome
well. On this data they do: the cross-fitted control-only prediction correlates
0.556 with `visit`, and variance reduction equals ρ² = 0.309 as the identity
requires.

This was checked for the obvious artifact. With 9% exact-duplicate rows, a
duplicated row can land in both the training and the held-out fold of the
cross-fitting, letting the model memorise its outcome and inflating ρ. Rerunning
the whole procedure on the deduplicated file gives ρ = 0.5518 and 30.44% —
essentially unchanged. **The variance reduction is real.**

## 5. Compliance is very low, so ITT and CACE are far apart

```
P(exposed | treated) = 0.0361      P(exposed | control) = 0.0000
```

Only 3.6% of users assigned to the campaign were actually shown an ad. Since
`CACE = ITT / first stage`, the complier effect is roughly **28× the ITT**. This
makes the ITT-versus-CACE distinction quantitatively dramatic on this data
rather than academic, and it makes conditioning on `exposure` catastrophic
rather than merely sloppy. See the IV module.

## 6. Design efficiency

```
allocation efficiency 4r(1−r) = 0.510 at r = 0.85
MDE (80% power, α=0.05): 0.945% relative at 85/15  vs  0.675% at 50/50
same MDE would need 1.96× the sample
```

The 85/15 split is 51% as statistically efficient as a balanced one — half the
sample is effectively wasted from a pure-precision standpoint. The design is
still correct: a business does not withhold ads from half its users to tighten a
confidence interval. The allocation buys revenue with precision.

---

## 7. Qini tie handling (an implementation finding, not a data one)

The reference Qini implementation initially integrated the curve at every unit.
That makes the result depend on the arbitrary ordering *within* a block of equal
scores, and the standard property test — reversing the ranking must flip the
sign — failed by 0.025 on a coefficient of 0.15.

The cause is that a Qini curve is defined by **thresholds** on the score, so
within a tied block there is no defined ordering and the curve should
interpolate linearly across the block. The test case `tau = 0.05 * (x > 0)` has
exactly two distinct score values, so the entire sample is two enormous ties —
a worst case that a continuous score would never have exposed.

Integrating at block boundaries instead fixes it: symmetry improves from 0.025
to 6e-5, and the change is a no-op on continuous scores (verified). Kept as
`tie_aware=True` with the alternative still reachable, and guarded by
`test_reversed_ranking_flips_the_sign` and `test_tie_aware_curve_collapses_tied_blocks`.

---

## 8. The secondary outcome — `conversion`

Revenue lives here, so it is reported despite the 0.29% base rate that makes it
a poor ranking target.

| Estimator | ATE | 95% CI | Relative | n |
|---|---|---|---|---|
| Difference-in-means | +0.001152 | [+0.001085, +0.001219] | **+59.4%** | 14.0M |
| Difference-in-means (same 2M) | +0.001116 | [+0.000936, +0.001296] | +56.1% | 2M |
| Lin regression-adjusted | +0.000980 | [+0.000803, +0.001156] | **+49.3%** | 2M |
| CUPAC-adjusted | +0.000998 | [+0.000828, +0.001167] | +51.0% | 2M |

Adjustment moves the estimate down here too, from +56.1% to +49.3% — the same
direction as `visit`, as the shared mechanism in section 3 requires. But the gap
is only **1.5 standard errors** against `visit`'s 7.1, because a 0.29% outcome
carries far less information. Do not present the conversion adjustment as
resolved; present it as consistent in sign with a much better-resolved result.

CUPAC on `conversion`: rho = 0.3322, variance reduction **11.03%** (≈1.12x
sample) — materially lower than `visit`'s 31%, exactly as the rho-squared bound
predicts for a rarer outcome.

Design MDE for `conversion` is **4.76% relative** at 80% power, against 1.05%
for `visit`. That is the honest statement of what this experiment can and cannot
resolve on the revenue metric.

## 9. What the numbers mean commercially

Assumptions, stated because every figure below is a function of them:
**$25.00 per conversion**, **$0.01 per treatment**. Both live in
`src/uplift/config.py` and are exposed as dashboard sliders.

| | Unadjusted | Adjusted (defensible) |
|---|---|---|
| Incremental visits caused | 122,895 | **92,214** |
| — as a share of the 576,824 visits in the treated arm | 21.3% | **16.0%** |
| Incremental conversions caused | 13,687 | **11,641** |
| — as a share of 36,711 conversions in the treated arm | 37.3% | **31.7%** |
| Campaign cost (11,882,655 × $0.01) | $118,827 | $118,827 |
| Incremental revenue | $342,183 | **$291,015** |
| Net | $223,356 | **$172,188** |
| ROAS | 2.88x | **2.45x** |
| Cost per incremental visit | $0.97 | **$1.29** |

The headline: of the 576,824 visits by people the campaign targeted, roughly
**92,000 were actually caused by it**. The other 84% would have happened without
spending a cent.

> **Corrected.** This paragraph used to say "visits a marketing dashboard would
> credit to this campaign" and "six out of seven". Both were wrong. 92,214 /
> 576,824 is 16.0%, so it is closer to five out of six. And an ad dashboard
> credits visits by people who were *shown* an ad, which is 3.6% of the treated
> arm.

For that smaller group the picture is very different. About 428,000 people were
exposed, and they visit at roughly 41.7% (the exposed-vs-control gap of 0.378
from section 13, plus the 0.038 control rate), which is about 178,000 visits. If
the whole effect runs through exposure, the campaign caused **52%** of those
visits on the adjusted estimate and **69%** on the unadjusted one. This leans on
the same exclusion restriction as CACE, so treat it as a rough range.

**The operational finding is bigger than the modelling one.** Only 3.6% of
targeted users were ever shown an ad — 11.9M "targeted", ~428,000 reached. The
entire measured lift comes from that 3.6%. Delivery, not targeting, is where the
leverage is: taking delivery from 3.6% to 7% would roughly double impact before
anyone touches a model. Caveat that honestly — the next tranche of reachable
users is probably less responsive than the current one, so "roughly double" is
an upper bound.

**On CACE.** ITT / 0.036 = +28.7 percentage points is arithmetically right and
stays in the repo as a secondary estimand, but it describes 3.6% of the
population and leans on an exclusion restriction that is shaky here — being
*reachable* correlates with actively browsing, which correlates with visiting.
It is not a stakeholder number and will be misquoted within a day if presented
as one.


---

## 10. The X-learner's blending weight is backwards on an 85/15 design

The first full evaluation produced a result that could not be a real effect:

```
x_learner   Qini = -0.0016   calibration slope 0.003   decile rank correlation -0.44
```

Not merely weak — **anti-ranked**. Its lowest-predicted decile carried the second
*highest* observed uplift (predicted −0.119, observed +0.0275).

The cause is the blending weight, not the model. The X-learner forms

```
tau(x) = g(x) * tau_0(x) + (1 - g(x)) * tau_1(x)
```

where `tau_0` is imputed through the CONTROL outcome model and `tau_1` through
the treated one. Künzel et al. suggest reusing the propensity score as `g`, and
EconML's default follows that. On an 85/15 design this sets g ≈ 0.85, putting
**85% of the weight on `tau_0` — the arm holding 15% of the data**, and therefore
the noisier of the two. The paper's own reasoning is that `g` should be *small*
when `tau_0` is noisy, so reusing the propensity gets the sign of the argument
backwards here.

Measured on a 400k train / 600k validation slice:

| blending weight `g` | Qini |
|---|---|
| `LogisticRegression` propensity (≈0.85) — EconML default | +0.0429 |
| g = 0.85 | +0.0459 |
| g = 0.15 (= 1 − treated share) | +0.0807 |
| **g = 0.50** | **+0.0854** |

Flipping the weight roughly doubles the Qini. `fit_x_learner` now defaults to
`blend=0.5`, with `blend=None` restoring the textbook propensity-weighted
behaviour so the comparison stays reproducible.

**Confirmed at full scale.** Re-running the whole pipeline with `blend=0.5`
moved the X-learner from **Qini -0.0016 to +0.0778** on the test split, and every
other model's Qini came back bit-identical (0.08283, 0.08932, 0.07118, 0.07492,
0.08772) - a clean control that exactly one thing changed. It now sits fourth of
six and is *just* distinguishable from the T-learner (+0.0066, CI
[+0.0004, +0.0125]).

Worth noting the subsample was *kinder* than the full run: the same
propensity-weighted configuration scored +0.0429 on 400k rows but −0.0016 when
fitted on 1.5M. A bug that looks like mild underperformance at development scale
became a total ranking failure at full scale, which is an argument for evaluating
at the scale you intend to ship.

## 11. Model results (`visit`, held-out test split, n = 2,796,413)

Point estimates on the full test split; bootstrap replicates draw 1M rows, so the
intervals are conservative (wider) by roughly sqrt(n/b). Reference for the paired
comparisons is the T-learner.

| Model | Qini | 95% CI | vs T-learner | Calib. slope | Response AUC* |
|---|---|---|---|---|---|
| S-learner | **0.0893** | [+0.0779, +0.1005] | +0.0182, **resolved** | 0.954 | 0.867 |
| Causal forest | 0.0877 | [+0.0762, +0.0980] | +0.0165, **resolved** | 1.086 | 0.887 |
| Class transformation | 0.0828 | [+0.0715, +0.0942] | +0.0114, **resolved** | 0.496 | 0.726 |
| X-learner (`blend=0.5`) | 0.0778 | [+0.0680, +0.0890] | +0.0066, **resolved** (barely) | 0.665 | 0.706 |
| DR-learner | 0.0749 | [+0.0651, +0.0860] | +0.0040, *overlapping* | 0.747 | 0.749 |
| T-learner | 0.0712 | [+0.0620, +0.0825] | (reference) | 0.541 | 0.690 |

\* Response AUC measures who RESPONDS, not who responds BECAUSE OF treatment. It
is reported only so it can be labelled as not the objective.

**Read the intervals, not the ordering.** The bootstrap CIs above are the
primary evidence that these models measure anything: the S-learner's
[+0.0779, +0.1005] excludes zero comfortably. The A/A test (section 17)
corroborates it from the other side — Qini under a true null is +0.0004 — but
the CI is the number to quote.

Two things worth stating plainly:

- **The DR-learner is not distinguishable from the T-learner** (+0.0038, CI
  [−0.0020, +0.0108]) even at 2.8M held-out rows. Reporting this leaderboard
  without intervals would have declared a winner over a gap the data cannot
  resolve.
- **The S-learner leads despite its degeneracy diagnostic firing.**
  `treatment_gain_share = 0.0023` — only 0.23% of total split gain came from the
  treatment column, the classic sign that the trees are barely modelling the
  treatment at all. It still ranks best, and its calibration slope of 0.954 is
  the second best of the six. The diagnostic flags a real pathology in how the
  model represents the effect; it does not by itself predict poor ranking, and
  conflating the two would be a mistake.

---

## 12. The bias table — observational estimators against RCT ground truth

> ## ⚠️ SUPERSEDED — see sections 16 and 17
>
> This section's bias table is **wrong**, in two independent ways, and the
> numbers in it should not be quoted:
>
> * matching was scored against the **ATE** while it estimates the **ATT**
>   (section 15.1), and
> * every *adjusted* estimator was scored against an **unadjusted** answer key,
>   which charged it for the covariate adjustment (section 16.3).
>
> Corrected, AIPW recovers the truth to **−0.7%** and the "matching wins"
> result disappears. The section is kept because the revision trail is the
> honest record of how the result was arrived at.


Confounding injected at strength 1.0 on 2M rows; 1,052,060 survive the selection.
Ground truth is the s(X)-weighted ATE computed from the RCT, which is the correct
target for the slice under an 85/15 design (see `inject_confounding`).

| Estimator | Estimate | Bias | Relative error |
|---|---|---|---|
| Ground truth (from the RCT) | 0.005314 | — | — |
| **Naive difference-in-means** | −0.032148 | −0.037462 | **−705%** |
| IPW (clipped, stabilized) | 0.001404 | −0.003910 | −73.6% |
| **Propensity matching (1:1)** | 0.004590 | −0.000724 | **−13.6%** |
| AIPW / doubly robust | 0.002641 | −0.002673 | −50.3% |

The headline holds: the naive comparison is not merely biased but **sign-flipped**,
reporting a negative effect where the truth is positive, and adjustment recovers
the sign and most of the magnitude.

Two honest departures from what I expected:

- **Matching wins here, not AIPW.** I expected the doubly-robust estimator
  to be best. At strength 1.0 matching lands within 13.6% and AIPW within 50.3%.
  AIPW is nonetheless the most *robust* — see the strength curve below, where it
  is the only estimator still improving at strength 4.0.
- **Relative errors are inflated by a small denominator.** The s(X)-weighting
  halves the target, from a population ATE of ~0.0105 to 0.0053, so a −0.0027
  absolute bias reads as −50%. Judge these on the absolute column too.

### Bias against confounding strength

| strength | truth | naive | IPW | matching | AIPW | treated outside control support |
|---|---|---|---|---|---|---|
| 0.0 | 0.010473 | **+0.000040** | −0.004864 | −0.002015 | −0.003163 | 1.6% |
| 0.5 | 0.006297 | −0.023955 | −0.002778 | −0.001231 | −0.002191 | 3.5% |
| 1.0 | 0.005314 | −0.037462 | −0.003910 | −0.000724 | −0.002673 | 9.4% |
| 2.0 | 0.004888 | −0.050614 | −0.004268 | −0.005621 | −0.002552 | 22.8% |
| 4.0 | 0.004778 | −0.057434 | −0.011023 | −0.004876 | **+0.001705** | 65.9% |

The strength-0 row is the setup's own validation: with no confounding injected
the naive bias is +0.000040, i.e. zero. If that row were not ~0 the whole
apparatus would be measuring its own bug.

As strength rises, overlap collapses — minimum propensity falls from 0.44 to
2.0×10⁻⁷ and the share of treated units with no control counterpart goes from
1.6% to 65.9%. **IPW degrades fastest** (−0.0039 → −0.0110), which is the
expected failure: it divides by propensities approaching zero. AIPW is the only
estimator whose bias does not grow. That is the concrete answer to "when should I
*not* trust a propensity-score analysis" — when this diagnostic, not the point
estimate, says overlap is gone.

### Negative controls

```
on the raw RCT            max|z| =  26.18     <- baseline for THIS file
on the confounded slice   max|z| = 331.47
after IPW reweighting     max|z| =  13.93     -> 104% of injected imbalance removed
```

The RCT baseline is **not** ~0, because Criteo v2.1 carries real covariate
imbalance (section 3). The negative-control check therefore fails on the raw
RCT — which is independent confirmation of that finding by a completely
different method than the SMD analysis that first found it. Adjustment must be
judged against 26.18, not against zero.

Reweighting overshoots slightly (13.93 is *below* the RCT baseline), because the
propensity model fitted on the confounded slice also absorbs part of the file's
native imbalance.

## 13. ITT vs CACE vs the invalid comparison

> **Note.** The ITT/CACE numbers here stand; they do not depend on the bias
> table. Only the bias table in section 12 is superseded.


```
ITT                        +0.010473  [+0.009715, +0.011231]   always valid
first stage P(exposed|Z=1)  0.035989
CACE                       +0.291005  [+0.269943, +0.312066]   27.8x the ITT
naive exposed-vs-control   +0.378360                           1.30x the CACE - INVALID
```

Conditioning on `exposure` — a post-treatment variable — overstates the complier
effect by 30%, and overstates the ITT, the number a launch decision actually
needs, by a factor of 36.

## 14. From scores to a decision, and a pricing bug worth recording

Off-policy evaluation on the held-out randomized test split, where the propensity
is known by design.

| Policy | Treated | DR value | 95% CI |
|---|---|---|---|
| Treat nobody | 0% | 0.03796 | [0.03699, 0.03893] |
| Treat everybody | 100% | **0.04838** | [0.04793, 0.04884] |
| Model targeting | 18.1% | 0.04715 | [0.04651, 0.04778] |
| Random at same budget | 18.1% | 0.03990 | [0.03900, 0.04081] |

**Model targeting beats random at the same budget by +0.00725 (SE 0.00056),
about 12.8 standard errors.** That is the row most projects omit and the only one
that shows the model is doing work.

But **treat-everybody has the highest raw value**, and saying otherwise would be
dishonest. The model policy wins only once treatment cost is counted; on outcome
alone, with a positive effect nearly everywhere and a very cheap treatment,
blanket treatment is hard to beat. The targeting case here is efficiency, not
raw lift.

**The pricing bug.** The first run valued an incremental *visit* at
`value_per_conversion_usd` = $25 — but $25 is the price of a **conversion**. A
visit converts with probability 0.0621, so it is worth about **$1.55**. The error
was not cosmetic: it moved the optimal treated fraction from **52.8% to 18.1%**
and expected profit from **$191,860 to $9,443**, a 20× overstatement, because the
break-even threshold `cost / value` was 16× too low. `Settings.value_per_outcome`
now prices each outcome explicitly and the readout prints the conversion, the
derived per-visit value, and the multiplier that connects them.

---

## 15. The bias table was wrong, and diagnosing it is the better result

Sections 12–13 reported a bias table in which every adjusted estimator was badly
biased and nearest-neighbour matching came closest to the truth. Three
diagnostics were run against it. All three found something, and together they
overturn that table.

### 15.1 Matching was scored against the wrong answer key

`matching_ate` matched each **treated** unit to its nearest control and averaged
over the treated. That is the **ATT**, not the ATE — the function name was wrong
as well as its use. It was being scored against the s(X)-weighted ATE.

`ground_truths()` now computes both targets from the RCT:

```
s(X)   = P(kept | X)                -> the ATE target
s_t(X) = P(kept AND treated | X)    -> the ATT target
```

| Estimator | Estimand | Estimate | vs own target | vs ATE (as published) |
|---|---|---|---|---|
| naive difference | ATE | −0.032148 | −705.0% | −705.0% |
| IPW | ATE | 0.001404 | −73.6% | −73.6% |
| AIPW | ATE | 0.002641 | −50.3% | −50.3% |
| **matching 1-NN** | **ATT** | 0.004590 | **+43.1%** | −13.6% |
| IPW (ATT weights) | ATT | 0.000494 | −84.6% | −90.7% |

Matching's "−13.6%, nearly recovers the truth" becomes **+43.1%**, and the error
changes sign. Its apparent win was an artifact. The two ATT estimators then
disagree by a factor of ten, so the correction explains the artifact without
rescuing the table.

### 15.2 Overlap was the obvious suspect and is not the answer

The pattern — naive sign-flipped, every adjusted estimator biased the same way,
weight-based worst, discard-based best — is the textbook signature of positivity
failure. It was checked rather than assumed:

```
common support gap  -0.275   (arms overlap)
ESS/n treated        0.833
ESS/n control        0.469
top 1% weight share  0.065   (weights are NOT concentrated)
clipped              7.4%    (the only bad number)
```

Degraded, not collapsed. Overlap does not explain the table.

### 15.3 The cause: estimating a propensity score on randomized data

At confounding strength **zero**, where nothing has been injected and overlap is
pristine (ESS 0.92, 0.03% clipped), the naive estimator is fine at **+7.1%** —
so the injection code is correct — while IPW is **−88%**.

The propensity model's AUC for predicting treatment is **0.506**. There is no
signal, because the treatment *is* randomized. Yet LightGBM still emits scores
from 0.47 to 0.99 (sd 0.028). That variation is pure overfitting noise, and
because these covariates strongly predict the **outcome** (ρ = 0.556, section 4),
reweighting by its inverse destroys the estimate:

| propensity used | IPW | AIPW |
|---|---|---|
| true constant (0.8501) | +0.010177 (**+3.9%**) | +0.007376 (−24.7%) |
| estimated (LightGBM) | +0.000699 (**−92.9%**) | +0.006576 (−32.9%) |

`true_propensity_in_slice()` derives the exact score in closed form —
`P(W=1 | X, kept) = p·e / (p·e + (1−p)(1−e))` — because we built the selection.
Having it lets the sweep separate *the method failed* from *the nuisance
estimate failed*.

### 15.4 The sweep, with both propensities

Mean over two seeds, 400k sampled rows, each estimator against its own estimand:

| strength | naive | IPW (est.) | **IPW (oracle)** | AIPW (oracle) | ESS ctrl | clipped |
|---|---|---|---|---|---|---|
| 0.00 | +7.1% | −88.1% | **+7.1%** | −17.3% | 0.917 | 0.0003 |
| 0.25 | −197.7% | −78.2% | **+10.2%** | −26.0% | 0.863 | 0.0001 |
| 0.50 | −422.8% | −82.2% | **+0.5%** | −35.2% | 0.684 | 0.004 |
| 1.00 | −798.8% | −89.0% | **−4.5%** | −27.2% | 0.451 | 0.081 |
| 1.50 | −1039.4% | −72.4% | −21.0% | −14.8% | 0.324 | 0.215 |
| 2.00 | −1193.9% | −55.9% | −31.7% | +12.0% | 0.259 | 0.429 |
| 3.00 | −1376.8% | −191.2% | −181.4% | −29.5% | 0.193 | 0.634 |
| 4.00 | −1444.0% | −316.7% | −282.2% | +19.2% | 0.153 | 0.764 |

**With the true propensity, IPW recovers the effect to within about 10% up to
strength 1.0, and then degrades — and the degradation coincides with effective
sample size falling below ~0.45 of nominal and the clipped fraction passing 8%.
The overlap diagnostic predicts the breakdown before the bias appears. With an
estimated propensity, IPW is 80–90% wrong at every strength, including zero.**

That is the finding. It is a boundary condition rather than a success, and it is
worth more than the clean table would have been:

> Inverse-propensity weighting works here until overlap collapses, and the
> overlap diagnostic says when. But none of that is visible if you estimate the
> propensity score, because the treatment is randomized — the model has nothing
> to learn and returns noise that is correlated with the outcome.

### 15.5 What is still unresolved

- **AIPW with the oracle propensity is still −17% to −35% in the low-strength
  regime.** Part of this is section 3: the ground truth is the *unadjusted* RCT
  contrast, which on this file is itself biased upward by the covariate
  imbalance, so any covariate-adjusted estimator differs from it by roughly the
  adjustment. That accounts for about −25% of it. The remainder is not yet
  explained.
- **The sweep is noise-dominated at 400k sampled rows.** Seed-to-seed swings of
  0.15 → 0.63 were observed on the same cell. Every percentage above needs a
  bootstrap interval before it is quoted, and at this sample size several of
  these "biases" may not be distinguishable from zero. Treat the table as
  directional until that is done.
- Three of my own test premises were wrong and were corrected while doing this:
  a constant propensity gives a support gap of exactly 0, not below it; ATT and
  ATE do not coincide at a 50/50 design, because `s_t` is e-weighted at any
  ratio; and comparing an estimate against the *truth's* standard error alone
  ignores the estimator's own, which made a 15% Monte-Carlo wobble look like
  bias. Verified against an analytic target at n = 400k: true s-weighted ATE
  0.044197, `ground_truths()` 0.043227, IPW with the oracle 0.045044.

---

## 16. The chapter resolves: it was the answer key, and one real bug

Section 15 diagnosed the bias table but left two things unexplained. Both are now
settled, and the resolution is simpler than the diagnosis.

### 16.1 The implementation was not the problem

In-sample propensities or unstabilized Horvitz–Thompson weights would each
produce the observed signature on their own, and both are one-line bugs. Checked
first, before concluding anything:

| check | result |
|---|---|
| propensity AUC, out-of-fold | 0.504 (no signal) |
| propensity AUC, in-sample | 0.640 (memorises) |
| ⇒ cross-fitting is genuinely out-of-fold | ✅ |
| `stabilized=True` equals the Hájek self-normalized form | ✅ |
| `stabilized=True` differs from Horvitz–Thompson | ✅ |

Worth noting: cross-fitting removes the *memorisation*, but the out-of-fold
scores still have sd **0.031**. It kills the bias in the score, not the variance.

### 16.2 The −88% is bias, not noise: |t| = 43

Twenty seeds at strength zero, where there is no confounding at all, so the
spread is the estimator's own sampling distribution:

| estimator | mean | SD | mean bias | SD of bias | **\|t\|** |
|---|---|---|---|---|---|
| naive | 0.009718 | 0.000925 | −0.8% | 9.4% | 0.4 |
| **IPW (oracle ps)** | 0.009718 | 0.000925 | **−0.8%** | 9.4% | **0.4** |
| **IPW (estimated ps)** | 0.000855 | 0.000928 | **−91.3%** | 9.5% | **43.1** |
| AIPW (oracle ps) | 0.007416 | 0.000686 | −24.3% | 7.0% | 15.5 |
| AIPW (estimated ps) | 0.006159 | 0.001034 | −37.1% | 10.6% | 15.7 |

IPW with the true propensity is **indistinguishable from unbiased** and exactly
equals naive — which is what must happen when the true propensity is constant.
With an estimated one it is −91.3% at |t| = 43.1.

**The noise floor is ±9.4%.** Every single-seed figure in section 15 carries that
much uncertainty, which is why the sweep there is directional only. −91% is ten
times outside it.

### 16.3 The answer key was wrong

AIPW's stubborn −24.3% was not estimator bias. It was the key.

The ground truth was the s-weighted **difference in means**, which inherits this
file's covariate imbalance (section 3). AIPW is a covariate-*adjusted*
estimator, so it was being scored against an unadjusted target and charged for
the adjustment. Scoring like with like — an adjusted estimator against an
s-weighted **Lin-adjusted** key — removes the mismatch:

**At strength 0, real data:**

```
key: s-weighted difference in means   0.009798
key: s-weighted Lin-adjusted          0.007412    (-24.3%)
```

| estimator | vs DIM key | vs **adjusted** key |
|---|---|---|
| naive | **+3.9%** | +37.3% |
| IPW (oracle ps) | **+3.9%** | +37.3% |
| **AIPW (oracle ps)** | −24.8% | **−0.7%** |
| AIPW (estimated ps) | −32.9% | −11.3% |
| IPW (estimated ps) | −92.9% | −90.6% |

**AIPW recovers the truth to −0.7% once it is scored against the target it
actually estimates.** The unadjusted estimators land at +3.9% against the
unadjusted key. Both families are right; scoring them across the diagonal is
what manufactured a ±25–39% "bias table".

The control matters: on synthetic data, where covariates are balanced by
construction, the two keys agree to **0.1%**. The correction is a no-op when
there is nothing to adjust for, which is what makes it a fix rather than a
second artifact.

### 16.4 What actually survives

Of the original chapter, exactly one finding stands, and it is a good one:

> **Estimating a propensity score on randomized data destroys the estimate.**
> The model has nothing to learn — AUC 0.504 — but still emits scores with sd
> 0.031, and because these covariates strongly predict the outcome (ρ = 0.556),
> reweighting by that noise biases IPW by −91% with |t| = 43. Use the design
> probability you already know.

Everything else in sections 12–13 was one of two artifacts: matching scored
against the ATE when it estimates the ATT (section 15.1), or adjusted
estimators scored against an unadjusted key (this section).

**Sections 12 and 13 are superseded and should be read only as a record of what
the table looked like before it was diagnosed.** The corrected statement is:
with the correct estimand, the correct key, and the known design propensity,
both estimator families recover the truth to within a few percent — and the one
genuine failure is one that most practitioners would never think to check.

---

## 17. The A/A test: the pipeline is clean, and IPW is not

Split the control arm in half, label one half "treated" at the real 85/15 ratio,
and run everything. There is no effect to find, so any non-null result is a bug.
Twenty repetitions give the sampling distribution of every estimator under a
true null.

This is the one test immune to the answer-key problem of section 16: under a
true null the effect is zero for the **adjusted** and the **unadjusted**
estimand alike, so there is no question of which target to score against.

400,000 control-arm units, 20 reps:

| quantity | mean | SD | \|t\| vs 0 | verdict |
|---|---|---|---|---|
| naive difference | −0.000082 | 0.001099 | 0.3 | null ✅ |
| Lin regression-adjusted | −0.000270 | 0.001350 | 0.9 | null ✅ |
| IPW (oracle ps) | −0.000082 | 0.001099 | 0.3 | null ✅ |
| **IPW (estimated ps)** | **−0.002890** | 0.001128 | **11.5** | **NOT NULL** ❌ |
| AIPW (oracle ps) | −0.000017 | 0.001058 | 0.1 | null ✅ |
| AIPW (estimated ps) | −0.000198 | 0.001079 | 0.8 | null ✅ |
| **Qini** | **+0.000422** | 0.013364 | 0.1 | null ✅ |

Plus: SRM flagged in 0/20, the naive CI covered zero in 18/20 (nominal 95%), and
max \|SMD\| averaged 0.0076.

### 17.1 The pipeline is clean

Every stage returns zero when zero is the answer. No leakage, no split
contamination, no label misalignment, no metric bug. That is the thing this test
exists to rule out, and it is ruled out.

### 17.2 The reported Qini is not an artifact

**The primary evidence that the models measure something is the bootstrap CI:
the S-learner's Qini is 0.0893 with a 95% interval of [+0.0779, +0.1005], which
excludes zero comfortably.** The A/A result corroborates that independently from
the other side — Qini under a true null is **+0.0004**, indistinguishable from
zero — so the measured value is not pipeline residue. Lead with the interval;
the null is the check on it, not the headline.

The SD of 0.0134 at 160,000 test rows is the Qini **noise floor**, and it
scales as 1/√n. On the real 2,796,413-row test split that is roughly

```
0.0134 × √(160,000 / 2,796,413) ≈ 0.0032
```

so 0.0893 sits about 28 standard errors clear of the floor. The uplift models
are measuring something. Whether they can be *ranked against each other* is a
separate question, answered by the paired bootstrap, and the answer there was
partly no.

### 17.3 Independent confirmation of the covariate imbalance

The A/A split uses the **same features** with a **genuinely random** assignment,
through the same code. The right comparison is in standard deviations, not as a
ratio — an SMD's standard error depends on the arm sizes, and the two runs have
very different ones:

| | n treated | n control | SE(SMD) | max \|SMD\| | in SD |
|---|---|---|---|---|---|
| Real assignment | 11,882,655 | 2,096,937 | 7.5e-4 | 0.0488 | **65.2** |
| A/A (fake) | 340,000 | 60,000 | 4.4e-3 | 0.0076 | **1.7** |

The A/A's 0.0076 is **its own noise floor** — the expected maximum of twelve
draws from N(0, 4.4e-3) is about 0.0102, so the observed value is if anything on
the low side of chance. The real file's 0.0488 is **65 standard deviations** out.

Quoting these as "six times larger" would have understated it and compared two
quantities with different sampling variances. That is section 3 confirmed by a
third method, and it disposes of the remaining alternative explanation: the
imbalance is not an artifact of how `balance.py` computes SMDs, because the same
function on the same columns returns pure noise when the assignment really is
random.

### 17.4 IPW with an estimated propensity fails, unambiguously

`ipw_estimated` returns **−0.00289 at \|t\| = 11.5** when the true effect is
exactly zero. No estimand ambiguity, no contaminated key, no confounding to
adjust for — the propensity model has nothing to learn and the answer is zero.
It still gets it wrong.

Note which estimators survive: **AIPW with the same estimated propensity is
fine** (\|t\| = 0.8). That is double robustness doing its job — the outcome
model carries the estimate when the propensity model is noise. The failure is
specific to leaning on the propensity alone.

So the surviving finding from sections 15–16 is now established three ways:
a 20-seed null calibration (\|t\| = 43), an oracle-versus-estimated comparison,
and an A/A test that cannot be argued with.

> **Do not estimate a propensity score on randomized data.** The model has
> nothing to learn — AUC 0.504 — but still emits scores with sd 0.02–0.03, and
> because these covariates strongly predict the outcome, reweighting by that
> noise biases IPW by a third of the effect size even when the true effect is
> zero. Use the assignment probability you already know.

### 17.6 The mechanism, measured

Why the noise is not harmless, at strength 0:

| quantity | value |
|---|---|
| corr(ps, **treatment**) — what the model is fitted to predict | **+0.008** |
| corr(ps, **outcome**) | **+0.104** |
| — within treated / within control | +0.109 / +0.067 |
| corr(control-arm weight 1/(1−ps), outcome) | **+0.152** |
| ps quantiles p1 / p50 / p99 / max | 0.763 / 0.850 / 0.939 / 0.992 |
| fraction above 0.98 | 0.015% |

**The score is 13× more correlated with the outcome than with the treatment it
was fitted to predict.** That is the whole mechanism. The control arm carries
weights of 1/(1−ps) ≈ 6.6, so a +0.15 correlation between weight and outcome
inflates the weighted control mean and collapses the treated-minus-control
difference from 0.0098 to 0.0007.

Note what is *not* driving it: only 0.015% of units exceed 0.98, and the
distribution is tight around 0.85. This is not an extreme-weights problem that
trimming would fix — it is the bulk correlation. Which is precisely why the
standard positivity diagnostics miss it: ESS/n is 0.92, clipping is 0.03%, and
the arms overlap. **None of them measure corr(ps, y).**

### 17.5 A bug this test found on its first run

Asking for 80,000 control-arm rows returned 12,078 — exactly the 15% control
share. DuckDB applies `USING SAMPLE` to the table rather than the filtered
result when the clause trails a `WHERE`, so `load_split('train', sample=100_000)`
had been silently returning 59,758 rows. Fixed, and pinned by tests.

It only bit when a split filter and a sample were used together, so the
published model results are unaffected — but it is exactly the class of silent
defect an A/A test is for, and no unit test had caught it.

---

## 18. The policy comparison used the wrong standard error

The reported "model targeting beats random at the same budget by 12.8 standard
errors" added the two policies' standard errors in quadrature:

```python
se_diff = sqrt(se_model**2 + se_random**2)  # assumes independence
```

Both policies are evaluated on the **same units**, and their per-unit
doubly-robust scores correlate at **+0.81**. Ignoring that covariance inflates
the standard error, so the published figure was **conservative**, not
overstated:

| | difference | SE | \|t\| |
|---|---|---|---|
| Independent SEs (as published) | +0.007246 | 0.000564 | 12.9 |
| **Paired (correct)** | +0.007246 | **0.000445** | **16.3** |

`paired_policy_difference()` now computes the per-unit score difference directly
and reports both, so the size of the correction stays visible.

### 18.1 The apparent contradiction, resolved

It looked inconsistent to claim that six uplift models are barely
distinguishable from one another while a model-based policy beats random by
sixteen standard errors. They are different comparisons:

- **Qini pairwise** asks whether model A ranks better than model B. The answer is
  mostly no — the models agree far more than they differ.
- **Policy versus random** asks whether *any* ranking beats *no* ranking. That is
  a much larger contrast, and the answer is emphatically yes.

Both can hold at once, and here both do.

### 18.2 The budget decomposition

| Policy | Treated | Value (DR) |
|---|---|---|
| Treat nobody | 0% | 0.03796 |
| **Random at 18.1%** | 18.1% | 0.03990 |
| **Model targeting** | 18.1% | **0.04715** |
| Treat everybody | 100% | 0.04838 |

Reading it properly: moving from random to model targeting **at a fixed 18.1%
budget** gains +0.00725, which is the ranking doing work. Treating everybody
gains only a further +0.00123 while treating 5.5× as many users. So the model
captures **88% of the extra visits at 18.1% of the volume**. Random targeting at
the same volume captures 19%.

```
model    (0.04715 − 0.03796) / (0.04838 − 0.03796) = 88%
random   (0.03990 − 0.03796) / (0.04838 − 0.03796) = 19%
```

> **Corrected.** This used to read "97.5% of the blanket-treatment value", which
> is 0.04715 / 0.04838. That ratio counts the visits that happen with no campaign
> at all. By the same arithmetic, treating *nobody* captures 78%.

The gain is therefore *both* effects, and they are separable: the ranking is
what beats random at equal budget, and the budget reduction is what makes it
efficient. Quoting only "beats random" would hide that treat-everybody still has
the highest raw value.
