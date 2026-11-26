# ab-test-analysis-toolkit

A small library for analysing online experiments, built for a carrier testing changes such as a new plan
upgrade checkout. Every method is checked **by simulation**: thousands of A/A tests (no real effect) to
confirm the false-positive rate, and planted effects to confirm power. A wrong method shows up as a wrong
number.

## What's in it

| Function | Purpose |
|---|---|
| `sample_size_proportion` | users per arm for a conversion rate and minimum detectable lift |
| `srm_check` | sample ratio mismatch: is the A/B split what the design said? |
| `two_proportion_z`, `welch` | conversion and mean tests |
| `cuped`, `cuped_test` | variance reduction using each user's pre-experiment value |
| `ratio_delta_test` | ratio metrics (revenue per session) with users as the unit, via the delta method |
| `obrien_fleming_bounds` | boundaries for looking at results several times (Lan–DeMets spending) |
| `holm` | correction when several metrics are tested |
| `report.analyze` | one call: SRM guardrail, all metrics, Holm decisions |

## Validation (`PYTHONPATH=src python -m abkit`)

| Check | Result |
|---|---|
| Planned size for 4% → 4.4% conversion | 39,475 per arm; simulated power **0.788** (target 0.80), false positives **4.8%** |
| Peeking: check 10 times, stop at the first p < 0.05 | false positives **19.2%** instead of 5% |
| Same, with O'Brien–Fleming boundaries | false positives **5.1%** |
| Same, with a real +8% lift | power 0.605 with boundaries vs 0.622 for one final test; stops at look 7.6 on average |
| Revenue, CUPED with last month's revenue (ρ = 0.7) | variance down to 60.1%; power 0.348 → **0.513** at 5,000 per arm; false positives unchanged (4.9% → 5.0%) |
| Revenue per session, sessions treated as independent rows | false positives **21.7%** |
| Same, delta method with users as the unit | false positives **5.4%** |
| 10 metrics, no real effect | chance of at least one "win": **40.3%**; with Holm: **4.3%** |

The sequential boundaries match the published Lan–DeMets O'Brien–Fleming values (4.877, 3.357, 2.680,
2.290, 2.031 for 5 looks), and a test checks this. My first version used a spending curve that also reaches
α = 0.05 at the end but has the wrong shape. It gave a first boundary of 4.38 instead of 4.88, which spends
too much α early. Comparing against the published table caught it.

## The SRM scenario

There's no real effect, but the treatment's analytics loses its least engaged 5% of users (bots, instant
bounces). Those users rarely convert, so B looks **+6.76% better, with p < 0.0001**. The split check
gives p = 6×10⁻⁵⁹ (189,890 vs 200,000 users). `analyze()` checks the split first and labels the metrics as
untrustworthy when it fails. The test suite covers that case too.

## Example report

A new upgrade checkout flow with a true effect of +10% conversion and +4% revenue, on 20,000 users:

| Metric | A | B | Relative | p | Significant after Holm |
|---|---|---|---|---|---|
| conversion | 3.75% | 4.36% | +16.3% | 0.029 | yes |
| revenue per user (plain) | 16.73 | 17.42 | +4.1% | 0.003 | (same hypothesis as CUPED) |
| revenue per user (CUPED) | | | +3.0% | 0.004 | yes |
| revenue per session (delta) | 3.35 | 3.47 | +3.7% | 0.012 | yes |

Two things to read here. First, the observed conversion lift (+16%) is well above the true +10%: at this
sample size, an experiment that clears p < 0.05 usually overstates the effect. Second, CUPED estimates
*less* revenue lift than the plain comparison. B happened to start with higher-spending users, and CUPED
adjusts for that, while the plain difference credits it to the treatment.

## Run

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m abkit      # ~30 s of simulations
pytest -q
```

```python
from abkit.report import analyze
result = analyze(users_df)   # columns: arm, converted, revenue, pre_revenue, sessions
```
