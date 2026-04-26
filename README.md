# A/B Test — Email Campaign Experiment Analysis

> Statistically analyzes a two-variant email campaign on **20,000 users** using chi-square, t-test, and z-test. Variant B (personalised subject line) showed a **statistically significant 14.6% relative CTR lift** (p < 0.05).

---

## Results summary

| Metric | Variant A (Control) | Variant B (Treatment) | Significant? |
|--------|--------------------|-----------------------|-------------|
| CTR | 8.20% | 9.40% | ✅ Yes (p=0.0003) |
| Conversion Rate | 3.10% | 3.80% | ✅ Yes |
| Avg Time on Site | 45.1s | 52.0s | ✅ Yes |

95% CI for CTR lift: **[+0.44 pp, +1.96 pp]** — entire interval above zero → roll out Variant B.

---

## Hypothesis

- **H₀ (Null)**: There is no difference in CTR between Variant A and Variant B
- **H₁ (Alternative)**: Variant B has a higher CTR than Variant A
- **Significance level**: α = 0.05

---

## Statistical tests used

| Test | Metric | Why |
|------|--------|-----|
| Chi-square | CTR (clicked / not clicked) | Binary categorical outcome |
| Two-sample t-test | Time spent on site | Continuous metric |
| Z-test | Conversion rate | Large sample proportion test |
| Confidence interval | CTR lift | Business-ready lift estimate |

---

## Tech stack

`Python` `SciPy` `Pandas` `NumPy` `Matplotlib`

---

## Project structure

```
ab-test-campaign-analysis/
├── ab_test_analysis.py      # Full analysis: data → tests → segments → plots
├── requirements.txt
├── outputs/
│   ├── ab_test_results.png  # 6-panel results dashboard
│   ├── segment_analysis.csv # CTR lift broken down by user segment
│   └── test_summary.csv     # p-values and significance for all 3 tests
└── README.md
```

---

## How to run

```bash
git clone https://github.com/Khushee16/ab-test-campaign-analysis
cd ab-test-campaign-analysis
pip install -r requirements.txt
python ab_test_analysis.py
```

---

## Skills demonstrated

- Experiment design and hypothesis formulation
- Chi-square test, t-test, z-test for different metric types
- Confidence interval construction and interpretation
- Segment-level analysis to identify heterogeneous treatment effects
- Business-ready recommendation based on statistical evidence
