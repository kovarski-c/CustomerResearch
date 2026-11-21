# Hypotheses

Carmen's questions from `GOALS.md`, rewritten as testable hypotheses. All of them are tested in
`customer_research.py`, section `8. HYPOTHESIS TESTS` (run `python customer_research.py`).
Data: 564 customers after cleaning, 3 segments (k = 3).

**Why these tests.** None of the numeric variables is normally distributed (Shapiro–Wilk, all
p < 0.001, table `08_normality.csv`), so we use non-parametric tests: Spearman ρ for relationships,
Mann–Whitney U for two groups, Kruskal–Wallis for three or more groups, χ² for categories. When one
hypothesis needs several tests, the significance level 0.05 is divided by their number (Bonferroni).

**How to read effect sizes.** Spearman ρ: 0.1 weak, 0.3 moderate, 0.5 strong. Rank-biserial r (Mann–Whitney):
0.1 small, 0.3 medium, 0.5 large. ε² (Kruskal–Wallis): 0.01 small, 0.08 medium, 0.26 large.
A significant p-value with a tiny effect means "real, but not important".

## Summary

| # | Hypothesis | Test | Key result | Verdict |
|---|---|---|---|---|
| H1 | Education level is related to income, household and spending | Kruskal–Wallis | Income: Basic 24.5k, Undergraduate 48.0k, Postgraduate 55.4k (ε² = 0.04); wine 1 / 124 / 274 (ε² = 0.08) | **Supported, weak effect** |
| H2 | More children → more sweets, less wine; older → more wine | Spearman | Small kids: sweets ρ = −0.47, wine ρ = −0.61; age: wine ρ = +0.27 | **Partly supported** — kids reduce sweets too |
| H3 | Campaigns work differently per segment; the response can be predicted | χ² per campaign; logistic regression and random forest, 5-fold CV | 4 of 6 campaigns differ by segment; AUC 0.84 (LR), 0.85 (RF) | **Supported** |
| H4 | Frequent website visitors also buy online | Spearman | Visits vs web purchases ρ = −0.16; vs all purchases ρ = −0.45; vs web share ρ = +0.51 | **Not supported** — they browse, but buy less |
| H5 | Catalogue customers are older and richer than web customers | Mann–Whitney U | Income 75.3k vs 51.4k (r = 0.61); age 50 vs 45 (r = 0.26, p = 0.03) | **Supported for income**; age only weakly |
| H6 | Discount buyers are lower-income families with children | Spearman; Kruskal–Wallis | Deal share vs income ρ = −0.74, vs small kids ρ = +0.72; by segment ε² = 0.65 | **Supported** |
| H7 | Customers who complained have stopped buying (higher recency) | Mann–Whitney U | Only 6 complaints; recency 43 vs 48 days, p = 0.37 | **Inconclusive** — too few complaints |

## Details

### H1 — Education vs income, household and spending
- **H0:** income, children and spending have the same distribution for every education level.
- **Result:** income, wine, meat, fish and sweets differ significantly after Bonferroni, but all effects are small
  (ε² ≤ 0.08). Postgraduates earn more and buy about twice as much wine as undergraduates. Children and gold do not
  differ significantly. Complaints are too rare to compare (5 in total among known education levels).
- **Caveat:** only 6 customers have basic education, so the "Basic" medians are unreliable; the main contrast is
  undergraduate vs postgraduate.
- Files: `08_h1_education.csv`, `06_h1_education.png`.

### H2 — Children and age vs sweets and wine
- **H0:** no monotonic relationship.
- **Result:** families with small children buy clearly **less** wine (ρ = −0.61) **and less** sweets (ρ = −0.47), so
  the "more sweets" part is rejected: small children mean a tighter budget for everything. Teenagers have only weak
  effects (wine +0.17, sweets −0.19). Older customers buy more wine (ρ = +0.27); age is unrelated to sweets.
- Files: `08_h2_children_age_sweets_wine.csv`, `07_h2_children_wine_sweets.png`.

### H3 — Campaigns by segment, and predicting the response
- **H0 (a):** the acceptance rate does not depend on the segment. **H0 (b):** the response cannot be predicted better
  than chance (AUC = 0.5).
- **Result (a):** campaigns 1, 4, 5 and the last one depend on the segment. Campaigns 1 and 5 worked almost only for
  High-Income Big Spenders (15 % and 18 %), campaign 4 for Moderate-Income and High-Income customers (17 % and 14 %),
  campaign 3 was the only one that reached Budget Families (7 %). The last campaign converted 22 % of big spenders vs
  9–10 % of the others.
- **Result (b):** cross-validated AUC 0.84 (logistic regression) and 0.85 (random forest), so the response is well
  predictable. Strongest factors (odds ratio per 1 SD): previous accepted campaigns 2.8×, tenure 1.6×, discount
  purchases 1.5×; recency 0.47× (recent buyers respond more), teenagers at home 0.44×, living with a partner 0.57×.
- Files: `08_h3_campaigns_by_segment.csv`, `08_h3_response_odds_ratios.csv`, `08_h3_campaigns.png`.

### H4 — Do frequent website visitors buy online?
- **H0:** web visits are not positively related to web purchases.
- **Result:** the more often customers visit the website, the **fewer** purchases they make in total (ρ = −0.45) and
  even slightly fewer web purchases (ρ = −0.16). Only the **share** of their purchases made online is higher
  (ρ = +0.51). Frequent visitors are mostly lower-income families who browse (and look for deals) but buy little.
- **Implication:** the website has a conversion problem for these customers.
- Files: `08_h4_web_visits.csv`, `09_h4_web_visits.png`.

### H5 — Are catalogue customers older and richer than web customers?
- Preferred channel = channel with the most purchases (store 389, web 73, catalogue 33, ties 69 excluded).
- **H0:** age and income are the same for customers preferring the catalogue and the web.
- **Result:** catalogue customers are much richer (median income 75.3k vs 51.4k, large effect r = 0.61). They are also
  older (50 vs 45 years, r = 0.26), but this is significant only without the Bonferroni correction (p = 0.03).
- Files: `08_h5_catalog_vs_web.csv`, `10_h5_channel_age_income.png`.

### H6 — Who buys with a discount?
- **H0:** the share of discount purchases is not related to income or children.
- **Result:** strongly supported. Discount share falls with income (ρ = −0.74) and rises with small children (ρ = +0.72)
  and web visits (ρ = +0.60). By segment: 6 % of purchases for big spenders, 28 % for the moderate-income group,
  33 % for budget families (ε² = 0.65, large).
- Files: `08_h6_discounts.csv`, `11_h6_discounts.png`.

### H7 — Complaints vs recency
- **H0:** recency is the same for customers with and without a complaint.
- **Result:** only 6 customers complained, so the test has almost no power (p = 0.37, median 43 vs 48 days). We cannot
  confirm or reject the hypothesis; we report it as a limitation of the data.

## Suggested "big questions" for the presentation
The meeting notes say we should answer 3–4 big questions. The hypotheses group naturally:
1. **Who are our customers?** Data, cleaning, 3 segments.
2. **What drives spending?** H1 (education), H2 (children and age).
3. **How do they buy?** H4 (web visitors), H5 (catalogue vs web), H6 (discounts).
4. **Who responds to marketing?** H3, plus recommendations per segment. H7 is mentioned as a limitation.
