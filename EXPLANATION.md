# EXPLANATION — the whole analysis in plain English

> This document exists so that the analysis in `customer_research.py` is **not a black box**
> for us. It explains, in order, every method we use (what it is, why we use it, what it
> told us about *our* data), and then tells the story of the results. It was written
> together with the final version of the script (v3) — all numbers below come from an actual
> run (`python3 customer_research.py`, outputs in `results/`). If something here disagrees
> with `results/`, the outputs win — tell us and we fix the text.
>
> Reading order suggestion: skim section 1 first, then read on; sections 10–13 contain the
> "big questions" you should know best for the oral part.

---

## 1. The project in one paragraph

We have data on **600 customers** of a grocery-type company (demographics, how much they
spent on 6 product categories over 2 years, how they buy — web / catalogue / store — and
whether they accepted 6 marketing campaigns). We (1) clean the data carefully and prove each
cleaning decision, (2) reduce the customers to **7 features**, (3) split them into **3
segments** with K-Means and prove the split is real, (4) test 7 concrete hypotheses about
education, children, channels, discounts and complaints, (5) find out **which campaign worked
best and for whom** and build a model that **predicts** who will respond to a campaign, and
(6) turn everything into marketing recommendations. The analysis answers four "big questions"
(segmentation, purchase channel, campaigns, recommendations) plus six smaller ones.

**How to run it:** `python3 customer_research.py` (a virtual environment with
`numpy pandas matplotlib seaborn scikit-learn scipy` — see `README.md`). It prints console
sections `1.`–`9.` (plus `7b.` and `8b.`) and saves 16 figures to `results/figures/` and
37 tables to `results/tables/`. Everything is seeded (`SEED = 42`), so reruns give identical
numbers. Old, superseded versions of the analysis live in `archive/` — nothing there is used.

---

## 2. What the raw data looked like (console section 1)

600 rows × 29 columns. Inspection (before touching anything!) found:

| Problem | How many | Example |
|---|---|---|
| `Education` missing | 119 (19.8 %) | |
| `Marital_Status` missing | 158 (26.3 %) | |
| `Income` missing | 13 | |
| **All behavioural columns missing at once** | 22 customers | no spending, no channel, no web visits — the whole behavioural record is absent |
| Invalid `Year_Birth` | 82 values | the code `-1` (= unknown) and impossible years 1893/1899/1900 |
| Constant columns | 2 | `Z_CostContact` = 3 and `Z_Revenue` = 11 for everyone |
| Duplicate customers | 0 "exact" ones… but 11 real ones | copies of the same customer stored under a **different ID**, some with fields blanked out — plain `drop_duplicates()` finds none of these |

Why inspect first? Because the report has to show we *understood* the data before changing
it — every later decision (drop vs impute vs fix) follows from what we saw here.

## 3. Cleaning, step by step — and how we justify it (section 2)

Final result: **600 → 564 customers**. Every step is printed with its count
(`02_cleaning_log.csv`).

1. **Drop constant columns.** A column with the same value for everyone carries zero
   information.
2. **Invalid birth years → missing** (82 values), imputed later. We do not delete these
   customers; only their birth year is unusable, not their whole record.
3. **Remove the 22 customers with no behavioural data at all.** Imputing them would *invent*
   whole customers from nothing — a median spending plus median purchases tells us nothing
   real. Deleting them is the honest option, and it is logged.
4. **Remove 11 duplicates** identified by comparing all behavioural + demographic columns
   (everything except `ID`, `Education`, `Marital_Status`, `Year_Birth`), keeping the *most
   complete* copy of each. Without this, customers that exist twice would be counted twice
   and would pull the clusters toward themselves.
5. **Remove 3 multivariate outliers (Mahalanobis distance).** A univariate rule (IQR) flags
   ~100 "outliers" here — but almost all are simply *big spenders*, which is genuine
   behaviour in this business, not an error. So instead of asking "is this one value
   extreme?", the **Mahalanobis distance** asks "is this *combination* of values plausible
   given how the variables co-vary?" — computed on log-transformed income + behaviour,
   compared to a χ² distribution with 12 degrees of freedom, cut-off p = 0.9999. Three
   customers exceed it, and they really are contradictory (e.g. yearly income 2 447 combined
   with 1 725 spent on meat and 28 catalogue purchases; income 5 648 with 20 web visits a
   month but almost no purchases). Table `02_mahalanobis_outliers.csv` shows them.
   **The remaining big spenders are kept** — they are the business's best customers, not
   mistakes.
6. **Is imputation even allowed? (MCAR test.)** Before filling gaps we tested whether
   customers *with* a missing value differ from those without (Mann–Whitney U on income,
   spending, children, web purchases, recency; 24 comparisons, `02_missingness_test.csv`).
   **None is significant** after Bonferroni correction → the gaps look "missing at random",
   so imputing will not systematically bias the results. This is the kind of justification
   teachers love, and it costs almost nothing.
7. **KNN imputation (k = 5) for `Year_Birth` and `Income`.** For each gap, take the 5 most
   similar customers (by standardized demographics + spending) and average their values.
   Why not the median? ~13 % of birth years were missing; filling them all with one median
   would create an artificial spike of ~70 customers of exactly the same age, which then
   distorts `Age`, correlations and clusters. KNN preserves the distribution.
8. **Categorical gaps → an explicit `"Unknown"` category** (`Education` 110,
   `Marital_Status` 148). With 20–26 % missing, guessing a category would be fabrication;
   "Unknown" is itself informative and is kept as its own group.
9. **Age** = reference year − Year_Birth, where the reference year **2014** is not invented
   but taken from the latest `Dt_Customer` enrolment year in the data.
10. **Recoding.** `Marital_Status` → `Living_With` ∈ {Partner, Single, Unknown}; `Education`
    → `Edu_Level` ∈ {Basic, Undergraduate, Postgraduate, Unknown}. Fewer sparse categories,
    easier tests later.

*Terminology note — Mann–Whitney U: a non-parametric test that asks "do two groups differ in
the typical size of their values?" without assuming normal distributions. Bonferroni
correction: when we run many tests, a "significant" result by pure luck becomes likely, so we
divide the significance level (0.05) by the number of tests; only p below that stricter bar
counts.*

## 4. New features (section 3)

From the raw columns we engineer, among others:

- `Total_Mnt` — sum of all 6 product-category spendings (how much the customer buys overall).
- `Total_Purchases` — sum of web + catalogue + store purchases (how often).
- `Children` = Kidhome + Teenhome.
- `Tenure_months` — time since enrolment; `Avg_Basket` = spending ÷ purchases.
- `Web_Share / Catalog_Share / Store_Share` — channel mix of each customer.
- `Deal_Share` = discount purchases ÷ all purchases (price sensitivity as a share).
- `Preferred_Channel` — the channel with the most purchases; ties → `Mixed`.
- `Prev_Accepted` — acceptances in campaigns 1–5 only. **Deliberately without `Response`**,
  because `Response` (last campaign) is what we later *predict* — including it would leak
  the answer into the model.

## 5. Skewness and the one transformation we do (section 3)

Shapiro–Wilk tests (table `08_normality.csv`) say **nothing is normally distributed** — the
spending variables are heavily right-skewed (a few big spenders). Consequences we follow
throughout: Spearman instead of Pearson correlation, Kruskal–Wallis / Mann–Whitney instead of
ANOVA / t-tests, and a **log(1+x) transform of `Total_Mnt`** before distance-based methods
(K-Means, PCA), because squared distances are dominated by huge values. Unlike the first
draft of the project, we do **not** winsorize/cap anything else — the contradictory records
were already removed in step 2.5, and what remains are genuine big spenders.

## 6. Choosing the 7 clustering features (section 4)

Clustering should describe the customer with as little redundancy as possible:

| Aspect | Feature | Why |
|---|---|---|
| who they are | `Income`, `Age`, `Children` | classic demographics |
| how much they buy | `Total_Mnt` (log), `Total_Purchases` | volume and frequency |
| how they engage | `NumWebVisitsMonth`, `NumDealsPurchases` | browsing and price sensitivity |

**Why not `Recency`?** It is uniformly distributed and correlated with *nothing* — for a
distance-based algorithm it is pure noise (silhouette drops from ≈ 0.33 to ≈ 0.25 when it is
included). It is *not* useless, though: it turns out to be one of the strongest predictors of
campaign response (section 13), so we keep it for targeting. This is a good story to tell:
the right features depend on the question.

Campaign acceptances, complaints, education and household are **deliberately excluded** so we
can later use them as an *independent* check on the segments (section 9).

The Spearman heatmap (`01_feature_correlation.png`) shows the features are mostly independent;
the one strong pair is Income × Total_Mnt (ρ = 0.86), kept because together they *define* the
purchasing-power dimension we build on. *Spearman correlation = correlation of the ranks:
measures monotone relationships and survives outliers, unlike Pearson.*

## 7. How many segments? (section 5)

Four criteria, one table (`05_choosing_k.csv`, figure `02_choosing_k.png`):

| k | silhouette | bootstrap stability (ARI) | agreement with Ward (ARI) | smallest cluster |
|---|---|---|---|---|
| 2 | **0.356** | 0.952 | 0.665 | 267 |
| **3** | 0.325 | **0.919** | 0.622 | 125 |
| 4 | 0.279 | **0.718 ⚠** | 0.431 | 84 |
| 5 | 0.269 | 0.892 | **0.782** | 44 |

- **Elbow (inertia):** no sharp bend, so it decides nothing alone. *Inertia = average squared
  distance of customers to their cluster centre; it always decreases with k, we look for a
  "knee".*
- **Silhouette (−1…1, higher = better separated):** best at k = 2 — but "rich vs poor" is too
  coarse for marketing. 0.25–0.35 at k = 3–5 means *moderately* separated segments: customers
  form a continuum, not isolated islands (we say this honestly).
- **Bootstrap stability:** re-run K-Means on 40 resampled datasets; how similar is the result
  to the original partition (adjusted Rand index, 1 = identical)? **k = 4 collapses to 0.72**
  — its clusters are partly a random-start artifact. k = 3 keeps 0.92.
- **Agreement with Ward hierarchical clustering** (a completely different algorithm):
  highest at k = 5 — a nice honest fact we report: a stable 5-segment solution exists and is
  fully analysed in the archived notebook, but the team + teacher chose the simpler k = 3.

## 8. K-Means, naming, PCA (section 6)

**K-Means** places k centroids and repeatedly assigns each customer to the nearest centroid
and moves centroids to their members' average, until stable. It needs *standardized* input
(mean 0, SD 1 per feature), otherwise Income (tens of thousands) would drown Children (0–4).
It assumes roughly ball-shaped clusters of similar size — approximately true here, checked
indirectly by the Ward agreement above.

Names are assigned from the profiles (lowest / middle / highest mean income) and a
**sanity check** is printed every run: "Moderate-Income **Mature** Customers" really is the
oldest group (mean 49.5 y vs 47.9 and 41.1 ✓).

**PCA** (principal component analysis) rotates the 7 standardized features to new,
uncorrelated axes ordered by explained variance, so we can draw 7 dimensions in 2D.
- PC1 = **49.1 %** of variance: purchasing power (Income +0.49, Total_Mnt +0.49,
  Total_Purchases +0.48; Children −0.32, web visits −0.39).
- PC2 = **22.2 %**: family / deal-seeking (NumDealsPurchases +0.70, Children +0.48, Age +0.31).
- Together **71.3 %**; the scree plot + **Kaiser criterion** (components with eigenvalue > 1
  = more than one original feature is worth) gives exactly **2** components, so the 2D picture
  is a fair summary (`13_pca_scree.png`).
- The clusters are not tight balls: Budget Families are clearly separated, the other two
  overlap along the income continuum — consistent with the modest silhouette.
- `14_parallel_coordinates.png` shows all 7 features at once (one line per customer, every
  axis rescaled to [0, 1], coloured by segment) — the "multimodal visualization" goal without
  collapsing dimensions.

## 9. Are the segments real? (section 7b — the strongest methodological part)

It is easy to "discover" differences that the clustering itself created. The fair test is on
variables the clustering **never saw** (external validation):

- Numeric: **Levene test** (are variances equal? mostly no → non-parametric territory), then
  **Kruskal–Wallis** (the non-parametric "is at least one group's distribution different?",
  generalizes Mann–Whitney to ≥ 3 groups) with **ε² effect size** (0.01 small / 0.08 medium /
  0.26 large).
- Categorical: **χ² test** (are category frequencies independent of the segment?) with
  **Cramér's V** (0–1 strength).

Result (`07_segment_validation_numeric.csv`): every variable **except Recency** differs
significantly (Bonferroni-corrected), including the external ones:

| External variable | ε² | reading |
|---|---|---|
| Avg_Basket | 0.74 | segments differ hugely in basket size |
| Deal_Share | 0.65 | …and in price sensitivity |
| Catalog_Share | 0.47 | …and in catalogue use |
| Kidhome / Teenhome | 0.46 / 0.26 | …in household composition |
| Prev_Accepted | 0.08, Response p = 0.0003 | …in campaign behaviour |
| Recency | 0.001, ns | …but not in recency (told you it's noise) |

χ² (`07_segment_validation_categorical.csv`): preferred channel V = 0.28 (clear), education
V = 0.12 (weak but significant), household type V = 0.03 (not significant). Conclusion: the
segments are meaningful **beyond** the variables that created them.

## 10. The three segments (sections 6–7)

Sizes, revenue and profiles (`07_*.csv`, heatmap `05_cluster_profile_heatmap.png`):

| | Budget Families | Moderate-Income Mature | High-Income Big Spenders |
|---|---|---|---|
| share of customers | **42.6 %** (240) | 22.2 % (125) | 35.3 % (199) |
| share of revenue | 5.5 % | 23.7 % | **70.8 %** |
| mean income / age / children | 32.4 k / 41.1 y / 1.2 | 54.1 k / **49.5 y** / 1.5 | **71.9 k** / 48.0 y / **0.4** |
| spending (2 y) / purchases | 77 / 5.4 | 629 / 15.1 | **1 180 / 18.8** |
| deal share | 33.3 % | 27.8 % | **6.2 %** |
| channel mix store/web/catalog | 57/36/8 | 47/37/16 | 45/27/**28** |
| product quirk | over-indexed on **gold**, sweets, fish | **wine = 63.8 %** of spending | over-indexed on **meat**, catalogue channel |
| response to last campaign | 9.2 % | 9.6 % | **21.6 %** |
| best past campaign | Cmp3 (7.1 %) | Cmp4 (16.8 %) | Cmp5 (18.1 %) / Cmp1 (14.6 %) |

One-sentence stories: **Budget Families** are young-ish parents with small budgets who hunt
discounts and are reachable only by cheap channels (one campaign ever reached them).
**Moderate-Income Mature Customers** are the oldest group, loyal, wine-obsessed, heavy
deal-users despite decent incomes — the "quality on sale" customer. **High-Income Big
Spenders** are affluent, child-light big-basket customers who order from the catalogue,
ignore discounts and respond to premium campaigns; they are a third of the customers and
seven tenths of the revenue.

(H1 answer to "education vs income" — one of our ⅓-questions: income rises with education —
medians Basic 24.5 k, Undergraduate 48.0 k, Postgraduate 55.4 k — but the effect is *weak*
ε² = 0.04, and with only 6 Basic customers be careful; see H1 below.)

## 11. Hypotheses H1–H7 (section 8)

All tests non-parametric (justified in section 5), all with Bonferroni correction and effect
sizes. Full summary: `08_hypotheses_summary.csv`. Figures `06`–`11`.

- **H1 — education ↔ income/household/spending** (Kruskal–Wallis over Basic / Undergraduate /
  Postgraduate, "Unknown" excluded): **supported but weak** — income and wine/meat/fish/sweets
  spending differ by education, ε² = 0.02–0.08 (small). Complaints (5 of the 6 in the whole
  dataset fall in these three education groups): far too rare to test.
- **H2 — children ↔ sweets/wine** (Spearman): our romantic hypothesis was **half wrong** —
  small children mean *less* wine (ρ = −0.61) **and less sweets too** (ρ = −0.47: budget goes
  to diapers, not candy); teens slightly increase wine (+0.17). Older customers buy more wine
  (ρ = +0.27, confirmed).
- **H3 — campaigns differ by segment & response is predictable:** **supported**, this is our
  big question — see section 13.
- **H4 — do frequent web visitors buy online?** **Not supported — they mostly browse.**
  Web visits correlate *negatively* with web purchases (ρ = −0.16) and with all purchases
  (ρ = −0.45); only the web *share* of purchases is higher (+0.51). Interpretation: people who
  visit the site a lot are low-budget browsers (window shoppers), and the web is just the
  cheapest way they occasionally buy.
- **H5 — catalogue vs web customers** (Mann–Whitney on customers with a clear preference;
  Catalog n = 33, Web n = 73): catalogue customers are **much richer** (median income 75 k vs
  51 k, rank-biserial r = 0.61 — strong) and nominally older (50 vs 45 y), though age alone
  does not survive Bonferroni.
- **H6 — who buys on discount?** **Supported, strongly**: deal share rises with small children
  (ρ = +0.72), falls with income (ρ = −0.74) and total spending (ρ = −0.70); across segments
  ε² = 0.65 (33 % / 28 % / 6 %). Price-sensitive families, full stop.
- **H7 — complainers vs recency:** **inconclusive** — the dataset contains only 6 complaints.
  Reported honestly as untestable (median recency 43 vs 48 days, p = 0.37).

*Effect-size cheat sheet: Spearman ρ and rank-biserial r — |0.1| small, |0.3| medium, |0.5|
large; Cramér's V — 0.1/0.3/0.5; ε² — 0.01/0.08/0.26. "Significant with tiny effect" is
usually uninteresting; we report both numbers everywhere.*

## 12. The targeted customer group (section 8b)

The assignment asks for "features relating to the **targeted customer group**". We define it
operationally as the customers the marketing actually targeted successfully: the **77
responders (13.7 %)** to the last campaign, and compare them to the other 487 with
Mann–Whitney + rank-biserial r (`08b_target_group_features.csv`, figure
`16_target_group_features.png`). The responder's fingerprint, strongest first:

1. **accepted campaigns before** (r = +0.51, large — the single best marker),
2. buys via **catalogue** (share r = +0.46) and less in stores (r = −0.45),
3. **spends ≈ 3.4× more** (median 1 008 vs 293) with bigger baskets (+0.33) and more gold/meat,
4. **bought recently** (median recency 30 vs 52 days, r = −0.32),
5. **fewer children / teenagers at home** (r = −0.31 / −0.26), longer tenure (+0.27),
   higher income (+0.24),
6. does **not** differ in age, web visits or web share — responders are *not* the web crowd.

Categorical: segment (Cramér's V = 0.17), preferred channel (V = 0.20) and living with a
partner (V = 0.16; 20.4 % of singles respond vs 8.0 % of customers living with a partner)
relate to responding;
education does not (p = 0.05). Note a nice subtlety: univariately, deal users respond *less*
(r = −0.21), but in the multivariate model deals get a *positive* coefficient — once income,
children and spending are held constant, deal-hunting raises response. Simpson's-paradox-ish;
we report both layers and explain the difference.

## 13. Campaigns: which worked best, for whom, and can we predict? (sections 7–9)

### 13.1 Acceptance by segment — the fair comparison

The same customers received all campaigns, so we can compare campaigns **within segments**
(`07_campaign_acceptance_rates.csv`, `08_h3_campaigns_by_segment.csv`). χ² tests per campaign:
**4 of 6 campaigns differ significantly across segments** (Cmp1, Cmp4, Cmp5, Response):

| Campaign | Budget | Mature | Big Spenders | significant? |
|---|---|---|---|---|
| Cmp1 | 0.0 % | 2.4 % | **14.6 %** | ✔ |
| Cmp2 | 0.0 % | 1.6 % | 2.5 % | ✘ (7 acceptances total) |
| Cmp3 | **7.1 %** | 2.4 % | 5.5 % | ✘ — but the only one reaching Budget Families |
| Cmp4 | 0.8 % | **16.8 %** | 14.1 % | ✔ |
| Cmp5 | 0.0 % | 0.0 % | **18.1 %** | ✔ |
| Last (Response) | 9.2 % | 9.6 % | **21.6 %** | ✔ |

Read: **Cmp1 and Cmp5 were premium/catalogue campaigns** (only the affluent responded),
**Cmp4 was a broad mid-market campaign** (worked for Mature + Big Spenders), and **Cmp3 was
the only campaign that ever reached Budget Families**. Campaigns clearly had different,
implicit audiences — which changes how "best" must be answered.

### 13.2 Overall league table (with a warning)

`08_h3_campaign_league.csv` — overall acceptance with 95 % Wilson confidence intervals
(a better CI than textbook "±1.96·SD" for small proportions near 0):

| Rank | Campaign | Accepted | Rate [95 % CI] | Best segment (its rate) |
|---|---|---|---|---|
| 1 | Last (Response) | 77 | **13.7 % [11.1, 16.7]** | Big Spenders (21.6 %) |
| 2 | Cmp4 | 51 | 9.0 % [6.9, 11.7] | Mature (16.8 %) |
| 3 | Cmp5 | 36 | 6.4 % [4.7, 8.7] | Big Spenders (18.1 %) |
| 4 | Cmp1 | 32 | 5.7 % [4.1, 7.9] | Big Spenders (14.6 %) |
| 5 | Cmp3 | 31 | 5.5 % [3.9, 7.7] | Budget (7.1 %) |
| 6 | Cmp2 | 7 | 1.2 % [0.6, 2.5] | — |

**Warning that belongs on the slide:** the campaigns targeted different audiences, so the
overall totals rank *reach*, not quality — a campaign aimed at everybody beats a niche
campaign by construction. The fair verdict is per segment (13.1). Overall: the last campaign
was the most effective, and **Cmp4 is the best of the five numbered ones even after
segment-mixing effects**.

**McNemar's test** (`08_h3_campaign_mcnemar.csv`) answers "do two campaigns differ *on the
same customers*?" — it looks only at customers who accepted one but not the other (paired
design, more powerful than comparing two loose percentages). After Bonferroni (15 pairs):
**Cmp2 differs from every other campaign** (genuinely bad), and every campaign differs from
the last one; Cmp4 vs Cmp1 (p = 0.013) and Cmp4 vs Cmp5 (p = 0.059) are *not* significant
after correction — so the Cmp1/3/4/5 differences are real across segments (13.1) but we
cannot rank them cleanly overall. Honest wording beats false precision.

### 13.3 Predicting who responds (logistic regression + random forest)

Target: `Response` (13.7 % positive — **imbalanced**). Predictors: 12 behavioural/demographic
variables (note `Prev_Accepted` excludes the target itself). Models: logistic regression
(interpretable) and random forest (flexible), each with 5-fold **cross-validation** — split
customers into 5 parts, always train on 4 and test on the held-out 5th, so no customer is
ever scored by a model that studied them.

**Metrics for the imbalanced target.** ROC AUC answers "does a random responder get a higher
score than a random non-responder?" — with only 13.7 % positives it flatters models, because
ranking the huge majority well is easy. **PR-AUC** (average precision) instead focuses purely
on the responders, and its "nothing learned" baseline equals the positive share (0.137):

| Model | ROC AUC | PR-AUC |
|---|---|---|
| logistic regression | 0.835 ± 0.070 | **0.573 ± 0.123** |
| logistic regression (class-balanced) | 0.837 | 0.572 |
| random forest | 0.859 ± 0.051 | 0.569 ± 0.086 |
| random forest (class-balanced) | 0.853 | 0.553 |

(`class_weight="balanced"` multiplies the loss of minority-class errors so the 86 % majority
can't drown the 14 % — it barely moves anything here, which is itself reassuring.) Curves in
`15_response_pr_curves.png` (out-of-fold predictions, so nothing can overfit). Verdict:
**response is genuinely predictable** — PR-AUC ≈ 0.57 is ~4× the baseline of 0.14; RF's
slight ROC edge buys nothing (its odds ratios are not interpretable anyway), so LR remains
the reporting model.

**Who responds** — odds ratios per 1 SD (`08_h3_response_odds_ratios.csv`):

- **previous acceptances ×2.8** — responders respond again (strongest),
- **long tenure ×1.6**, **deal purchases ×1.5**, web visits ×1.2, income ×1.1,
- **high recency ×0.47** (customers who bought recently respond ~2× more),
- **living with a partner ×0.6**, **teenager at home ×0.44**.

Income itself is weak — affluent segments respond more mostly *because* they contain more
past responders and fewer children, not because of income per se. This is exactly the
targeting rule in section 14.

### 13.4 Factors affecting the purchase method of choice (assignment goal, section 9)

Multinomial logistic regression on customers with a clear preferred channel (Store 389 =
reference / Web 73 / Catalog 33), bootstrap 95 % CIs on odds ratios per 1 SD
(`09_channel_odds_ratios.png/.csv`):

- **Web instead of Store:** website visits **OR ≈ 6.1**, total spending OR ≈ 5.3; shorter
  tenure 0.6. (Income alone is not significant once Total_Mnt is in — collinearity, ρ = 0.86;
  read them as one purchasing-power factor.)
- **Catalogue instead of Store:** total spending **OR ≈ 14**, age ×1.6 per year-SD, and
  **kid at home OR = 0.04 [0.01–0.11]** — *no customer with a small child prefers the
  catalogue*; the effect is essentially a rule, not a tendency.
- Combined with H4/H5: **money moves customers from store to catalogue, small children pin
  them to the store, browsing + deal-hunting pushes them to the web.**
- Limitation we state: the model's CV accuracy (0.778) does not beat "always guess Store"
  (0.786) — with an 86/10/4 channel split, plain accuracy favours the majority; the bootstrap
  ORs and the χ²/ε² differences in channel shares are the evidence we stand on, and the small
  Catalog group means its CIs are wide.

## 14. Recommendations (section 9 + `09_segment_recommendation_inputs.csv`)

| Segment | Who / value | What to do |
|---|---|---|
| **High-Income Big Spenders** (35 % of customers, **71 % of revenue**) | affluent, no small kids, catalogue lovers, ignore discounts, respond 21.6 % | Top priority in every campaign. Premium catalogue, wine+gourmet bundles, loyalty/VIP programme **instead of** discounts. Cmp5-style offers. |
| **Moderate-Income Mature** (22 % / 24 %) | oldest, loyal, wine = 64 % of spending, 28 % of purchases on deal, respond to Cmp4 | Wine club / subscription, quality-with-discount promotions, catalogue + web offers; family-sized formats for the ones with teens. |
| **Budget Families** (43 % / 5.5 %) | young parents, 1/3 of purchases discounted, almost unreachable by mail campaigns (only Cmp3 got them, 7 %) | Exclude from costly campaigns; cheap digital channels, personalised coupons, bulk family packs, child-oriented offers; improve web conversion (they browse the most). |

**Targeting rule from the model** (works across segments): prioritize customers who accepted
earlier campaigns, bought recently (low `Recency`), have long tenure, and have no partner /
no teenagers at home. **Best next-campaign guess:** Cmp4-style broad offer for Mature +
Spenders, Cmp3-style discount promo for Budget Families; retire anything Cmp2-like.
Typical targeted customer (section 12): past responder, catalogue buyer, big basket, bought
in the last month, no kids at home, income ~65 k.

## 15. Limitations — say them before the teacher does

- **Silhouette 0.25–0.35:** segments are a useful partition of a continuum, not natural
  islands; k = 3 vs k = 5 is partly a business choice (both defensible; k = 4 is not).
- **Cross-sectional data:** everything is association, **never causation** ("catalogue
  customers are richer" ≠ "catalogue makes you rich").
- **n = 564** after cleaning; some groups are tiny (33 catalogue-preferrers, 6 Basic-educated,
  6 complainers, 5 campaigns' acceptances in the single digits) → wide CIs, tests without
  power; H7 is simply not decidable.
- **Only ~6 events per predictor** in the response model (77 responders / 12 predictors) —
  below the textbook rule of 10–20, which is why we never trust the coefficients alone and
  always cross-validate; the archived notebook additionally ran a Box–Tidwell
  linearity-of-log-odds check (passed) in statsmodels.
- The channel model cannot beat majority-class accuracy — stated in 13.4; ORs + external χ²
  are the real evidence.
- Campaign costs/revenues per acceptance are not in the data, so "best campaign" = best
  **conversion within its audience**, not most profitable. And "what happens in ten years"
  (meeting note) cannot be modelled from a single snapshot — beyond a tenure/recency cohort
  hint we deliberately don't speculate.

## 16. Figure & table map (where to grab what for the slides)

| Question | Figure | Table |
|---|---|---|
| what was wrong with the data | — | `01_missing_values_raw`, `02_cleaning_log`, `02_mahalanobis_outliers` |
| why imputation is OK | — | `02_missingness_test` |
| feature selection | `01_feature_correlation` | `04_feature_correlation`, `03_outliers_and_skewness` |
| why k = 3 | `02_choosing_k` | `05_choosing_k` |
| segments in 2D / all dims | `03_pca_clusters`, `13_pca_scree`, `14_parallel_coordinates` | `06_pca_loadings`, `06_pca_explained_variance` |
| segment profiles | `05_cluster_profile_heatmap`, `04_purchase_channels` | `07_*` (sizes, metrics, spending, shares, education…) |
| segments are real | — | `07_segment_validation_numeric/_categorical` |
| the 7 hypotheses | `06_h1`…`11_h6` | `08_h1…h6`, `08_hypotheses_summary` |
| campaigns per segment | `08_h3_campaigns` | `07_campaign_acceptance_rates`, `08_h3_campaigns_by_segment` |
| which campaign best overall | — | `08_h3_campaign_league`, `08_h3_campaign_mcnemar` |
| predicting response | `15_response_pr_curves` | `08_h3_model_metrics`, `08_h3_response_odds_ratios` |
| targeted group fingerprint | `16_target_group_features` | `08b_target_group_features/_categorical` |
| purchase channel factors | `12_channel_odds_ratios`, `10_h5_channel_age_income` | `09_channel_odds_ratios`, `08_h4/h5…` |
| recommendations | — | `09_segment_recommendation_inputs` |

## 17. Mini-glossary (for the oral exam)

- **p-value:** if the null hypothesis were true, the chance of seeing data at least this
  extreme. Not "the probability the hypothesis is true".
- **Bonferroni correction:** significance threshold ÷ number of tests, guards against
  finding fake effects when testing many things.
- **Effect size (ρ, r, ε², Cramér's V):** *how big* the difference is, independent of sample
  size; significance only says *whether* a difference exists.
- **Spearman ρ:** correlation of ranks; robust to outliers and non-linearity.
- **Mann–Whitney U / Kruskal–Wallis:** non-parametric "do the groups differ" tests for
  2 / ≥ 3 groups; no normality assumption.
- **Levene:** are variances equal across groups (a classical ANOVA precondition — violated
  here, another reason for non-parametrics).
- **χ² test / Cramér's V:** association between categorical variables / its size.
- **Inertia, silhouette, elbow:** cluster tightness / cluster separation quality / plotting
  inertia against k.
- **ARI (adjusted Rand index):** agreement of two partitions of the same customers, chance-
  corrected; here used for bootstrap stability and K-Means-vs-Ward comparison.
- **PCA, eigenvalue, Kaiser:** variance-maximizing rotation; an eigenvalue = variance a
  component carries; Kaiser keeps components carrying more than one raw feature.
- **Odds ratio (OR):** multiplicative change in the odds of an outcome per 1 SD of the
  predictor; OR = 1 means no effect. If the 95 % CI crosses 1, it's not significant.
- **Cross-validation:** train/test split repeated over folds; nothing is evaluated on data
  the model studied.
- **ROC AUC vs PR-AUC:** ranking quality over all customers vs ranking quality focused on
  the rare positives; use PR-AUC (baseline = positive share) when classes are imbalanced.
- **KNN imputation / Mahalanobis distance:** fill gaps from similar customers / how strange
  is a whole *combination* of values, not one value.
