# Goals

This is the planning/checklist file for the seminar work. The **canonical analysis** is
`customer_research.py` (Efra's pipeline, k = 3 segmentation, enriched with the valuable parts
of Meiirim's notebook). Superseded versions are stored in `archive/` and are not used anymore.
Every method and every result is explained in plain English in **`EXPLANATION.md`**.

Run `python3 customer_research.py`. The console output is split into numbered sections
(`1.`–`9.`, plus `7b.` and `8b.`). All figures are saved in `results/figures/` and all
tables in `results/tables/`.

## Suggested goals from the file
- [x] Application of appropriate data pre-processing methods for subsequent valid data analysis

  We inspected the raw data (missing values, duplicates, ranges) and logged every cleaning
  step with the number of affected records (600 → 564 customers): dropped constant columns
  (`Z_CostContact`, `Z_Revenue`), set invalid `Year_Birth` values (< 1920, incl. the code −1;
  82 values) to missing, removed 22 customers whose whole behavioural record was missing,
  11 duplicated customers stored under another ID (keeping the most complete copy) and 3
  contradictory records found by the multivariate Mahalanobis distance. Before imputing we
  tested that the missingness is random (Mann–Whitney, no significant difference after
  Bonferroni), then imputed `Year_Birth` and `Income` with KNN (k = 5) — median imputation
  would have created an artificial age peak — and gave `Education` (110) and
  `Marital_Status` (148) an explicit "Unknown" category. `Age` uses the reference year 2014
  taken from the latest `Dt_Customer`. Skewness was checked with Shapiro–Wilk; only the most
  skewed clustering variable (`Total_Mnt`) is log-transformed, and all clustering features
  are standardized because K-Means and PCA are distance/variance based.
  <details>
    <summary><b>What to write and where to find it</b></summary>

    **Console:** sections `1. DATA INSPECTION`, `2. DATA PRE-PROCESSING & CLEANING LOG` and `3. OUTLIERS & SKEWNESS`.

    **Files:** `results/tables/01_missing_values_raw.csv`, `01_describe_raw.csv`, `02_cleaning_log.csv`, `02_missingness_test.csv`, `02_mahalanobis_outliers.csv`, `02_imputed_numeric_values.csv`, `03_outliers_and_skewness.csv`

    **What to put in the report:**
    - Dataset size and what was wrong with it: number of missing values per column (section 1), 82 invalid `Year_Birth` values (< 1920 or −1), 22 customers with ALL behavioural columns missing at once (not a random gap), 11 duplicates hidden under different IDs, 2 constant columns.
    - How each problem was handled and why: constant columns dropped, invalid birth years → KNN imputation (k = 5, on standardized demographics + spending; robust against the artificial "everyone of the same age" peak of median imputation), behavioural blanks dropped (imputing them would invent whole customers), duplicates deduplicated keeping the most complete copy, 3 contradictory records (e.g. income 2 447 with 1 725 spent on meat) removed via Mahalanobis distance with χ² (0.9999, df = 12) cut-off.
    - Justification of imputation: 24 Mann–Whitney tests of "customers with vs. without a missing value" — none significant after Bonferroni → missing at random, imputation does not bias the analysis.
    - How `Age` was computed (reference year 2014, taken from the latest `Dt_Customer` year, printed in section 2).
    - Marital status grouped into `Living_With` = Partner / Single / Unknown and education into `Edu_Level` = Basic / Undergraduate / Postgraduate / Unknown.
    - Outliers and skewness (section 3, table `03_outliers_and_skewness.csv`): no variable is normally distributed (Shapiro–Wilk), `Total_Mnt` is right-skewed → log1p transform for modelling only; the remaining high values are genuine big spenders (proved by the Mahalanobis analysis), so nothing else is capped.
    - Scaling: all clustering features standardized (`StandardScaler`) because K-Means and PCA are distance/variance based.

    </details>

- [x] Selection of the features relating to the targeted customer group

  Two levels. (1) For the whole customer base: seven features describing who the customer is
  (`Income`, `Age`, `Children`), how much they buy (`Total_Mnt`, `Total_Purchases`) and how
  they engage (`NumWebVisitsMonth`, `NumDealsPurchases`), some engineered from raw columns;
  the Spearman heatmap shows they carry mostly independent information. `Recency` was
  deliberately excluded from clustering (uniformly distributed, uncorrelated with everything
  → pure noise for K-Means) but kept for campaign targeting. (2) For the targeted group in
  the marketing sense — the 77 customers (13.7 %) who accepted the last campaign — section
  8b screens every feature (Mann–Whitney + rank-biserial r): responders are characterized by
  previous campaign acceptance (r = +0.51), catalogue share (+0.46), higher spending (+0.33),
  lower recency (−0.32) and fewer children (−0.31). Variables not used for clustering
  (campaigns, complaints, education, household) are kept to describe and validate segments.

  <details>
    <summary><b>What to write and where to find it</b></summary>

    **Console:** section `4. FEATURE SELECTION` and `8b. TARGET CUSTOMER GROUP`.

    **Files:** `results/figures/01_feature_correlation.png`, `16_target_group_features.png`, `results/tables/04_feature_correlation.csv`, `08b_target_group_features.csv`, `08b_target_group_categorical.csv`, `03_outliers_and_skewness.csv`

    **What to put in the report:**
    - Define the targeted customer group first (all customers of the company, split into segments for marketing; plus the concrete "targeted group" = responders to the last campaign).
    - List the 7 clustering features (`Income`, `Age`, `Total_Mnt`, `Total_Purchases`, `Children`, `NumWebVisitsMonth`, `NumDealsPurchases`) and why each is relevant: who the customer is (income, age, children), how much they buy (total spending, purchases), how they engage (web visits, discount/deal-seeking = price sensitivity).
    - Explain engineered features (`Total_Mnt`, `Total_Purchases`, `Children`): they summarize several raw columns into one meaningful variable.
    - Explain why `Recency` is NOT clustered with (uniform, uncorrelated — noise) but IS used for targeting, and why `NumDealsPurchases` replaced it (adds price sensitivity; silhouette improves from ≈ 0.25 to ≈ 0.33).
    - Use the correlation heatmap to show the features are not redundant (biggest pair: `Income`×`Total_Mnt` ρ = 0.86 — kept, they define the main purchasing-power axis).
    - Describe the targeted group's features from 8b (top rank-biserial effects + Cramér's V for segment/channel/preference).

    </details>

- [x] Identifying and interpreting different groups of customers with similar/different „characteristics“

  K-Means clustering (k = 3, fixed by team + teacher decision) is supported by elbow,
  silhouette (0.325, second-best after the too-coarse k = 2), bootstrap stability
  (ARI = 0.919) and agreement with Ward hierarchical clustering; k = 4 is provably unstable
  (ARI drops to 0.718) and the stable k = 5 alternative is archived in Meiirim's notebook.
  The segments are visualized with PCA (49.1 % + 22.2 = 71.3 % of variance) and named from
  their profiles — the sanity check confirms "Moderate-Income Mature Customers" really is
  the oldest group (mean 49.5 years). Kruskal–Wallis/χ² validation (section 7b) proves the
  segments differ significantly also on variables NOT used for clustering (average basket
  ε² = 0.74, deal share ε² = 0.65, catalogue share ε² = 0.47, preferred channel V = 0.28).

  <details>
    <summary><b>What to write and where to find it</b></summary>

    **Console:** sections `5. CHOOSING THE NUMBER OF CLUSTERS`, `6. CLUSTERING & PCA`, `7. SEGMENT PROFILES` and `7b. STATISTICAL VALIDATION OF THE SEGMENTS`.

    **Figures:** `02_choosing_k.png`, `03_pca_clusters.png`, `13_pca_scree.png`, `14_parallel_coordinates.png`, `04_purchase_channels.png`, `05_cluster_profile_heatmap.png`

    **Tables:** `05_choosing_k.csv`, `06_pca_loadings.csv`, `06_pca_explained_variance.csv`, `07_segment_sizes.csv`, `07_summary_metrics.csv`, `07_spending_by_category.csv`, `07_spending_share_by_category.csv`, `07_campaign_acceptance_rates.csv`, `07_other_behaviour.csv`, `07_education_by_cluster.csv`, `07_living_with_by_cluster.csv`, `07_segment_validation_numeric.csv`, `07_segment_validation_categorical.csv`

    **What to put in the report:**
    - **Why 3 clusters:** use `02_choosing_k.png` / `05_choosing_k.csv` (elbow + silhouette + bootstrap stability + agreement with Ward). Honest line: silhouette is highest at k = 2 (0.356) but that split is only "rich vs poor"; k = 3 keeps a good silhouette (0.325) and stability (0.919), k = 4 is not reproducible (0.718), k = 5 is a stable but less parsimonious alternative (analysed in the archived notebook).
    - **PCA (`03_pca_clusters.png`, `13_pca_scree.png`):** PC1 49.1 % = purchasing power (Income, Total_Mnt, Total_Purchases positive; Children, web visits negative), PC2 22.2 % = family/deal axis (NumDealsPurchases, Children, Age); Kaiser says 2 dimensions. Say whether clusters look separated or overlapping.
    - **Segment sizes:** Budget Families 240 (42.6 %), High-Income Big Spenders 199 (35.3 %), Moderate-Income Mature 125 (22.2 %) — `07_segment_sizes.csv`.
    - **Profile of each segment:** heatmap `05_cluster_profile_heatmap.png` (red = above average) + `07_summary_metrics.csv`; describe each group in one sentence. Sanity check of names already printed in section 6 (Mature = oldest ✓).
    - **Validation (7b):** every variable except `Recency` differs significantly across segments; stress that variables NOT used for clustering differ too (Avg_Basket ε² = 0.74, Deal_Share ε² = 0.65, Catalog_Share ε² = 0.47, Preferred_Channel Cramér's V = 0.28, education weak V = 0.12, household not significant) → the segmentation is meaningful beyond the variables that created it.
    - **Behaviour beyond clustering:** product mix (`07_spending_share_by_category.csv`: Mature spend 63.8 % on wine, Budget over-index on gold), channels (`04_purchase_channels.png`), campaign response (`07_campaign_acceptance_rates.csv`), discounts/complaints (`07_other_behaviour.csv`), education/household (`07_education_by_cluster.csv`, `07_living_with_by_cluster.csv`).

    </details>
- [x] Identifying the factors affecting selected method of purchase

  Solved in section 9 + hypotheses H4/H5. Each customer gets a `Preferred_Channel`
  (Store 389, Web 73, Catalog 33, Mixed 69). A multinomial logistic regression (Store =
  reference, bootstrap 95 % CIs on odds ratios per 1 SD) shows: **web instead of store** is
  driven by website visits (OR ≈ 6.1) and total spending (OR ≈ 5.3); **catalogue instead of
  store** by spending (OR ≈ 14), older age (OR ≈ 1.6) and — with a decisive OR = 0.04 —
  NOT having a small child at home. Hypothesis H4 adds that frequent browser-customers buy
  less overall (only the web *share* rises), H5 that catalogue customers are much richer
  than web customers (median 75k vs 51k, r = 0.61). The channel differences across segments
  (Catalog_Share ε² = 0.47, `Preferred_Channel` χ² V = 0.28) close the loop with segmentation.

- [x] Summarizing the recommendations for effective marketing of the products to particular groups of customers

  The summary table `09_segment_recommendation_inputs.csv` (section 9) puts per segment: size,
  revenue share, income, children, deal share, channel mix, over-indexed product and channel,
  the best past campaign and the last-campaign response rate; §12 of `EXPLANATION.md` turns it
  into concrete per-segment recommendations plus a targeting rule taken from the response
  model (previous acceptances, recency, tenure, no teenagers).

- [x] Effective visualization of measured multimodal data

  Cross-cutting goal — it underlines all other tasks rather than being a separate analysis.
  Evidence: every figure is saved in one consistent style; the 7-dimensional customer data are
  shown three complementary ways — PCA scatter with explained-variance axes (+ loadings table,
  scree plot with Kaiser criterion), a **parallel-coordinates plot** `14_parallel_coordinates.png`
  that shows all 7 dimensions at once without collapsing them, and profile heatmaps (correlation,
  z-score segment profile, campaign acceptance). A PCA **biplot** variant is available in the
  archived notebook if we want it for the presentation.

- [x] ... (no limits :-)

  Covered by the seven hypothesis tests H1–H7 (section 8), the target-group screening (8b),
  the campaign league table with McNemar tests, and the PR-AUC/model comparison — see
  `EXPLANATION.md` §10–§13.

## Structure of the repo now
```
customer_research.py     <- canonical analysis (Efra v2 + merged notebook parts = v3)
EXPLANATION.md           <- plain-English walkthrough of every method and result
GOALS.md / checklist.md  <- planning + oral-exam prep
customer_personality_Final.csv
results/figures, results/tables   <- generated outputs (regenerated by running the script)
presentation/            <- the talk: customer_research_vmm.pptx + make_pptx.py generator (edit script, re-run)
archive/                 <- superseded: v1 script, Meiirim's k=5 notebook + figures, old results
VMM_Projects2026.pdf     <- assignment
```

## Efra's work
- [x] Preferred purchase segments across customer segments — now part of the canonical script (sections 6–7, 9).
- [x] Customer segments visualized in PCA — now part of the canonical script (section 6; scree + parallel coordinates added in v3).

## Carmen's suggestions of what could we find more
1. [x] Relationship between education and income, kids/teenhome, complain, product amounts → **H1** (KW test): education related to income and wine/meat/fish/sweets spending, but the effect is weak (ε² ≈ 0.04–0.08); complaints too rare to test.
2. [x] Kids/teens/age vs sweets or wine → **H2** (Spearman): more children means LESS wine (ρ = −0.61) *and* less sweets (ρ = −0.47 — hypothesis partly wrong); older customers buy more wine (ρ = +0.27).
3. [x] Which campaign worked best and for which segments; predictability → **H3 + league table + McNemar + 8b**: campaigns differ significantly by segment (4/6), overall ranking (Response 13.7 % > Cmp4 9.0 % > Cmp5 6.4 % > Cmp1 5.7 % > Cmp3 5.5 % > Cmp2 1.2 %, with targeting caveat), response predictable (ROC AUC 0.84/0.86, PR-AUC ≈ 0.57 vs baseline 0.14).
4. [x] Web visitors also buy online, or just browse? → **H4**: they just browse — visits correlate negatively with web purchases (ρ = −0.16) and negatively with all purchases (ρ = −0.45); only the web *share* is higher (+0.51).
5. [x] Are catalogue customers older or richer than web customers? → **H5**: much richer (75k vs 51k, strong r = 0.61), nominally older (50 vs 45) but not significant after Bonferroni.
6. [x] Who is buying in discounts? → **H6**: deal share strongly higher with children (ρ = +0.72) and lower income (ρ = −0.74); by segment 33 % / 28 % / 6 % (ε² = 0.65).
7. [x] Relationship between `Complain` and `Recency`? → **H7**: inconclusive — only 6 complaints in the data; reported as such.

<details><summary><h2>Data structure</h2></summary>

`customer_personality_Final.csv` – summarises data on the target customer group in terms of
demographic characteristics, shopping habits, etc..:
- `ID`: customer’s ID
- `Year_Birth`: customer’s birth year
- `Education`: customer’s education level
- `Marital_Status`: customer’s marital status
- `Income`: customer’s yearly household income
- `Kidhome`: number of children in customer’s household
- `Teenhome`: number of teenagers in customer’s household
- `Dt_Customer`: date of customer’s enrollment with the company
- `Recency`: number of days since customer’s last purchase
- `Complain`: 1 if the customer complained in the last 2 years, 0 otherwise
- `MntWines`: Amount spent on wine in last 2 years
- `MntFruits`: Amount spent on fruits in last 2 years
- `MntMeatProducts`: Amount spent on meat in last 2 years
- `MntFishProducts`: Amount spent on fish in last 2 years
- `MntSweetProducts`: Amount spent on sweets in last 2 years
- `MntGoldProds`: Amount spent on gold in last 2 years
- `NumDealsPurchases`: Number of purchases made with a discount
- `AcceptedCmp1`: 1 if customer accepted the offer in the 1st campaign, 0 otherwise
- `AcceptedCmp2`: 1 if customer accepted the offer in the 2nd campaign, 0 otherwise
- `AcceptedCmp3`: 1 if customer accepted the offer in the 3rd campaign, 0 otherwise
- `AcceptedCmp4`: 1 if customer accepted the offer in the 4th campaign, 0 otherwise
- `AcceptedCmp5`: 1 if customer accepted the offer in the 5th campaign, 0 otherwise
- `Response`: 1 if customer accepted the offer in the last campaign, 0 otherwise
- `NumWebPurchases`: Number of purchases made through the company’s website
- `NumCatalogPurchases`: Number of purchases made using a catalogue
- `NumStorePurchases`: Number of purchases made directly in stores
- `NumWebVisitsMonth`: Number of visits to company’s website in the last month
</details>

# Notes from the meeting

How many values were missing, which methods did we use to handle with them…

Which category of people buy most – which parameters are most important for the person to buy something

Hypothesis of what the shop is – does it sell to rich people or bucket f. e.? → typical buyer (and his threshold for features, like min max income, percentages of such consumer of the ratio of all customers…)

Education vs income → like 1/3 of big question

We have to answer like 3-4 big questions

eta, kmean, pca(+biplot), umap…

What will happen in ten years → bankruptcy? Bigger profit?

First on presentation → explain the dataset → basic parameters, statistical dependencies, which features are there, what does it show to us, missing values, how we imputed them, 

10 mins presentation + 5 mins questions
