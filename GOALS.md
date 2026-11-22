# Goals

Run `python3 customer_research.py`. The console output is split into numbered sections (`1.` – `7.`). All figures are saved in `results/figures/` and all tables in `results/tables/`.

## Suggested goals from the file
- [x] Application of appropriate data pre-processing methods for subsequent valid data analysis

  We inspected the raw data (missing values, duplicates, ranges) and cleaned it in a logged sequence (600 → 564 customers): dropped the 2 constant columns, set 82 invalid birth years (−1, 1893–1900) to missing, removed 22 customers with no spending/channel data at all, removed 11 duplicate customers stored under a different ID, and removed 3 contradictory records found with the Mahalanobis distance (χ² cut-off p = 0.9999). A Mann–Whitney test showed the remaining missing values are random, so `Year_Birth` and `Income` were imputed with KNN (k = 5) and `Education` / `Marital_Status` got an "Unknown" category. `Total_Mnt` is log-transformed and all clustering features are standardized.
  <details>
    <summary><b>What to write and where to find it</b></summary>

    **Console:** sections `1. DATA INSPECTION`, `2. DATA PRE-PROCESSING & CLEANING LOG` and `3. OUTLIERS & SKEWNESS`.

    **Files:** `results/tables/01_missing_values_raw.csv`, `01_describe_raw.csv`, `02_cleaning_log.csv`, `02_mahalanobis_outliers.csv`, `02_missingness_test.csv`, `02_imputed_numeric_values.csv`, `03_outliers_and_skewness.csv`

    **What to put in the report:**
    - Dataset size and what was wrong with it: number of missing values per column (section 1), 82 invalid `Year_Birth` values, 22 empty records, 11 duplicates under another ID, 3 contradictory records (`02_cleaning_log.csv`).
    - Why not the median: ~14 % of birth years are invalid, so the median would give all of them the same age (artificial peak). KNN takes the age of the 5 most similar customers. The missingness test (`02_missingness_test.csv`, no significant row) shows that imputation does not bias the results.
    - Why Mahalanobis and not IQR: the IQR rule flags ~100 genuine big spenders. Mahalanobis looks at the combination of values and finds only 3 impossible records (e.g. income 2 447 with 1 725 spent on meat and 28 catalogue purchases) — see `02_mahalanobis_outliers.csv`.
    - How `Age` was computed (reference year printed in section 2, taken from the latest `Dt_Customer` year).
    - Marital status grouping into `Partner` / `Single` / `Unknown` / `Other`.
    - Skewness (section 3): `Total_Mnt` is right-skewed and is log-transformed for modelling (`skew_raw` vs `skew_after_processing`).
    - Scaling: all features were standardized (`StandardScaler`) because K-Means and PCA are distance/variance based.

    </details>

- [x] Selection of the features relating to the targeted customer group

  We selected seven features describing who the customer is (`Income`, `Age`, `Children`), how much they buy (`Total_Mnt`, `Total_Purchases`) and how they behave (`NumDealsPurchases` = price sensitivity, `NumWebVisitsMonth` = online engagement), some of them aggregated from the raw columns. `Recency` was replaced by `NumDealsPurchases` because it is uniformly distributed and uncorrelated with everything else, i.e. noise for clustering (silhouette for k = 3 rises from ~0.25 to 0.33 without it); it is still used for campaign response (H3). Variables not used for clustering (channels, campaigns, complaints, education, household) are kept to describe and validate the segments afterwards.

  <details>
    <summary><b>What to write and where to find it</b></summary>

    **Console:** section `4. FEATURE SELECTION - correlation of the clustering features`.

    **Files:** `results/figures/01_feature_correlation.png`, `results/tables/04_feature_correlation.csv`, `results/tables/03_outliers_and_skewness.csv`

    **What to put in the report:**
    - Define the targeted customer group first (e.g. all customers of the company, to be split into segments for marketing).
    - List the 7 clustering features (`Income`, `Age`, `Children`, `Total_Mnt`, `Total_Purchases`, `NumDealsPurchases`, `NumWebVisitsMonth`) and explain why each is relevant: who the customer is (income, age, children), how much they buy (total spending, purchases), how they behave (discount purchases, web visits). Explain why `Recency` was left out (see above).
    - Explain engineered features (`Total_Mnt`, `Total_Purchases`, `Children`): they summarize several raw columns into one meaningful variable.
    - Use the correlation heatmap to show that the features are not redundant. Point out the pairs with high correlation (probably `Income` with `Total_Mnt`) and state whether you kept both and why.
    - Explain what was deliberately NOT used for clustering (campaign acceptance, complaints, education, household type, discount purchases) and that these are used afterwards to describe the segments (see next point).

    </details>

- [x] Identifying and interpreting different groups of customers with similar/different „characteristics“

  K-Means clustering (k = 3: silhouette 0.33, bootstrap stability 0.93, i.e. the segments are reproducible; k = 2 only splits "rich vs poor" and k = 4 is unstable, 0.69) splits customers into three segments: Budget Families (43 %), Moderate-Income Mature Customers (22 %, the most deal-oriented group) and High-Income Big Spenders (35 %, 71 % of all revenue), which are visualized with PCA and named from their profiles. Each segment is described by its size, income, age, children, spending, preferred channel and web visits, and by variables outside the clustering (spending mix, campaign acceptance, complaints, discount purchases, education, household). This interpretation will be extended by the follow-up questions.

  <details>
    <summary><b>What to write and where to find it</b></summary>

    **Console:** sections `5. CHOOSING THE NUMBER OF CLUSTERS`, `6. CLUSTERING & PCA` and `7. SEGMENT PROFILES`.

    **Figures:** `02_choosing_k.png`, `03_pca_clusters.png`, `04_purchase_channels.png`, `05_cluster_profile_heatmap.png`

    **Tables:** `05_choosing_k.csv`, `06_pca_loadings.csv`, `07_segment_sizes.csv`, `07_summary_metrics.csv`, `07_spending_by_category.csv`, `07_campaign_acceptance_rates.csv`, `07_other_behaviour.csv`, `07_education_by_cluster.csv`, `07_living_with_by_cluster.csv`

    **What to put in the report:**
    - **Why 3 clusters:** use `02_choosing_k.png` / `05_choosing_k.csv` (elbow + silhouette). Be honest if the scores are low or another k looks better, and say why 3 is still a practical choice.
    - **PCA graph (`03_pca_clusters.png`):** state how much variance PC1 and PC2 explain (section 6) and what the axes mean using `06_pca_loadings.csv` (which features have the largest weights). Say whether the clusters are visibly separated or overlap.
    - **Segment sizes:** share of customers in each segment (`07_segment_sizes.csv`).
    - **Profile of each segment:** use the heatmap (`05_cluster_profile_heatmap.png`, red = above average, blue = below) and `07_summary_metrics.csv` to describe each group in a sentence (income, age, children, spending, web visits, recency).
    - **Check the cluster names** against these tables. The names are assigned automatically from income and number of children, so make sure they really describe the groups (especially "Mature Customers": check the `Age` column).
    - **Behaviour beyond clustering:** favourite product categories (`07_spending_by_category.csv`), preferred purchase channel (`04_purchase_channels.png`), campaign response per campaign (`07_campaign_acceptance_rates.csv`), discount use and complaints (`07_other_behaviour.csv`), education and household (`07_education_by_cluster.csv`, `07_living_with_by_cluster.csv`).
    - **Recommendation per segment:** who they are, how they shop, and what to offer them (e.g. which campaign worked best for which group, which channel to use).

    </details>
- [ ] Identifying the factors affecting selected method of purchase

  Partly answered by hypotheses H4 (web visitors) and H5 (catalogue vs web customers) in `HYPOTHESES.md`; the full multinomial model is in `customer_research_analysis_2.ipynb`, section 7.
- [ ] Summarizing the recommendations for effective marketing of the products to particular groups of
customers
- [ ] Effective visualization of measured multimodal data
- [ ] ... (no limits :-)

## Efra's work
- [x] Preferred purchase segments across customer segments
- [x] Customer segments visualized in PCA
 
## Carmen's suggestions of what could we find more
1. Is there any relationship between education and, f. e., income, kid/teenhome, complain, amount of wine, fruits, vegetables, meat, fish, sweet, gold products?
2. What is the relationship between how many kids/teens are in the household or what's the customer's age, and number of sweets or wine purchased?
3. Which campaign worked best and for which segments? Is it possible to predict it (logreg or random forest)?
4. Do people visiting web often also buy things online or do they just look at the goods they will purchase in the shop?
5. Are catalogue customers older or richer than web customers?
6. Who is buying in discounts?
7. Relationship between `Complain` and `Recency`?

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
