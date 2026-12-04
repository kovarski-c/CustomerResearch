Questions we should be able to answer orally about the canonical analysis
(`customer_research.py`, k = 3). Numbers below match the current outputs in `results/` —
if we ever change the pipeline, regenerate and update them.

### 1. What the PCA picture is about (Efra)

Because we group customers across 7 variables at once, we cannot draw a 7-dimensional chart,
so PCA compresses those 7 (standardized) features into 2 summary axes that together retain
**71.3 %** of the original variance (PC1 49.1 %, PC2 22.2 %; the scree plot with the Kaiser
criterion — `13_pca_scree.png` — says exactly 2 components have eigenvalue > 1, so the 2D
picture is a fair summary). **PC1 separates customers by purchasing power** (Income,
Total_Mnt, Total_Purchases load positively; Children and web visits negatively), **PC2 is a
family/deal-seeking axis** (NumDealsPurchases, Children, Age). The scatter (`03_pca_clusters.png`)
shows the Budget Families clearly pulled to one side while the other two segments overlap
along the purchasing-power continuum — which is expected and honestly reported.

### 2. Where we got the 7 features (Carmen)

Instead of feeding all 29 raw columns — which contain noise, constant fields and fragmented
product/channel counts — into the clustering algorithm, we condensed the dataset into 7 core
behavioral and demographic metrics. Two come directly from the dataset (`Income`,
`NumWebVisitsMonth`), one was swapped in (`NumDealsPurchases`) and four are engineered
summaries: `Age` (from Year_Birth, reference year 2014 taken from the data), `Total_Mnt`
(sum of all 6 product categories, log-transformed), `Total_Purchases` (sum of web, catalog
and store purchases) and `Children` (Kidhome + Teenhome).

**Why NumDealsPurchases instead of Recency** (team decision, 21 Nov): Recency is uniformly
distributed and uncorrelated with every other variable — pure noise for a distance-based
algorithm (silhouette ≈ 0.25 with it vs ≈ 0.33 without); deals add the missing aspect of
price sensitivity. Recency is still used for campaign response/targeting, where it matters
(OR ≈ 0.47 per SD).

Selection logic: domain-based coverage of **three aspects of the customer** (demographics,
spending, engagement), raw columns **aggregated to avoid redundancy** (Income × Total_Mnt
ρ = 0.86 is the only strong pair, kept because together they define the purchasing-power
axis), and campaign/complaint/education variables **intentionally excluded** so they could
later validate and describe the segments independently.

### 3. Based on what are the clusters chosen (Efra)

The clusters are chosen mathematically by the K-Means clustering algorithm using Euclidean
distance across the 7 standardized features (Income, Age, Children, log Total_Mnt,
Total_Purchases, NumDealsPurchases, NumWebVisitsMonth).

First, StandardScaler puts all 7 features on the exact same scale (mean 0, SD 1) so that
high-number variables like Income don't overpower small ones like Children. Then K-Means
places 3 centroids in that 7-dimensional space and assigns each customer to the closest
centroid, repeating until the groups are as compact as possible.

The names describe the average profile (sanity check printed in section 6 of the script):

**Budget Families** (42.6 %): lowest income (~32 k) and spending, 1.2 children, most gold
purchases, 1/3 of purchases on discount, only campaign that reaches them is Cmp3.

**Moderate-Income Mature Customers** (22.2 %): oldest (49.5 y), income ~54 k, most deal
purchases (4.7), wine is 64 % of their spending, best response to Cmp4 (16.8 %).

**High-Income Big Spenders** (35.3 %): income ~72 k, almost no children at home, biggest
baskets, heaviest catalogue users (28 % of purchases), barely use discounts (6 %),
35 % of customers = 71 % of revenue, best campaign response (21.6 %).

### 4. Why we chose 3 clusters and not 4 based on Elbow and Silhouette methods (Carmen)

The elbow curve has no sharp bend, and the silhouette is highest for k = 2 (0.356), but that
split is only "rich vs poor" — too coarse for targeted marketing. k = 3 keeps a nearly as
good silhouette (0.325) with high bootstrap stability (ARI = 0.919: re-fitting on 40
resampled datasets reproduces the same partition) and an interpretable business story.
k = 4 is the one to reject: its bootstrap stability collapses to 0.718, i.e. the 4-cluster
solution is not reproducible — the clusters are partly an artifact of the random start.
k = 5 is actually stable (0.892; best agreement with Ward clustering, ARI 0.782) and was
analysed in detail in the archived notebook, but the team + teacher chose the simpler
k = 3, whose smallest segment (125 customers) is still comfortably targetable. Values
0.25–0.35 mean the segments are moderately separated — customers form a continuum along
income/spending rather than isolated islands, which we state honestly.

### 5. Upload notebook (Meiirim)

Done — uploaded as `archive/customer_research_analysis_2_Meiirim.ipynb` (the k = 5 variant).

### 6. Deliberately: aggregate Meiirim's notebook with ours (Meiirim)

Done — the valuable parts were merged into the canonical `customer_research.py` (marked
`# NEW(v3)` in the code): segment validation with Levene/Kruskal–Wallis/χ² + effect sizes
on externally-held-out variables (section 7b), product-mix shares, PCA scree + Kaiser,
target-group screening of responders (section 8b), Wilson-CI campaign league table, McNemar
tests and PR-AUC / class-balanced metrics for the imbalanced response target. Parallel
coordinates were added for the "multimodal visualization" goal. The k = 5-specific analysis
remains in the archived notebook.
