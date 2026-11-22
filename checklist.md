### 1. Understand what the PCA (picture 3) is about (Efra)

What the PCA plot is about: Because we group customers across 7 variables at once, we cannot draw a 7-dimensional chart, 
so PCA compresses those 7 features into 2 summary axes (PCA1 and PCA2) that retain 62.7% of the original data's variance. 
PCA1 separates customers by spending power versus household size and web visits, while PCA2 separates them primarily by age,
allowing us to visually confirm on a flat 2D scatter plot that our customer clusters form distinct, 
well-separated groups rather than random overlapping points.

### 2. Where we got the 7 features (Carmen)

Where we got the 7 features: Instead of feeding all 29 raw columns—which contain noise, constant fields, 
and fragmented product or channel counts—into the clustering algorithm, we condensed the dataset into 7 core behavioral and demographic metrics. 
Three come directly from the dataset (Income, NumWebVisitsMonth, and Recency), while four are engineered summaries created to avoid redundancy: 
Age (derived from Year_Birth), Total_Mnt (total spent across all 6 product categories), Total_Purchases (total transactions across web, catalog, and store), 
and Children (Kidhome + Teenhome).

Features were selected on a domain basis to cover **three aspects of the customer** (demographics, spending, engagement), raw product/channel columns were **aggregated 
to avoid redundancy**, and campaign/complaint/education variables were **intentionally excluded** from clustering so they could be used to validate and describe segments.

### 3. Based on what are the clusters chosen (Efra)
The clusters are chosen mathematically by the K-Means clustering algorithm using Euclidean distance across the 7 standardized features (Income, Age, Total_Mnt, Total_Purchases, Children, NumWebVisitsMonth, and Recency).

First, StandardScaler puts all 7 features on the exact same scale (mean of 0, standard deviation of 1) so that high-number variables like Income don't overpower smaller ones like Children. Then, K-Means places 3 center points (centroids) in that 7-dimensional space and assigns each customer to the closest centroid based on their overall similarity across all 7 behaviors and demographics, repeating the process until the groups are as compact and distinct as possible.

The names describe the average profile of the customers in each mathematical group:

Budget Families: Lowest average income and spending, but most children.

High-Income Big Spenders: Highest average income and spending, with almost no children at home.

Moderate-Income Mature Customers: Oldest average age with middle-tier income and spending.

### 4. Why we chose 3 clusters and not 4 based on Elbow and Silhouette method (Carmen)

The elbow curve shows no distinct bend, and the silhouette score is highest for k = 2 (0.315) but low overall, indicating weak cluster separation. We chose k = 3 because it scores better than k = 4 on silhouette and because it gives three business-interpretable segments (high income/big spens, low income/families, middle class), which a two-cluster solution would not (only "rich" vs. "poor").

### 5. Upload notebook (Meiirim)
### 6. Deliberately: aggregate Meiirims notebook with ours (Meiirim)

Done in branch `merge-k3-cleaning-hypotheses` (team decisions: k = 3, `Recency` out of the clustering, Meiirim's cleaning):
- `customer_research.py` section 2 now uses the stricter cleaning (600 → 564 customers), section 5 adds bootstrap stability and Ward agreement for choosing k, and the new section 8 tests Carmen's questions as hypotheses H1–H7.
- Results of the hypotheses: `HYPOTHESES.md`, tables `results/tables/08_*.csv`, figures `results/figures/06_*` – `11_*`.
- `customer_research_analysis_2.ipynb` stays as an appendix (k = 5 version, multinomial channel model, documentation of every method). The 5 segments are sub-groups of our 3, so it does not contradict the main analysis.
- Note for point 4 above: the numbers changed with the new cleaning and features (k = 3 silhouette is now 0.325, k = 2 0.356; without `Recency` the clusters are better separated).
