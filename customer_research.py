# -*- coding: utf-8 -*-
"""customer research - CANONICAL ANALYSIS PIPELINE (v3)

The team's final analysis, built on Efra's script (v2, approved by the teacher,
k = 3 segmentation) and enriched with the parts of Meiirim's notebook
(archive/customer_research_analysis_2_Meiirim.ipynb) that were worth keeping:
    - statistical validation of the segments (Levene, Kruskal-Wallis, chi-square,
      effect sizes) on variables that were NOT used for clustering,
    - product-mix shares, PCA scree plot, parallel-coordinates plot,
    - target-customer-group screening (campaign responders vs. the rest),
    - extended campaign analysis: overall league table with 95 % CIs, McNemar
      tests between campaigns, and PR-AUC / class-balanced models to cope with
      the imbalanced response target (~14 % responders).

Superseded versions live in archive/ (v1 basic script, Meiirim's k = 5 notebook,
its figures and the first results). They are kept for reference only.

Legend for the comments in this file:
    # NEW:      a block that was not in the original script
    # CHANGED:  a block that existed before but was modified
    # NEW(v3):  added when merging Meiirim's notebook into Efra's script
    # Why:      the reason for the change
Everything without these tags is unchanged.

Run:  python3 customer_research.py
Outputs: console sections 1.-9., figures -> results/figures, tables -> results/tables
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas.plotting import parallel_coordinates  # NEW(v3): multimodal visualization
import seaborn as sns
from scipy import stats  # NEW: statistical tests (section 2 and 8)
from sklearn.cluster import AgglomerativeClustering, KMeans  # CHANGED: Ward added (section 5)
from sklearn.covariance import EmpiricalCovariance  # NEW: Mahalanobis outliers (section 2)
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier  # NEW: hypothesis H3
from sklearn.impute import KNNImputer  # NEW: KNN imputation (section 2)
from sklearn.linear_model import LogisticRegression  # NEW: hypothesis H3
from sklearn.metrics import (  # CHANGED: ARI added (section 5); PR/ROC metrics (v3)
    adjusted_rand_score,
    average_precision_score,
    precision_recall_curve,
    silhouette_score,
)
from sklearn.model_selection import (  # NEW: hypothesis H3
    StratifiedKFold,
    cross_val_predict,  # NEW(v3): out-of-fold predictions for the PR curves
    cross_val_score,
)
from sklearn.pipeline import make_pipeline  # NEW: hypothesis H3
from sklearn.preprocessing import StandardScaler

# Set aesthetic visual style
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

# NEW: central settings + helper functions.
# Why: the numbers that matter for the report (k, reference year, output folder)
# are now in one place instead of being buried in the code, and every table and
# figure is saved to disk so the team can find the outputs easily.
FILE_PATH = "customer_personality_Final.csv"
OUTPUT_DIR = "results"               # figures -> results/figures, tables -> results/tables
REFERENCE_YEAR_FALLBACK = 2015       # used only if Dt_Customer cannot be parsed
N_CLUSTERS = 3                       # team + teacher decision: keep k = 3 (section 5, EXPLANATION.md)
SHOW_PLOTS = False                   # set to False to only save the figures
SEED = 42                            # NEW: one random seed for every random step
ALPHA = 0.05                         # NEW: significance level for the hypothesis tests

os.makedirs(os.path.join(OUTPUT_DIR, "figures"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "tables"), exist_ok=True)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)


def section(title):
    """Print a clearly visible header so outputs can be found in the console."""
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def save_table(table, name):
    """Save a DataFrame as CSV into results/tables."""
    table.to_csv(os.path.join(OUTPUT_DIR, "tables", name + ".csv"))


def save_figure(name):
    """Save the current matplotlib figure into results/figures."""
    plt.savefig(os.path.join(OUTPUT_DIR, "figures", name + ".png"), dpi=150)


def mann_whitney(a, b):
    """Mann-Whitney U test + rank-biserial r (r > 0: values in a are higher)."""
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    return p, 2 * u / (len(a) * len(b)) - 1


def kruskal(groups):
    """Kruskal-Wallis test + epsilon squared."""
    h, p = stats.kruskal(*groups)
    return p, h / (sum(len(g) for g in groups) - 1)


def wilson_ci(k, n, z=1.96):
    """NEW(v3): 95 % Wilson confidence interval for a proportion (campaign acceptance)."""
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return center - half, center + half


def cramers_v(table):
    """NEW(v3): Cramer's V effect size for a chi-square contingency table (0-1)."""
    chi2_stat = stats.chi2_contingency(table)[0]
    n = table.values.sum()
    return np.sqrt(chi2_stat / (n * (min(table.shape) - 1)))


"""# 1. DATA LOADING & INSPECTION"""

# CHANGED: the script prints much more than just the shape of the data.
# Why: the report has to show that we looked at the raw data (missing values,
# duplicates, ranges) BEFORE deciding how to clean it.
section("1. DATA INSPECTION (raw data)")
file_path = FILE_PATH
df = pd.read_csv(file_path)

print("Initial Dataset Shape:", df.shape)

missing_raw = df.isna().sum()
missing_raw = missing_raw[missing_raw > 0].rename("missing_count").to_frame()
print("\nMissing values per column:")
print(missing_raw if len(missing_raw) else "none")
save_table(missing_raw, "01_missing_values_raw")

n_duplicates = int(df.duplicated().sum())
print(f"\nFully duplicated rows: {n_duplicates}")

describe_raw = df.describe().T.round(2)
print("\nDescriptive statistics of numeric columns (raw):")
print(describe_raw)
save_table(describe_raw, "01_describe_raw")

"""2. DATA PRE-PROCESSING & CLEANING"""

# CHANGED: the whole cleaning was replaced by the stricter variant from Meiirim's
# notebook (team decision, 21 Nov). Every step prints how many records it affects.
# Why, in short:
#   - median imputation gave ~14 % of customers exactly the same age (artificial peak);
#   - 22 customers had ALL behaviour columns missing - filling them invents customers;
#   - duplicates have a different ID, so drop_duplicates() on full rows found none;
#   - IQR flags ~100 genuine big spenders, so outliers are found multivariately instead.
section("2. DATA PRE-PROCESSING & CLEANING LOG")

spend_cols = [
    "MntWines", "MntFruits", "MntMeatProducts",
    "MntFishProducts", "MntSweetProducts", "MntGoldProds",
]
channel_cols = ["NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases"]
behaviour_cols = spend_cols + channel_cols + ["NumWebVisitsMonth"]

df_clean = df.copy()
cleaning_log = []

# A. Constant columns (Z_CostContact = 3, Z_Revenue = 11 for everybody) carry no information.
drop_cols = [c for c in df_clean.columns if df_clean[c].nunique(dropna=False) == 1]
df_clean = df_clean.drop(columns=drop_cols)
cleaning_log.append(("Drop constant columns", ", ".join(drop_cols), len(df_clean)))

# B. Invalid birth years (-1 = unknown code; 1893/1899/1900 = older than 110) -> missing,
#    imputed later with KNN (step F).
n_bad_birth = int((df_clean["Year_Birth"] < 1920).sum())
df_clean.loc[df_clean["Year_Birth"] < 1920, "Year_Birth"] = np.nan
cleaning_log.append(("Year_Birth < 1920 (incl. -1) set to missing", n_bad_birth, len(df_clean)))

# C. Customers without ANY behavioural data: the whole record is absent, not a random gap.
no_behaviour = df_clean[behaviour_cols].isna().all(axis=1)
df_clean = df_clean[~no_behaviour]
cleaning_log.append(("Remove customers with no spending/channel data", int(no_behaviour.sum()), len(df_clean)))

# D. Duplicates: the same customer stored under another ID (in some copies Education,
#    Marital_Status or Year_Birth was blanked). Keep the most complete copy.
key_cols = [c for c in df_clean.columns if c not in ["ID", "Education", "Marital_Status", "Year_Birth"]]
df_clean["_n_missing"] = df_clean.isna().sum(axis=1)
df_clean = df_clean.sort_values("_n_missing")
is_dup = df_clean.duplicated(subset=key_cols, keep="first")
df_clean = df_clean[~is_dup].drop(columns="_n_missing").sort_index()
cleaning_log.append(("Remove duplicate customers (different ID)", int(is_dup.sum()), len(df_clean)))

# E. Multivariate outliers: squared Mahalanobis distance on log-transformed income + behaviour,
#    compared with the chi-square distribution (cut-off p = 0.9999). Finds contradictory
#    records (e.g. income 2 447 with 1 725 spent on meat) and keeps genuine big spenders.
out_cols = ["Income", "NumDealsPurchases"] + channel_cols + ["NumWebVisitsMonth"] + spend_cols
complete = df_clean[out_cols].dropna()
X_log = np.log1p(complete.values)
d2 = EmpiricalCovariance().fit(X_log).mahalanobis(X_log)
cutoff = stats.chi2.ppf(0.9999, df=len(out_cols))
outliers = complete.index[d2 > cutoff]
outlier_records = df_clean.loc[outliers, ["Income", "MntMeatProducts"] + channel_cols + ["NumWebVisitsMonth"]].copy()
outlier_records["Mahalanobis_D2"] = d2[d2 > cutoff].round(1)
print(f"Mahalanobis cut-off chi2(0.9999, {len(out_cols)}) = {cutoff:.1f}; removed records:")
print(outlier_records)
save_table(outlier_records, "02_mahalanobis_outliers")
df_clean = df_clean.drop(index=outliers)
cleaning_log.append(("Remove multivariate outliers (Mahalanobis)", len(outliers), len(df_clean)))

# F. Is the missingness random? Mann-Whitney: customers with / without a missing value
#    should not differ. If they do not, imputation does not bias the analysis.
mcar_rows = []
df_clean["_Total_Mnt"] = df_clean[spend_cols].sum(axis=1)
for target in ["Year_Birth", "Income", "Education", "Marital_Status"]:
    miss = df_clean[target].isna()
    for var in ["Income", "_Total_Mnt", "Kidhome", "Teenhome", "NumWebPurchases", "Recency"]:
        if var == target:
            continue
        a, b = df_clean.loc[miss, var].dropna(), df_clean.loc[~miss, var].dropna()
        mcar_rows.append({"missing_in": target, "n_missing": int(miss.sum()),
                          "compared_variable": var.strip("_"),
                          "p_value": stats.mannwhitneyu(a, b).pvalue})
mcar = pd.DataFrame(mcar_rows)
mcar["significant_bonferroni"] = mcar["p_value"] < ALPHA / len(mcar)
df_clean = df_clean.drop(columns="_Total_Mnt")
print("\nMissingness test (no significant row = missing at random, imputation is safe):")
print(mcar.round(3))
save_table(mcar.round(4), "02_missingness_test")

# G. KNN imputation (k = 5) of Year_Birth and Income on standardized demographic + spending
#    features: each gap is filled from the 5 most similar customers.
knn_cols = ["Year_Birth", "Income", "Kidhome", "Teenhome", "NumWebPurchases", "NumCatalogPurchases",
            "NumStorePurchases", "NumWebVisitsMonth", "NumDealsPurchases"] + spend_cols
n_imputed = df_clean[["Year_Birth", "Income"]].isna().sum().rename("imputed_with_KNN").to_frame()
scaler_imp = StandardScaler()
Z_imp = KNNImputer(n_neighbors=5).fit_transform(scaler_imp.fit_transform(df_clean[knn_cols]))
imputed = pd.DataFrame(scaler_imp.inverse_transform(Z_imp), columns=knn_cols, index=df_clean.index)
df_clean["Year_Birth"] = imputed["Year_Birth"].round()
df_clean["Income"] = imputed["Income"]
save_table(n_imputed, "02_imputed_numeric_values")
cleaning_log.append(("KNN-impute Year_Birth and Income", int(n_imputed.values.sum()), len(df_clean)))

# Reference year for Age = latest enrolment year in Dt_Customer (unchanged logic).
reference_year = REFERENCE_YEAR_FALLBACK
enrolment = pd.to_datetime(df_clean["Dt_Customer"], dayfirst=True, errors="coerce")
if enrolment.notna().any():
    reference_year = int(enrolment.dt.year.max())
print(f"\nReference year used to compute Age: {reference_year}")
df_clean["Age"] = reference_year - df_clean["Year_Birth"]
# NEW: tenure (months since enrolment), used in hypothesis H3.
df_clean["Tenure_months"] = (enrolment.max() + pd.Timedelta(days=1) - enrolment).dt.days / 30.44

# H. Categorical gaps (Education ~20 %, Marital_Status ~26 %) -> explicit "Unknown".
n_edu_missing = int(df_clean["Education"].isna().sum())
n_status_missing = int(df_clean["Marital_Status"].isna().sum())
df_clean["Education"] = df_clean["Education"].fillna("Unknown")
df_clean["Marital_Status"] = df_clean["Marital_Status"].fillna("Unknown")
cleaning_log.append(("Education / Marital_Status -> 'Unknown'", f"{n_edu_missing} / {n_status_missing}", len(df_clean)))

# Normalize Marital_Status categories
status_map = {
    "Married": "Partner",
    "Together": "Partner",
    "Single": "Single",
    "Divorced": "Single",
    "Widow": "Single",
    "Alone": "Single",
    "Unknown": "Unknown",
}
df_clean["Living_With"] = df_clean["Marital_Status"].map(status_map)
unmapped = df_clean.loc[df_clean["Living_With"].isna(), "Marital_Status"].value_counts()
if len(unmapped):
    print("\nMarital_Status values not in status_map (set to 'Other'):")
    print(unmapped)
df_clean["Living_With"] = df_clean["Living_With"].fillna("Other")

# NEW: education grouped into levels (used in hypothesis H1).
df_clean["Edu_Level"] = df_clean["Education"].map({
    "Basic": "Basic", "2n Cycle": "Undergraduate", "Graduation": "Undergraduate",
    "Master": "Postgraduate", "PhD": "Postgraduate", "Unknown": "Unknown",
})

cleaning_table = pd.DataFrame(cleaning_log, columns=["step", "affected", "rows_remaining"]).set_index("step")
print("\nCleaning log:")
print(cleaning_table)
save_table(cleaning_table, "02_cleaning_log")

"""# 3. FEATURE ENGINEERING"""

# Aggregate Spending
df_clean["Total_Mnt"] = df_clean[
    [
        "MntWines",
        "MntFruits",
        "MntMeatProducts",
        "MntFishProducts",
        "MntSweetProducts",
        "MntGoldProds",
    ]
].sum(axis=1)

# Aggregate Total Purchases & Children
df_clean["Total_Purchases"] = df_clean[
    ["NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases"]
].sum(axis=1)
df_clean["Children"] = df_clean["Kidhome"] + df_clean["Teenhome"]

# Campaign Engagement
df_clean["Total_Accepted_Cmp"] = df_clean[
    [
        "AcceptedCmp1",
        "AcceptedCmp2",
        "AcceptedCmp3",
        "AcceptedCmp4",
        "AcceptedCmp5",
        "Response",
    ]
].sum(axis=1)

# NEW: previous campaigns only (Cmp1-5), without the last one.
# Why: used to PREDICT the last campaign (H3); Total_Accepted_Cmp contains Response
# itself, so it would leak the answer into the model.
df_clean["Prev_Accepted"] = df_clean[
    ["AcceptedCmp1", "AcceptedCmp2", "AcceptedCmp3", "AcceptedCmp4", "AcceptedCmp5"]
].sum(axis=1)

# NEW: channel shares, preferred channel and share of discount purchases (hypotheses H4-H6).
# NEW(v3): all three channel shares + average basket (merged from Meiirim's notebook) -
# used in the segment validation (section 7b) and the target-group screening (section 8b).
df_clean["Web_Share"] = df_clean["NumWebPurchases"] / df_clean["Total_Purchases"]
df_clean["Catalog_Share"] = df_clean["NumCatalogPurchases"] / df_clean["Total_Purchases"]
df_clean["Store_Share"] = df_clean["NumStorePurchases"] / df_clean["Total_Purchases"]
df_clean["Deal_Share"] = df_clean["NumDealsPurchases"] / df_clean["Total_Purchases"]
df_clean["Avg_Basket"] = df_clean["Total_Mnt"] / df_clean["Total_Purchases"].replace(0, np.nan)
ch = df_clean[channel_cols]
df_clean["Preferred_Channel"] = np.where(
    ch.eq(ch.max(axis=1), axis=0).sum(axis=1) > 1, "Mixed",
    ch.idxmax(axis=1).str.replace("Num", "").str.replace("Purchases", ""),
)

"""4. CUSTOMER SEGMENTATION (Clustering)"""

# CHANGED: Recency replaced by NumDealsPurchases (team decision, 21 Nov).
# Why: Recency is uniformly distributed and not correlated with any other variable,
# so for clustering it is pure noise (silhouette for k = 3: ~0.25 with it, ~0.33 without).
# NumDealsPurchases adds the missing aspect "price sensitivity". Recency is still used
# later for campaign response (H3), where it matters.
features_for_clustering = [
    "Income",
    "Age",
    "Children",
    "Total_Mnt",
    "Total_Purchases",
    "NumDealsPurchases",
    "NumWebVisitsMonth",
]

# CHANGED: no winsorizing any more - contradictory records were already removed in
# section 2 and the remaining high values are genuine big spenders. Only the most skewed
# variable, Total_Mnt, is log-transformed. The transform is applied ONLY to the copy X
# used for modelling; df_clean keeps the real values for all tables.
section("3. OUTLIERS & SKEWNESS OF THE CLUSTERING FEATURES")

outlier_rows = {}
for col in features_for_clustering:
    q1, q3 = df_clean[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    n_out = int(((df_clean[col] < q1 - 1.5 * iqr) | (df_clean[col] > q3 + 1.5 * iqr)).sum())
    outlier_rows[col] = {"outliers_IQR_rule": n_out, "skew_raw": df_clean[col].skew()}

X = df_clean[features_for_clustering].copy()
X["Total_Mnt"] = np.log1p(X["Total_Mnt"])

for col in features_for_clustering:
    outlier_rows[col]["skew_after_processing"] = X[col].skew()

outlier_table = pd.DataFrame(outlier_rows).T.round(2)
outlier_table["outliers_IQR_rule"] = outlier_table["outliers_IQR_rule"].astype(int)
print(outlier_table)
print("(IQR 'outliers' left in the data are genuine values - see the Mahalanobis step in section 2.)")
save_table(outlier_table, "03_outliers_and_skewness")

section("4. FEATURE SELECTION - correlation of the clustering features")
feature_corr = df_clean[features_for_clustering].corr(method="spearman").round(2)
print(feature_corr)
save_table(feature_corr, "04_feature_correlation")

plt.figure(figsize=(8, 6))
sns.heatmap(feature_corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Spearman correlation of the clustering features", fontsize=13)
plt.tight_layout()
save_figure("01_feature_correlation")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# CHANGED: besides elbow and silhouette, two stability checks were added.
# Why: silhouette alone favours k = 2 ("rich vs poor"), which is too coarse.
#   - bootstrap stability: re-fit K-Means on 40 resampled data sets and compare with the
#     full solution (adjusted Rand index, 1 = identical);
#   - agreement with hierarchical Ward clustering (does the result depend on the algorithm?).
section("5. CHOOSING THE NUMBER OF CLUSTERS")
rng = np.random.default_rng(SEED)
k_rows = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, random_state=SEED, n_init=50).fit(X_scaled)
    ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(X_scaled)
    boot = []
    for b in range(40):
        idx = rng.choice(len(X_scaled), len(X_scaled), replace=True)
        kb = KMeans(n_clusters=k, n_init=10, random_state=b).fit(X_scaled[idx])
        boot.append(adjusted_rand_score(km.labels_, kb.predict(X_scaled)))
    k_rows.append({
        "k": k,
        "inertia": round(km.inertia_, 1),
        "silhouette": round(silhouette_score(X_scaled, km.labels_), 3),
        "bootstrap_stability_ARI": round(float(np.mean(boot)), 3),
        "agreement_with_Ward_ARI": round(adjusted_rand_score(km.labels_, ward.labels_), 3),
        "smallest_cluster": int(np.bincount(km.labels_).min()),
    })
k_table = pd.DataFrame(k_rows).set_index("k")
print(k_table)
save_table(k_table, "05_choosing_k")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot(k_table.index, k_table["inertia"], marker="o")
axes[0].set_title("Elbow method (inertia)")
axes[0].set_ylabel("Inertia")
axes[1].plot(k_table.index, k_table["silhouette"], marker="o", color="tab:orange")
axes[1].set_title("Silhouette score")
axes[1].set_ylabel("Silhouette score")
axes[2].plot(k_table.index, k_table["bootstrap_stability_ARI"], marker="o", color="tab:green",
             label="bootstrap stability")
axes[2].plot(k_table.index, k_table["agreement_with_Ward_ARI"], marker="s", color="tab:purple",
             label="agreement with Ward")
axes[2].set_title("Stability (adjusted Rand index)")
axes[2].legend()
for ax in axes:
    ax.set_xlabel("Number of clusters k")
    ax.axvline(N_CLUSTERS, color="grey", ls="--", lw=1)
plt.tight_layout()
save_figure("02_choosing_k")

section("6. CLUSTERING & PCA")

kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=SEED, n_init=50)
df_clean["Cluster"] = kmeans.fit_predict(X_scaled)

# CHANGED: names follow the order of mean Income (lowest = budget families, middle =
# moderate-income mature customers, highest = big spenders).
# Why: with NumDealsPurchases in the features the budget and the middle group have a
# similar number of children, so "most children" no longer identifies the families.
# IMPORTANT: still read the labels against the profile tables in section 7.
if N_CLUSTERS == 3:
    by_income = df_clean.groupby("Cluster")["Income"].mean().sort_values().index
    cluster_names = {
        by_income[0]: f"Cluster {by_income[0]}: Budget Families",
        by_income[1]: f"Cluster {by_income[1]}: Moderate-Income Mature Customers",
        by_income[2]: f"Cluster {by_income[2]}: High-Income Big Spenders",
    }
else:
    cluster_names = {c: f"Cluster {c}" for c in range(N_CLUSTERS)}
df_clean["Cluster_Name"] = df_clean["Cluster"].map(cluster_names)
segment_order = [cluster_names[c] for c in sorted(cluster_names, key=lambda c: df_clean.loc[df_clean["Cluster"] == c, "Income"].mean())]

# NEW(v3): sanity check of the names against the real profiles (GOALS checklist:
# the "Mature" label claims the middle-income group is the oldest - verify!).
print("\nName sanity check - mean profile of each named segment:")
print(df_clean.groupby("Cluster_Name")[["Income", "Age", "Children"]].mean()
      .reindex(segment_order).round(1))

pca = PCA(n_components=2)
pca_coords = pca.fit_transform(X_scaled)
df_clean["PCA1"] = pca_coords[:, 0]
df_clean["PCA2"] = pca_coords[:, 1]

explained = pca.explained_variance_ratio_
print(f"PC1 explains {explained[0]:.1%} and PC2 explains {explained[1]:.1%} "
      f"of the variance (together {explained.sum():.1%}).")
pca_loadings = pd.DataFrame(
    pca.components_.T, columns=["PC1", "PC2"], index=features_for_clustering
).round(2)
print("\nPCA loadings (weights of the original features):")
print(pca_loadings)
save_table(pca_loadings, "06_pca_loadings")

# NEW(v3): scree plot + Kaiser criterion (merged from Meiirim's notebook).
# Why: tells how many independent dimensions the 7 features really span and how
# much of that information the 2D PCA picture keeps.
pca_full = PCA(random_state=SEED).fit(X_scaled)
ev = pd.DataFrame(
    {
        "eigenvalue": pca_full.explained_variance_.round(3),
        "explained_var_%": (pca_full.explained_variance_ratio_ * 100).round(1),
        "cumulative_%": (pca_full.explained_variance_ratio_.cumsum() * 100).round(1),
    },
    index=[f"PC{i+1}" for i in range(X_scaled.shape[1])],
)
print("\nPCA of the 7 clustering features - all components:")
print(ev)
print("Kaiser criterion (eigenvalue > 1):", int((pca_full.explained_variance_ > 1).sum()), "components")
save_table(ev, "06_pca_explained_variance")

fig, ax = plt.subplots(figsize=(8, 4))
idx = np.arange(1, len(ev) + 1)
ax.bar(idx, ev["explained_var_%"], color="tab:blue", width=0.7, label="individual")
ax.plot(idx, ev["cumulative_%"], color="tab:orange", marker="o", label="cumulative")
ax.axhline(100 / len(ev), color="grey", ls="--", lw=1, label="'equal share' line")
ax.set(xlabel="principal component", ylabel="explained variance (%)", xticks=idx,
       title="PCA scree plot (7 clustering features)")
ax.legend()
plt.tight_layout()
save_figure("13_pca_scree")

# NEW(v3): parallel-coordinates plot - every customer as one line crossing all 7
# feature axes, colored by segment. Why: supports the goal "effective visualization
# of multimodal data" - shows all dimensions at once instead of collapsing them to
# two PCA axes. Features are rescaled to [0, 1] so every axis is comparable.
X_pc = df_clean[features_for_clustering].copy()
X_pc = (X_pc - X_pc.min()) / (X_pc.max() - X_pc.min())
X_pc["Segment"] = df_clean["Cluster_Name"].str.split(": ").str[1]
plt.figure(figsize=(11, 6))
parallel_coordinates(X_pc, "Segment", colormap="Set2", alpha=0.15)
plt.tick_params(labelsize=9)
plt.title("All 7 clustering features at once (each axis rescaled to [0, 1])", fontsize=13)
plt.legend(title="Customer Group", fontsize=8)
plt.tight_layout()
save_figure("14_parallel_coordinates")

"""# 5. VISUALIZATION & OUTPUT"""

# Figure 1: PCA Cluster Map
plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=df_clean,
    x="PCA1",
    y="PCA2",
    hue="Cluster_Name",
    hue_order=segment_order,  # CHANGED: legend ordered by income
    palette="Set2",
    s=70,
    alpha=0.8,
)
plt.title(
    "Customer Segments Visualized via PCA (Multidimensional Analysis)",
    fontsize=13,
)
# CHANGED: axis labels show the share of variance explained by each component.
# Why: readers can see how much of the original information the 2D plot keeps.
plt.xlabel(f"Principal Component 1 ({explained[0]:.0%} of variance)")
plt.ylabel(f"Principal Component 2 ({explained[1]:.0%} of variance)")
plt.legend(title="Customer Group")
plt.tight_layout()
# NEW: save_figure(...)  Why: every graph is stored as a PNG for the report.
save_figure("03_pca_clusters")

# Figure 2: Purchase Channel Preference by Cluster
channel_cols = ["NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases"]
channel_summary = (
    df_clean.groupby("Cluster_Name")[channel_cols].mean().reset_index()
)
channel_melted = pd.melt(
    channel_summary,
    id_vars="Cluster_Name",
    var_name="Channel",
    value_name="Avg_Purchases",
)

plt.figure(figsize=(10, 5))
sns.barplot(
    data=channel_melted,
    x="Cluster_Name",
    y="Avg_Purchases",
    hue="Channel",
    palette="viridis",
)
plt.title(
    "Preferred Purchase Channels Across Customer Segments", fontsize=13
)
plt.ylabel("Average Number of Purchases")
plt.xticks(rotation=15)
plt.tight_layout()
save_figure("04_purchase_channels")  # NEW: saved to disk

# Display Group Characteristics
section("7. SEGMENT PROFILES (interpretation of the groups)")

# NEW: segment sizes.  Why: a segment's size tells us how important it is.
sizes = df_clean["Cluster_Name"].value_counts().rename("customers").to_frame()
sizes["share_%"] = (sizes["customers"] / len(df_clean) * 100).round(1)
print("--- Segment sizes ---")
print(sizes)
save_table(sizes, "07_segment_sizes")

print("\n--- Summary Recommendations Table ---")
# CHANGED: the table now also contains all clustering features (NumWebVisitsMonth,
# Recency were missing before).  Why: the table should show exactly the variables
# the segments were built from, so each segment can be described from it.
summary_cols = features_for_clustering + ["Response"]
summary_metrics = df_clean.groupby("Cluster_Name")[summary_cols].mean()
print(summary_metrics.round(2))
save_table(summary_metrics.round(2), "07_summary_metrics")

# NEW: profile heatmap (cluster mean vs. overall mean in standard deviations).
# Why: quickest way to read what makes each segment different. Red = above
# average, blue = below average.
profile_z = (
    summary_metrics[features_for_clustering] - df_clean[features_for_clustering].mean()
) / df_clean[features_for_clustering].std()
plt.figure(figsize=(10, 4))
sns.heatmap(profile_z, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Segment profile: deviation from the overall mean (in std. deviations)", fontsize=13)
plt.ylabel("")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
save_figure("05_cluster_profile_heatmap")

# NEW: describe the segments with variables that were NOT used for clustering.
# Why: this turns the clusters into real interpretation (spending mix, campaign
# response, complaints, discount use, education, household).
spend_cols = [
    "MntWines", "MntFruits", "MntMeatProducts",
    "MntFishProducts", "MntSweetProducts", "MntGoldProds",
]
spend_by_cluster = df_clean.groupby("Cluster_Name")[spend_cols].mean().reindex(segment_order).round(1)
print("\n--- Average spending per product category ---")
print(spend_by_cluster)
save_table(spend_by_cluster, "07_spending_by_category")

# NEW(v3): product mix as % of each segment's total spending (merged from Meiirim's
# notebook). Means say HOW MUCH a segment buys, shares say WHAT IT PREFERS.
_spend_tot = df_clean.groupby("Cluster_Name")[spend_cols].sum().reindex(segment_order)
spend_share = (_spend_tot.div(_spend_tot.sum(axis=1), axis=0) * 100).round(1)
print("\n--- Product mix: % of the segment's total spending ---")
print(spend_share)
save_table(spend_share, "07_spending_share_by_category")

campaign_cols = [
    c for c in ["AcceptedCmp1", "AcceptedCmp2", "AcceptedCmp3", "AcceptedCmp4",
                "AcceptedCmp5", "Response"] if c in df_clean.columns
]
campaign_rates = (df_clean.groupby("Cluster_Name")[campaign_cols].mean() * 100).round(1)
print("\n--- Campaign acceptance rate per segment (%) ---")
print(campaign_rates)
save_table(campaign_rates, "07_campaign_acceptance_rates")

other_cols = [c for c in ["Total_Accepted_Cmp", "NumDealsPurchases", "Complain"]
              if c in df_clean.columns]
other_by_cluster = df_clean.groupby("Cluster_Name")[other_cols].mean().round(2)
print("\n--- Other behaviour per segment (averages) ---")
print(other_by_cluster)
save_table(other_by_cluster, "07_other_behaviour")

for cat_col in ["Education", "Living_With"]:
    crosstab = (
        pd.crosstab(df_clean["Cluster_Name"], df_clean[cat_col], normalize="index") * 100
    ).round(1)
    print(f"\n--- {cat_col} distribution within each segment (%) ---")
    print(crosstab)
    save_table(crosstab, f"07_{cat_col.lower()}_by_cluster")

# --------------------------------------------------------------------------------
# NEW(v3) 7b: DO THE SEGMENTS DIFFER SIGNIFICANTLY? (validation block merged from
# Meiirim's notebook - the strongest part of her work).
# Numeric variables: Levene test (equal variances?) then Kruskal-Wallis + epsilon^2
# (normality is violated -> non-parametric). Categorical: chi-square + Cramer's V.
# Variables marked external were NOT used to build the clusters, so differences
# there are an INDEPENDENT validation of the segmentation, not a tautology.
section("7b. STATISTICAL VALIDATION OF THE SEGMENTS")

val_vars = ["Income", "Age", "Children", "Kidhome", "Teenhome", "Tenure_months",
            "Recency", "Total_Mnt", "Total_Purchases", "Avg_Basket",
            "NumDealsPurchases", "Deal_Share", "NumWebVisitsMonth",
            "Web_Share", "Catalog_Share", "Store_Share", "Prev_Accepted", "Response"]
val_rows = []
for var in val_vars:
    groups = [df_clean.loc[df_clean["Cluster_Name"] == n, var].dropna() for n in segment_order]
    lev_p = stats.levene(*groups).pvalue
    p_val, eps2 = kruskal(groups)
    val_rows.append({"variable": var, "in_clustering": var in features_for_clustering,
                     "Levene_p": lev_p, "p_value": p_val, "epsilon2": eps2})
val_num = pd.DataFrame(val_rows)
val_num["significant_bonferroni"] = val_num["p_value"] < ALPHA / len(val_num)
val_num = val_num.sort_values("epsilon2", ascending=False)
print("--- Kruskal-Wallis across the 3 segments (in_clustering=False = external validation) ---")
print(val_num.round(4).to_string(index=False))
save_table(val_num.round(4).set_index("variable"), "07_segment_validation_numeric")

val_cat = []
for var in ["Edu_Level", "Living_With", "Preferred_Channel"]:
    tab = pd.crosstab(df_clean["Cluster_Name"], df_clean[var])
    chi2_stat, p_val, dof, _ = stats.chi2_contingency(tab)
    val_cat.append({"variable": var, "chi2": chi2_stat, "dof": dof,
                    "p_value": p_val, "cramers_v": cramers_v(tab)})
val_cat = pd.DataFrame(val_cat).set_index("variable")
print("\n--- Chi-square tests for categorical variables across segments ---")
print(val_cat.round(4))
save_table(val_cat.round(4), "07_segment_validation_categorical")

# NEW: section 8 - Carmen's questions turned into testable hypotheses.
# Every hypothesis has: H0 / H1, the test, the effect size, and a verdict.
# Choice of tests: the numeric variables are not normally distributed (Shapiro-Wilk below),
# so non-parametric tests are used: Spearman rho, Mann-Whitney U, Kruskal-Wallis.
# Effect sizes: rho; rank-biserial r for Mann-Whitney (|r| 0.1 small, 0.3 medium, 0.5 large);
# epsilon^2 for Kruskal-Wallis (0.01 small, 0.08 medium, 0.26 large).
# Several tests per hypothesis -> Bonferroni correction (alpha / number of tests).
section("8. HYPOTHESIS TESTS")

# NOTE(v3): the helper tests mann_whitney() / kruskal() moved to the top of the file
# because the new segment-validation block (section 7b) uses them too.

hyp_rows = []  # one summary row per hypothesis

normality_vars = ["Income", "Age", "Total_Mnt", "MntWines", "MntSweetProducts", "NumWebVisitsMonth",
                  "NumWebPurchases", "Deal_Share", "Recency"]
normality = pd.DataFrame(
    {"shapiro_W": [stats.shapiro(df_clean[v])[0] for v in normality_vars],
     "shapiro_p": [stats.shapiro(df_clean[v])[1] for v in normality_vars]},
    index=normality_vars,
)
normality["normal"] = normality["shapiro_p"] > ALPHA
print("Normality check (Shapiro-Wilk):")
print(normality.round(4))
save_table(normality.round(4), "08_normality")

# ---------------------------------------------------------------------------------------
# H1 (Carmen Q1): education level is related to income, household and spending.
# H0: the distributions are the same for all education levels.
# Test: Kruskal-Wallis over Basic / Undergraduate / Postgraduate ("Unknown" excluded).
# Complaints: only a handful exist, so they are reported as counts, not tested.
print("\n--- H1: education vs income, household and spending ---")
edu = df_clean[df_clean["Edu_Level"] != "Unknown"]
edu_levels = ["Basic", "Undergraduate", "Postgraduate"]
h1_vars = ["Income", "Kidhome", "Teenhome"] + spend_cols
h1 = []
for v in h1_vars:
    p, eps2 = kruskal([edu.loc[edu["Edu_Level"] == lvl, v] for lvl in edu_levels])
    row = {"variable": v, **{f"median_{lvl}": edu.loc[edu["Edu_Level"] == lvl, v].median() for lvl in edu_levels},
           "p_value": p, "epsilon2": eps2}
    h1.append(row)
h1 = pd.DataFrame(h1).set_index("variable")
h1["significant_bonferroni"] = h1["p_value"] < ALPHA / len(h1)
print(h1.round(4))
print("Group sizes:", edu["Edu_Level"].value_counts().to_dict())
print("Complaints per education level:", edu.groupby("Edu_Level")["Complain"].sum().to_dict())
save_table(h1.round(4), "08_h1_education")
hyp_rows.append({"hypothesis": "H1 education ~ income & spending",
                 "test": "Kruskal-Wallis", "key_result": f"Income eps2 = {h1.loc['Income', 'epsilon2']:.3f}, "
                 f"Wine eps2 = {h1.loc['MntWines', 'epsilon2']:.3f}",
                 "p_value": h1.loc["Income", "p_value"],
                 "verdict": "supported, weak effect" if h1.loc["Income", "significant_bonferroni"] else "not supported"})

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
sns.boxplot(data=edu, x="Edu_Level", y="Income", order=edu_levels, ax=axes[0], color="tab:blue")
sns.boxplot(data=edu, x="Edu_Level", y="MntWines", order=edu_levels, ax=axes[1], color="tab:purple")
axes[0].set_title("H1: income by education level")
axes[1].set_title("H1: wine spending (2 years) by education level")
for ax in axes:
    ax.set_xlabel("")
plt.tight_layout()
save_figure("06_h1_education")

# ---------------------------------------------------------------------------------------
# H2 (Carmen Q2): households with more children buy more sweets and less wine;
# older customers buy more wine.
# H0: no monotonic relationship (Spearman rho = 0).
print("\n--- H2: children / age vs sweets and wine ---")
h2 = []
for a in ["Kidhome", "Teenhome", "Age"]:
    for b in ["MntSweetProducts", "MntWines"]:
        rho, p = stats.spearmanr(df_clean[a], df_clean[b])
        h2.append({"x": a, "y": b, "spearman_rho": rho, "p_value": p})
h2 = pd.DataFrame(h2)
h2["significant_bonferroni"] = h2["p_value"] < ALPHA / len(h2)
print(h2.round(4))
save_table(h2.round(4), "08_h2_children_age_sweets_wine")
r_ks = h2.query("x == 'Kidhome' and y == 'MntSweetProducts'")["spearman_rho"].iloc[0]
r_kw = h2.query("x == 'Kidhome' and y == 'MntWines'")["spearman_rho"].iloc[0]
r_aw = h2.query("x == 'Age' and y == 'MntWines'")["spearman_rho"].iloc[0]
hyp_rows.append({"hypothesis": "H2 more kids -> more sweets, less wine; older -> more wine",
                 "test": "Spearman", "key_result": f"Kidhome~sweets rho = {r_ks:.2f}, Kidhome~wine rho = {r_kw:.2f}, "
                 f"Age~wine rho = {r_aw:.2f}",
                 "p_value": h2.loc[[0, 1, 5], "p_value"].max(),  # the three tested pairs
                 "verdict": "partly: kids REDUCE sweets too; less wine and older -> more wine confirmed"})

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
sns.boxplot(data=df_clean, x="Kidhome", y="MntWines", ax=axes[0], color="tab:purple", showfliers=False)
sns.boxplot(data=df_clean, x="Kidhome", y="MntSweetProducts", ax=axes[1], color="tab:pink", showfliers=False)
axes[0].set_title("H2: wine spending by number of small children")
axes[1].set_title("H2: sweets spending by number of small children")
plt.tight_layout()
save_figure("07_h2_children_wine_sweets")

# ---------------------------------------------------------------------------------------
# H3 (Carmen Q3): campaigns work differently for different segments, and the response
# to the last campaign can be predicted.
# H0 (a): acceptance rate does not depend on the segment (chi-square test per campaign).
# H0 (b): a model cannot predict the response better than chance (AUC = 0.5).
print("\n--- H3: campaigns by segment and prediction of the response ---")
h3_rows = []
for c in campaign_cols:
    table = pd.crosstab(df_clean["Cluster_Name"], df_clean[c])
    chi2_stat, p, dof, _ = stats.chi2_contingency(table)
    rates = df_clean.groupby("Cluster_Name")[c].mean() * 100
    h3_rows.append({"campaign": c, "overall_rate_%": df_clean[c].mean() * 100,
                    **{f"rate_%_{n.split(': ')[1]}": rates[n] for n in segment_order},
                    "chi2": chi2_stat, "p_value": p})
h3 = pd.DataFrame(h3_rows).set_index("campaign")
h3["significant_bonferroni"] = h3["p_value"] < ALPHA / len(h3)
print(h3.round(4))
save_table(h3.round(4), "08_h3_campaigns_by_segment")

# NEW(v3): "WHICH CAMPAIGN WORKED BEST?" - overall league table with Wilson 95 % CIs.
# Important caveat (also printed): the campaigns were targeted at different audiences,
# so their raw overall rates are NOT directly comparable - the fair comparison is the
# per-segment table above, the league table only ranks raw reach.
league = []
for c in campaign_cols:
    k_acc, n_tot = int(df_clean[c].sum()), len(df_clean)
    lo, hi = wilson_ci(k_acc, n_tot)
    seg_rates = (df_clean.groupby("Cluster_Name")[c].mean() * 100).reindex(segment_order)
    league.append({"campaign": c, "accepted": k_acc, "acceptance_%": k_acc / n_tot * 100,
                   "ci95_low_%": lo * 100, "ci95_high_%": hi * 100,
                   "best_segment": seg_rates.idxmax(), "best_segment_rate_%": seg_rates.max()})
league = pd.DataFrame(league).set_index("campaign").sort_values("acceptance_%", ascending=False)
print("\n--- Campaign league table (overall acceptance, 95 % Wilson CI) ---")
print(league.round(2))
print("(The campaigns targeted different audiences - to judge 'best', compare segments,"
      " not the overall totals.)")
save_table(league.round(2), "08_h3_campaign_league")

# NEW(v3): McNemar's test - paired comparison of two campaigns on the SAME customers.
# The same people received several campaigns, so acceptance is paired data; McNemar
# tests whether the off-diagonal customers (accepted A but not B vs. B but not A) are
# balanced. Continuity-corrected chi-square, Bonferroni correction for the 15 pairs.
mc_rows = []
for i, a in enumerate(campaign_cols):
    for b in campaign_cols[i + 1:]:
        n01 = int(((df_clean[a] == 0) & (df_clean[b] == 1)).sum())
        n10 = int(((df_clean[a] == 1) & (df_clean[b] == 0)).sum())
        if n01 + n10 == 0:
            continue
        stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
        mc_rows.append({"campaign_A": a, "campaign_B": b, "A_only": n10, "B_only": n01,
                        "statistic": stat, "p_value": stats.chi2.sf(stat, 1)})
mc = pd.DataFrame(mc_rows)
mc["significant_bonferroni"] = mc["p_value"] < ALPHA / len(mc)
print("\n--- McNemar tests: do the campaigns differ on the same customers? ---")
print(mc.round(4).to_string(index=False))
save_table(mc.round(4), "08_h3_campaign_mcnemar")

pred_vars = ["Income", "Age", "Kidhome", "Teenhome", "Tenure_months", "Recency", "NumDealsPurchases",
             "NumWebVisitsMonth", "Prev_Accepted", "Total_Purchases", "Total_Mnt"]
X_pred = df_clean[pred_vars].copy()
X_pred["Has_Partner"] = (df_clean["Living_With"] == "Partner").astype(int)
y_pred = df_clean["Response"]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
forest = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=SEED)
auc_lr = cross_val_score(logreg, X_pred, y_pred, cv=cv, scoring="roc_auc")
auc_rf = cross_val_score(forest, X_pred, y_pred, cv=cv, scoring="roc_auc")
print(f"Cross-validated ROC AUC: logistic regression {auc_lr.mean():.3f} +/- {auc_lr.std():.3f}, "
      f"random forest {auc_rf.mean():.3f} +/- {auc_rf.std():.3f}")

# NEW(v3): METRICS FOR AN IMBALANCED TARGET. Only ~14 % of customers responded, and
# for such data ROC AUC is overly optimistic (a model that ranks the majority well
# scores high without actually finding responders). PR-AUC (average precision) focuses
# on the responders and its baseline equals their share. Models with
# class_weight="balanced" (minority class treated as heavier) are reported alongside.
logreg_b = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
forest_b = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=SEED,
                                  class_weight="balanced")
model_metrics = []
for name, mdl in [("logistic regression", logreg), ("logistic regression (balanced)", logreg_b),
                  ("random forest", forest), ("random forest (balanced)", forest_b)]:
    roc = cross_val_score(mdl, X_pred, y_pred, cv=cv, scoring="roc_auc")
    pr = cross_val_score(mdl, X_pred, y_pred, cv=cv, scoring="average_precision")
    model_metrics.append({"model": name, "ROC_AUC": roc.mean(), "ROC_AUC_sd": roc.std(),
                          "PR_AUC": pr.mean(), "PR_AUC_sd": pr.std()})
model_metrics = pd.DataFrame(model_metrics).set_index("model")
baseline_pr = float(y_pred.mean())
print(f"\n--- Response model metrics (5-fold CV; PR-AUC baseline = responder share = {baseline_pr:.3f}) ---")
print(model_metrics.round(3))
save_table(model_metrics.round(3), "08_h3_model_metrics")

# NEW(v3): precision-recall curves from out-of-fold predictions (every customer is
# scored by a model that never saw them), so the curves cannot be over-fitted.
fig, ax = plt.subplots(figsize=(8, 5))
for name, mdl, col in [("logistic regression", logreg, "tab:blue"), ("random forest", forest, "tab:orange")]:
    proba = cross_val_predict(mdl, X_pred, y_pred, cv=cv, method="predict_proba")[:, 1]
    prec, rec, _ = precision_recall_curve(y_pred, proba)
    ax.plot(rec, prec, color=col,
            label=f"{name} (PR-AUC {average_precision_score(y_pred, proba):.2f})")
ax.axhline(baseline_pr, color="grey", ls="--", lw=1,
           label=f"baseline = responder share ({baseline_pr:.2f})")
ax.set(xlabel="recall", ylabel="precision",
       title="H3: precision-recall curves, response to the last campaign (out-of-fold)")
plt.tight_layout()
save_figure("15_response_pr_curves")

logreg.fit(X_pred, y_pred)
odds = pd.Series(np.exp(logreg[-1].coef_[0]), index=X_pred.columns, name="odds_ratio_per_1_SD").sort_values()
print("Odds ratios (per 1 standard deviation; >1 raises, <1 lowers the chance to respond):")
print(odds.round(2))
save_table(odds.round(3).to_frame(), "08_h3_response_odds_ratios")
hyp_rows.append({"hypothesis": "H3 campaigns differ by segment; response is predictable",
                 "test": "chi-square per campaign; McNemar; logistic regression / random forest, 5-fold CV ROC AUC + PR-AUC",
                 "key_result": f"{int(h3['significant_bonferroni'].sum())}/{len(h3)} campaigns differ by segment; "
                 f"AUC LR {auc_lr.mean():.2f}, RF {auc_rf.mean():.2f}; "
                 f"PR-AUC LR {model_metrics.loc['logistic regression', 'PR_AUC']:.2f} vs baseline {baseline_pr:.2f}",
                 "p_value": h3.loc["Response", "p_value"],  # last campaign vs segment
                 "verdict": "supported" if auc_lr.mean() > 0.7 else "not supported"})

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), gridspec_kw={"width_ratios": [1.3, 1]})
rates_plot = (df_clean.groupby("Cluster_Name")[campaign_cols].mean() * 100).reindex(segment_order)
sns.heatmap(rates_plot, annot=True, fmt=".1f", cmap="Blues", ax=axes[0], cbar_kws={"label": "acceptance %"})
axes[0].set_title("H3: acceptance rate (%) per campaign and segment")
axes[0].set_ylabel("")
odds.plot.barh(ax=axes[1], color=["tab:red" if v < 1 else "tab:green" for v in odds])
axes[1].axvline(1, color="black", lw=1)
axes[1].set_xscale("log")
axes[1].set_xticks([0.5, 1, 2, 3])
axes[1].set_xticklabels(["0.5", "1", "2", "3"])
axes[1].minorticks_off()
axes[1].set_title(f"H3: who responds? odds ratios (CV AUC = {auc_lr.mean():.2f})")
axes[1].set_xlabel("odds ratio per 1 SD (log scale)")
plt.tight_layout()
save_figure("08_h3_campaigns")

# ---------------------------------------------------------------------------------------
# H4 (Carmen Q4): customers who visit the website often also buy online
# (and do not just browse before buying in the shop).
# H0: web visits are not positively related to web purchases.
print("\n--- H4: web visits vs online purchases ---")
h4 = []
for v in ["NumWebPurchases", "Web_Share", "NumStorePurchases", "Total_Purchases"]:
    rho, p = stats.spearmanr(df_clean["NumWebVisitsMonth"], df_clean[v])
    h4.append({"y": v, "spearman_rho_with_web_visits": rho, "p_value": p})
h4 = pd.DataFrame(h4).set_index("y")
print(h4.round(4))
save_table(h4.round(4), "08_h4_web_visits")
hyp_rows.append({"hypothesis": "H4 frequent web visitors buy online",
                 "test": "Spearman",
                 "key_result": f"visits~web purchases rho = {h4.loc['NumWebPurchases', 'spearman_rho_with_web_visits']:.2f}, "
                 f"visits~web share rho = {h4.loc['Web_Share', 'spearman_rho_with_web_visits']:.2f}, "
                 f"visits~all purchases rho = {h4.loc['Total_Purchases', 'spearman_rho_with_web_visits']:.2f}",
                 "p_value": h4.loc["NumWebPurchases", "p_value"],
                 "verdict": "not supported: they browse more but buy less (only the web SHARE is higher)"})

df_clean["Web_Visits_Group"] = pd.cut(df_clean["NumWebVisitsMonth"], [-1, 3, 6, 100],
                                      labels=["0-3 visits", "4-6 visits", "7+ visits"])
visits_long = df_clean.melt(id_vars="Web_Visits_Group", value_vars=channel_cols, var_name="Channel",
                            value_name="Purchases")
plt.figure(figsize=(9, 4.5))
sns.barplot(data=visits_long, x="Web_Visits_Group", y="Purchases", hue="Channel", palette="viridis", errorbar=None)
plt.title("H4: average purchases per channel by website visits per month")
plt.xlabel("")
plt.tight_layout()
save_figure("09_h4_web_visits")

# ---------------------------------------------------------------------------------------
# H5 (Carmen Q5): catalogue customers are older and richer than web customers.
# H0: age / income distributions are the same for customers preferring catalogue vs web.
# Preferred channel = channel with most purchases (ties "Mixed" excluded).
print("\n--- H5: catalogue vs web customers ---")
cat_ = df_clean[df_clean["Preferred_Channel"] == "Catalog"]
web_ = df_clean[df_clean["Preferred_Channel"] == "Web"]
h5 = []
for v in ["Age", "Income"]:
    p, r = mann_whitney(cat_[v], web_[v])
    h5.append({"variable": v, "median_catalog": cat_[v].median(), "median_web": web_[v].median(),
               "rank_biserial_r": r, "p_value": p})
h5 = pd.DataFrame(h5).set_index("variable")
h5["significant_bonferroni"] = h5["p_value"] < ALPHA / len(h5)
print("Preferred channel counts:", df_clean["Preferred_Channel"].value_counts().to_dict())
print(h5.round(4))
save_table(h5.round(4), "08_h5_catalog_vs_web")
hyp_rows.append({"hypothesis": "H5 catalogue customers are older and richer than web customers",
                 "test": "Mann-Whitney U",
                 "key_result": f"income {h5.loc['Income', 'median_catalog']:,.0f} vs {h5.loc['Income', 'median_web']:,.0f} "
                 f"(r = {h5.loc['Income', 'rank_biserial_r']:.2f}); age {h5.loc['Age', 'median_catalog']:.0f} vs "
                 f"{h5.loc['Age', 'median_web']:.0f} (r = {h5.loc['Age', 'rank_biserial_r']:.2f})",
                 "p_value": h5["p_value"].max(),
                 "verdict": ("supported: richer (strong); older (small effect"
                             + (")" if h5.loc["Age", "significant_bonferroni"] else ", not significant after Bonferroni)"))})

channel_order = ["Store", "Web", "Catalog"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
known = df_clean[df_clean["Preferred_Channel"].isin(channel_order)]
sns.boxplot(data=known, x="Preferred_Channel", y="Income", order=channel_order, ax=axes[0], color="tab:blue")
sns.boxplot(data=known, x="Preferred_Channel", y="Age", order=channel_order, ax=axes[1], color="tab:orange")
axes[0].set_title("H5: income by preferred channel")
axes[1].set_title("H5: age by preferred channel")
for ax in axes:
    ax.set_xlabel("")
plt.tight_layout()
save_figure("10_h5_channel_age_income")

# ---------------------------------------------------------------------------------------
# H6 (Carmen Q6): discount buyers are lower-income families with children.
# H0: the share of purchases made with a discount is not related to income / children.
print("\n--- H6: who buys with a discount ---")
h6 = []
for v in ["Income", "Kidhome", "Teenhome", "Age", "NumWebVisitsMonth", "Total_Mnt"]:
    rho, p = stats.spearmanr(df_clean[v], df_clean["Deal_Share"])
    h6.append({"variable": v, "spearman_rho_with_deal_share": rho, "p_value": p})
h6 = pd.DataFrame(h6).set_index("variable")
h6["significant_bonferroni"] = h6["p_value"] < ALPHA / len(h6)
p_seg, eps_seg = kruskal([df_clean.loc[df_clean["Cluster_Name"] == n, "Deal_Share"] for n in segment_order])
print(h6.round(4))
print(f"Deal share by segment: Kruskal-Wallis p = {p_seg:.2e}, epsilon2 = {eps_seg:.3f}")
print((df_clean.groupby("Cluster_Name")["Deal_Share"].median() * 100).round(1))
save_table(h6.round(4), "08_h6_discounts")
hyp_rows.append({"hypothesis": "H6 discount buyers are lower-income families with children",
                 "test": "Spearman; Kruskal-Wallis by segment",
                 "key_result": f"deal share~income rho = {h6.loc['Income', 'spearman_rho_with_deal_share']:.2f}, "
                 f"~small kids rho = {h6.loc['Kidhome', 'spearman_rho_with_deal_share']:.2f}, "
                 f"by segment eps2 = {eps_seg:.2f}",
                 "p_value": h6.loc[["Income", "Kidhome"], "p_value"].max(),
                 "verdict": "supported"})

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
sns.boxplot(data=df_clean, x="Kidhome", y="Deal_Share", ax=axes[0], color="tab:green", showfliers=False)
sns.scatterplot(data=df_clean, x="Income", y="Deal_Share", hue="Cluster_Name", hue_order=segment_order,
                palette="Set2", s=25, alpha=0.7, ax=axes[1])
axes[0].set_title("H6: share of discount purchases by small children")
axes[1].set_title("H6: share of discount purchases vs income")
axes[1].legend(title="", fontsize=8)
plt.tight_layout()
save_figure("11_h6_discounts")

# ---------------------------------------------------------------------------------------
# H7 (Carmen Q7): customers who complained have not bought for longer (higher Recency).
# H0: Recency is the same for customers with and without a complaint.
print("\n--- H7: complaints vs recency ---")
compl = df_clean[df_clean["Complain"] == 1]["Recency"]
no_compl = df_clean[df_clean["Complain"] == 0]["Recency"]
p7, r7 = mann_whitney(compl, no_compl)
print(f"Customers with a complaint: {len(compl)}; median recency {compl.median():.0f} vs {no_compl.median():.0f} days; "
      f"Mann-Whitney p = {p7:.3f}, r = {r7:.2f}")
hyp_rows.append({"hypothesis": "H7 complainers have higher recency",
                 "test": "Mann-Whitney U",
                 "key_result": f"only {len(compl)} complaints; median {compl.median():.0f} vs {no_compl.median():.0f} days",
                 "p_value": p7,
                 "verdict": "inconclusive (too few complaints to test)" if len(compl) < 20 else
                 ("supported" if p7 < ALPHA and r7 > 0 else "not supported")})

hypotheses = pd.DataFrame(hyp_rows).set_index("hypothesis")
print("\n--- SUMMARY OF THE HYPOTHESES ---")
print(hypotheses.to_string())
save_table(hypotheses, "08_hypotheses_summary")

# ---------------------------------------------------------------------------------------
# NEW(v3) 8b: TARGET CUSTOMER GROUP - serves the assignment goal "selection of the
# features relating to the targeted customer group" (block merged from Meiirim's
# notebook). The targeted group = customers who accepted the LAST campaign
# (Response = 1). They are compared with all other customers feature by feature:
# Mann-Whitney U + rank-biserial r for numeric features (|r| ~0.1 small, 0.3 medium,
# 0.5 large), chi-square + Cramer's V for categorical ones, Bonferroni correction.
# This complements section 4 (which features describe the WHOLE customer base) with
# the features of the group the marketing actually targets.
section("8b. TARGET CUSTOMER GROUP (responders to the last campaign vs. the rest)")

fs_vars = ["Income", "Age", "Children", "Kidhome", "Teenhome", "Tenure_months", "Recency",
           "Total_Mnt", "Total_Purchases", "Avg_Basket", "NumDealsPurchases", "Deal_Share",
           "NumWebVisitsMonth", "Web_Share", "Catalog_Share", "Store_Share",
           "Prev_Accepted"] + spend_cols
resp = df_clean["Response"] == 1
fs_rows = []
for v in fs_vars:
    a, b = df_clean.loc[resp, v].dropna(), df_clean.loc[~resp, v].dropna()
    p_val, r = mann_whitney(a, b)
    fs_rows.append({"feature": v, "median_responders": a.median(), "median_others": b.median(),
                    "rank_biserial_r": r, "p_value": p_val})
fs = pd.DataFrame(fs_rows)
fs["significant_bonferroni"] = fs["p_value"] < ALPHA / len(fs)
fs = fs.reindex(fs["rank_biserial_r"].abs().sort_values(ascending=False).index)
print(f"Targeted group: n = {int(resp.sum())} responders ({resp.mean():.1%} of customers)")
print(fs.round(4).to_string(index=False))
save_table(fs.round(4), "08b_target_group_features")

fs_cat = []
for v in ["Cluster_Name", "Living_With", "Edu_Level", "Preferred_Channel"]:
    tab = pd.crosstab(df_clean[v], df_clean["Response"])
    chi2_stat, p_val, dof, _ = stats.chi2_contingency(tab)
    fs_cat.append({"feature": v, "chi2": chi2_stat, "p_value": p_val, "cramers_v": cramers_v(tab)})
fs_cat = pd.DataFrame(fs_cat).set_index("feature")
print("\nCategorical features of the targeted group:")
print(fs_cat.round(4))
save_table(fs_cat.round(4), "08b_target_group_categorical")

top = fs.head(14).iloc[::-1]
plt.figure(figsize=(9, 6))
plt.barh(top["feature"], top["rank_biserial_r"],
         color=["tab:blue" if r > 0 else "tab:orange" for r in top["rank_biserial_r"]])
for y_pos, (r_val, sig) in enumerate(zip(top["rank_biserial_r"], top["significant_bonferroni"])):
    plt.text(r_val + (0.01 if r_val > 0 else -0.01), y_pos,
             f"{r_val:+.2f}{' *' if sig else ''}", va="center",
             ha="left" if r_val > 0 else "right", fontsize=9)
plt.axvline(0, color="grey", lw=1)
plt.xlim(-0.6, 0.6)
plt.title("Responders vs. the rest: effect size (rank-biserial r)", fontsize=13)
plt.xlabel("r  (blue = higher among responders; * = significant after Bonferroni)")
plt.tight_layout()
save_figure("16_target_group_features")

# ---------------------------------------------------------------------------------------
# NEW: section 9 - goal "factors affecting the method of purchase" + recommendations.
# Multinomial logistic regression for the preferred channel (Store = reference).
# Predictors are standardized, so exp(coef) = odds ratio per 1 SD. Bootstrap (200x) gives
# 95 % intervals. Cross-validated accuracy is compared with always guessing "Store".
section("9. FACTORS AFFECTING THE PURCHASE CHANNEL")
chan_vars = ["Income", "Age", "Kidhome", "Teenhome", "Tenure_months", "NumDealsPurchases",
             "NumWebVisitsMonth", "Total_Mnt"]
dfc = df_clean[df_clean["Preferred_Channel"].isin(["Store", "Web", "Catalog"])].copy()
dfc["Total_Mnt"] = np.log1p(dfc["Total_Mnt"])
Xc = dfc[chan_vars]
yc = dfc["Preferred_Channel"]
mlr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1e6))


def channel_odds(Xd, yd):
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1e6)).fit(Xd, yd)
    cls = list(m[-1].classes_)
    return {c: np.exp(m[-1].coef_[cls.index(c)] - m[-1].coef_[cls.index("Store")]) for c in ["Web", "Catalog"]}


rng9 = np.random.default_rng(SEED)
boots = {"Web": [], "Catalog": []}
for _ in range(200):
    idx = rng9.choice(len(dfc), len(dfc), replace=True)
    o = channel_odds(Xc.iloc[idx], yc.iloc[idx])
    for c in boots:
        boots[c].append(o[c])
point = channel_odds(Xc, yc)
rows9 = []
for c in ["Web", "Catalog"]:
    lo, hi = np.percentile(boots[c], [2.5, 97.5], axis=0)
    for i, v in enumerate(chan_vars):
        rows9.append({"channel_vs_store": c, "variable": v, "odds_ratio_per_SD": point[c][i],
                      "ci_low": lo[i], "ci_high": hi[i], "significant": not (lo[i] <= 1 <= hi[i])})
chan_or = pd.DataFrame(rows9)
print("Customers with a clear preferred channel:", yc.value_counts().to_dict())
print(chan_or.round(2).to_string(index=False))
save_table(chan_or.round(3).set_index("channel_vs_store"), "09_channel_odds_ratios")

acc = cross_val_score(mlr, Xc, yc, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), scoring="accuracy")
base = yc.value_counts(normalize=True).max()
print(f"\nCV accuracy {acc.mean():.3f} vs always-'Store' baseline {base:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
for ax, c in zip(axes, ["Web", "Catalog"]):
    d = chan_or[chan_or["channel_vs_store"] == c].set_index("variable").sort_values("odds_ratio_per_SD")
    ax.errorbar(d["odds_ratio_per_SD"], range(len(d)),
                xerr=[d["odds_ratio_per_SD"] - d["ci_low"], d["ci_high"] - d["odds_ratio_per_SD"]],
                fmt="o", color="tab:blue", capsize=3)
    ax.axvline(1, color="black", lw=1)
    ax.set_xscale("log")
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(d.index)
    ax.set_title(f"Preferring {c} instead of Store")
    ax.set_xlabel("odds ratio per 1 SD (log scale, 95 % bootstrap CI)")
plt.tight_layout()
save_figure("12_channel_odds_ratios")

# Segment summary table that feeds the recommendations (all numbers from the data).
# NEW(v3): added revenue share, over-indexed product/channel (merged from Meiirim's
# notebook: a segment's share of a category divided by the overall share; > 1 means
# the segment prefers it more than the average customer) and the campaign that worked
# best for each segment in the past.
rev = df_clean.groupby("Cluster_Name")["Total_Mnt"].sum()
_seg_spend = df_clean.groupby("Cluster_Name")[spend_cols].sum().reindex(segment_order)
_seg_chan = df_clean.groupby("Cluster_Name")[channel_cols].sum().reindex(segment_order)
over_product = (_seg_spend.div(_seg_spend.sum(axis=1), axis=0)
                / (df_clean[spend_cols].sum() / df_clean[spend_cols].sum().sum())).idxmax(axis=1)
over_channel = (_seg_chan.div(_seg_chan.sum(axis=1), axis=0)
                / (df_clean[channel_cols].sum() / df_clean[channel_cols].sum().sum())).idxmax(axis=1)
best_cmp = campaign_rates.drop(columns="Response").idxmax(axis=1)
reco = pd.DataFrame({
    "customers_%": sizes["share_%"],
    "revenue_%": (rev / rev.sum() * 100).round(1),
    "median_income": df_clean.groupby("Cluster_Name")["Income"].median().round(0),
    "avg_children": df_clean.groupby("Cluster_Name")["Children"].mean().round(2),
    "deal_share_%": (df_clean.groupby("Cluster_Name")["Deal_Share"].median() * 100).round(1),
    "web_visits": df_clean.groupby("Cluster_Name")["NumWebVisitsMonth"].mean().round(1),
    "store_%": (df_clean.groupby("Cluster_Name")["NumStorePurchases"].sum() / df_clean.groupby("Cluster_Name")["Total_Purchases"].sum() * 100).round(0),
    "web_%": (df_clean.groupby("Cluster_Name")["NumWebPurchases"].sum() / df_clean.groupby("Cluster_Name")["Total_Purchases"].sum() * 100).round(0),
    "catalog_%": (df_clean.groupby("Cluster_Name")["NumCatalogPurchases"].sum() / df_clean.groupby("Cluster_Name")["Total_Purchases"].sum() * 100).round(0),
    "over_indexed_product": over_product,
    "over_indexed_channel": over_channel.str.replace("Num", "").str.replace("Purchases", ""),
    "best_past_campaign": best_cmp,
    "last_campaign_%": campaign_rates["Response"],
}).reindex(segment_order)
print("\n--- Segment summary for the recommendations ---")
print(reco)
save_table(reco, "09_segment_recommendation_inputs")

print(f"\nAll figures and tables were saved to the folder '{OUTPUT_DIR}/'.")

# CHANGED: SHOW_PLOTS flag; plt.show() stays ONCE at the very end.
# Why: with a single plt.show() all windows open together and the script does not
# stop after the first graph (plt.show() blocks until the windows are closed).
if SHOW_PLOTS:
    plt.show()
