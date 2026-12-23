# Customer Grouping: Clustering (Machine Learning Course Project)

**University:** Helwan National University, Faculty of Computers and Information Technology
**Course:** Machine Learning (Fall 2026/2027)
**Task type:** Unsupervised learning, clustering (customer grouping)
**Repository:** https://github.com/mostafa-2512/ml-customer-grouping

---

## What this project does

An online retailer's transaction log is turned into one row per customer (RFM + average order
value), then grouped with five clustering families from the course: **K-Means** (plain,
K-Means++ and Bisecting K-Means), **DBSCAN**, **hierarchical agglomerative**, **Gaussian Mixture
Models** and **HDBSCAN**. Six models in total are tuned with `GridSearchCV`, compared on
**Silhouette Score** and **Davies-Bouldin Index**, and the winner is used to profile and name the
resulting customer segments. A small **Streamlit** app predicts the
segment of a new customer from their RFM values.

**Result:** the customers split into two clear segments: 219 VIP / high-spend regulars and 4,119
low-engagement / occasional buyers. K-Means++ was selected as the final model.

---

## Dataset

| | |
| :--- | :--- |
| **Name** | Online Retail II |
| **Source** | UCI Machine Learning Repository, dataset 502, <https://archive.ics.uci.edu/dataset/502/online+retail+ii> |
| **Publisher** | UCI ML Repository, donated 20 Sep 2019 |
| **Content** | All transactions of a UK-registered, non-store online retailer between 01/12/2009 and 09/12/2011 (gift-ware; many customers are wholesalers) |
| **Sheet used** | **Year 2010-2011** only |
| **Raw size used** | 541,910 rows × 8 columns |
| **Licence** | CC BY 4.0, as published by UCI |

**The raw file is not in this repository**: it is 46 MB, so it is listed in `.gitignore`. To get it:
open the UCI link above, download `online_retail_II.xlsx`, open the **"Year 2010-2011"** sheet and
save it as `online_retail_II_2010_2011.csv` in the repository root. The notebooks read exactly that
file name, so nothing else needs changing.

---

## Repository structure

```
.
├── README.md
├── app.py                            # four-screen Streamlit GUI
├── scaler.pkl                        # fitted RobustScaler (used by app.py)
├── best_model.pkl                    # final K-Means++ model (used by app.py)
├── cluster_name_map.json             # cluster id -> segment name
├── notebooks/
│   ├── 01_preprocessing_rfm.ipynb
│   ├── 02_kmeans_models.ipynb
│   ├── 03_dbscan.ipynb
│   ├── 04_hierarchical.ipynb
│   ├── 05_gmm.ipynb
│   └── 07_hdbscan_bonus.ipynb
└── data/
    ├── rfm_unclipped.csv
    ├── rfm_raw.csv
    ├── rfm_scaled.csv
    ├── labels_kmeans_family.csv
    ├── labels_dbscan.csv
    ├── labels_hierarchical.csv
    ├── labels_gmm.csv
    ├── results_kmeans_family.json
    ├── results_dbscan.json
    ├── results_hierarchical.json
    ├── results_gmm.json
    ├── results_hdbscan.json
    ├── cluster_profiles.csv
    └── final_customer_segments.csv
```

`data/` holds the saved outputs, committed so the reported numbers can be checked without re-running
anything. Notebook 06 (comparison and profiling) is not in the repository yet; it is added separately.

---

## Pipeline

1. **Cleaning** (`01`): drop the 135,080 rows with no `Customer ID`, drop the 5,268 exact
   duplicates, parse `InvoiceDate`, drop cancelled invoices (`Invoice` starting with `C`) and rows
   with `Quantity <= 0` or `Price <= 0`. 541,910 rows become **392,693**.
2. **RFM features** (`01`): one row per customer: **Recency** (days since last purchase, reference
   date = last invoice date + 1 day = 2011-12-10), **Frequency** (distinct invoices),
   **Monetary** (sum of `Quantity × Price`) and **AvgOrderValue** (Monetary / Frequency).
   → **4,338 customers**.
3. **Outlier handling** (`01`): the unclipped RFM is kept as `rfm_unclipped.csv` for honest
   profiling; extreme upper wholesale values are capped at the **99th percentile** before scaling.
4. **Scaling** (`01`): `RobustScaler` on the four features, saved as `scaler.pkl` and used
   identically by every model.
5. **Clustering** (`02`–`05`): each model is tuned with `GridSearchCV` and visualised in 2-D with
   PCA; each notebook saves its results JSON and its label file.
6. **Density-based upgrade** (`07`): HDBSCAN, the upgraded form of DBSCAN, replaces the fixed `eps`
   with a cluster hierarchy and is tuned the same way; it saves `results_hdbscan.json` and its label
   file.
7. **Comparison, winner and profiling** (`06`): all six models are loaded side by side, DBSCAN and
   HDBSCAN are re-scored on all customers so the comparison is fair, K-Means++ is chosen, and the two
   segments are profiled on the **unclipped** data and named.
8. **GUI** (`app.py`): a four-screen Streamlit app over the saved results: assign a new customer to
   a segment, the segment profiles, the model comparison with the winner justified, and a
   summary of the dataset and pipeline. It reads `scaler.pkl`, `best_model.pkl` and
   `cluster_name_map.json`, and uses `cluster_profiles.csv` plus the four `results_*.json` files
   when they are present.

---

## Models and results

All models were tuned on the same 4,338 × 4 scaled feature matrix. Higher Silhouette is better;
lower Davies-Bouldin is better.

| Model | Best parameters | Clusters | Silhouette | Davies-Bouldin | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **DBSCAN** | `eps=0.8, min_samples=10` | 2 | 0.8574\* | 0.1224\* | 191 customers labelled noise (-1) |
| **HDBSCAN** (bonus variant) | `cluster_selection_method='eom', min_cluster_size=10, min_samples=15` | 2 | 0.8315\* | 0.1727\* | 70 customers labelled noise (-1) |
| **Hierarchical (Agglomerative)** | `linkage='average', n_clusters=2` | 2 | 0.8194 | 0.3501 | No native `predict()` for new customers |
| **Gaussian Mixture (GMM)** | `covariance_type='tied', n_components=2` | 2 | 0.7942 | 0.4961 | Soft (probabilistic) assignment |
| **K-Means++ (selected)** | `init='k-means++', n_clusters=2, n_init=10` | 2 | 0.7438 | 0.6933 | Covers all customers, native `predict()` |
| **Bisecting K-Means** (bonus variant) | `bisecting_strategy='biggest_inertia', n_clusters=2, n_init=5` | 2 | 0.7438 | 0.6933 | Splits the cluster with the largest inertia |

\* The two density-based scores are computed on the customers they keep, not on all 4,338: DBSCAN
on 4,147 (191 noise) and HDBSCAN on 4,268 (70 noise). Scored on **all** 4,338 customers, DBSCAN gets
**Silhouette 0.7234** and **Davies-Bouldin 0.8119**, and HDBSCAN gets **0.7821** and **0.9325**.

**Why K-Means++ was selected.** It is the deployment model, and the table above is the honest
comparison rather than a ranking in its favour. It assigns all 4,338 customers with no noise class,
and it exposes `predict()` so the app can place a new customer in a segment. The density-based
models post the highest raw Silhouette scores, but only after setting 191 and 70 customers aside as
noise, and on an all-customer basis DBSCAN's Silhouette (0.7234) falls below K-Means++ (0.7438).
Hierarchical clustering and GMM score better than K-Means++ on both metrics; they were kept as
comparisons rather than chosen for deployment, because hierarchical clustering has no `predict()` for
new customers and GMM's output is a probability per component that still has to be reduced to one
named segment. `n_clusters=2` was chosen by the elbow method and the silhouette curve in notebook 02
and confirmed by the same result across the other families.

### The two segments (K-Means++, profiled on unclipped RFM)

| Segment | Customers | Avg Recency (days) | Avg Frequency | Avg Monetary (£) | Avg Order Value (£) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **VIP / High-Spend Regulars** | 219 | 22.18 | 23.37 | 20,499.59 | 1,837.82 |
| **Low-Engagement / Occasional Buyers** | 4,119 | 96.28 | 3.26 | 1,067.69 | 342.14 |

The VIP group is roughly 5% of the customer base and buys about 19× more per customer, far more
often and far more recently.

---

## How to reproduce

Python 3.13 was used (the notebooks were executed on 3.13.9).

```bash
# 1. environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. data: see the Dataset section above
#    put online_retail_II_2010_2011.csv in this folder

# 3. run the notebooks in order, from this folder
#    01 -> 02 -> 03 -> 04 -> 05 -> 07 -> 06   (07 is the bonus HDBSCAN notebook)
jupyter lab

# 4. optional: the Streamlit app
streamlit run app.py
```

The notebook reads its input by bare filename, so copy `data/rfm_scaled.csv` into `notebooks/`
before running it, or run it from a folder where both files sit together.

The notebooks are ordered and each one writes the files the next one reads:

| Notebook | Reads | Writes |
| :--- | :--- | :--- |
| `01_preprocessing_rfm.ipynb` | `online_retail_II_2010_2011.csv` | `rfm_unclipped.csv`, `rfm_raw.csv`, `rfm_scaled.csv`, `scaler.pkl` |
| `02_kmeans_models.ipynb` | `rfm_scaled.csv` | `results_kmeans_family.json`, `labels_kmeans_family.csv`, `model_kmeans.pkl` |
| `03_dbscan.ipynb` | `rfm_scaled.csv` | `results_dbscan.json`, `labels_dbscan.csv` |
| `04_hierarchical.ipynb` | `rfm_scaled.csv` | `results_hierarchical.json`, `labels_hierarchical.csv` |
| `05_gmm.ipynb` | `rfm_scaled.csv` | `results_gmm.json`, `labels_gmm.csv`, `model_gmm.pkl` |
| `07_hdbscan_bonus.ipynb` | `rfm_scaled.csv`, `labels_dbscan.csv` | `results_hdbscan.json`, `labels_hdbscan.csv` |
| `06_comparison_and_profiling.ipynb` | all four results JSONs, all four label files, `rfm_scaled.csv`, `rfm_unclipped.csv`, `model_kmeans.pkl` | `cluster_profiles.csv`, `cluster_name_map.json`, `final_customer_segments.csv`, `best_model.pkl` |

Notebook 06 needs notebooks 02–05 to have been run first; notebooks 02–05 are independent of each
other and can be run in any order.

### The Streamlit app

`app.py` is a four-screen GUI:

- **Assign a customer**: enter Recency, Frequency and Monetary, or start from one of the presets.
  AvgOrderValue is derived (Monetary / Frequency), the four values are scaled with the same
  `RobustScaler` the models were trained on, and the tuned K-Means++ model returns the segment next
  to that segment's profile.
- **Segment profiles**: the two segments side by side, with their size and their average recency,
  frequency, monetary value and order value, computed on the unclipped RFM.
- **Model comparison**: the five models ranked on Silhouette and Davies-Bouldin, with the reason
  K-Means++ was chosen.
- **How it works**: the dataset, the cleaning counts and the pipeline behind the numbers.

It loads `scaler.pkl`, `best_model.pkl` and `cluster_name_map.json` from the folder it sits in.
`cluster_profiles.csv` and the four `results_*.json` files are optional: the app uses them for the
profile and comparison screens and falls back to the same numbers built into `app.py` when they are
missing.

---

## Team members and responsibilities

| Member | Student ID | Part |
| :--- | :--- | :--- |
| **مصطفى محمود العبد** (leader) | 931240357 | K-Means family: `02_kmeans_models.ipynb` |
| **مصطفى خالد فضل** | 931240358 | DBSCAN: `03_dbscan.ipynb` |
| **يوسف سمير زكي** | 931240418 | Data cleaning, RFM and scaling: `01_preprocessing_rfm.ipynb` |
| **خالد محمد سعيد** | 931260176 | Hierarchical clustering: `04_hierarchical.ipynb` |
| **محمد يحيا محمود** | 931240325 | Gaussian Mixture Models: `05_gmm.ipynb` |
| **محمود ايمن محمد** | 931240329 | Comparison, profiling and the app: `06_comparison_and_profiling.ipynb`, `app.py` |

Each notebook opens with a markdown cell naming its owner.

---

## Notes and limitations

- The retailer is UK-based and Monetary is in **pounds sterling**.
- `Country` is deliberately **not** used as a clustering feature: it is high-cardinality and would
  distort the distance metric. Encoding and class-imbalance handling are not applicable to this
  problem, and notebook 01 says so explicitly.
- Clustering quality here is limited by the shape of the data: the two-segment split separates
  high-value regulars from the long tail, which is the commercially useful cut, but it is a coarse
  one: the low-engagement group is broad and could be split further with a business rule (for
  example by recency) rather than by clustering alone.
- The saved `.pkl` files were produced with scikit-learn 1.x on Python 3.13; loading them on a much
  older scikit-learn may warn. Re-running notebooks 01 and 06 regenerates them.
