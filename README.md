# SmartCart: Customer Segmentation Using Unsupervised Learning

A minor project that groups SmartCart's customers into distinct segments using **unsupervised machine learning** (K-Means and Agglomerative Clustering), so the business can understand who its customers are and target them better.

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Problem Statement](#problem-statement)
3. [Dataset](#dataset)
4. [Tech Stack](#tech-stack)
5. [Project Workflow](#project-workflow)
6. [Results: Customer Segments](#results-customer-segments)
7. [Business Insights](#business-insights)
8. [Project Structure](#project-structure)
9. [How to Run](#how-to-run)
10. [Limitations and Future Work](#limitations-and-future-work)
11. [Author](#author)

---

## Project Overview

Retailers serve customers with very different incomes, family situations and buying habits, yet often market to everyone in the same way. This project applies clustering to SmartCart customer data (demographics, income, spending and purchase behaviour) to discover natural customer groups **without any predefined labels**.

The pipeline covers data cleaning, feature engineering, encoding, scaling, dimensionality reduction (PCA), choosing the number of clusters (Elbow method and Silhouette score), clustering, and profiling each cluster.

## Problem Statement

> Segment SmartCart's customer base into meaningful groups based on their demographics and purchasing behaviour, and describe each group so that marketing and product teams can design targeted strategies.

## Dataset

- **File:** `smartcart_customers.csv`
- **Note:** the dataset is listed in `.gitignore`, so it is **not included in this repository**. Download or obtain the CSV separately and place it in the project root before running the notebook.
- **Size:** 2,240 customers, 22 original columns
- **Key attributes**

| Category | Columns |
|---|---|
| Demographics | `Year_Birth`, `Education`, `Marital_Status`, `Income`, `Kidhome`, `Teenhome` |
| Customer history | `Dt_Customer` (enrolment date), `Recency` (days since last purchase) |
| Spending (last 2 years) | `MntWines`, `MntFruits`, `MntMeatProducts`, `MntFishProducts`, `MntSweetProducts`, `MntGoldProds` |
| Purchase channels | `NumDealsPurchases`, `NumWebPurchases`, `NumCatalogPurchases`, `NumStorePurchases`, `NumWebVisitsMonth` |
| Other | `Complain`, `Response` (responded to the last campaign) |

- **Missing values:** only `Income` (24 rows).

## Tech Stack

- **Language:** Python 3
- **Libraries:** pandas, matplotlib, seaborn, scikit-learn, kneed
- **Environment:** Jupyter Notebook

## Project Workflow

### 1. Data Preprocessing
- **Missing values:** `Income` filled with the median.
- **Feature engineering**
  - `Age` = 2026 − `Year_Birth`
  - `Cutomer_Tenure_Days` = days between the customer's enrolment date and the latest enrolment date in the data
  - `Total_Spending` = sum of all six `Mnt*` product categories
  - `Total_Children` = `Kidhome` + `Teenhome`
  - `Education` grouped into **Undergraduate** (Basic, 2n Cycle), **Graduate** (Graduation) and **Postgraduate** (Master, PhD)
  - `Marital_Status` simplified into `Living_With`: **Partner** (Married, Together) or **Alone** (Single, Divorced, Widow, Alone, Absurd, YOLO)
- **Dropped columns:** `ID`, `Year_Birth`, `Marital_Status`, `Kidhome`, `Teenhome`, `Dt_Customer`, and the six individual spending columns (replaced by the engineered features).
- **Outlier removal:** `Age >= 90` and `Income >= 600,000` removed, leaving **2,236** customers.
- **Exploration:** pair plots and a correlation heatmap.

### 2. Encoding and Scaling
- **One-Hot Encoding** of `Education` and `Living_With`, giving 18 features in total.
- **StandardScaler** so every feature contributes equally to distance calculations.

### 3. Dimensionality Reduction (PCA)
- Visualised the data in 2D and 3D using PCA.
- The first two components explain about **34%** of the variance (23.2% + 11.4%), so a 2D plot loses a lot of information. **3 components** were therefore used for clustering and 3D visualisation.

### 4. Choosing the Number of Clusters (K)
- **Elbow method** (WCSS), with `KneeLocator` from `kneed` to detect the elbow automatically, which suggested **K = 4**.
- **Silhouette score** compared for K = 2 to 10, and plotted together with WCSS.

### 5. Clustering
- **K-Means** (`n_clusters=4`, `random_state=42`)
- **Agglomerative Clustering** (`n_clusters=4`, `linkage="ward"`)
- Both are visualised in 3D PCA space. The Agglomerative labels are used for the final cluster profiling.

### 6. Cluster Characterisation
- Cluster sizes (count plot)
- Income vs. Total Spending scatter plot coloured by cluster
- Per-cluster mean of every feature (`groupby("cluster").mean()`)

## Results: Customer Segments

Cluster averages (from the Agglomerative Clustering run in the notebook):

| Cluster | Living with | Avg. income | Avg. total spending | Avg. children | Avg. catalog purchases | Avg. web visits / month | Campaign response |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **0** | Partner | ~39,700 | ~222 | 1.24 | 0.97 | 6.3 | 7.6% |
| **1** | Partner | ~72,800 | ~1,237 | 0.51 | 5.50 | 3.6 | 16.7% |
| **2** | Alone | ~37,000 | ~166 | 1.27 | 0.84 | 6.7 | 14.2% |
| **3** | Alone | ~70,700 | ~1,190 | 0.46 | 5.01 | 3.7 | **32.0%** |

**Segment descriptions**

- **Cluster 0: Budget-conscious families (partnered).** Lower income and spending, more children, frequent website visitors, lowest campaign response.
- **Cluster 1: Affluent partnered shoppers.** High income and spending, few children, heavy catalog and store buyers, visit the website less often.
- **Cluster 2: Budget-conscious singles.** Lowest income and spending, more children, highest web visits.
- **Cluster 3: Affluent singles.** High income and spending, few children, and by far the **most responsive to marketing campaigns**.

Across all clusters, average `Recency` is similar (about 48 to 50 days), so recency does not separate the segments.

> The labels above are interpretations of the cluster averages. Rename them to suit the business context.

## Business Insights

- **Income level is the main divider.** Two high-value clusters (1 and 3) spend roughly 5 to 7 times more than the two low-value clusters (0 and 2).
- **Cluster 3 is the best campaign target**, with about twice the response rate of Cluster 1 and about four times that of Cluster 0.
- **High spenders buy through catalogs and stores**, while **low spenders browse the website a lot but buy little**. That suggests web promotions, discounts and deals could convert the low-spending clusters.
- **Families with children** sit in the lower-spending groups, so bundles, value packs and family offers may suit them.

## Project Structure

```
smartcart/
├── smartcart.ipynb            # Full analysis notebook
├── smartcart_customers.csv    # Dataset (git-ignored; add it manually)
├── .gitignore                 # Excludes the dataset from version control
└── README.md
```

## How to Run

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd smartcart
   ```
2. **Install dependencies**
   ```bash
   pip install pandas matplotlib seaborn scikit-learn kneed jupyter
   ```
3. **Add the dataset:** `smartcart_customers.csv` is excluded via `.gitignore`, so it won't be in the clone. Obtain it separately and place it in the project root (next to `smartcart.ipynb`).
4. **Launch the notebook**
   ```bash
   jupyter notebook smartcart.ipynb
   ```
5. Run all cells from top to bottom.



