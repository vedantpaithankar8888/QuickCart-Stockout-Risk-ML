# 📦 QuickCart Warehouse Inventory Stockout Risk Prediction

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange?logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-150458?logo=pandas&logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-success)

An end-to-end **multi-table supervised machine learning classification project** that predicts daily inventory stockout risk (`Safe`, `At-Risk`, or `Imminent`) per SKU, per store, per day for a quick-commerce dark-store operator across 6 Indian metros.

---

## 📌 Business Problem & Objective

QuickCart operates **12 dark stores**, stocking **60 SKUs** across **8 categories**, sourced from **15 suppliers**. Every day, inventory planners face an asymmetric-cost triage problem:
* **Under-ordering (False Negatives on `Imminent`):** Empty shelves, lost sales, and negative customer reviews.
* **Over-ordering (False Positives):** Tied-up working capital and wasted warehouse space, especially for perishable goods.

**Goal:** Build a leak-free classification pipeline optimized for **`Imminent` stockout recall**, enabling proactive replenishment before shelves run dry—especially during high-demand spikes like **Diwali Week**.

---

## 🗂️ Repository Structure

```text
QuickCart-Stockout-Risk-ML/
├── dim_stores.csv              # 12 dark stores across 6 Indian metros
├── dim_skus.csv                # 60 SKUs across 8 categories (perishable & festive flags)
├── dim_suppliers.csv           # 15 suppliers with lead times & reliability scores
├── dim_events.csv              # 30-day event calendar (Oct 1–30, 2026)
├── fact_inventory_daily.csv    # 21,600 daily store-SKU inventory records (12×60×30)
├── train_stockout_model.py     # End-to-end ETL, feature engineering & ML pipeline
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation
```

---

## 🔍 Data Quality & Verification

Before modeling, all 5 relational CSV tables were joined and audited against operational sanity checks:

| Check | Result |
| :--- | :--- |
| **Table Row Counts** | `stores`: 12 \| `skus`: 60 \| `suppliers`: 15 \| `events`: 30 \| `fact`: 21,600 |
| **Target Distribution** | `Safe`: 14,131 (**65.42%**) \| `At-Risk`: 5,186 (**24.01%**) \| `Imminent`: 2,283 (**10.57%**) |
| **Missing `lead_time_days_actual`** | 19,899 / 21,600 (**92.1%**) — expected by construction (populated only on reorder days) |
| **Festival Week Effect** | Non-festival `Imminent` rate: **9.51%** vs. Diwali Week: **23.31%** (**2.45x spike**) |
| **Perishable Effect** | Non-perishable: **9.30%** vs. Perishable: **12.77%** |

### Planted Data-Quality Issues Resolved
1. **Inconsistent City Casing (`dim_stores.csv`):** 2 of 12 rows (`ST03`: `BENGALURU`, `ST09`: `hyderabad`) had inconsistent casing in `city_display`. Standardized using `.str.title()`.
2. **Literal `'N/A'` Reliability Scores (`dim_suppliers.csv`):** 3 of 15 suppliers (`SUP06`, `SUP14`, `SUP15`) stored reliability scores as literal `'N/A'` strings. Explicitly handled via `na_values=['N/A', 'missing', '--', 'NA', 'null']` on load and imputed with the **category median** (global median fallback).

---

## ⚙️ Feature Engineering & Validation Strategy

### Key Engineered Features (29 Total)
* **`reorder_gap`:** `reorder_point - closing_stock` (distance past or before the replenishment trigger)
* **`days_of_cover_ratio`:** `days_of_cover / lead_time_days_expected` (normalized stock runway)
* **`supplier_reliability_clean`:** Category-median imputed supplier reliability score
* **`is_recent_reorder_3d`:** Strictly lagged rolling indicator checking if a reorder was placed in the prior 3 days per `(store_id, sku_id)` (prevents lookahead leakage)
* **Temporal & Event Signals:** `day_of_month`, `days_since_festival_start` (relative to Diwali Week Oct 22–26, 2026)
* **Categorical Encoding:** One-hot encoded `category`, `store_size`, `popularity_tier`, and `event_type`

### Leak-Free Time-Based Split
Because this is a daily panel dataset (same store–SKU pairs repeated over 30 days), a random row-level split would cause severe temporal leakage. Instead, we used a strict chronological split:
* **Training Set:** Oct 1 – Oct 23, 2026 (**16,560 rows**, 9.11% `Imminent`)
* **Test Set:** Oct 24 – Oct 30, 2026 (**5,040 rows**, 15.38% `Imminent` — captures the peak of Diwali Week)

---

## 📊 Model Comparison (Test Set: Oct 24–30, 2026)

| Model | Accuracy | Macro F1 | `Imminent` Recall | `Imminent` F1 |
| :--- | :---: | :---: | :---: | :---: |
| **Majority Baseline** | 62.28% | 0.256 | 0.00% | 0.000 |
| **Logistic Regression (balanced)** | 93.31% | 0.888 | **93.16%** | 0.837 |
| **Random Forest (balanced)** | 94.64% | 0.902 | 79.74% | 0.825 |
| **Gradient Boosting** | **95.83%** | **0.923** | 82.97% | **0.861** |

### Key Takeaways & Business Insights
* **Best Overall Model:** **Gradient Boosting** delivers the strongest balanced performance with **95.83% accuracy**, **0.923 macro F1**, and **0.861 `Imminent` F1**.
* **Best for Stockout Prevention (Recall):** **Balanced Logistic Regression** catches **93.16%** of all `Imminent` stockouts (missing far fewer critical stockouts during the Diwali surge compared to default tree thresholds).
* **Top Predictive Signals:** `days_of_cover`, `days_of_cover_ratio`, `reorder_gap`, and `closing_stock` drive the vast majority of classification decisions.

---

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/vedantpaithankar8888/QuickCart-Stockout-Risk-ML.git
   cd QuickCart-Stockout-Risk-ML
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the training & evaluation pipeline:**
   ```bash
   python train_stockout_model.py
   ```

---

## 🛠️ Tech Stack
* **Language:** Python 3.9+
* **Data Manipulation:** Pandas, NumPy
* **Machine Learning:** scikit-learn (`ColumnTransformer`, `Pipeline`, `LogisticRegression`, `RandomForestClassifier`, `GradientBoostingClassifier`)

---

## 👤 Author
**Vedant Vijay Paithankar**
