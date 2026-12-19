import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report, accuracy_score, recall_score, f1_score


def load_and_verify_data():
    """Load all 5 QuickCart CSVs explicitly handling literal 'N/A' values."""
    na_vals = ['N/A', 'missing', '--', 'NA', 'null']
    stores = pd.read_csv('dim_stores.csv', na_values=na_vals, keep_default_na=True)
    skus = pd.read_csv('dim_skus.csv', na_values=na_vals, keep_default_na=True)
    suppliers = pd.read_csv('dim_suppliers.csv', na_values=na_vals, keep_default_na=True)
    events = pd.read_csv('dim_events.csv', na_values=na_vals, keep_default_na=True)
    fact = pd.read_csv('fact_inventory_daily.csv', na_values=na_vals, keep_default_na=True)

    # Planted Data Quality Fix 1: standardize city_display casing
    stores['city_display'] = stores['city_display'].str.title()

    print("=== Row Counts ===")
    print(f"dim_stores: {stores.shape[0]} | dim_skus: {skus.shape[0]} | dim_suppliers: {suppliers.shape[0]} | dim_events: {events.shape[0]} | fact: {fact.shape[0]}")

    print("\n=== Target Distribution ===")
    vc = fact['stockout_risk'].value_counts()
    pct = fact['stockout_risk'].value_counts(normalize=True) * 100
    for k in ['Safe', 'At-Risk', 'Imminent']:
        print(f"  {k}: {vc[k]:,} ({pct[k]:.2f}%)")

    miss_lt = fact['lead_time_days_actual'].isna().sum()
    print(f"\nMissing lead_time_days_actual: {miss_lt:,} / {len(fact):,} ({miss_lt / len(fact) * 100:.1f}%)")
    return stores, skus, suppliers, events, fact


def build_features(stores, skus, suppliers, events, fact):
    """Join tables and engineer domain features."""
    df = (
        fact
        .merge(stores, on='store_id', how='left')
        .merge(skus, on=['sku_id', 'supplier_id'], how='left')
        .merge(suppliers, on='supplier_id', how='left')
        .merge(events, on='date', how='left')
    )

    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values(['store_id', 'sku_id', 'date']).reset_index(drop=True)

    # Engineered features
    df['reorder_gap'] = df['reorder_point'] - df['closing_stock']
    df['days_of_cover_ratio'] = df['days_of_cover'] / df['lead_time_days_expected'].replace(0, np.nan)

    # Planted Data Quality Fix 2: impute supplier reliability_score with category median
    cat_medians = df.groupby('category')['reliability_score'].transform('median')
    global_median = df['reliability_score'].median()
    df['supplier_reliability_clean'] = df['reliability_score'].fillna(cat_medians).fillna(global_median)

    # Binary flags
    df['is_perishable_bin'] = (df['is_perishable'] == 'Y').astype(int)
    df['festive_relevant_bin'] = (df['festive_relevant'] == 'Y').astype(int)
    df['is_festival_week_bin'] = (df['is_festival_week'] == 'Y').astype(int)
    df['reorder_placed_bin'] = (df['reorder_placed'] == 'Y').astype(int)

    # Recent reorder within prior 3 days (strictly lagged to prevent leakage)
    grp = df.groupby(['store_id', 'sku_id'])['reorder_placed_bin']
    df['is_recent_reorder_3d'] = (
        (grp.shift(1).fillna(0) + grp.shift(2).fillna(0) + grp.shift(3).fillna(0)) > 0
    ).astype(int)

    # Temporal features around Diwali Week (Oct 22-26, 2026)
    df['day_of_month'] = df['date'].dt.day
    festival_start = pd.Timestamp('2026-10-22')
    df['days_since_festival_start'] = (df['date'] - festival_start).dt.days.clip(lower=-30)

    return df


def train_and_evaluate(df):
    """Leak-free time-based split: Train Oct 1-23, Test Oct 24-30."""
    num_features = [
        'opening_stock', 'closing_stock', 'units_demanded', 'units_sold',
        'reorder_point', 'lead_time_days_expected', 'sales_velocity_7d',
        'days_of_cover', 'reorder_gap', 'days_of_cover_ratio',
        'supplier_reliability_clean', 'lead_time_variance_days',
        'unit_price_inr', 'shelf_life_days', 'sqft', 'baseline_daily_orders',
        'demand_multiplier_festive', 'demand_multiplier_other',
        'is_perishable_bin', 'festive_relevant_bin', 'is_festival_week_bin',
        'reorder_placed_bin', 'is_recent_reorder_3d',
        'day_of_month', 'days_since_festival_start'
    ]
    cat_features = ['category', 'store_size', 'popularity_tier', 'event_type']

    train_mask = df['date'] <= '2026-10-23'
    test_mask = df['date'] >= '2026-10-24'

    X_train = df.loc[train_mask, num_features + cat_features]
    y_train = df.loc[train_mask, 'stockout_risk']
    X_test = df.loc[test_mask, num_features + cat_features]
    y_test = df.loc[test_mask, 'stockout_risk']

    print(f"\nTrain shape: {X_train.shape} | Test shape: {X_test.shape}")

    preprocess = ColumnTransformer([
        ('num', StandardScaler(), num_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features)
    ])

    models = {
        'Majority Baseline': Pipeline([('prep', preprocess), ('clf', DummyClassifier(strategy='most_frequent'))]),
        'Logistic Regression (balanced)': Pipeline([('prep', preprocess), ('clf', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))]),
        'Random Forest (balanced)': Pipeline([('prep', preprocess), ('clf', RandomForestClassifier(n_estimators=200, max_depth=12, class_weight='balanced', random_state=42, n_jobs=-1))]),
        'Gradient Boosting': Pipeline([('prep', preprocess), ('clf', GradientBoostingClassifier(n_estimators=150, max_depth=4, learning_rate=0.08, random_state=42))])
    }

    results = []
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = accuracy_score(y_test, preds)
        macro_f1 = f1_score(y_test, preds, average='macro', zero_division=0)
        imm_recall = recall_score(y_test, preds, labels=['Imminent'], average=None, zero_division=0)[0]
        imm_f1 = f1_score(y_test, preds, labels=['Imminent'], average=None, zero_division=0)[0]
        results.append({
            'Model': name,
            'Accuracy': f"{acc * 100:.2f}%",
            'Macro F1': f"{macro_f1:.3f}",
            'Imminent Recall': f"{imm_recall * 100:.2f}%",
            'Imminent F1': f"{imm_f1:.3f}"
        })
        print(f"\n=== {name} ===")
        print(classification_report(y_test, preds, labels=['Safe', 'At-Risk', 'Imminent'], digits=3, zero_division=0))

    print("\n=== MODEL COMPARISON SUMMARY ===")
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == '__main__':
    stores, skus, suppliers, events, fact = load_and_verify_data()
    df = build_features(stores, skus, suppliers, events, fact)
    train_and_evaluate(df)
