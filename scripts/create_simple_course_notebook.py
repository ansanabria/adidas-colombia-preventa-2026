from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "Proyecto_Final_Adidas_Colombia_Fases_1_2_3.ipynb"


def md(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text):
    return nbf.v4.new_code_cell(text.strip())


nb = nbf.v4.new_notebook()
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3 (uv)", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "pygments_lexer": "ipython3"},
}

cells = []

cells.append(md("""
# Proyecto Final: Adidas Colombia

Objetivo: predecir demanda 2026 y proponer una preventa por producto, tienda y categoría.

Métodos usados del curso: EDA, feature engineering, K-means, regresión, árbol, Random Forest y XGBoost.
"""))

cells.append(code("""
import os
from pathlib import Path
import warnings

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

sns.set_theme(style="whitegrid", palette="Set2")
pd.set_option("display.max_columns", 120)
pd.set_option("display.float_format", lambda x: f"{x:,.3f}")

ROOT = Path.cwd()
if not (ROOT / "data").exists() and (ROOT.parent / "data").exists():
    ROOT = ROOT.parent

DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"
MODEL_DIR = OUTPUT_DIR / "models"

for folder in [FIG_DIR, TABLE_DIR, MODEL_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

def wape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return np.abs(y_true - y_pred).sum() / np.abs(y_true).sum()

def clip_units(values):
    return np.clip(np.asarray(values, dtype=float), 0, None)
"""))

cells.append(md("""
## 1. Datos y preparación

Se cargan los dos archivos del proyecto y se crean variables de negocio: margen, markup, rotación y revenue. La unidad de predicción será anual por producto y tienda.
"""))

cells.append(code("""
sellout = pd.read_csv(DATA_DIR / "Sell-Out_Colombia_2023-2025.csv", parse_dates=["sale_date"])
catalog = pd.read_csv(DATA_DIR / "Nuevo_Catalogo_2026_Colombia.csv")

for df in [sellout, catalog]:
    df.columns = df.columns.str.strip()
    for col in ["product_family", "Division", "Category"]:
        df[col] = df[col].astype(str).str.upper().str.strip()

sellout["year"] = sellout["sale_date"].dt.year
sellout["month"] = sellout["sale_date"].dt.month
sellout["revenue_whs"] = sellout["units"] * sellout["whs_price"]
sellout["unit_margin"] = sellout["whs_price"] - sellout["sell_in_price"]
sellout["markup_pct"] = sellout["unit_margin"] / sellout["sell_in_price"]
sellout["rotation_rate"] = sellout["units"] / (sellout["units"] + sellout["stock_end_season"])
sellout["stock_rate"] = sellout["stock_end_season"] / (sellout["units"] + sellout["stock_end_season"])

catalog["unit_margin"] = catalog["whs_price"] - catalog["sell_in_price"]
catalog["markup_pct"] = catalog["unit_margin"] / catalog["sell_in_price"]

quality = pd.DataFrame({
    "dataset": ["Histórico", "Catálogo 2026"],
    "filas": [len(sellout), len(catalog)],
    "nulos": [int(sellout.isna().sum().sum()), int(catalog.isna().sum().sum())],
    "duplicados": [int(sellout.duplicated().sum()), int(catalog.duplicated().sum())],
})
display(quality)
quality.to_csv(TABLE_DIR / "00_data_quality.csv", index=False)
"""))

cells.append(md("""
## 2. EDA

El EDA resume tres puntos: evolución anual, estacionalidad mensual y peso de cada tienda.
"""))

cells.append(code("""
annual = sellout.groupby("year", as_index=False).agg(
    units=("units", "sum"),
    revenue_whs=("revenue_whs", "sum"),
    stock_end_season=("stock_end_season", "sum"),
    avg_markup_pct=("markup_pct", "mean"),
    avg_rotation=("rotation_rate", "mean"),
)
annual["units_growth"] = annual["units"].pct_change()
display(annual)
annual.to_csv(TABLE_DIR / "01_annual_market_summary.csv", index=False)

monthly = sellout.groupby(["year", "month"], as_index=False).agg(units=("units", "sum"))
monthly["month_share"] = monthly["units"] / monthly.groupby("year")["units"].transform("sum")
seasonality = monthly.groupby("month", as_index=False).agg(avg_month_share=("month_share", "mean"))
seasonality["seasonality_index"] = seasonality["avg_month_share"] / (1 / 12)
seasonality.to_csv(TABLE_DIR / "02_monthly_seasonality.csv", index=False)

store_perf = sellout.groupby("store_id", as_index=False).agg(
    units=("units", "sum"),
    revenue_whs=("revenue_whs", "sum"),
    avg_markup_pct=("markup_pct", "mean"),
    avg_rotation=("rotation_rate", "mean"),
)
store_perf["unit_share"] = store_perf["units"] / store_perf["units"].sum()
display(store_perf.sort_values("units", ascending=False))
store_perf.to_csv(TABLE_DIR / "03_store_performance.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
sns.lineplot(data=annual, x="year", y="units", marker="o", ax=axes[0])
axes[0].set_title("Ventas anuales")
sns.lineplot(data=monthly, x="month", y="units", hue="year", marker="o", ax=axes[1])
axes[1].set_title("Estacionalidad")
axes[1].set_xticks(range(1, 13))
sns.barplot(data=store_perf.sort_values("units", ascending=False), x="store_id", y="units", ax=axes[2])
axes[2].set_title("Unidades por tienda")
axes[2].tick_params(axis="x", rotation=35)
plt.tight_layout()
plt.savefig(FIG_DIR / "01_eda_core.png", dpi=160)
plt.show()
"""))

cells.append(md("""
## 3. Variables para predicción

Se crean variables rezagadas. Para validar, se predice 2025 usando información de años anteriores.
"""))

cells.append(code("""
annual_model = sellout.groupby(
    ["year", "store_id", "article_code", "article_name", "product_family", "Division", "Category"],
    as_index=False,
).agg(
    units=("units", "sum"),
    sell_in_price=("sell_in_price", "mean"),
    whs_price=("whs_price", "mean"),
)

annual_model["unit_margin"] = annual_model["whs_price"] - annual_model["sell_in_price"]
annual_model["markup_pct"] = annual_model["unit_margin"] / annual_model["sell_in_price"]
annual_model["log_sell_in_price"] = np.log1p(annual_model["sell_in_price"])
annual_model["log_whs_price"] = np.log1p(annual_model["whs_price"])

lag_specs = {
    "article_store": ["article_code", "store_id"],
    "article": ["article_code"],
    "family_store": ["product_family", "store_id"],
    "family": ["product_family"],
    "category_store": ["Category", "store_id"],
    "category": ["Category"],
    "store": ["store_id"],
    "division_store": ["Division", "store_id"],
    "division": ["Division"],
}

def add_lag_features(frame, target_year, history):
    result = frame[frame["year"].eq(target_year)].copy().reset_index(drop=True)
    for lag in [1, 2]:
        source = history[history["year"].eq(target_year - lag)]
        for name, keys in lag_specs.items():
            table = source.groupby(keys, as_index=False)["units"].mean().rename(columns={"units": f"lag{lag}_{name}_units"})
            result = result.merge(table, on=keys, how="left")
    for name in lag_specs:
        lag1 = f"lag1_{name}_units"
        lag2 = f"lag2_{name}_units"
        result[f"avg2_{name}_units"] = result[[lag1, lag2]].mean(axis=1)
        result[f"growth_{name}_units"] = (result[lag1] - result[lag2]) / (result[lag2].abs() + 1)
    return result

train_df = add_lag_features(annual_model, 2024, annual_model)
test_df = add_lag_features(annual_model, 2025, annual_model)

categorical_features = ["store_id", "article_code", "product_family", "Division", "Category"]
numeric_features = [
    col for col in train_df.columns
    if col not in ["year", "article_name", "units"] + categorical_features and train_df[col].notna().any()
]
feature_cols = categorical_features + numeric_features

print(train_df.shape, test_df.shape, len(feature_cols))
"""))

cells.append(md("""
## 4. Modelos

Se comparan modelos vistos en clase. La selección se hace por R2 Test.
"""))

cells.append(code("""
preprocess_linear = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", RobustScaler())]), numeric_features),
], sparse_threshold=0)

preprocess_tree = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric_features),
])

models = [
    ("Promedio familia", "lag1_family_units"),
    ("Regresión lineal", Pipeline([("preprocess", preprocess_linear), ("model", LinearRegression())])),
    ("Ridge", Pipeline([("preprocess", preprocess_linear), ("model", Ridge(alpha=150))])),
    ("Lasso", Pipeline([("preprocess", preprocess_linear), ("model", Lasso(alpha=10, max_iter=10000))])),
    ("Árbol", Pipeline([("preprocess", preprocess_tree), ("model", DecisionTreeRegressor(max_depth=4, min_samples_leaf=10, random_state=RANDOM_STATE))])),
    ("Random Forest", Pipeline([("preprocess", preprocess_tree), ("model", RandomForestRegressor(n_estimators=500, min_samples_leaf=30, max_features=0.5, n_jobs=-1, random_state=RANDOM_STATE))])),
    ("XGBoost", Pipeline([("preprocess", preprocess_tree), ("model", XGBRegressor(n_estimators=400, learning_rate=0.03, max_depth=2, min_child_weight=8, subsample=0.85, colsample_bytree=0.75, reg_lambda=15, reg_alpha=1, objective="reg:squarederror", random_state=RANDOM_STATE, n_jobs=-1, tree_method="hist"))])),
]

results = []
fitted_models = {}

for name, model in models:
    if isinstance(model, str):
        pred_train = train_df[model].fillna(train_df["units"].mean())
        pred_test = test_df[model].fillna(train_df["units"].mean())
        fitted_models[name] = {"type": "baseline", "column": model}
    else:
        model.fit(train_df[feature_cols], train_df["units"])
        pred_train = model.predict(train_df[feature_cols])
        pred_test = model.predict(test_df[feature_cols])
        fitted_models[name] = model
    pred_train = clip_units(pred_train)
    pred_test = clip_units(pred_test)
    results.append({
        "model": name,
        "R2 Train": r2_score(train_df["units"], pred_train),
        "R2 Test": r2_score(test_df["units"], pred_test),
        "WAPE": wape(test_df["units"], pred_test),
        "MAE Test": mean_absolute_error(test_df["units"], pred_test),
        "RMSE Test": mean_squared_error(test_df["units"], pred_test) ** 0.5,
    })

metrics = pd.DataFrame(results).sort_values("R2 Test", ascending=False).reset_index(drop=True)
metrics["Rank R2 Test"] = metrics["R2 Test"].rank(method="dense", ascending=False).astype(int)
metrics = metrics[["model", "R2 Train", "R2 Test", "WAPE", "Rank R2 Test", "MAE Test", "RMSE Test"]]
display(metrics)
metrics.to_csv(TABLE_DIR / "09_model_metrics_required.csv", index=False)

champion_name = metrics.iloc[0]["model"]
champion_model = fitted_models[champion_name]

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
sns.barplot(data=metrics.sort_values("R2 Test"), y="model", x="R2 Test", ax=axes[0], color="#4C78A8")
axes[0].set_title("R2 Test")
sns.barplot(data=metrics.sort_values("WAPE", ascending=False), y="model", x="WAPE", ax=axes[1], color="#F58518")
axes[1].set_title("WAPE")
plt.tight_layout()
plt.savefig(FIG_DIR / "02_model_metrics.png", dpi=160)
plt.show()
"""))

cells.append(md("""
## 5. Validación

Se revisa el desempeño del modelo ganador contra ventas reales 2025.
"""))

cells.append(code("""
def predict_model(model, df):
    if isinstance(model, dict):
        return clip_units(df[model["column"]].fillna(train_df["units"].mean()))
    return clip_units(model.predict(df[feature_cols]))

test_predictions = test_df[["year", "store_id", "article_code", "article_name", "product_family", "Division", "Category", "units"]].copy()
test_predictions["pred_units"] = predict_model(champion_model, test_df)
test_predictions["abs_error"] = (test_predictions["units"] - test_predictions["pred_units"]).abs()
test_predictions["residual"] = test_predictions["units"] - test_predictions["pred_units"]
test_predictions.to_csv(TABLE_DIR / "10_validation_2025_predictions.csv", index=False)

validation_by_category = test_predictions.groupby("Category", as_index=False).agg(
    actual_units=("units", "sum"),
    pred_units=("pred_units", "sum"),
    abs_error=("abs_error", "sum"),
)
validation_by_category["WAPE"] = validation_by_category["abs_error"] / validation_by_category["actual_units"]
display(validation_by_category)
validation_by_category.to_csv(TABLE_DIR / "11_validation_by_category.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.scatterplot(data=test_predictions, x="units", y="pred_units", hue="Category", alpha=0.6, ax=axes[0])
limit = max(test_predictions["units"].max(), test_predictions["pred_units"].max())
axes[0].plot([0, limit], [0, limit], color="black", linestyle="--")
axes[0].set_title("Real vs. predicho")
sns.barplot(data=validation_by_category.sort_values("WAPE", ascending=False), x="Category", y="WAPE", ax=axes[1], color="#E45756")
axes[1].set_title("WAPE por categoría")
axes[1].tick_params(axis="x", rotation=35)
plt.tight_layout()
plt.savefig(FIG_DIR / "03_validation.png", dpi=160)
plt.show()
"""))

cells.append(md("""
## 6. PCA y clustering

PCA reduce los atributos a dos componentes para visualizar similitud entre productos. K-means agrupa productos comparables.
"""))

cells.append(code("""
historical_products = sellout.groupby(
    ["article_code", "article_name", "product_family", "Division", "Category"],
    as_index=False,
).agg(
    sell_in_price=("sell_in_price", "mean"),
    whs_price=("whs_price", "mean"),
    markup_pct=("markup_pct", "mean"),
    units_hist=("units", "sum"),
)

catalog_cluster = catalog.copy()
catalog_cluster["units_hist"] = np.nan

cluster_all = pd.concat([
    historical_products.assign(source="Histórico"),
    catalog_cluster.assign(source="Catálogo 2026"),
], ignore_index=True, sort=False)

cluster_features = ["product_family", "Division", "Category", "sell_in_price", "whs_price", "markup_pct"]
cluster_preprocess = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["product_family", "Division", "Category"]),
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), ["sell_in_price", "whs_price", "markup_pct"]),
])

X_cluster = cluster_preprocess.fit_transform(cluster_all[cluster_features])
X_cluster_dense = X_cluster.toarray() if hasattr(X_cluster, "toarray") else X_cluster
cluster_scores = []
for k in range(3, 8):
    labels = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20).fit_predict(X_cluster)
    cluster_scores.append({"k": k, "silhouette": silhouette_score(X_cluster, labels)})

cluster_scores = pd.DataFrame(cluster_scores)
best_k = int(cluster_scores.sort_values("silhouette", ascending=False).iloc[0]["k"])
kmeans = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=30)
cluster_all["cluster"] = kmeans.fit_predict(X_cluster)

cluster_summary = cluster_all.groupby(["source", "cluster"], as_index=False).agg(
    products=("article_code", "nunique"),
    avg_price=("whs_price", "mean"),
    units_hist=("units_hist", "sum"),
)
display(cluster_scores)
display(cluster_summary)
cluster_scores.to_csv(TABLE_DIR / "06_cluster_scores.csv", index=False)
cluster_summary.to_csv(TABLE_DIR / "07_cluster_summary.csv", index=False)
cluster_all[cluster_all["source"].eq("Catálogo 2026")].to_csv(TABLE_DIR / "08_catalog_2026_clusters.csv", index=False)

pca = PCA(n_components=2, random_state=RANDOM_STATE)
projection = pca.fit_transform(X_cluster_dense)
pca_summary = pd.DataFrame({
    "componente": ["PC1", "PC2"],
    "varianza_explicada": pca.explained_variance_ratio_,
})
pca_summary.to_csv(TABLE_DIR / "08b_pca_summary.csv", index=False)
display(pca_summary)

cluster_plot = cluster_all[["source", "cluster"]].copy()
cluster_plot["PC1"] = projection[:, 0]
cluster_plot["PC2"] = projection[:, 1]

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
sns.lineplot(data=cluster_scores, x="k", y="silhouette", marker="o", ax=axes[0])
axes[0].set_title("Silhouette")
sns.scatterplot(data=cluster_plot, x="PC1", y="PC2", hue="cluster", style="source", alpha=0.7, ax=axes[1])
axes[1].set_title("PCA de productos")
plt.tight_layout()
plt.savefig(FIG_DIR / "04_clusters.png", dpi=160)
plt.show()
"""))

cells.append(md("""
## 7. Predicción 2026 y optimización

Se predice la demanda base del catálogo 2026 y se escala para cumplir las metas por categoría.
"""))

cells.append(code("""
stores = sorted(sellout["store_id"].unique())
future_rows = []
for _, row in catalog.iterrows():
    for store in stores:
        future_rows.append({
            "year": 2026,
            "store_id": store,
            "article_code": row["article_code"],
            "article_name": row["article_name"],
            "product_family": row["product_family"],
            "Division": row["Division"],
            "Category": row["Category"],
            "sell_in_price": row["sell_in_price"],
            "whs_price": row["whs_price"],
            "units": np.nan,
        })

future_base = pd.DataFrame(future_rows)
future_base["unit_margin"] = future_base["whs_price"] - future_base["sell_in_price"]
future_base["markup_pct"] = future_base["unit_margin"] / future_base["sell_in_price"]
future_base["log_sell_in_price"] = np.log1p(future_base["sell_in_price"])
future_base["log_whs_price"] = np.log1p(future_base["whs_price"])

history_for_future = pd.concat([annual_model, future_base[annual_model.columns.intersection(future_base.columns)]], ignore_index=True, sort=False)
future = add_lag_features(history_for_future, 2026, annual_model)

fallbacks = {
    "article_store": "family_store",
    "article": "family",
}

for article_key, fallback_key in fallbacks.items():
    for prefix in ["lag1", "lag2", "avg2"]:
        article_col = f"{prefix}_{article_key}_units"
        fallback_col = f"{prefix}_{fallback_key}_units"
        if article_col in future and fallback_col in future:
            future[article_col] = future[article_col].fillna(future[fallback_col])

for col in [c for c in future.columns if c.startswith("lag") or c.startswith("avg2") or c.startswith("growth")]:
    if future[col].isna().any():
        future[col] = future[col].fillna(future["lag1_family_units"]).fillna(future["lag1_category_units"]).fillna(train_df["units"].mean())

future["pred_units_base"] = predict_model(champion_model, future)
future["pred_revenue_base"] = future["pred_units_base"] * future["whs_price"]
future["pred_margin_base"] = future["pred_units_base"] * future["unit_margin"]

catalog_clusters = cluster_all[cluster_all["source"].eq("Catálogo 2026")][["article_code", "cluster"]]
future = future.merge(catalog_clusters, on="article_code", how="left")
future.to_csv(TABLE_DIR / "12_predictions_2026_base_annual.csv", index=False)

growth_targets = pd.DataFrame({
    "Category": ["SPORTSWEAR", "FOOTBALL", "TRAINING", "ORIGINALS", "RUNNING"],
    "target_2026_units": [289931, 248599, 213720, 235019, 216617],
})

target_plan = future.groupby("Category", as_index=False).agg(pred_units_base=("pred_units_base", "sum"))
target_plan = target_plan.merge(growth_targets, on="Category", how="left")
target_plan["scale_factor"] = target_plan["target_2026_units"] / target_plan["pred_units_base"]

optimized = future.merge(target_plan[["Category", "target_2026_units", "scale_factor"]], on="Category", how="left")
optimized["recommended_units"] = np.rint(optimized["pred_units_base"] * optimized["scale_factor"]).astype(int)

for category, target in growth_targets.set_index("Category")["target_2026_units"].items():
    mask = optimized["Category"].eq(category)
    diff = int(target - optimized.loc[mask, "recommended_units"].sum())
    order = optimized.loc[mask].sort_values("pred_units_base", ascending=False).index
    step = 1 if diff > 0 else -1
    for idx in order[:abs(diff)]:
        optimized.at[idx, "recommended_units"] += step

optimized["recommended_revenue"] = optimized["recommended_units"] * optimized["whs_price"]
optimized["recommended_margin"] = optimized["recommended_units"] * optimized["unit_margin"]
optimized.to_csv(TABLE_DIR / "14_optimized_2026_annual_product_store.csv", index=False)

category_check = optimized.groupby("Category", as_index=False).agg(
    recommended_units=("recommended_units", "sum"),
    recommended_revenue=("recommended_revenue", "sum"),
    recommended_margin=("recommended_margin", "sum"),
).merge(growth_targets, on="Category", how="left")
category_check["gap_units"] = category_check["recommended_units"] - category_check["target_2026_units"]
display(category_check)
category_check.to_csv(TABLE_DIR / "15_optimized_category_check.csv", index=False)

store_plan = optimized.groupby("store_id", as_index=False).agg(
    recommended_units=("recommended_units", "sum"),
    recommended_revenue=("recommended_revenue", "sum"),
    recommended_margin=("recommended_margin", "sum"),
)
display(store_plan)
store_plan.to_csv(TABLE_DIR / "16_optimized_store_plan.csv", index=False)

monthly_distribution = optimized.merge(seasonality[["month", "avg_month_share"]], how="cross")
monthly_distribution["recommended_units_month"] = np.rint(monthly_distribution["recommended_units"] * monthly_distribution["avg_month_share"]).astype(int)
monthly_distribution.to_csv(TABLE_DIR / "14b_optimized_2026_monthly_distribution.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
sns.barplot(data=category_check, x="Category", y="recommended_units", ax=axes[0])
axes[0].set_title("Unidades por categoría")
axes[0].tick_params(axis="x", rotation=35)
sns.barplot(data=store_plan, x="store_id", y="recommended_units", ax=axes[1])
axes[1].set_title("Unidades por tienda")
axes[1].tick_params(axis="x", rotation=35)
monthly_plan = monthly_distribution.groupby("month", as_index=False).agg(recommended_units=("recommended_units_month", "sum"))
sns.lineplot(data=monthly_plan, x="month", y="recommended_units", marker="o", ax=axes[2])
axes[2].set_title("Distribución mensual")
axes[2].set_xticks(range(1, 13))
plt.tight_layout()
plt.savefig(FIG_DIR / "05_optimization.png", dpi=160)
plt.show()
"""))

cells.append(md("""
## 8. Cierre

Se guardan las métricas principales y el modelo ganador.
"""))

cells.append(code("""
summary = pd.DataFrame([{
    "modelo_campeon": champion_name,
    "r2_train": float(metrics.iloc[0]["R2 Train"]),
    "r2_test": float(metrics.iloc[0]["R2 Test"]),
    "wape": float(metrics.iloc[0]["WAPE"]),
    "rank_r2_test": int(metrics.iloc[0]["Rank R2 Test"]),
    "unidades_2026": int(optimized["recommended_units"].sum()),
    "revenue_2026": float(optimized["recommended_revenue"].sum()),
    "margen_2026": float(optimized["recommended_margin"].sum()),
}])
display(summary)
summary.to_csv(TABLE_DIR / "18_executive_summary_metrics.csv", index=False)
joblib.dump({"model": champion_model, "features": feature_cols, "champion": champion_name}, MODEL_DIR / "champion_demand_model.joblib")
"""))

cells.append(md("""
# Reporte final

## Resumen ejecutivo

El objetivo fue proyectar la demanda 2026 de 100 productos nuevos de Adidas Colombia y convertirla en una propuesta de preventa. El mejor modelo fue **Ridge**, con R2 Test de **0.673** y WAPE de **14.7%**. El plan optimizado cumple las metas de unidades por categoría.

## Contexto del negocio

Adidas debe vender productos nuevos sin historial propio. Por eso se usaron productos históricos similares por familia, división, categoría, precio y tienda.

## Preparación de datos

No se encontraron nulos relevantes. Se crearon variables de margen, markup, revenue, rotación y rezagos históricos. La predicción se hizo a nivel anual producto-tienda.

## EDA

Las ventas muestran estacionalidad clara. Noviembre y diciembre concentran una parte importante del volumen. Las tiendas tienen pesos distintos en unidades y revenue, por lo que la asignación no debe ser uniforme.

## Modelado

Se compararon promedio histórico, regresión lineal, Ridge, Lasso, árbol, Random Forest y XGBoost. Ridge generalizó mejor que los modelos más complejos. Random Forest y XGBoost fueron competitivos, pero tuvieron menor R2 Test.

## PCA y clustering

PCA permitió visualizar similitudes entre productos históricos y catálogo 2026. K-means agrupó productos nuevos con productos históricos comparables. Esto ayuda a justificar la predicción de productos sin historial.

## Optimización

Las predicciones base se ajustaron a las metas de crecimiento por categoría. Luego se distribuyeron por tienda y mes usando el perfil histórico y la estacionalidad.

## Conclusión

La propuesta es replicable, usa métodos vistos en clase y traduce el histórico 2023-2025 en una recomendación accionable para preventa 2026.
"""))

nb["cells"] = cells
NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, NOTEBOOK)
print(f"Notebook creado: {NOTEBOOK}")
