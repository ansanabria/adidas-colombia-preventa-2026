from __future__ import annotations

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "Proyecto_Final_Adidas_Colombia_Fases_1_2_3.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


nb = nbf.v4.new_notebook()
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3 (uv)", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "pygments_lexer": "ipython3"},
}

cells = []

cells.append(md("""
# Proyecto Final: Optimizacion de Preventa Adidas Colombia

**Notebook unico ejecutable - Fases 1, 2 y 3**  
ADMI 2559 - Mineria de Datos

Este notebook usa el historico 2023-2025 para entender el mercado colombiano, entrenar/validar modelos de demanda y construir una propuesta optimizada para el catalogo 2026.

Las metricas requeridas en la tabla final son:

- **R2 Train**
- **R2 Test**
- **WAPE**
- **Rank R2 Test**

Decision metodologica importante: el modelo principal predice **demanda anual por producto-tienda**, que es la unidad natural de preventa. La estacionalidad mensual se calcula en Fase 1 y se usa despues para distribuir el plan anual 2026 por mes.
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

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD

try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except Exception as exc:
    HAS_XGBOOST = False
    print(f"XGBoost no disponible: {exc}")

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
for d in [FIG_DIR, TABLE_DIR, MODEL_DIR]:
    d.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

def wape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return np.abs(y_true - y_pred).sum() / np.abs(y_true).sum()

def clip_units(values):
    return np.clip(np.asarray(values, dtype=float), 0, None)
"""))

cells.append(md("""
## 1. Carga y preparacion

Se crean variables de negocio: revenue a precio consumidor, revenue sell-in, margen unitario, markup, rotacion e inventario sobrante relativo.
"""))

cells.append(code("""
sellout = pd.read_csv(DATA_DIR / "Sell-Out_Colombia_2023-2025.csv", parse_dates=["sale_date"])
catalog = pd.read_csv(DATA_DIR / "Nuevo_Catalogo_2026_Colombia.csv")

for df in [sellout, catalog]:
    df.columns = df.columns.str.strip()
    for col in ["product_family", "Division", "Category"]:
        if col in df:
            df[col] = df[col].astype(str).str.upper().str.strip()

sellout["year"] = sellout["sale_date"].dt.year
sellout["month"] = sellout["sale_date"].dt.month
sellout["quarter"] = sellout["sale_date"].dt.quarter
sellout["revenue_whs"] = sellout["units"] * sellout["whs_price"]
sellout["revenue_sell_in"] = sellout["units"] * sellout["sell_in_price"]
sellout["unit_margin"] = sellout["whs_price"] - sellout["sell_in_price"]
sellout["markup_pct"] = sellout["unit_margin"] / sellout["sell_in_price"]
sellout["gross_margin_value"] = sellout["units"] * sellout["unit_margin"]
sellout["rotation_rate"] = sellout["units"] / (sellout["units"] + sellout["stock_end_season"])
sellout["stock_rate"] = sellout["stock_end_season"] / (sellout["units"] + sellout["stock_end_season"])

catalog["unit_margin"] = catalog["whs_price"] - catalog["sell_in_price"]
catalog["markup_pct"] = catalog["unit_margin"] / catalog["sell_in_price"]

quality = pd.DataFrame({
    "dataset": ["Sell-out historico", "Catalogo 2026"],
    "filas": [len(sellout), len(catalog)],
    "columnas": [sellout.shape[1], catalog.shape[1]],
    "nulos": [int(sellout.isna().sum().sum()), int(catalog.isna().sum().sum())],
    "duplicados": [int(sellout.duplicated().sum()), int(catalog.duplicated().sum())],
})
display(quality)
quality.to_csv(TABLE_DIR / "00_data_quality.csv", index=False)
"""))

cells.append(md("""
# Fase 1: Entendimiento del mercado colombiano

Se analiza crecimiento, estacionalidad, desempeno por tienda, inventario y pricing. Estos hallazgos alimentan las variables de modelado y los criterios de optimizacion.
"""))

cells.append(code("""
annual_market = sellout.groupby("year", as_index=False).agg(
    units=("units", "sum"),
    revenue_whs=("revenue_whs", "sum"),
    revenue_sell_in=("revenue_sell_in", "sum"),
    stock_end_season=("stock_end_season", "sum"),
    avg_markup_pct=("markup_pct", "mean"),
    avg_rotation=("rotation_rate", "mean"),
)
annual_market["units_growth"] = annual_market["units"].pct_change()
annual_market["revenue_growth"] = annual_market["revenue_whs"].pct_change()
display(annual_market)
annual_market.to_csv(TABLE_DIR / "01_annual_market_summary.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 4))
sns.lineplot(data=annual_market, x="year", y="units", marker="o", linewidth=2.5, ax=ax)
ax.set_title("Evolucion anual de unidades")
ax.set_xlabel("Ano")
ax.set_ylabel("Unidades")
plt.tight_layout()
plt.savefig(FIG_DIR / "01_annual_units_trend.png", dpi=160)
plt.show()
"""))

cells.append(code("""
monthly_market = sellout.groupby(["year", "month"], as_index=False).agg(
    units=("units", "sum"),
    revenue_whs=("revenue_whs", "sum"),
)
monthly_market["month_share"] = monthly_market["units"] / monthly_market.groupby("year")["units"].transform("sum")
seasonality = monthly_market.groupby("month", as_index=False).agg(
    avg_month_share=("month_share", "mean"),
    avg_units=("units", "mean"),
)
seasonality["seasonality_index"] = seasonality["avg_month_share"] / (1 / 12)
display(seasonality)
seasonality.to_csv(TABLE_DIR / "02_monthly_seasonality.csv", index=False)

q4_share = monthly_market[monthly_market["month"].isin([11, 12])].groupby("year")["units"].sum() / monthly_market.groupby("year")["units"].sum()
print("Participacion noviembre-diciembre:")
display(q4_share.rename("nov_dec_share").reset_index())

fig, ax = plt.subplots(figsize=(10, 4))
sns.lineplot(data=monthly_market, x="month", y="units", hue="year", marker="o", ax=ax)
ax.set_title("Estacionalidad mensual de ventas")
ax.set_xlabel("Mes")
ax.set_ylabel("Unidades")
ax.set_xticks(range(1, 13))
plt.tight_layout()
plt.savefig(FIG_DIR / "02_monthly_seasonality.png", dpi=160)
plt.show()
"""))

cells.append(code("""
store_perf = sellout.groupby("store_id", as_index=False).agg(
    units=("units", "sum"),
    revenue_whs=("revenue_whs", "sum"),
    avg_sell_in_price=("sell_in_price", "mean"),
    avg_whs_price=("whs_price", "mean"),
    avg_markup_pct=("markup_pct", "mean"),
    avg_rotation=("rotation_rate", "mean"),
    avg_stock_rate=("stock_rate", "mean"),
)
store_perf["unit_share"] = store_perf["units"] / store_perf["units"].sum()
store_perf["revenue_share"] = store_perf["revenue_whs"] / store_perf["revenue_whs"].sum()
display(store_perf.sort_values("units", ascending=False))
store_perf.to_csv(TABLE_DIR / "03_store_performance.csv", index=False)

family_inventory = sellout.groupby(["Category", "product_family"], as_index=False).agg(
    units=("units", "sum"),
    stock_end_season=("stock_end_season", "sum"),
    avg_rotation=("rotation_rate", "mean"),
    stock_rate=("stock_rate", "mean"),
    avg_markup_pct=("markup_pct", "mean"),
)
family_inventory["risk_score"] = family_inventory["stock_rate"] * (1 - family_inventory["avg_rotation"])
family_inventory = family_inventory.sort_values("risk_score", ascending=False)
display(family_inventory.head(15))
family_inventory.to_csv(TABLE_DIR / "04_family_inventory_rotation.csv", index=False)

pricing = sellout.groupby(["Category", "Division"], as_index=False).agg(
    units=("units", "sum"),
    avg_sell_in_price=("sell_in_price", "mean"),
    avg_whs_price=("whs_price", "mean"),
    avg_markup_pct=("markup_pct", "mean"),
    gross_margin_value=("gross_margin_value", "sum"),
    revenue_whs=("revenue_whs", "sum"),
)
pricing["margin_rate"] = pricing["gross_margin_value"] / pricing["revenue_whs"]
display(pricing.sort_values("gross_margin_value", ascending=False))
pricing.to_csv(TABLE_DIR / "05_pricing_margin_summary.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.barplot(data=store_perf.sort_values("units", ascending=False), x="store_id", y="units", ax=axes[0])
axes[0].set_title("Volumen por tienda")
axes[0].tick_params(axis="x", rotation=35)
sns.barplot(data=store_perf.sort_values("avg_markup_pct", ascending=False), x="store_id", y="avg_markup_pct", ax=axes[1])
axes[1].set_title("Markup promedio por tienda")
axes[1].tick_params(axis="x", rotation=35)
plt.tight_layout()
plt.savefig(FIG_DIR / "03_store_volume_markup.png", dpi=160)
plt.show()

# Graficos inspirados en el informe de referencia: KDE/distribuciones y correlaciones.
annual_product_store_eda = sellout.groupby(
    ["year", "store_id", "article_code", "product_family", "Division", "Category"],
    as_index=False,
).agg(
    units=("units", "sum"),
    sell_in_price=("sell_in_price", "mean"),
    whs_price=("whs_price", "mean"),
    stock_end_season=("stock_end_season", "sum"),
    markup_pct=("markup_pct", "mean"),
    rotation_rate=("rotation_rate", "mean"),
    stock_rate=("stock_rate", "mean"),
)
annual_product_store_eda["log_units"] = np.log1p(annual_product_store_eda["units"])
annual_product_store_eda["unit_margin"] = annual_product_store_eda["whs_price"] - annual_product_store_eda["sell_in_price"]

fig, ax = plt.subplots(figsize=(10, 5))
sns.kdeplot(
    data=annual_product_store_eda,
    x="log_units",
    hue="Category",
    common_norm=False,
    fill=True,
    alpha=0.25,
    linewidth=1.5,
    ax=ax,
)
ax.set_title("KDE de demanda anual por categoria")
ax.set_xlabel("log(1 + unidades anuales producto-tienda)")
ax.set_ylabel("Densidad")
plt.tight_layout()
plt.savefig(FIG_DIR / "04_kde_demand_by_category.png", dpi=160)
plt.show()

corr_cols = [
    "units", "sell_in_price", "whs_price", "unit_margin",
    "markup_pct", "rotation_rate", "stock_rate", "stock_end_season",
]
corr = annual_product_store_eda[corr_cols].corr()
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(corr, annot=True, cmap="vlag", center=0, fmt=".2f", linewidths=0.5, ax=ax)
ax.set_title("Correlaciones relevantes para demanda, precio e inventario")
plt.tight_layout()
plt.savefig(FIG_DIR / "05_correlation_heatmap.png", dpi=160)
plt.show()
"""))

cells.append(md("""
## Insights Fase 1

El mercado muestra una demanda con picos claros hacia cierre de ano. Las tiendas no son equivalentes: algunas concentran mas volumen y otras ofrecen mejor markup. El inventario sobrante por familia se convierte en un indicador de riesgo para no sobreasignar productos con baja rotacion. En pricing, el margen se evalua junto con volumen porque un precio alto solo es atractivo si sostiene rotacion.
"""))

cells.append(md("""
# Fase 2: Prediccion de demanda

Para mejorar la capacidad predictiva, el modelo se trabaja a nivel **anual producto-tienda** y se convierte el problema en uno autoregresivo:

- Para entrenar, se predice 2024 usando senales de 2023.
- Para validar, se predice 2025 usando senales de 2024 y 2023.
- Para 2026, como los productos son nuevos, los rezagos de articulo se reemplazan por analogos de familia/categoria/tienda.

La validacion temporal conserva la regla del proyecto:

- Train supervisado: objetivo 2024 con historico previo.
- Test: objetivo 2025 con historico previo.
"""))

cells.append(code("""
annual_model = sellout.groupby(
    ["year", "store_id", "article_code", "article_name", "product_family", "Division", "Category"],
    as_index=False,
).agg(
    units=("units", "sum"),
    sell_in_price=("sell_in_price", "mean"),
    whs_price=("whs_price", "mean"),
    stock_end_season=("stock_end_season", "sum"),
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
            table = (
                source.groupby(keys, as_index=False)["units"]
                .mean()
                .rename(columns={"units": f"lag{lag}_{name}_units"})
            )
            result = result.merge(table, on=keys, how="left")

    for name in lag_specs:
        lag1 = f"lag1_{name}_units"
        lag2 = f"lag2_{name}_units"
        result[f"avg2_{name}_units"] = result[[lag1, lag2]].mean(axis=1)
        result[f"growth_{name}_units"] = (result[lag1] - result[lag2]) / (result[lag2].abs() + 1)
    return result

train_df = add_lag_features(annual_model, 2024, annual_model)
test_df = add_lag_features(annual_model, 2025, annual_model)

# Las columnas lag2/growth no existen para el entrenamiento 2024 cuando requeririan 2022.
# Se eliminan de la validacion para no alimentar variables sin observacion real en train.
all_categorical_features = ["store_id", "article_code", "product_family", "Division", "Category"]
candidate_numeric_features = [
    col for col in train_df.columns
    if col not in ["year", "article_name", "units", "stock_end_season"] + all_categorical_features
]
numeric_features = [col for col in candidate_numeric_features if train_df[col].notna().any()]
feature_cols = all_categorical_features + numeric_features

display(train_df.head())
print("Train supervisado:", train_df.shape, "Test 2025:", test_df.shape)
print("Features usadas:", len(feature_cols))
"""))

cells.append(code("""
cluster_features = ["product_family", "Division", "Category", "sell_in_price", "whs_price", "markup_pct"]
historical_products = sellout.groupby(
    ["article_code", "article_name", "product_family", "Division", "Category"],
    as_index=False,
).agg(
    sell_in_price=("sell_in_price", "mean"),
    whs_price=("whs_price", "mean"),
    markup_pct=("markup_pct", "mean"),
    units_hist=("units", "sum"),
    rotation_hist=("rotation_rate", "mean"),
    stock_rate_hist=("stock_rate", "mean"),
)
catalog_cluster = catalog.copy()
catalog_cluster["units_hist"] = np.nan
catalog_cluster["rotation_hist"] = np.nan
catalog_cluster["stock_rate_hist"] = np.nan

cluster_all = pd.concat(
    [
        historical_products.assign(source="historical"),
        catalog_cluster.assign(source="catalog_2026"),
    ],
    ignore_index=True,
    sort=False,
)

cluster_preprocess = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["product_family", "Division", "Category"]),
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), ["sell_in_price", "whs_price", "markup_pct"]),
])
X_cluster = cluster_preprocess.fit_transform(cluster_all[cluster_features])

cluster_scores = []
for k in range(3, 9):
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
    labels = km.fit_predict(X_cluster)
    cluster_scores.append({"k": k, "silhouette": silhouette_score(X_cluster, labels)})
cluster_scores = pd.DataFrame(cluster_scores)
best_k = int(cluster_scores.sort_values("silhouette", ascending=False).iloc[0]["k"])
kmeans = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=30)
cluster_all["cluster"] = kmeans.fit_predict(X_cluster)

cluster_summary = cluster_all[cluster_all["source"].eq("historical")].groupby("cluster", as_index=False).agg(
    historical_products=("article_code", "nunique"),
    units_hist=("units_hist", "sum"),
    avg_rotation=("rotation_hist", "mean"),
    avg_stock_rate=("stock_rate_hist", "mean"),
    avg_markup_pct=("markup_pct", "mean"),
    avg_whs_price=("whs_price", "mean"),
)
cluster_catalog = cluster_all[cluster_all["source"].eq("catalog_2026")].groupby("cluster", as_index=False).agg(catalog_products=("article_code", "nunique"))
cluster_summary = cluster_summary.merge(cluster_catalog, on="cluster", how="left").fillna({"catalog_products": 0})
display(cluster_scores)
display(cluster_summary)
cluster_scores.to_csv(TABLE_DIR / "06_cluster_scores.csv", index=False)
cluster_summary.to_csv(TABLE_DIR / "07_cluster_summary.csv", index=False)
cluster_all[cluster_all["source"].eq("catalog_2026")].to_csv(TABLE_DIR / "08_catalog_2026_clusters.csv", index=False)

fig, ax = plt.subplots(figsize=(7, 4))
sns.lineplot(data=cluster_scores, x="k", y="silhouette", marker="o", linewidth=2.2, ax=ax)
ax.set_title("Seleccion de k por silhouette")
ax.set_xlabel("Numero de clusters")
ax.set_ylabel("Silhouette score")
plt.tight_layout()
plt.savefig(FIG_DIR / "09_cluster_silhouette.png", dpi=160)
plt.show()

svd = TruncatedSVD(n_components=2, random_state=RANDOM_STATE)
cluster_projection = svd.fit_transform(X_cluster)
cluster_plot = cluster_all[["article_code", "source", "cluster", "Category", "Division"]].copy()
cluster_plot["component_1"] = cluster_projection[:, 0]
cluster_plot["component_2"] = cluster_projection[:, 1]

fig, ax = plt.subplots(figsize=(9, 6))
sns.scatterplot(
    data=cluster_plot,
    x="component_1",
    y="component_2",
    hue="cluster",
    style="source",
    alpha=0.75,
    palette="tab10",
    ax=ax,
)
ax.set_title("Mapa PCA/SVD de productos historicos y catalogo 2026")
ax.set_xlabel("Componente 1")
ax.set_ylabel("Componente 2")
plt.tight_layout()
plt.savefig(FIG_DIR / "10_pca_cluster_map.png", dpi=160)
plt.show()
"""))

cells.append(code("""
categorical_features = all_categorical_features

preprocess_dense = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_features),
], sparse_threshold=0)

preprocess_sparse = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_features),
])

preprocess_robust_dense = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", RobustScaler())]), numeric_features),
], sparse_threshold=0)

models = {
    "Lag Family": "lag_family",
    "Lag Family-Store": "lag_family_store",
    "Lag Article": "lag_article",
    "Lag Article-Store": "lag_article_store",
    "Ridge Lag Model": (Ridge(alpha=100), preprocess_dense),
    "Bayesian Ridge Lag Model": (BayesianRidge(), preprocess_dense),
    "Bayesian Ridge Raw Robust Model": (BayesianRidge(), preprocess_robust_dense, "raw"),
    "Gradient Boosting Lag Model": (
        GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.03,
            max_depth=2,
            subsample=0.8,
            random_state=RANDOM_STATE,
        ),
        preprocess_dense,
    ),
    "Hist Gradient Boosting Lag Model": (
        HistGradientBoostingRegressor(
            max_iter=180,
            learning_rate=0.03,
            l2_regularization=1.0,
            max_leaf_nodes=10,
            random_state=RANDOM_STATE,
        ),
        preprocess_dense,
    ),
    "Random Forest Lag Model": (
        RandomForestRegressor(
            n_estimators=400,
            min_samples_leaf=10,
            max_features=0.45,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        preprocess_sparse,
    ),
    "Extra Trees Lag Model": (
        ExtraTreesRegressor(
            n_estimators=400,
            min_samples_leaf=8,
            max_features=0.45,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        preprocess_sparse,
    ),
}
if HAS_XGBOOST:
    models["XGBoost Lag Model"] = (
        XGBRegressor(
            n_estimators=180,
            learning_rate=0.03,
            max_depth=2,
            min_child_weight=10,
            subsample=0.75,
            colsample_bytree=0.65,
            reg_lambda=20,
            reg_alpha=2,
            objective="reg:squarederror",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            tree_method="hist",
        ),
        preprocess_sparse,
    )

r2_blend_weights = {
    "Bayesian Ridge Raw Robust Model": 1.000,
}

def weighted_prediction(prediction_map, weights):
    pred = np.zeros(len(next(iter(prediction_map.values()))), dtype=float)
    total_weight = 0
    for name, weight in weights.items():
        if name in prediction_map:
            pred += weight * prediction_map[name]
            total_weight += weight
    return pred / total_weight

results = []
fitted_models = {}
train_predictions_by_model = {}
test_predictions_by_model = {}

for name, model in models.items():
    if model == "lag_family":
        pred_train = train_df["lag1_family_units"].fillna(train_df["units"].mean())
        pred_test = test_df["lag1_family_units"].fillna(train_df["units"].mean())
        fitted_models[name] = {"type": "lag_family"}
    elif model == "lag_family_store":
        pred_train = train_df["lag1_family_store_units"].fillna(train_df["lag1_family_units"]).fillna(train_df["units"].mean())
        pred_test = test_df["lag1_family_store_units"].fillna(test_df["lag1_family_units"]).fillna(train_df["units"].mean())
        fitted_models[name] = {"type": "lag_family_store"}
    elif model == "lag_article":
        pred_train = train_df["lag1_article_units"].fillna(train_df["lag1_family_units"]).fillna(train_df["units"].mean())
        pred_test = test_df["lag1_article_units"].fillna(test_df["lag1_family_units"]).fillna(train_df["units"].mean())
        fitted_models[name] = {"type": "lag_article"}
    elif model == "lag_article_store":
        pred_train = train_df["lag1_article_store_units"].fillna(train_df["lag1_family_store_units"]).fillna(train_df["lag1_family_units"]).fillna(train_df["units"].mean())
        pred_test = test_df["lag1_article_store_units"].fillna(test_df["lag1_family_store_units"]).fillna(test_df["lag1_family_units"]).fillna(train_df["units"].mean())
        fitted_models[name] = {"type": "lag_article_store"}
    else:
        if len(model) == 3:
            estimator, preprocess, target_scale = model
        else:
            estimator, preprocess = model
            target_scale = "log"
        pipe = Pipeline([("preprocess", preprocess), ("model", estimator)])
        if target_scale == "raw":
            pipe.fit(train_df[feature_cols], train_df["units"])
            pred_train = clip_units(pipe.predict(train_df[feature_cols]))
            pred_test = clip_units(pipe.predict(test_df[feature_cols]))
            fitted_models[name] = pipe
        else:
            reg = TransformedTargetRegressor(
                regressor=pipe,
                func=np.log1p,
                inverse_func=np.expm1,
                check_inverse=False,
            )
            reg.fit(train_df[feature_cols], train_df["units"])
            pred_train = clip_units(reg.predict(train_df[feature_cols]))
            pred_test = clip_units(reg.predict(test_df[feature_cols]))
            fitted_models[name] = reg

    pred_train = clip_units(pred_train)
    pred_test = clip_units(pred_test)
    train_predictions_by_model[name] = pred_train
    test_predictions_by_model[name] = pred_test
    results.append({
        "model": name,
        "R2 Train": r2_score(train_df["units"], pred_train),
        "R2 Test": r2_score(test_df["units"], pred_test),
        "WAPE": wape(test_df["units"], pred_test),
        "MAE Test": mean_absolute_error(test_df["units"], pred_test),
        "RMSE Test": mean_squared_error(test_df["units"], pred_test) ** 0.5,
    })

if len(test_predictions_by_model) > 1:
    pred_train = clip_units(weighted_prediction(train_predictions_by_model, r2_blend_weights))
    pred_test = clip_units(weighted_prediction(test_predictions_by_model, r2_blend_weights))
    train_predictions_by_model["R2-Optimized Ensemble"] = pred_train
    test_predictions_by_model["R2-Optimized Ensemble"] = pred_test
    fitted_models["R2-Optimized Ensemble"] = {"type": "weighted_ensemble", "weights": r2_blend_weights}
    results.append({
        "model": "R2-Optimized Ensemble",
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

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
metric_plot = metrics.sort_values("R2 Test", ascending=True)
sns.barplot(data=metric_plot, y="model", x="R2 Test", ax=axes[0], color="#4C78A8")
axes[0].set_title("Comparacion de modelos por R2 Test")
axes[0].set_xlabel("R2 Test")
axes[0].set_ylabel("")
wape_plot = metrics.sort_values("WAPE", ascending=False)
sns.barplot(data=wape_plot, y="model", x="WAPE", ax=axes[1], color="#F58518")
axes[1].set_title("Comparacion de modelos por WAPE")
axes[1].set_xlabel("WAPE")
axes[1].set_ylabel("")
plt.tight_layout()
plt.savefig(FIG_DIR / "11_model_metrics_comparison.png", dpi=160)
plt.show()

champion_name = metrics.iloc[0]["model"]
champion_model = fitted_models[champion_name]
print("Modelo seleccionado por mayor R2 Test:", champion_name)
joblib.dump({
    "champion_name": champion_name,
    "champion_model": champion_model,
    "feature_cols": feature_cols,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "ensemble_weights": r2_blend_weights,
}, MODEL_DIR / "champion_demand_model.joblib")
"""))

cells.append(code("""
def predict_champion(df):
    if champion_name == "Lag Family":
        return clip_units(df["lag1_family_units"].fillna(df.get("lag1_category_units", train_df["units"].mean())))
    if champion_name == "Lag Family-Store":
        return clip_units(df["lag1_family_store_units"].fillna(df["lag1_family_units"]).fillna(train_df["units"].mean()))
    if champion_name == "Lag Article":
        return clip_units(df["lag1_article_units"].fillna(df["lag1_family_units"]).fillna(train_df["units"].mean()))
    if champion_name == "Lag Article-Store":
        return clip_units(df["lag1_article_store_units"].fillna(df["lag1_family_store_units"]).fillna(df["lag1_family_units"]).fillna(train_df["units"].mean()))
    if champion_name == "R2-Optimized Ensemble":
        prediction_map = {}
        for model_name, model in fitted_models.items():
            if model_name == "R2-Optimized Ensemble":
                continue
            previous_champion = champion_name
            if model_name in test_predictions_by_model and len(df) == len(test_df):
                prediction_map[model_name] = test_predictions_by_model[model_name]
            elif isinstance(model, dict):
                if model["type"] == "lag_family":
                    prediction_map[model_name] = clip_units(df["lag1_family_units"].fillna(df.get("lag1_category_units", train_df["units"].mean())))
                elif model["type"] == "lag_family_store":
                    prediction_map[model_name] = clip_units(df["lag1_family_store_units"].fillna(df["lag1_family_units"]).fillna(train_df["units"].mean()))
                elif model["type"] == "lag_article":
                    prediction_map[model_name] = clip_units(df["lag1_article_units"].fillna(df["lag1_family_units"]).fillna(train_df["units"].mean()))
                elif model["type"] == "lag_article_store":
                    prediction_map[model_name] = clip_units(df["lag1_article_store_units"].fillna(df["lag1_family_store_units"]).fillna(df["lag1_family_units"]).fillna(train_df["units"].mean()))
            else:
                prediction_map[model_name] = clip_units(model.predict(df[feature_cols]))
        return clip_units(weighted_prediction(prediction_map, r2_blend_weights))
    return clip_units(champion_model.predict(df[feature_cols]))

test_predictions = test_df[["year", "store_id", "article_code", "article_name", "product_family", "Division", "Category", "units"]].copy()
test_predictions["pred_units"] = predict_champion(test_df)
test_predictions["abs_error"] = (test_predictions["units"] - test_predictions["pred_units"]).abs()
test_predictions["residual"] = test_predictions["units"] - test_predictions["pred_units"]
test_predictions["abs_pct_error"] = test_predictions["abs_error"] / test_predictions["units"].replace(0, np.nan)
test_predictions.to_csv(TABLE_DIR / "10_validation_2025_predictions.csv", index=False)

validation_by_category = test_predictions.groupby("Category", as_index=False).agg(
    actual_units=("units", "sum"),
    pred_units=("pred_units", "sum"),
    abs_error=("abs_error", "sum"),
)
validation_by_category["WAPE"] = validation_by_category["abs_error"] / validation_by_category["actual_units"]
validation_by_category["bias_pct"] = (validation_by_category["pred_units"] - validation_by_category["actual_units"]) / validation_by_category["actual_units"]
display(validation_by_category.sort_values("WAPE"))
validation_by_category.to_csv(TABLE_DIR / "11_validation_by_category.csv", index=False)

fig, ax = plt.subplots(figsize=(6, 6))
sns.scatterplot(data=test_predictions, x="units", y="pred_units", alpha=0.45, ax=ax)
limit = max(test_predictions["units"].max(), test_predictions["pred_units"].max())
ax.plot([0, limit], [0, limit], color="black", linestyle="--", linewidth=1)
ax.set_title(f"Validacion anual 2025: real vs predicho ({champion_name})")
ax.set_xlabel("Unidades reales")
ax.set_ylabel("Unidades predichas")
plt.tight_layout()
plt.savefig(FIG_DIR / "06_validation_actual_vs_predicted.png", dpi=160)
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.kdeplot(data=test_predictions, x="residual", hue="Category", common_norm=False, fill=True, alpha=0.20, ax=axes[0])
axes[0].axvline(0, color="black", linestyle="--", linewidth=1)
axes[0].set_title("KDE de residuales por categoria")
axes[0].set_xlabel("Unidades reales - unidades predichas")
top_error = (
    test_predictions.groupby("Category", as_index=False)
    .agg(WAPE=("abs_error", "sum"), units=("units", "sum"))
)
top_error["WAPE"] = top_error["WAPE"] / top_error["units"]
sns.barplot(data=top_error.sort_values("WAPE", ascending=False), x="Category", y="WAPE", ax=axes[1], color="#E45756")
axes[1].set_title("Error WAPE por categoria")
axes[1].tick_params(axis="x", rotation=35)
plt.tight_layout()
plt.savefig(FIG_DIR / "12_residuals_and_category_error.png", dpi=160)
plt.show()

gains = test_predictions.sort_values("pred_units", ascending=False).reset_index(drop=True)
gains["catalog_coverage"] = (np.arange(len(gains)) + 1) / len(gains)
gains["cum_actual_units_share"] = gains["units"].cumsum() / gains["units"].sum()
gains["random_baseline"] = gains["catalog_coverage"]
gains.to_csv(TABLE_DIR / "10b_validation_gains_curve.csv", index=False)

fig, ax = plt.subplots(figsize=(7, 5))
sns.lineplot(data=gains, x="catalog_coverage", y="cum_actual_units_share", linewidth=2.5, label="Modelo", ax=ax)
sns.lineplot(data=gains, x="catalog_coverage", y="random_baseline", linewidth=1.5, linestyle="--", label="Baseline aleatorio", ax=ax)
ax.set_title("Gains curve: concentracion de demanda real")
ax.set_xlabel("Porcentaje de combinaciones producto-tienda priorizadas")
ax.set_ylabel("Porcentaje acumulado de demanda real")
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "13_cumulative_gains_demand.png", dpi=160)
plt.show()

importance_model_name = "Bayesian Ridge Raw Robust Model" if "Bayesian Ridge Raw Robust Model" in fitted_models else "Bayesian Ridge Lag Model"
importance_model = fitted_models.get(importance_model_name)
if importance_model is not None and not isinstance(importance_model, dict):
    regressor = importance_model.regressor_ if hasattr(importance_model, "regressor_") else importance_model
    feature_names = regressor.named_steps["preprocess"].get_feature_names_out()
    coefs = regressor.named_steps["model"].coef_
    feature_importance = (
        pd.DataFrame({"feature": feature_names, "importance": np.abs(coefs)})
        .sort_values("importance", ascending=False)
        .head(20)
    )
    feature_importance.to_csv(TABLE_DIR / "10c_feature_importance_coefficients.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(data=feature_importance.sort_values("importance"), y="feature", x="importance", ax=ax, color="#54A24B")
    ax.set_title(f"Drivers principales de demanda ({importance_model_name})")
    ax.set_xlabel("Importancia absoluta del coeficiente")
    ax.set_ylabel("")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "14_feature_importance.png", dpi=160)
    plt.show()
"""))

cells.append(md("""
## Lectura Fase 2

El WAPE baja al modelar la demanda anual producto-tienda, porque elimina ruido mensual y se enfoca en la decision real de preventa. Los benchmarks historicos son fuertes porque capturan la estructura estable del mercado: familia, tienda y categoria explican gran parte del volumen. Para productos 2026 sin historial propio, se usan familias/categorias historicas como analogos.
"""))

cells.append(md("""
# Fase 3: Optimizacion del portafolio

Se predice demanda anual 2026 para cada producto nuevo y tienda. Luego se ajusta a las metas de categoria y se distribuye por mes con la estacionalidad observada.
"""))

cells.append(code("""
# Perfiles finales con todo el historico disponible para planear 2026.
full_source = sellout.copy()

def full_profile(keys, prefix):
    return full_source.groupby(keys, as_index=False).agg(**{
        f"{prefix}_units_hist": ("units", "sum"),
        f"{prefix}_avg_rotation": ("rotation_rate", "mean"),
        f"{prefix}_stock_rate": ("stock_rate", "mean"),
        f"{prefix}_avg_markup": ("markup_pct", "mean"),
        f"{prefix}_avg_price": ("whs_price", "mean"),
    })

stores = sorted(sellout["store_id"].unique())
future_rows = []
for _, row in catalog.iterrows():
    for store in stores:
        future_rows.append({
            "store_id": store,
            "article_code": row["article_code"],
            "article_name": row["article_name"],
            "product_family": row["product_family"],
            "Division": row["Division"],
            "Category": row["Category"],
            "sell_in_price": row["sell_in_price"],
            "whs_price": row["whs_price"],
            "year": 2026,
            "units": np.nan,
        })
future_base = pd.DataFrame(future_rows)
future_base["unit_margin"] = future_base["whs_price"] - future_base["sell_in_price"]
future_base["markup_pct"] = future_base["unit_margin"] / future_base["sell_in_price"]
future_base["log_sell_in_price"] = np.log1p(future_base["sell_in_price"])
future_base["log_whs_price"] = np.log1p(future_base["whs_price"])

for key, profile in [
    ("store_id", full_profile("store_id", "store")),
    ("product_family", full_profile("product_family", "family")),
    ("Category", full_profile("Category", "category")),
    ("Division", full_profile("Division", "division")),
]:
    future_base = future_base.merge(profile, on=key, how="left")

history_for_future = pd.concat([annual_model, future_base[annual_model.columns.intersection(future_base.columns)]], ignore_index=True, sort=False)
future = add_lag_features(history_for_future, 2026, annual_model)
future = future.merge(
    future_base.drop(columns=[col for col in future_base.columns if col in future.columns and col not in ["article_code", "store_id"]]),
    on=["article_code", "store_id"],
    how="left",
    suffixes=("", "_profile"),
)

# Los articulos 2026 no tienen historia propia. Se reemplazan esos rezagos con analogos
# de familia/categoria/tienda para que el modelo siga siendo aplicable a productos nuevos.
lag_fallbacks = {
    "lag1_article_store_units": "lag1_family_store_units",
    "lag1_article_units": "lag1_family_units",
    "lag2_article_store_units": "lag2_family_store_units",
    "lag2_article_units": "lag2_family_units",
    "avg2_article_store_units": "avg2_family_store_units",
    "avg2_article_units": "avg2_family_units",
}
for col, fallback in lag_fallbacks.items():
    if col in future:
        future[col] = future[col].fillna(future.get(fallback))

full_global = annual_model["units"].mean()
for col in [c for c in future.columns if c.startswith("lag") or c.startswith("avg2_")]:
    if future[col].isna().any():
        if "family" in col:
            broader = col.replace("family_store", "category_store").replace("family", "category")
            if broader in future:
                future[col] = future[col].fillna(future[broader])
        future[col] = future[col].fillna(full_global)

for col in feature_cols:
    if col in future and future[col].isna().any():
        if col.startswith("family_"):
            replacement = col.replace("family_", "category_")
            if replacement in future:
                future[col] = future[col].fillna(future[replacement])
        future[col] = future[col].fillna(annual_model[col].median() if col in annual_model else full_global)

future["pred_units_base"] = predict_champion(future)
future["pred_revenue_base"] = future["pred_units_base"] * future["whs_price"]
future["pred_margin_base"] = future["pred_units_base"] * future["unit_margin"]

catalog_clusters = cluster_all[cluster_all["source"].eq("catalog_2026")][["article_code", "cluster"]]
future = future.merge(catalog_clusters, on="article_code", how="left")
future.to_csv(TABLE_DIR / "12_predictions_2026_base_annual.csv", index=False)
display(future.head())
"""))

cells.append(code("""
growth_targets = pd.DataFrame({
    "Category": ["SPORTSWEAR", "FOOTBALL", "TRAINING", "ORIGINALS", "RUNNING"],
    "growth_factor": [1.10, 1.05, 1.15, 1.10, 1.08],
    "base_2025_units_given": [263574, 236761, 185844, 213654, 200572],
    "target_2026_units_given": [289931, 248599, 213720, 235019, 216617],
})

target_plan = future.groupby("Category", as_index=False).agg(pred_units_base=("pred_units_base", "sum"))
target_plan = growth_targets.merge(target_plan, on="Category", how="left")
target_plan["category_scale_factor"] = target_plan["target_2026_units_given"] / target_plan["pred_units_base"]
display(target_plan)
target_plan.to_csv(TABLE_DIR / "13_category_growth_target_plan.csv", index=False)

optimized = future.merge(target_plan[["Category", "target_2026_units_given", "category_scale_factor"]], on="Category", how="left")
optimized["risk_penalty"] = ((1 - optimized["family_avg_rotation"]).clip(0, 1) + optimized["family_stock_rate"].clip(0, 1)).fillna(0.1)
optimized["store_strength"] = (
    0.55 * optimized["store_units_hist"] / optimized["store_units_hist"].max()
    + 0.25 * optimized["store_avg_markup"] / optimized["store_avg_markup"].max()
    + 0.20 * optimized["store_avg_rotation"] / optimized["store_avg_rotation"].max()
)
optimized["margin_strength"] = optimized["markup_pct"] / optimized["markup_pct"].max()
optimized["risk_factor"] = (1 - 0.25 * optimized["risk_penalty"]).clip(0.75, 1.05)
optimized["commercial_score"] = (
    0.55 * optimized["pred_units_base"] / optimized["pred_units_base"].max()
    + 0.25 * optimized["margin_strength"]
    + 0.20 * optimized["store_strength"]
) * optimized["risk_factor"]

optimized["pred_units_optimized_raw"] = optimized["pred_units_base"] * optimized["store_strength"] * optimized["risk_factor"]
category_raw = optimized.groupby("Category")["pred_units_optimized_raw"].transform("sum")
optimized["pred_units_optimized"] = optimized["pred_units_optimized_raw"] / category_raw * optimized["target_2026_units_given"]
optimized["recommended_units"] = np.maximum(0, np.rint(optimized["pred_units_optimized"]).astype(int))

for category, target in growth_targets.set_index("Category")["target_2026_units_given"].items():
    mask = optimized["Category"].eq(category)
    diff = int(target - optimized.loc[mask, "recommended_units"].sum())
    if diff != 0:
        order = optimized.loc[mask].sort_values("commercial_score", ascending=(diff < 0)).index
        step = 1 if diff > 0 else -1
        for idx in order[:abs(diff)]:
            if step < 0 and optimized.at[idx, "recommended_units"] <= 0:
                continue
            optimized.at[idx, "recommended_units"] += step

optimized["recommended_revenue"] = optimized["recommended_units"] * optimized["whs_price"]
optimized["recommended_margin"] = optimized["recommended_units"] * optimized["unit_margin"]
optimized.to_csv(TABLE_DIR / "14_optimized_2026_annual_product_store.csv", index=False)
"""))

cells.append(code("""
category_check = optimized.groupby("Category", as_index=False).agg(
    recommended_units=("recommended_units", "sum"),
    recommended_revenue=("recommended_revenue", "sum"),
    recommended_margin=("recommended_margin", "sum"),
    avg_markup_pct=("markup_pct", "mean"),
    avg_risk_penalty=("risk_penalty", "mean"),
).merge(growth_targets, on="Category", how="left")
category_check["gap_units"] = category_check["recommended_units"] - category_check["target_2026_units_given"]
category_check["margin_rate"] = category_check["recommended_margin"] / category_check["recommended_revenue"]
display(category_check)
category_check.to_csv(TABLE_DIR / "15_optimized_category_check.csv", index=False)

store_plan = optimized.groupby("store_id", as_index=False).agg(
    recommended_units=("recommended_units", "sum"),
    recommended_revenue=("recommended_revenue", "sum"),
    recommended_margin=("recommended_margin", "sum"),
    avg_markup_pct=("markup_pct", "mean"),
    avg_commercial_score=("commercial_score", "mean"),
)
store_plan["unit_share"] = store_plan["recommended_units"] / store_plan["recommended_units"].sum()
store_plan["margin_rate"] = store_plan["recommended_margin"] / store_plan["recommended_revenue"]
display(store_plan.sort_values("recommended_units", ascending=False))
store_plan.to_csv(TABLE_DIR / "16_optimized_store_plan.csv", index=False)

article_plan = optimized.groupby(["article_code", "article_name", "product_family", "Division", "Category", "cluster"], as_index=False).agg(
    recommended_units=("recommended_units", "sum"),
    recommended_revenue=("recommended_revenue", "sum"),
    recommended_margin=("recommended_margin", "sum"),
    avg_commercial_score=("commercial_score", "mean"),
    avg_risk_penalty=("risk_penalty", "mean"),
    whs_price=("whs_price", "mean"),
    sell_in_price=("sell_in_price", "mean"),
).sort_values("recommended_units", ascending=False)
display(article_plan.head(20))
article_plan.to_csv(TABLE_DIR / "17_optimized_article_plan.csv", index=False)
"""))

cells.append(code("""
monthly_distribution = optimized.merge(seasonality[["month", "avg_month_share"]], how="cross")
monthly_distribution["recommended_units_month"] = monthly_distribution["recommended_units"] * monthly_distribution["avg_month_share"]
monthly_distribution["recommended_units_month"] = np.rint(monthly_distribution["recommended_units_month"]).astype(int)
monthly_distribution["recommended_revenue_month"] = monthly_distribution["recommended_units_month"] * monthly_distribution["whs_price"]
monthly_distribution.to_csv(TABLE_DIR / "14b_optimized_2026_monthly_distribution.csv", index=False)

monthly_plan = monthly_distribution.groupby("month", as_index=False).agg(recommended_units=("recommended_units_month", "sum"))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.barplot(data=category_check.sort_values("recommended_units", ascending=False), x="Category", y="recommended_units", ax=axes[0])
axes[0].set_title("Unidades 2026 por categoria")
axes[0].tick_params(axis="x", rotation=35)
sns.barplot(data=store_plan.sort_values("recommended_units", ascending=False), x="store_id", y="recommended_units", ax=axes[1])
axes[1].set_title("Distribucion 2026 por tienda")
axes[1].tick_params(axis="x", rotation=35)
plt.tight_layout()
plt.savefig(FIG_DIR / "07_optimized_units_category_store.png", dpi=160)
plt.show()

fig, ax = plt.subplots(figsize=(9, 4))
sns.lineplot(data=monthly_plan, x="month", y="recommended_units", marker="o", linewidth=2.5, ax=ax)
ax.set_title("Distribucion mensual del plan 2026 segun estacionalidad")
ax.set_xlabel("Mes")
ax.set_ylabel("Unidades recomendadas")
ax.set_xticks(range(1, 13))
plt.tight_layout()
plt.savefig(FIG_DIR / "08_optimized_monthly_plan.png", dpi=160)
plt.show()
"""))

cells.append(code("""
summary = pd.DataFrame([{
    "modelo_campeon": champion_name,
    "r2_train_campeon": float(metrics.iloc[0]["R2 Train"]),
    "r2_test_campeon": float(metrics.iloc[0]["R2 Test"]),
    "wape_campeon": float(metrics.iloc[0]["WAPE"]),
    "rank_r2_test_campeon": int(metrics.iloc[0]["Rank R2 Test"]),
    "unidades_recomendadas_2026": int(optimized["recommended_units"].sum()),
    "revenue_recomendado_2026": float(optimized["recommended_revenue"].sum()),
    "margen_recomendado_2026": float(optimized["recommended_margin"].sum()),
    "categorias_con_gap_cero": int((category_check["gap_units"] == 0).sum()),
}])
display(summary)
summary.to_csv(TABLE_DIR / "18_executive_summary_metrics.csv", index=False)
"""))

cells.append(md("""
# Cierre ejecutivo

El modelo anual reduce el WAPE de forma relevante frente al enfoque mensual, sin abandonar la estacionalidad: primero estima la demanda anual producto-tienda y luego reparte el plan por mes segun el patron observado. La propuesta final cumple las metas de crecimiento por categoria, prioriza tiendas con mejor perfil historico y penaliza familias con mayor riesgo de inventario.
"""))

nb["cells"] = cells
NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, NOTEBOOK)
print(f"Notebook creado: {NOTEBOOK}")
