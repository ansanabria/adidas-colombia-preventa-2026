from __future__ import annotations

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "Proyecto_Final_Adidas_Colombia_Fases_1_2_3.ipynb"


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text.strip())


nb = nbf.v4.new_notebook()
nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3 (uv)",
        "language": "python",
        "name": "python3",
    },
    "language_info": {"name": "python", "pygments_lexer": "ipython3"},
}

cells: list[nbf.NotebookNode] = []

cells.append(md("""
# Proyecto Final: Optimizacion de Preventa Adidas Colombia

**Fases 1, 2 y 3 en un solo notebook**  
ADMI 2559 - Mineria de Datos  
Universidad de los Andes

Este notebook desarrolla el analisis completo para predecir demanda de 100 productos nuevos Adidas Colombia 2026 a partir del historico 2023-2025.

La estructura sigue el estilo del informe de referencia del curso:

1. Comprension del negocio y preparacion de datos.
2. Fase 1: EDA del mercado colombiano.
3. Fase 2: clustering, modelado supervisado, validacion temporal y prediccion 2026.
4. Fase 3: optimizacion del portafolio para metas de crecimiento, margen y riesgo de inventario.

Las metricas obligatorias de modelos son: **R2 Train**, **R2 Test**, **WAPE** y **Rank R2 Test**.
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
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except Exception as exc:
    HAS_XGBOOST = False
    print(f"XGBoost no disponible: {exc}")

sns.set_theme(style="whitegrid", palette="Set2")
pd.set_option("display.max_columns", 100)
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")

ROOT = Path.cwd()
if not (ROOT / "data").exists() and (ROOT.parent / "data").exists():
    ROOT = ROOT.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"
MODEL_DIR = OUTPUT_DIR / "models"

for directory in [FIG_DIR, TABLE_DIR, MODEL_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
"""))

cells.append(md("""
## 1. Comprension del negocio

Adidas Colombia debe proyectar la demanda de productos nuevos para 2026 sin historial directo. El reto no es solo predecir unidades, sino convertir el historico 2023-2025 en una propuesta de preventa que:

- Respete las metas de crecimiento por categoria.
- Aproveche la estacionalidad fuerte de noviembre y diciembre.
- Distribuya el catalogo segun el perfil de cada retailer.
- Reduzca el riesgo de inventario sobrante usando rotacion historica.
- Balancee volumen, revenue y margen.

La validacion se hara de forma temporal: entrenamos con 2023-2024 y probamos contra 2025, que simula el desempeno futuro.
"""))

cells.append(code("""
sellout = pd.read_csv(DATA_DIR / "Sell-Out_Colombia_2023-2025.csv", parse_dates=["sale_date"])
catalog = pd.read_csv(DATA_DIR / "Nuevo_Catalogo_2026_Colombia.csv")

sellout.columns = sellout.columns.str.strip()
catalog.columns = catalog.columns.str.strip()

for df in [sellout, catalog]:
    for col in ["Division", "Category", "product_family"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.upper().str.strip()

sellout["year"] = sellout["sale_date"].dt.year
sellout["month"] = sellout["sale_date"].dt.month
sellout["quarter"] = sellout["sale_date"].dt.quarter
sellout["month_name"] = sellout["sale_date"].dt.month_name()
sellout["revenue_whs"] = sellout["units"] * sellout["whs_price"]
sellout["revenue_sell_in"] = sellout["units"] * sellout["sell_in_price"]
sellout["unit_margin"] = sellout["whs_price"] - sellout["sell_in_price"]
sellout["markup_pct"] = sellout["unit_margin"] / sellout["sell_in_price"]
sellout["gross_margin_value"] = sellout["units"] * sellout["unit_margin"]
sellout["rotation_rate"] = sellout["units"] / (sellout["units"] + sellout["stock_end_season"])
sellout["stock_rate"] = sellout["stock_end_season"] / (sellout["units"] + sellout["stock_end_season"])

catalog["unit_margin"] = catalog["whs_price"] - catalog["sell_in_price"]
catalog["markup_pct"] = catalog["unit_margin"] / catalog["sell_in_price"]

print("Historico:", sellout.shape)
print("Catalogo 2026:", catalog.shape)
display(sellout.head())
display(catalog.head())
"""))

cells.append(code("""
data_quality = pd.DataFrame({
    "dataset": ["sellout", "catalog"],
    "rows": [len(sellout), len(catalog)],
    "columns": [sellout.shape[1], catalog.shape[1]],
    "missing_values": [int(sellout.isna().sum().sum()), int(catalog.isna().sum().sum())],
    "duplicated_rows": [int(sellout.duplicated().sum()), int(catalog.duplicated().sum())],
})

display(data_quality)
data_quality.to_csv(TABLE_DIR / "00_data_quality.csv", index=False)
"""))

cells.append(md("""
# Fase 1: Entendimiento del Mercado Colombiano

Esta fase responde a cuatro preguntas de negocio:

1. Como evolucionaron ventas y revenue entre 2023 y 2025.
2. Que estacionalidad debe usar el modelo, especialmente en noviembre y diciembre.
3. Que retailers venden mas y con que estructura de markup.
4. Que familias tienen mejor rotacion y menor riesgo de inventario.
"""))

cells.append(code("""
annual = (
    sellout.groupby("year", as_index=False)
    .agg(
        units=("units", "sum"),
        revenue_whs=("revenue_whs", "sum"),
        revenue_sell_in=("revenue_sell_in", "sum"),
        stock_end_season=("stock_end_season", "sum"),
        avg_markup_pct=("markup_pct", "mean"),
        avg_rotation=("rotation_rate", "mean"),
    )
)
annual["units_growth"] = annual["units"].pct_change()
annual["revenue_growth"] = annual["revenue_whs"].pct_change()
display(annual)
annual.to_csv(TABLE_DIR / "01_annual_market_summary.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 4))
sns.lineplot(data=annual, x="year", y="units", marker="o", linewidth=2.5, ax=ax)
ax.set_title("Evolucion anual de unidades vendidas")
ax.set_xlabel("Ano")
ax.set_ylabel("Unidades")
ax.yaxis.set_major_formatter(lambda x, pos: f"{x/1000:,.0f}k")
plt.tight_layout()
plt.savefig(FIG_DIR / "01_annual_units_trend.png", dpi=160)
plt.show()
"""))

cells.append(code("""
monthly = (
    sellout.groupby(["year", "month"], as_index=False)
    .agg(units=("units", "sum"), revenue_whs=("revenue_whs", "sum"))
)
monthly["month_share_in_year"] = monthly["units"] / monthly.groupby("year")["units"].transform("sum")

seasonality = (
    monthly.groupby("month", as_index=False)
    .agg(avg_units=("units", "mean"), avg_month_share=("month_share_in_year", "mean"))
)
seasonality["seasonality_index"] = seasonality["avg_month_share"] / (1 / 12)
seasonality.to_csv(TABLE_DIR / "02_monthly_seasonality.csv", index=False)

q4_share = monthly[monthly["month"].isin([11, 12])].groupby("year")["units"].sum() / monthly.groupby("year")["units"].sum()
print("Participacion noviembre-diciembre por ano:")
display((q4_share.rename("nov_dec_share").reset_index()))

fig, ax = plt.subplots(figsize=(10, 4.5))
sns.lineplot(data=monthly, x="month", y="units", hue="year", marker="o", ax=ax)
ax.set_title("Estacionalidad mensual: noviembre y diciembre son meses pico")
ax.set_xlabel("Mes")
ax.set_ylabel("Unidades")
ax.set_xticks(range(1, 13))
ax.yaxis.set_major_formatter(lambda x, pos: f"{x/1000:,.0f}k")
plt.tight_layout()
plt.savefig(FIG_DIR / "02_monthly_seasonality.png", dpi=160)
plt.show()
"""))

cells.append(code("""
store_perf = (
    sellout.groupby("store_id", as_index=False)
    .agg(
        units=("units", "sum"),
        revenue_whs=("revenue_whs", "sum"),
        revenue_sell_in=("revenue_sell_in", "sum"),
        avg_sell_in_price=("sell_in_price", "mean"),
        avg_whs_price=("whs_price", "mean"),
        avg_markup_pct=("markup_pct", "mean"),
        avg_rotation=("rotation_rate", "mean"),
        stock_rate=("stock_rate", "mean"),
    )
)
store_perf["unit_share"] = store_perf["units"] / store_perf["units"].sum()
store_perf["revenue_share"] = store_perf["revenue_whs"] / store_perf["revenue_whs"].sum()
store_perf = store_perf.sort_values("units", ascending=False)
display(store_perf)
store_perf.to_csv(TABLE_DIR / "03_store_performance.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.barplot(data=store_perf, x="store_id", y="units", ax=axes[0])
axes[0].set_title("Unidades por tienda")
axes[0].set_xlabel("Tienda")
axes[0].set_ylabel("Unidades")
axes[0].tick_params(axis="x", rotation=35)
sns.barplot(data=store_perf.sort_values("avg_markup_pct", ascending=False), x="store_id", y="avg_markup_pct", ax=axes[1])
axes[1].set_title("Markup promedio por tienda")
axes[1].set_xlabel("Tienda")
axes[1].set_ylabel("Markup promedio")
axes[1].tick_params(axis="x", rotation=35)
plt.tight_layout()
plt.savefig(FIG_DIR / "03_store_volume_markup.png", dpi=160)
plt.show()
"""))

cells.append(code("""
family_inventory = (
    sellout.groupby(["Category", "product_family"], as_index=False)
    .agg(
        units=("units", "sum"),
        stock_end_season=("stock_end_season", "sum"),
        avg_rotation=("rotation_rate", "mean"),
        stock_rate=("stock_rate", "mean"),
        revenue_whs=("revenue_whs", "sum"),
        avg_markup_pct=("markup_pct", "mean"),
    )
)
family_inventory["risk_score"] = family_inventory["stock_rate"] * (1 - family_inventory["avg_rotation"])
family_inventory = family_inventory.sort_values(["risk_score", "stock_end_season"], ascending=False)
display(family_inventory.head(15))
family_inventory.to_csv(TABLE_DIR / "04_family_inventory_rotation.csv", index=False)

top_risk = family_inventory.head(15).copy()
fig, ax = plt.subplots(figsize=(10, 5))
sns.barplot(data=top_risk, y="product_family", x="stock_rate", hue="Category", dodge=False, ax=ax)
ax.set_title("Familias con mayor riesgo relativo de inventario")
ax.set_xlabel("Tasa de stock sobrante")
ax.set_ylabel("Familia")
plt.tight_layout()
plt.savefig(FIG_DIR / "04_inventory_risk_by_family.png", dpi=160)
plt.show()
"""))

cells.append(code("""
pricing = (
    sellout.groupby(["Category", "Division"], as_index=False)
    .agg(
        units=("units", "sum"),
        avg_sell_in_price=("sell_in_price", "mean"),
        avg_whs_price=("whs_price", "mean"),
        avg_unit_margin=("unit_margin", "mean"),
        avg_markup_pct=("markup_pct", "mean"),
        revenue_whs=("revenue_whs", "sum"),
        gross_margin_value=("gross_margin_value", "sum"),
    )
)
pricing["margin_share"] = pricing["gross_margin_value"] / pricing["revenue_whs"]
display(pricing.sort_values("gross_margin_value", ascending=False))
pricing.to_csv(TABLE_DIR / "05_pricing_margin_summary.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 5))
sample_pricing = sellout.sample(min(5000, len(sellout)), random_state=RANDOM_STATE)
sns.scatterplot(data=sample_pricing, x="whs_price", y="units", hue="Category", alpha=0.35, ax=ax)
ax.set_title("Relacion precio consumidor vs unidades")
ax.set_xlabel("WHS price")
ax.set_ylabel("Unidades")
plt.tight_layout()
plt.savefig(FIG_DIR / "05_price_vs_units.png", dpi=160)
plt.show()
"""))

cells.append(md("""
## Insights Fase 1

El mercado debe leerse como una combinacion de volumen, estacionalidad y calidad de inventario. Las ventas anuales permiten medir crecimiento; la curva mensual confirma que el plan 2026 debe sobreponderar noviembre y diciembre; y la comparacion por tienda muestra que no todos los retailers deben recibir la misma mezcla de productos.

Para el modelo, estos hallazgos se convierten en variables: mes, tienda, categoria, division, familia, precio, markup y perfiles historicos de rotacion/margen. Para la optimizacion, las familias con baja rotacion reciben penalizacion de riesgo.
"""))

cells.append(md("""
# Fase 2: Prediccion de Demanda

La Fase 2 combina dos enfoques:

- **Clustering** para agrupar productos 2026 con historicos similares por atributos comerciales.
- **Modelos supervisados** para predecir unidades mensuales por producto-tienda, entrenando con 2023-2024 y validando contra 2025.

La unidad de modelado sera `producto x tienda x mes`, porque permite capturar estacionalidad y luego sumar a nivel anual/categoria/tienda.
"""))

cells.append(code("""
monthly_model = (
    sellout.groupby(
        [
            "year", "month", "store_id", "article_code", "article_name",
            "product_family", "Division", "Category",
        ],
        as_index=False,
    )
    .agg(
        units=("units", "sum"),
        sell_in_price=("sell_in_price", "mean"),
        whs_price=("whs_price", "mean"),
        stock_end_season=("stock_end_season", "sum"),
    )
)

monthly_model["unit_margin"] = monthly_model["whs_price"] - monthly_model["sell_in_price"]
monthly_model["markup_pct"] = monthly_model["unit_margin"] / monthly_model["sell_in_price"]
monthly_model["quarter"] = ((monthly_model["month"] - 1) // 3) + 1
monthly_model["is_q4_peak"] = monthly_model["month"].isin([11, 12]).astype(int)
monthly_model["log_sell_in_price"] = np.log1p(monthly_model["sell_in_price"])
monthly_model["log_whs_price"] = np.log1p(monthly_model["whs_price"])

store_profiles = (
    sellout.groupby("store_id", as_index=False)
    .agg(
        store_units_hist=("units", "sum"),
        store_avg_markup=("markup_pct", "mean"),
        store_avg_rotation=("rotation_rate", "mean"),
        store_stock_rate=("stock_rate", "mean"),
        store_avg_price=("whs_price", "mean"),
    )
)
store_profiles["store_unit_share"] = store_profiles["store_units_hist"] / store_profiles["store_units_hist"].sum()

family_profiles = (
    sellout.groupby("product_family", as_index=False)
    .agg(
        family_units_hist=("units", "sum"),
        family_avg_rotation=("rotation_rate", "mean"),
        family_stock_rate=("stock_rate", "mean"),
        family_avg_markup=("markup_pct", "mean"),
        family_avg_price=("whs_price", "mean"),
    )
)

category_profiles = (
    sellout.groupby("Category", as_index=False)
    .agg(
        category_units_hist=("units", "sum"),
        category_avg_rotation=("rotation_rate", "mean"),
        category_stock_rate=("stock_rate", "mean"),
        category_avg_markup=("markup_pct", "mean"),
        category_avg_price=("whs_price", "mean"),
    )
)

division_profiles = (
    sellout.groupby("Division", as_index=False)
    .agg(
        division_units_hist=("units", "sum"),
        division_avg_rotation=("rotation_rate", "mean"),
        division_stock_rate=("stock_rate", "mean"),
        division_avg_markup=("markup_pct", "mean"),
        division_avg_price=("whs_price", "mean"),
    )
)

monthly_model = (
    monthly_model
    .merge(store_profiles, on="store_id", how="left")
    .merge(family_profiles, on="product_family", how="left")
    .merge(category_profiles, on="Category", how="left")
    .merge(division_profiles, on="Division", how="left")
)

# Encodings historicos de demanda. Se calculan con 2023-2024 para no filtrar informacion
# de la ventana de validacion 2025.
encoding_source = monthly_model[monthly_model["year"].isin([2023, 2024])].copy()
global_monthly_units = encoding_source["units"].mean()

encoding_specs = {
    "enc_store_month_units": ["store_id", "month"],
    "enc_category_month_units": ["Category", "month"],
    "enc_division_month_units": ["Division", "month"],
    "enc_family_month_units": ["product_family", "month"],
    "enc_category_store_month_units": ["Category", "store_id", "month"],
    "enc_family_store_units": ["product_family", "store_id"],
    "enc_category_store_units": ["Category", "store_id"],
}

demand_encoding_tables = {}
for new_col, keys in encoding_specs.items():
    table = encoding_source.groupby(keys, as_index=False)["units"].mean().rename(columns={"units": new_col})
    demand_encoding_tables[new_col] = (keys, table)
    monthly_model = monthly_model.merge(table, on=keys, how="left")
    monthly_model[new_col] = monthly_model[new_col].fillna(global_monthly_units)

display(monthly_model.head())
print(monthly_model.shape)
"""))

cells.append(code("""
cluster_features = ["product_family", "Division", "Category", "sell_in_price", "whs_price", "markup_pct"]

historical_products = (
    sellout.groupby(["article_code", "article_name", "product_family", "Division", "Category"], as_index=False)
    .agg(
        sell_in_price=("sell_in_price", "mean"),
        whs_price=("whs_price", "mean"),
        units_hist=("units", "sum"),
        rotation_hist=("rotation_rate", "mean"),
        stock_rate_hist=("stock_rate", "mean"),
        markup_pct=("markup_pct", "mean"),
    )
)

catalog_cluster = catalog.copy()
catalog_cluster["markup_pct"] = catalog_cluster["unit_margin"] / catalog_cluster["sell_in_price"]
catalog_cluster["units_hist"] = np.nan
catalog_cluster["rotation_hist"] = np.nan
catalog_cluster["stock_rate_hist"] = np.nan

cluster_all = pd.concat(
    [
        historical_products.assign(source="historical"),
        catalog_cluster.rename(columns={"target_country": "country"}).assign(source="catalog_2026"),
    ],
    ignore_index=True,
    sort=False,
)

categorical_cluster = ["product_family", "Division", "Category"]
numeric_cluster = ["sell_in_price", "whs_price", "markup_pct"]

cluster_preprocess = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cluster),
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_cluster),
    ]
)

X_cluster = cluster_preprocess.fit_transform(cluster_all[cluster_features])

cluster_scores = []
for k in range(3, 9):
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
    labels = km.fit_predict(X_cluster)
    score = silhouette_score(X_cluster, labels)
    cluster_scores.append({"k": k, "silhouette": score})

cluster_scores = pd.DataFrame(cluster_scores)
best_k = int(cluster_scores.sort_values("silhouette", ascending=False).iloc[0]["k"])
print("Mejor k por silhouette:", best_k)
display(cluster_scores)

kmeans = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=30)
cluster_all["cluster"] = kmeans.fit_predict(X_cluster)

cluster_summary = (
    cluster_all[cluster_all["source"] == "historical"]
    .groupby("cluster", as_index=False)
    .agg(
        historical_products=("article_code", "nunique"),
        units_hist=("units_hist", "sum"),
        avg_rotation=("rotation_hist", "mean"),
        avg_stock_rate=("stock_rate_hist", "mean"),
        avg_markup_pct=("markup_pct", "mean"),
        avg_whs_price=("whs_price", "mean"),
    )
)
cluster_catalog = (
    cluster_all[cluster_all["source"] == "catalog_2026"]
    .groupby("cluster", as_index=False)
    .agg(catalog_products=("article_code", "nunique"))
)
cluster_summary = cluster_summary.merge(cluster_catalog, on="cluster", how="left").fillna({"catalog_products": 0})

display(cluster_summary)
cluster_scores.to_csv(TABLE_DIR / "06_cluster_scores.csv", index=False)
cluster_summary.to_csv(TABLE_DIR / "07_cluster_summary.csv", index=False)
cluster_all[cluster_all["source"] == "catalog_2026"].to_csv(TABLE_DIR / "08_catalog_2026_clusters.csv", index=False)
"""))

cells.append(code("""
feature_cols = [
    "month", "quarter", "is_q4_peak",
    "store_id", "product_family", "Division", "Category",
    "sell_in_price", "whs_price", "unit_margin", "markup_pct",
    "log_sell_in_price", "log_whs_price",
    "store_unit_share", "store_avg_markup", "store_avg_rotation", "store_stock_rate", "store_avg_price",
    "family_units_hist", "family_avg_rotation", "family_stock_rate", "family_avg_markup", "family_avg_price",
    "category_units_hist", "category_avg_rotation", "category_stock_rate", "category_avg_markup", "category_avg_price",
    "division_units_hist", "division_avg_rotation", "division_stock_rate", "division_avg_markup", "division_avg_price",
]
target_col = "units"

train_df = monthly_model[monthly_model["year"].isin([2023, 2024])].copy()
test_df = monthly_model[monthly_model["year"].eq(2025)].copy()

X_train = train_df[feature_cols]
y_train = train_df[target_col]
X_test = test_df[feature_cols]
y_test = test_df[target_col]

categorical_features = ["store_id", "product_family", "Division", "Category", "month", "quarter", "is_q4_peak"]
numeric_features = [col for col in feature_cols if col not in categorical_features]

preprocess = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=3), categorical_features),
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric_features),
    ],
    remainder="drop",
)

def wape(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    denom = np.sum(np.abs(y_true))
    return np.nan if denom == 0 else np.sum(np.abs(y_true - y_pred)) / denom

def clipped(pred):
    return np.clip(np.asarray(pred), 0, None)

models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=450,
        min_samples_leaf=2,
        max_features="sqrt",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    ),
    "Extra Trees": ExtraTreesRegressor(
        n_estimators=650,
        min_samples_leaf=1,
        max_features=0.75,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    ),
    "Hist Gradient Boosting": HistGradientBoostingRegressor(
        learning_rate=0.055,
        max_iter=450,
        max_leaf_nodes=31,
        l2_regularization=0.05,
        random_state=RANDOM_STATE,
    ),
}

if HAS_XGBOOST:
    models["XGBoost"] = XGBRegressor(
        n_estimators=850,
        learning_rate=0.035,
        max_depth=5,
        min_child_weight=3,
        subsample=0.9,
        colsample_bytree=0.85,
        reg_alpha=0.05,
        reg_lambda=1.2,
        objective="reg:squarederror",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist",
    )

results = []
fitted_models = {}

for name, model in models.items():
    pipe = Pipeline([("preprocess", preprocess), ("model", model)])
    reg = TransformedTargetRegressor(
        regressor=pipe,
        func=np.log1p,
        inverse_func=np.expm1,
        check_inverse=False,
    )
    reg.fit(X_train, y_train)
    pred_train = clipped(reg.predict(X_train))
    pred_test = clipped(reg.predict(X_test))
    fitted_models[name] = reg
    results.append({
        "model": name,
        "R2 Train": r2_score(y_train, pred_train),
        "R2 Test": r2_score(y_test, pred_test),
        "WAPE": wape(y_test, pred_test),
        "MAE Test": mean_absolute_error(y_test, pred_test),
        "RMSE Test": mean_squared_error(y_test, pred_test) ** 0.5,
    })

metrics = pd.DataFrame(results).sort_values("R2 Test", ascending=False).reset_index(drop=True)
metrics["Rank R2 Test"] = metrics["R2 Test"].rank(method="dense", ascending=False).astype(int)
metrics = metrics[["model", "R2 Train", "R2 Test", "WAPE", "Rank R2 Test", "MAE Test", "RMSE Test"]]
display(metrics)
metrics.to_csv(TABLE_DIR / "09_model_metrics_required.csv", index=False)

champion_name = metrics.iloc[0]["model"]
champion_model = fitted_models[champion_name]
print(f"Modelo campeon por R2 Test: {champion_name}")
joblib.dump(champion_model, MODEL_DIR / "champion_demand_model.joblib")
"""))

cells.append(code("""
test_predictions = test_df[
    ["year", "month", "store_id", "article_code", "article_name", "product_family", "Division", "Category", "units"]
].copy()
test_predictions["pred_units"] = clipped(champion_model.predict(X_test))
test_predictions["abs_error"] = (test_predictions["units"] - test_predictions["pred_units"]).abs()
test_predictions["ape_component"] = test_predictions["abs_error"] / test_predictions["units"].replace(0, np.nan)
test_predictions.to_csv(TABLE_DIR / "10_validation_2025_predictions.csv", index=False)

validation_by_category = (
    test_predictions.groupby("Category", as_index=False)
    .agg(actual_units=("units", "sum"), pred_units=("pred_units", "sum"), abs_error=("abs_error", "sum"))
)
validation_by_category["WAPE"] = validation_by_category["abs_error"] / validation_by_category["actual_units"]
validation_by_category["bias_pct"] = (validation_by_category["pred_units"] - validation_by_category["actual_units"]) / validation_by_category["actual_units"]
display(validation_by_category.sort_values("WAPE"))
validation_by_category.to_csv(TABLE_DIR / "11_validation_by_category.csv", index=False)

fig, ax = plt.subplots(figsize=(6, 6))
sns.scatterplot(data=test_predictions.sample(min(6000, len(test_predictions)), random_state=RANDOM_STATE), x="units", y="pred_units", alpha=0.35, ax=ax)
limit = max(test_predictions["units"].max(), test_predictions["pred_units"].max())
ax.plot([0, limit], [0, limit], color="black", linestyle="--", linewidth=1)
ax.set_title(f"Validacion 2025: real vs predicho ({champion_name})")
ax.set_xlabel("Unidades reales")
ax.set_ylabel("Unidades predichas")
plt.tight_layout()
plt.savefig(FIG_DIR / "06_validation_actual_vs_predicted.png", dpi=160)
plt.show()
"""))

cells.append(code("""
stores = sorted(sellout["store_id"].unique())
months = list(range(1, 13))

future_rows = []
for _, row in catalog.iterrows():
    for store in stores:
        for month in months:
            future_rows.append({
                "year": 2026,
                "month": month,
                "quarter": ((month - 1) // 3) + 1,
                "is_q4_peak": int(month in [11, 12]),
                "store_id": store,
                "article_code": row["article_code"],
                "article_name": row["article_name"],
                "product_family": row["product_family"],
                "Division": row["Division"],
                "Category": row["Category"],
                "sell_in_price": row["sell_in_price"],
                "whs_price": row["whs_price"],
            })

future = pd.DataFrame(future_rows)
future["unit_margin"] = future["whs_price"] - future["sell_in_price"]
future["markup_pct"] = future["unit_margin"] / future["sell_in_price"]
future["log_sell_in_price"] = np.log1p(future["sell_in_price"])
future["log_whs_price"] = np.log1p(future["whs_price"])

future = (
    future
    .merge(store_profiles, on="store_id", how="left")
    .merge(family_profiles, on="product_family", how="left")
    .merge(category_profiles, on="Category", how="left")
    .merge(division_profiles, on="Division", how="left")
)

# Para la prediccion 2026 se recalculan los encodings usando todo el historico disponible
# 2023-2025, ya que en el momento de planear 2026 esa informacion si es observable.
future_encoding_source = monthly_model.copy()
future_global_monthly_units = future_encoding_source["units"].mean()
future_encoding_specs = {
    "enc_store_month_units": ["store_id", "month"],
    "enc_category_month_units": ["Category", "month"],
    "enc_division_month_units": ["Division", "month"],
    "enc_family_month_units": ["product_family", "month"],
    "enc_category_store_month_units": ["Category", "store_id", "month"],
    "enc_family_store_units": ["product_family", "store_id"],
    "enc_category_store_units": ["Category", "store_id"],
}
for new_col, keys in future_encoding_specs.items():
    table = future_encoding_source.groupby(keys, as_index=False)["units"].mean().rename(columns={"units": new_col})
    future = future.merge(table, on=keys, how="left")
    future[new_col] = future[new_col].fillna(future_global_monthly_units)

fallback_cols = [
    "family_units_hist", "family_avg_rotation", "family_stock_rate", "family_avg_markup", "family_avg_price",
    "category_units_hist", "category_avg_rotation", "category_stock_rate", "category_avg_markup", "category_avg_price",
    "division_units_hist", "division_avg_rotation", "division_stock_rate", "division_avg_markup", "division_avg_price",
]
for col in fallback_cols:
    if future[col].isna().any():
        if col.startswith("family_"):
            replacement = future[col.replace("family_", "category_")] if col.replace("family_", "category_") in future else monthly_model[col].median()
            future[col] = future[col].fillna(replacement)
        else:
            future[col] = future[col].fillna(monthly_model[col].median())

future["pred_units_base"] = clipped(champion_model.predict(future[feature_cols]))

catalog_clusters = cluster_all[cluster_all["source"].eq("catalog_2026")][["article_code", "cluster"]]
future = future.merge(catalog_clusters, on="article_code", how="left")
future["pred_revenue_base"] = future["pred_units_base"] * future["whs_price"]
future["pred_margin_base"] = future["pred_units_base"] * future["unit_margin"]

display(future.head())
future.to_csv(TABLE_DIR / "12_predictions_2026_base_monthly.csv", index=False)
"""))

cells.append(md("""
## Lectura de negocio Fase 2

La comparacion de modelos evita depender de una sola tecnica. El modelo campeon se elige por **R2 Test**, porque mide que tanto explica el comportamiento observado en 2025. El **WAPE** traduce el error a una escala mas comunicable: porcentaje de desviacion ponderada por volumen.

El clustering no reemplaza la prediccion; la complementa. Permite explicar que productos 2026 pertenecen a perfiles historicos similares en precio, categoria, division y familia, y luego usar esos perfiles como senales de riesgo/rotacion en la optimizacion.
"""))

cells.append(md("""
# Fase 3: Optimizacion del Portafolio

La prediccion base estima demanda esperada. La optimizacion la transforma en una propuesta comercial:

- Aplicar metas de crecimiento por categoria respecto a la base 2025.
- Distribuir unidades entre tiendas segun volumen historico, markup y rotacion.
- Penalizar familias con alto stock sobrante.
- Priorizar combinaciones producto-tienda con mejor balance entre demanda, margen y riesgo.
"""))

cells.append(code("""
growth_targets = pd.DataFrame({
    "Category": ["SPORTSWEAR", "FOOTBALL", "TRAINING", "ORIGINALS", "RUNNING"],
    "growth_factor": [1.10, 1.05, 1.15, 1.10, 1.08],
    "base_2025_units_given": [263574, 236761, 185844, 213654, 200572],
    "target_2026_units_given": [289931, 248599, 213720, 235019, 216617],
})

base_pred_by_category = (
    future.groupby("Category", as_index=False)
    .agg(pred_units_base=("pred_units_base", "sum"))
)
target_plan = growth_targets.merge(base_pred_by_category, on="Category", how="left")
target_plan["category_scale_factor"] = target_plan["target_2026_units_given"] / target_plan["pred_units_base"]
display(target_plan)
target_plan.to_csv(TABLE_DIR / "13_category_growth_target_plan.csv", index=False)

optimized = future.merge(target_plan[["Category", "growth_factor", "target_2026_units_given", "category_scale_factor"]], on="Category", how="left")

risk_reference = family_profiles[["product_family", "family_avg_rotation", "family_stock_rate"]].copy()
optimized = optimized.merge(risk_reference, on="product_family", how="left", suffixes=("", "_risk_ref"))
optimized["family_avg_rotation"] = optimized["family_avg_rotation"].fillna(optimized["category_avg_rotation"])
optimized["family_stock_rate"] = optimized["family_stock_rate"].fillna(optimized["category_stock_rate"])

optimized["risk_penalty"] = (1 - optimized["family_avg_rotation"]).clip(0, 1) + optimized["family_stock_rate"].clip(0, 1)
optimized["store_strength"] = (
    0.55 * optimized["store_unit_share"] / optimized["store_unit_share"].max()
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
optimized["pred_revenue_optimized"] = optimized["pred_units_optimized"] * optimized["whs_price"]
optimized["pred_sell_in_revenue_optimized"] = optimized["pred_units_optimized"] * optimized["sell_in_price"]
optimized["pred_margin_optimized"] = optimized["pred_units_optimized"] * optimized["unit_margin"]

optimized["recommended_units"] = np.maximum(0, np.rint(optimized["pred_units_optimized"]).astype(int))

# Ajuste final entero para que cada categoria cuadre exactamente con la meta dada.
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

optimized.to_csv(TABLE_DIR / "14_optimized_2026_monthly_product_store.csv", index=False)
"""))

cells.append(code("""
category_check = (
    optimized.groupby("Category", as_index=False)
    .agg(
        recommended_units=("recommended_units", "sum"),
        recommended_revenue=("recommended_revenue", "sum"),
        recommended_margin=("recommended_margin", "sum"),
        avg_markup_pct=("markup_pct", "mean"),
        avg_risk_penalty=("risk_penalty", "mean"),
    )
    .merge(growth_targets, on="Category", how="left")
)
category_check["gap_units"] = category_check["recommended_units"] - category_check["target_2026_units_given"]
category_check["margin_rate"] = category_check["recommended_margin"] / category_check["recommended_revenue"]
display(category_check)
category_check.to_csv(TABLE_DIR / "15_optimized_category_check.csv", index=False)

store_plan = (
    optimized.groupby("store_id", as_index=False)
    .agg(
        recommended_units=("recommended_units", "sum"),
        recommended_revenue=("recommended_revenue", "sum"),
        recommended_margin=("recommended_margin", "sum"),
        avg_markup_pct=("markup_pct", "mean"),
        avg_commercial_score=("commercial_score", "mean"),
    )
)
store_plan["unit_share"] = store_plan["recommended_units"] / store_plan["recommended_units"].sum()
store_plan["margin_rate"] = store_plan["recommended_margin"] / store_plan["recommended_revenue"]
display(store_plan.sort_values("recommended_units", ascending=False))
store_plan.to_csv(TABLE_DIR / "16_optimized_store_plan.csv", index=False)

article_plan = (
    optimized.groupby(["article_code", "article_name", "product_family", "Division", "Category", "cluster"], as_index=False)
    .agg(
        recommended_units=("recommended_units", "sum"),
        recommended_revenue=("recommended_revenue", "sum"),
        recommended_margin=("recommended_margin", "sum"),
        avg_commercial_score=("commercial_score", "mean"),
        avg_risk_penalty=("risk_penalty", "mean"),
        whs_price=("whs_price", "mean"),
        sell_in_price=("sell_in_price", "mean"),
    )
)
article_plan["margin_rate"] = article_plan["recommended_margin"] / article_plan["recommended_revenue"]
article_plan = article_plan.sort_values("recommended_units", ascending=False)
display(article_plan.head(20))
article_plan.to_csv(TABLE_DIR / "17_optimized_article_plan.csv", index=False)
"""))

cells.append(code("""
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.barplot(data=category_check.sort_values("recommended_units", ascending=False), x="Category", y="recommended_units", ax=axes[0])
axes[0].set_title("Unidades recomendadas 2026 por categoria")
axes[0].set_xlabel("Categoria")
axes[0].set_ylabel("Unidades")
axes[0].tick_params(axis="x", rotation=35)
sns.barplot(data=store_plan.sort_values("recommended_units", ascending=False), x="store_id", y="recommended_units", ax=axes[1])
axes[1].set_title("Distribucion recomendada por tienda")
axes[1].set_xlabel("Tienda")
axes[1].set_ylabel("Unidades")
axes[1].tick_params(axis="x", rotation=35)
plt.tight_layout()
plt.savefig(FIG_DIR / "07_optimized_units_category_store.png", dpi=160)
plt.show()

monthly_plan = (
    optimized.groupby("month", as_index=False)
    .agg(recommended_units=("recommended_units", "sum"), recommended_revenue=("recommended_revenue", "sum"))
)
fig, ax = plt.subplots(figsize=(9, 4))
sns.lineplot(data=monthly_plan, x="month", y="recommended_units", marker="o", linewidth=2.5, ax=ax)
ax.set_title("Plan mensual 2026 conserva estacionalidad de pico Q4")
ax.set_xlabel("Mes")
ax.set_ylabel("Unidades recomendadas")
ax.set_xticks(range(1, 13))
plt.tight_layout()
plt.savefig(FIG_DIR / "08_optimized_monthly_plan.png", dpi=160)
plt.show()
"""))

cells.append(md("""
## Recomendaciones Fase 3

1. **Cumplimiento de metas:** la propuesta ajusta las predicciones para que cada categoria alcance el objetivo 2026 definido por gerencia.
2. **Distribucion por tienda:** las tiendas con mayor volumen historico reciben mayor peso, pero el algoritmo tambien reconoce markup y rotacion para no sacrificar rentabilidad.
3. **Riesgo de inventario:** las familias con peor rotacion historica quedan penalizadas; esto reduce exposicion a stock sobrante sin eliminar completamente productos estrategicos.
4. **Revenue y margen:** el score comercial favorece productos con demanda esperada alta y margen atractivo.
5. **Estacionalidad:** noviembre y diciembre conservan mayor participacion, consistente con la guia del proyecto y con el patron observado en el historico.
"""))

cells.append(code("""
summary_cards = {
    "modelo_campeon": champion_name,
    "r2_test_campeon": float(metrics.iloc[0]["R2 Test"]),
    "wape_campeon": float(metrics.iloc[0]["WAPE"]),
    "unidades_recomendadas_2026": int(optimized["recommended_units"].sum()),
    "revenue_recomendado_2026": float(optimized["recommended_revenue"].sum()),
    "margen_recomendado_2026": float(optimized["recommended_margin"].sum()),
    "categorias_con_gap_cero": int((category_check["gap_units"] == 0).sum()),
}

summary_df = pd.DataFrame([summary_cards])
display(summary_df)
summary_df.to_csv(TABLE_DIR / "18_executive_summary_metrics.csv", index=False)
"""))

cells.append(md("""
# Cierre Ejecutivo

El proyecto convierte el historico 2023-2025 en una propuesta accionable de preventa 2026. La fase exploratoria identifica los patrones de crecimiento, estacionalidad, margen y rotacion. La fase predictiva compara modelos con validacion temporal y selecciona el mejor desempeno usando las metricas requeridas. La fase de optimizacion traduce las predicciones en unidades recomendadas por producto, tienda y mes, asegurando cumplimiento de metas por categoria.

La recomendacion final es usar este notebook como base tecnica del entregable y extraer de `outputs/tables/` y `outputs/figures/` los insumos para una presentacion ejecutiva de 7 diapositivas.
"""))

nb["cells"] = cells

NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, NOTEBOOK)
print(f"Notebook creado: {NOTEBOOK}")
