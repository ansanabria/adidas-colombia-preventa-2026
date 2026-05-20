from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Informe_Final_Adidas_Colombia.docx"
TABLE_DIR = ROOT / "outputs" / "tables"
FIG_DIR = ROOT / "outputs" / "figures"


def fmt_int(value):
    return f"{int(round(float(value))):,}".replace(",", ".")


def fmt_pct(value):
    return f"{float(value) * 100:.1f}%"


def fmt_cop(value):
    return "$" + f"{float(value) / 1_000_000_000:,.1f}".replace(",", "X").replace(".", ",").replace("X", ".") + " mil MM"


def add_df_table(document, df, columns=None):
    if columns is not None:
        df = df[columns]
    table = document.add_table(rows=1, cols=len(df.columns))
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    for idx, col in enumerate(df.columns):
        hdr[idx].text = str(col)
    for _, row in df.iterrows():
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            if isinstance(value, float):
                cells[idx].text = f"{value:,.3f}"
            else:
                cells[idx].text = str(value)
    document.add_paragraph()


def add_picture(document, filename, caption):
    path = FIG_DIR / filename
    if path.exists():
        document.add_picture(str(path), width=Inches(6.3))
        paragraph = document.add_paragraph(caption)
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for run in paragraph.runs:
            run.italic = True
            run.font.size = Pt(9)


def set_black_text(document):
    for paragraph in document.paragraphs:
        for run in paragraph.runs:
            run.font.color.rgb = RGBColor(0, 0, 0)
            run.font.name = "Arial"
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    for run in paragraph.runs:
                        run.font.color.rgb = RGBColor(0, 0, 0)
                        run.font.name = "Arial"


metrics = pd.read_csv(TABLE_DIR / "09_model_metrics_required.csv")
summary = pd.read_csv(TABLE_DIR / "18_executive_summary_metrics.csv").iloc[0]
annual = pd.read_csv(TABLE_DIR / "01_annual_market_summary.csv")
store_plan = pd.read_csv(TABLE_DIR / "16_optimized_store_plan.csv")
category_check = pd.read_csv(TABLE_DIR / "15_optimized_category_check.csv")
pca = pd.read_csv(TABLE_DIR / "08b_pca_summary.csv")
validation_category = pd.read_csv(TABLE_DIR / "11_validation_by_category.csv")

document = Document()
styles = document.styles
styles["Normal"].font.name = "Arial"
styles["Normal"].font.size = Pt(10)
styles["Heading 1"].font.name = "Arial"
styles["Heading 2"].font.name = "Arial"
styles["Normal"].font.color.rgb = RGBColor(0, 0, 0)
styles["Heading 1"].font.color.rgb = RGBColor(0, 0, 0)
styles["Heading 2"].font.color.rgb = RGBColor(0, 0, 0)

title = document.add_heading("Informe Final: Optimización de Preventa Adidas Colombia", 0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
subtitle = document.add_paragraph("ADMI 2559 - Minería de Datos")
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
team = document.add_paragraph("Equipo: Andrés Sanabria y Juan Forero")
team.alignment = WD_ALIGN_PARAGRAPH.CENTER
document.add_paragraph()

document.add_heading("Resumen ejecutivo", level=1)
document.add_paragraph(
    "Este proyecto estima la demanda 2026 de 100 productos nuevos de Adidas Colombia para cinco retailers. "
    "El análisis usa el histórico 2023-2025, valida el modelo contra 2025 y genera una propuesta de preventa por categoría, tienda y mes."
)
document.add_paragraph(
    f"El mejor modelo fue {summary['modelo_campeon']}, con R2 Test de {float(summary['r2_test']):.3f} y WAPE de {fmt_pct(summary['wape'])}. "
    f"La propuesta final recomienda {fmt_int(summary['unidades_2026'])} unidades, con revenue estimado de {fmt_cop(summary['revenue_2026'])} "
    f"y margen estimado de {fmt_cop(summary['margen_2026'])}."
)
document.add_paragraph(
    "La solución combina análisis exploratorio, reducción de dimensionalidad con PCA, segmentación con K-means y modelos supervisados vistos en clase. "
    "El resultado no se limita a una predicción: transforma el pronóstico en una recomendación comercial que cumple las metas de crecimiento por categoría."
)

document.add_heading("1. Contexto y problema de negocio", level=1)
document.add_paragraph(
    "Adidas Colombia debe proyectar ventas para productos nuevos sin historial propio. "
    "La decisión comercial no consiste solo en predecir unidades: también debe cumplir metas por categoría, distribuir el portafolio entre tiendas y controlar el riesgo de inventario."
)
document.add_paragraph(
    "El reto se abordó como un problema de predicción supervisada con validación temporal. "
    "Se entrenó con información anterior y se probó contra 2025 para simular una predicción futura."
)
document.add_paragraph(
    "El problema es común en preventa: los productos nuevos no tienen ventas pasadas, pero sí comparten atributos con productos históricos. "
    "Por eso el modelo usa señales por familia, división, categoría, tienda y precio. Estas variables permiten construir analogías razonables entre productos nuevos y productos ya vendidos."
)

document.add_heading("2. Datos y preparación", level=1)
document.add_paragraph(
    "Se usaron dos bases: el sell-out histórico 2023-2025 y el catálogo 2026. "
    "Se crearon variables de margen, markup, revenue, rotación y rezagos históricos por artículo, familia, categoría y tienda."
)
document.add_paragraph(
    "La unidad de modelado fue anual producto-tienda. Esta unidad es coherente con la decisión de preventa y reduce ruido mensual."
)
document.add_paragraph(
    "La validación se hizo de forma temporal para evitar una evaluación artificialmente optimista. "
    "El modelo aprende con información disponible antes del año objetivo y se prueba contra un año posterior. "
    "Así, el desempeño sobre 2025 sirve como aproximación de cómo se comportaría el modelo al proyectar 2026."
)
document.add_paragraph(
    "Para productos del catálogo 2026, los rezagos de artículo se reemplazan por señales de familia, categoría y tienda. "
    "Esta decisión evita usar información inexistente y mantiene el modelo aplicable a productos sin historial."
)

document.add_heading("3. Análisis exploratorio", level=1)
document.add_paragraph(
    "El mercado muestra estacionalidad clara, con mayor concentración hacia el cierre del año. "
    "Las tiendas tienen pesos similares, aunque no idénticos, en volumen y revenue. "
    "Esto justifica una asignación por tienda basada en datos y no una distribución uniforme simple."
)
document.add_paragraph(
    "La Figura 1 resume tres lecturas principales. Primero, el volumen anual permite observar la escala del mercado. "
    "Segundo, la serie mensual confirma que la demanda no es plana durante el año. "
    "Tercero, el desempeño por tienda muestra que cada retailer aporta una fracción distinta del negocio, por lo que la propuesta debe considerar perfiles comerciales."
)
add_picture(document, "01_eda_core.png", "Figura 1. Ventas anuales, estacionalidad y volumen por tienda.")

document.add_heading("4. PCA y clustering", level=1)
document.add_paragraph(
    "PCA se usó para visualizar similitudes entre productos históricos y productos del catálogo 2026. "
    "Los dos primeros componentes explican "
    f"{fmt_pct(pca.loc[0, 'varianza_explicada'])} y {fmt_pct(pca.loc[1, 'varianza_explicada'])} de la varianza, respectivamente."
)
document.add_paragraph(
    "Luego se aplicó K-means para agrupar productos por familia, división, categoría y precio. "
    "Esto permite asociar productos nuevos con perfiles históricos comparables."
)
document.add_paragraph(
    "El PCA no se usó como modelo predictivo principal, sino como herramienta de diagnóstico visual. "
    "Su valor está en mostrar si el catálogo nuevo cae dentro de regiones parecidas a los productos históricos. "
    "K-means complementa esta lectura al asignar cada producto a un grupo interpretable, útil para explicar qué tipo de producto histórico sirve como referencia."
)
add_picture(document, "04_clusters.png", "Figura 2. Selección de k y mapa PCA de clusters.")

document.add_heading("5. Modelado predictivo", level=1)
document.add_paragraph(
    "Se compararon modelos vistos en el curso: promedio histórico, regresión lineal, Ridge, Lasso, árbol de regresión, Random Forest y XGBoost. "
    "La métrica principal fue R2 Test; WAPE se usó para interpretar el error en lenguaje de negocio."
)
add_df_table(document, metrics[["model", "R2 Train", "R2 Test", "WAPE", "Rank R2 Test"]])
document.add_paragraph(
    "Ridge fue el modelo con mejor desempeño. La regresión lineal simple mostró sobreajuste: tuvo R2 Train alto, pero R2 Test bajo. "
    "Random Forest y XGBoost fueron competitivos, aunque no superaron a Ridge en esta validación."
)
document.add_paragraph(
    "La razón principal es que el problema tiene pocos años históricos, pero muchas variables categóricas. "
    "Ridge penaliza coeficientes extremos y reduce sobreajuste, mientras que los modelos más flexibles pueden aprender patrones demasiado específicos del año de entrenamiento. "
    "Por eso el modelo más simple y regularizado generalizó mejor sobre 2025."
)
add_picture(document, "02_model_metrics.png", "Figura 3. Comparación de modelos por R2 Test y WAPE.")

document.add_heading("6. Validación", level=1)
document.add_paragraph(
    "La validación contra 2025 muestra que el modelo captura una parte importante de la variación de demanda. "
    "El WAPE total fue de 14,7%, lo que indica un error agregado manejable para planeación de preventa."
)
document.add_paragraph(
    "R2 Test mide qué tanto de la variación real de 2025 logra explicar el modelo. "
    "WAPE mide el error absoluto como proporción del volumen real, por lo que es más fácil de traducir a negocio. "
    "Usar ambas métricas permite evaluar precisión estadística y utilidad comercial."
)
add_df_table(document, validation_category[["Category", "actual_units", "pred_units", "WAPE"]])
add_picture(document, "03_validation.png", "Figura 4. Real vs. predicho y WAPE por categoría.")

document.add_heading("7. Optimización de portafolio 2026", level=1)
document.add_paragraph(
    "Las predicciones base se escalaron para cumplir las metas de crecimiento por categoría. "
    "El ajuste final cierra con brecha cero frente a las metas de unidades."
)
document.add_paragraph(
    "La optimización parte de la demanda esperada por producto-tienda y luego aplica factores de ajuste por categoría. "
    "Este paso es importante porque el modelo predice demanda esperada, mientras que el negocio exige cumplir metas específicas de crecimiento. "
    "El resultado final conserva la lógica del modelo, pero respeta las restricciones comerciales."
)
add_df_table(document, category_check[["Category", "recommended_units", "target_2026_units", "gap_units", "recommended_revenue", "recommended_margin"]])
document.add_paragraph(
    "La distribución por tienda mantiene balance entre retailers y conserva una lógica de demanda histórica."
)
document.add_paragraph(
    "La distribución mensual usa la estacionalidad observada en el histórico. "
    "Esto evita tratar todos los meses como equivalentes y permite anticipar una mayor concentración de unidades en los meses de mayor demanda."
)
add_df_table(document, store_plan[["store_id", "recommended_units", "recommended_revenue", "recommended_margin"]])
add_picture(document, "05_optimization.png", "Figura 5. Unidades por categoría, tienda y mes.")

document.add_heading("8. Conclusiones", level=1)
document.add_paragraph(
    "El proyecto traduce el histórico 2023-2025 en una propuesta accionable para 2026. "
    "El modelo Ridge entrega el mejor equilibrio entre precisión y generalización dentro de los métodos vistos en clase."
)
document.add_paragraph(
    "La recomendación final cumple las metas por categoría, usa la estacionalidad histórica y distribuye el portafolio entre las cinco tiendas. "
    "El enfoque es replicable y puede actualizarse cuando existan ventas reales de la temporada 2026."
)
document.add_paragraph(
    "La principal limitación es que los productos 2026 no tienen historial propio. "
    "Por eso la calidad de la predicción depende de qué tan parecidos sean los productos nuevos a los productos históricos usados como referencia. "
    "Aun así, el uso de familias, categorías, tiendas y precios hace que la propuesta sea defendible y accionable."
)

set_black_text(document)
document.save(OUT)
print(OUT)
