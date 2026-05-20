# Contexto del Proyecto para Agentes

## Proyecto

Proyecto final de Mineria de Datos ADMI 2559, Universidad de los Andes.

Tema: optimizacion de preventa para Adidas Colombia con prediccion de demanda de 100 productos nuevos del catalogo 2026.

## Objetivo Analitico

Usar el historico de sell-out 2023-2025 para:

- Entender tendencias, estacionalidad, desempeno por tienda, inventario y pricing.
- Entrenar modelos supervisados que predigan demanda para productos sin historial.
- Agrupar productos nuevos con historicos similares mediante clustering.
- Optimizar la propuesta 2026 para cumplir metas de crecimiento por categoria y minimizar riesgo de inventario.

## Datos

- `data/Sell-Out_Colombia_2023-2025.csv`: historico de ventas 2023-2025.
- `data/Nuevo_Catalogo_2026_Colombia.csv`: catalogo nuevo 2026 con 100 productos.
- `ejemplo-informe.docx`: referencia de estilo/metodologia del curso, no fuente de datos del caso Adidas.
- `Proyecto_Final_Adidas_Colombia.md`: guia principal del proyecto.

## Entregable Principal

El analisis de las fases 1, 2 y 3 debe estar concentrado en un solo notebook:

- `notebooks/Proyecto_Final_Adidas_Colombia_Fases_1_2_3.ipynb`

El notebook debe incluir explicaciones en espanol, codigo reproducible, tablas de metricas y recomendaciones accionables.

## Metricas Requeridas

Para los modelos predictivos se deben reportar:

- `R2 Train`
- `R2 Test`
- `WAPE`
- `Rank R2 Test`

La seleccion del modelo final debe priorizar `R2 Test`; `WAPE` se usa como lectura de error porcentual de negocio.

## Entorno

Usar `uv` por defecto.

Comandos utiles:

```bash
uv sync
uv run jupyter lab
uv run jupyter nbconvert --to notebook --execute notebooks/Proyecto_Final_Adidas_Colombia_Fases_1_2_3.ipynb --output Proyecto_Final_Adidas_Colombia_Fases_1_2_3_executed.ipynb --output-dir notebooks
```

Si Matplotlib intenta escribir en `~/.config`, definir `MPLCONFIGDIR=/tmp/matplotlib`.

## Salidas Esperadas

El notebook genera insumos en:

- `outputs/tables/`: metricas, predicciones y propuesta optimizada.
- `outputs/figures/`: visualizaciones principales.
- `outputs/models/`: modelo campeon serializado.

## Criterios de Trabajo

- Mantener lenguaje de negocio junto a las metricas tecnicas.
- Validar con esquema temporal: entrenar 2023-2024 y probar 2025.
- Evitar leakage: las predicciones 2026 solo pueden usar atributos disponibles del catalogo y perfiles historicos agregados.
- No hacer cambios destructivos ni borrar datos fuente.
