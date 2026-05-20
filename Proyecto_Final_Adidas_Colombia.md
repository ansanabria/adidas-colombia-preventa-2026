# Proyecto Final de Minería de Datos

**Optimización de Preventa - Mercado Colombiano**  
**Caso Real: Adidas Colombia**

**Universidad de los Andes**  
**Facultad de Administración**  
**ADMI 2559 - Minería de Datos**

**Fecha de entrega:** 18-22 de mayo, 2026

---

## Contexto del negocio: el reto

Este proyecto final, basado en una prueba técnica real de Adidas, los desafiará a predecir la demanda de **100 productos nuevos** para la temporada 2026 en el mercado colombiano.

Trabajarán como Analistas de Business Intelligence para 5 retailers estratégicos:

- `STORE_A1`
- `STORE_F1`
- `STORE_D1`
- `STORE_P1`
- `STORE_M1`

Su misión es diseñar una propuesta basada en datos utilizando **3 años de histórico de ventas (2023-2025)** para:

- Proyectar ventas de productos nuevos que no tienen historial.
- Optimizar el portafolio para cumplir las metas financieras de crecimiento.
- Minimizar el riesgo de inventario sobrante.

El modelo debe ser **replicable y accionable**.

---

## Objetivos financieros

La gerencia global ha establecido los siguientes objetivos de crecimiento por categoría que el modelo debe cumplir respecto a 2025:

| Categoría | Crecimiento | Base 2025 | Objetivo 2026 |
|---|---:|---:|---:|
| Sportswear | +10% | 263,574 unidades | 289,931 unidades |
| Football | +5% | 236,761 unidades | 248,599 unidades |
| Training | +15% | 185,844 unidades | 213,720 unidades |
| Originals | +10% | 213,654 unidades | 235,019 unidades |
| Running | +8% | 200,572 unidades | 216,617 unidades |

---

## Los datos

Trabajarán con dos archivos CSV.

### 1. `Sell-Out_Colombia_2023-2025.csv`

Histórico de ventas con **50,938 registros**.

| Campo | Descripción |
|---|---|
| `sale_date` | Fecha de la venta: 2023-01-01 a 2025-12-31 |
| `country` | Colombia |
| `store_id` | Tienda: `STORE_A1`, `STORE_F1`, `STORE_D1`, `STORE_P1`, `STORE_M1` |
| `article_code` | Código del producto |
| `article_name` | Nombre del producto |
| `product_family` | Familia: Samba, Predator, Ultraboost, Stan Smith, etc. |
| `Division` | División: `APP` = Ropa, `FTW` = Calzado, `ACC` = Accesorios |
| `Category` | Categoría: Sportswear, Football, Running, Originals, Training |
| `units` | Unidades vendidas |
| `sell_in_price` | Precio al que Adidas vende a la tienda, en COP |
| `whs_price` | Precio al que la tienda vende al consumidor final, en COP |
| `stock_end_season` | Inventario sobrante |

### 2. `Nuevo_Catalogo_2026_Colombia.csv`

Productos nuevos sin historial, con **100 productos**.

| Campo | Descripción |
|---|---|
| `target_country` | Colombia |
| `article_code` | Código del producto nuevo: `2026_0001` - `2026_0100` |
| `article_name` | Nombre del producto |
| `product_family` | Familia del producto |
| `Division` | División del producto |
| `Category` | Categoría |
| `sell_in_price` | Precio sugerido a tiendas, en COP |
| `whs_price` | Precio recomendado al consumidor, en COP |

---

## Fases del proyecto y entregables

Deberán entregar:

- Un **Jupyter Notebook en Python** con el análisis completo.
- Una **Presentación Ejecutiva**.

Todas las herramientas están habilitadas:

- Python
- RapidMiner
- Excel

---

## Fase 1: Entendimiento del mercado colombiano (EDA)

Analicen 3 años de histórico, de 2023 a 2025, para entender el mercado.

Deben cubrir:

- **Tendencias temporales:** cómo han crecido las ventas de 2023 a 2024 y de 2024 a 2025. Identifiquen estacionalidad. Noviembre y diciembre son picos.
- **Performance por tienda:** qué retailers venden más. Revisen si hay diferencias de markup entre tiendas.
- **Análisis de inventario:** qué familias tienen más stock sobrante. Calculen tasa de rotación.
- **Análisis de pricing:** comparen `sell_in_price` vs. `whs_price`. Identifiquen qué productos tienen mejor margen.

---

## Fase 2: Predicción de demanda (modelado)

Los 100 productos del catálogo 2026 no tienen historial. Deben predecir sus ventas usando:

- **Clustering:** agrupar productos 2026 con históricos similares por familia, división y precio.
- **Regresión / árboles:** modelar ventas usando:
  - `product_family`
  - `Division`
  - `Category`
  - `sell_in_price`
  - `whs_price`
  - `store_id`
- **Validación:** entrenar con 2023-2024, validar con 2025 y predecir 2026.
- **Estacionalidad:** ajustar predicciones considerando que noviembre y diciembre son meses pico.

---

## Fase 3: Optimización del portafolio

Ajustar predicciones para cumplir metas de crecimiento por categoría:

- Aplicar factores de crecimiento:
  - Sportswear: +10%
  - Football: +5%
  - Training: +15%
  - Originals: +10%
  - Running: +8%
- Distribuir productos estratégicamente entre las 5 tiendas según su perfil histórico:
  - markup
  - volumen
- Minimizar riesgo de inventario priorizando familias con mejor rotación histórica.
- Optimizar revenue balanceando volumen vs. margen por tienda.

---

## Fase 4: Presentación ejecutiva / roleplay

La presentación debe tener máximo **7 diapositivas** y durar máximo **15 minutos**.

Deben hablar en lenguaje de negocio, no técnico.

### Estructura sugerida

| Slide | Tema |
|---:|---|
| 1 | Insights del mercado colombiano 2023-2025: estacionalidad y crecimiento |
| 2 | Performance por tienda y análisis de márgenes |
| 3 | Desafío de productos sin historial: nuestra solución |
| 4 | El modelo predictivo, explicado de forma simple para no técnicos |
| 5 | Propuesta de surtido 2026: cumplimiento de metas por categoría |
| 6 | Estrategia de distribución por tienda y optimización de márgenes |
| 7 | Plan de implementación y próximos pasos |

---

## Rúbricas de calificación

Este proyecto será evaluado como una competencia de desempeño del modelo. La calidad de sus predicciones determinará su ranking.

| Componente | Peso | Descripción |
|---|---:|---|
| Informe / análisis escrito | 30% | Calidad del EDA, interpretación de insights, análisis de pricing |
| Código / Jupyter Notebook | 30% | Implementación técnica, modelos, validación, código limpio |
| Presentación ejecutiva | 40% | Claridad, storytelling de negocio, recomendaciones accionables |
| Nota base | 4.0 | Nota máxima alcanzable con informe, código y presentación |

---

## Sistema de bonificación

La nota con informe, código y presentación va sobre **4.0**. Para llegar a **5.0**, los grupos competirán por unidades Uniandes según el desempeño predictivo de su modelo.

- **Los 5 mejores grupos:** recibirán automáticamente **+1.0 unidad Uniandes**, garantizando que su nota final llegue a 5.0.
- **Grupos restantes:** recibirán bonificación decreciente según ranking, siendo 0.0 el mínimo.

> **Importante:** Sin bonificación, la nota máxima es 4.0. Para llegar a 5.0 deben estar entre los mejores grupos.

---

## Consejos del profesor

### Aprovechen la estacionalidad

Noviembre y diciembre representan el **25% de las ventas anuales**. Los productos que se lancen en Q4 2026 tendrán mayor volumen. Ajusten sus predicciones considerando el mes de entrada al mercado.

### Cada tienda tiene un perfil distinto

Analicen el histórico por `store_id`. Algunas tiendas tienen markup del 40%, otras del 60%. Algunas venden más volumen, otras son más premium. Usen estos patrones para personalizar la distribución del catálogo 2026.

### Pricing es clave

Tienen `sell_in_price` y `whs_price`. Analicen elasticidad:

- ¿Los productos más caros venden menos?
- ¿Cómo se optimiza el revenue total, calculado como `units × whs_price`, frente al volumen?
- ¿Cómo afecta el margen de la tienda, calculado como `whs_price - sell_in_price`?

### Hablen en lenguaje de negocio

No digan:

> “Nuestro modelo tiene RMSE de 2,340.”

Digan:

> “Nuestro modelo predice con un margen de error de ±15%, lo que nos permite cumplir las metas con 95% de confianza.”

Traduzcan métricas técnicas a impacto financiero.

---

## Cierre

Mucho éxito, analistas. Este es un proyecto real que pueden incluir en su portafolio profesional.

**ADMI 2559 - Minería de Datos**  
**Universidad de los Andes | Facultad de Administración**
