# Guión — Presentación Final Adidas Colombia

---

## Diapositiva 5 — Modelo Predictivo

- 7 modelos comparados: promedio histórico, regresión lineal, Ridge, Lasso, Árbol, Random Forest, XGBoost
- Validación temporal: entrenamiento 2023-2024 → prueba en 2025 (nunca visto)
- Métrica de selección: **R² Test** (generalización); WAPE como lectura de negocio

**Resultados clave:**
| Modelo | R² Train | R² Test | WAPE |
|---|---|---|---|
| **Ridge** | 0.723 | **0.673** | **14.7%** |
| Lasso | 0.712 | 0.666 | 14.9% |
| XGBoost | 0.767 | 0.584 | 16.4% |
| Random Forest | 0.738 | 0.583 | 16.4% |
| Árbol | 0.744 | 0.572 | 16.6% |
| Promedio familia | 0.630 | 0.540 | 17.6% |
| Regresión lineal | 0.837 | 0.430 | 19.7% |

- **Ridge gana**: mejor generalización, regularización evita sobreajuste
- **Regresión lineal**: R² Train 0.84 → R² Test 0.43 → sobreajuste clásico
- XGBoost/RF más complejos pero menor R² Test que Ridge

---

## Diapositiva 6 — Propuesta de Surtido 2026

**KPIs de la propuesta:**
- **1,203,886 unidades** recomendadas
- **$282 mil MM COP** en revenue estimado
- **$92.9 mil MM COP** en margen estimado

**Por categoría (cumplimiento exacto, brecha = 0 en todas):**
| Categoría | Unidades | Revenue |
|---|---|---|
| Sportswear | 289,931 | $63.7 mil MM |
| Football | 248,599 | $56.6 mil MM |
| Originals | 235,019 | $55.2 mil MM |
| Running | 216,617 | $55.2 mil MM |
| Training | 213,720 | $51.3 mil MM |

**Por tienda (distribución balanceada):**
| Tienda | Unidades | Revenue |
|---|---|---|
| STORE_P1 | 242,126 | $56.7 mil MM |
| STORE_A1 | 240,772 | $56.4 mil MM |
| STORE_D1 | 240,622 | $56.3 mil MM |
| STORE_F1 | 240,344 | $56.3 mil MM |
| STORE_M1 | 240,022 | $56.2 mil MM |

---

## Diapositiva 7 — Estrategia de Distribución y Optimización

**Cómo se distribuyó mensualmente:**
- Índice de estacionalidad calculado sobre histórico 2023-2025
- Q4 (nov-dic) concentra la mayor demanda → inventario anticipado
- Distribución respeta el perfil histórico, no cuotas iguales

**Clustering para productos sin historial:**
- K-Means con k=5 (mejor Silhouette = 0.283)
- PCA para visualizar similitud: PC1 + PC2 explican 60% de la varianza
- Cada producto nuevo queda emparejado con históricos comparables por precio, familia y categoría

**Validación del modelo en 2025 por categoría:**
| Categoría | WAPE |
|---|---|
| Football | 13.9% |
| Running | 14.2% |
| Training | 14.2% |
| Originals | 14.8% |
| Sportswear | 16.1% |

---

## Diapositiva 8 — Plan de Implementación

- **Fase 1** → Asignar surtido inicial por categoría y retailer (propuesta lista a nivel producto-tienda-mes)
- **Fase 2** → Monitoreo mensual: real vs. proyección | benchmark: WAPE < 14.7%
- **Fase 3** → Reentrenar con datos reales 2026 (el esquema de features rezagados está diseñado para eso)
- **Fase 4** → Replicar en otros mercados LATAM | concentrar lanzamientos en Q4

**Cierre:**
- De 50,938 registros históricos → 1.2M unidades de preventa recomendadas
- Metodología reproducible, auditeable y escalable
