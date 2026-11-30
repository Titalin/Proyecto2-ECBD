# Fraude financiero, abandono de clientes (churn) y estabilidad de red eléctrica

Proyecto de **Dispositivos Inteligentes** (UTEQ, grupo IDGS17).  
Alumno: Ricardo Porras Reyes · Docente: M.C.C. Emmanuel Martínez Hernández

Tres bases SQLite, tres modelos (Regresión Logística, XGBoost y Red Neuronal con backpropagation) y nueve preguntas analíticas.

| Base | Problema | Tipo | Métrica principal |
|---|---|---|---|
| `fintech_fraud.db` | Fraude con tarjeta | Binaria (6.2 % fraude) | PR-AUC, ROC-AUC |
| `ecommerce_churn_ltv.db` | Riesgo de abandono 0/1/2 | Multiclase | Macro F1 |
| `smart_grid_energy.db` | Carga nominal / elevada / crítica | Multiclase | Macro F1, recall clase 2 |

## Estructura
```
proyecto_fraude_churn_red.py   # script único (ETL + caracterización + entrenamiento + gráficas)
main.tex                       # reporte en LaTeX (Overleaf)
figuras/                       # gráficas del reporte (generadas por el script)
README.md
requirements.txt
```
> Las bases `.db` pesan cientos de MB: **no** se suben al repositorio (agregarlas a `.gitignore`).

## Requisitos
```
pip install -r requirements.txt
```
Python 3.10+ (probado con 3.12). `tkinter` se usa para el selector de archivos.

## Uso
```
python proyecto_fraude_churn_red.py              # todas las bases
python proyecto_fraude_churn_red.py --solo fraude   # o churn / red
```
El script **busca solo** las tres bases `.db` (carpeta del script, carpeta actual, Descargas, Escritorio y Documentos; también `--carpeta RUTA`). Si alguna no aparece, abre un **selector de archivos** de selección múltiple.
Las gráficas se **muestran en pantalla** (`plt.show`); el script no guarda imágenes.
Tiempo aproximado en una laptop de 1 núcleo: fraude ≈ 1 min, churn ≈ 40 s, red eléctrica ≈ 2 min.

## Fases
1. **ETL**: duplicados, centinelas (`-999`, `999999.9`), nulos, texto inconsistente, `voltaje_v` como texto; ruido gaussiano N(0, σ²) con σ = `ALFA_RUIDO`·desv. estándar (0.05).
2. **Caracterización**: estadísticos, distribuciones y comparación contra la clase.
3. **Entrenamiento**: Reg. Logística (`max_iter` 150/225/300), XGBoost (≤1000 árboles, `learning_rate=0.05`, parada temprana 50), Red Neuronal (80 épocas fraude, 60 churn, 120 red eléctrica).

## Parámetros útiles (inicio del script)
`ALFA_RUIDO`, `EPOCAS_FRAUDE`, `EPOCAS_CHURN`, `EPOCAS_RED`, y el `WHERE ... % N` de las funciones `etl_*` (tamaño de la muestra).

## Notas
- La base de red eléctrica no trae etiqueta: clase 0 si `consumo_kwh` < P75, clase 1 entre P75 y P95, clase 2 (sobrecarga crítica) ≥ P95. El consumo no se usa como variable de entrada.
- Las métricas finales se calculan solo en el conjunto de prueba (60/20/20 estratificado).
