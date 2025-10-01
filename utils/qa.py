# utils/qa.py
from __future__ import annotations

import unicodedata
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils import charts
from utils import eda
# Opcional: para "conclusiones"
from utils.insights import generate_auto_insights_pt

# Flags para features aún no activadas (Paso 4 y 5)
ENABLE_TRENDS = False   # Paso 4
ENABLE_OUTLIERS = False # Paso 5

# ----------------------- Normalización & helpers ------------------------

def _normalize(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.lower()
    s = "".join(
        c for c in unicodedata.normalize("NFD", s)
        if unicodedata.category(c) != "Mn"
    )
    return s

def _df_ready(df) -> bool:
    return isinstance(df, pd.DataFrame) and not df.empty

def _map_norm_cols(df: pd.DataFrame) -> Dict[str, str]:
    """Devuelve un mapping nombre_normalizado -> nombre_real."""
    m = {}
    for c in df.columns:
        m[_normalize(str(c))] = c
    return m

def _extract_columns(df: pd.DataFrame, question: str, max_cols: int = 3) -> List[str]:
    """Intenta encontrar columnas mencionadas en la pregunta (por substring normalizado)."""
    text = _normalize(question)
    norm_map = _map_norm_cols(df)
    found = []
    for norm, real in norm_map.items():
        if norm and norm in text:
            found.append(real)
        if len(found) >= max_cols:
            break
    return found

def _auto_numeric(df: pd.DataFrame, k: int = 2) -> List[str]:
    cols = df.select_dtypes(include="number").columns.tolist()
    return cols[:k]

def _auto_categorical(df: pd.DataFrame, max_unique: int = 30) -> List[str]:
    # no-numéricas y numéricas discretas de baja cardinalidad
    cats = df.select_dtypes(exclude="number").columns.tolist()
    for c in df.select_dtypes(include="number").columns.tolist():
        if df[c].nunique(dropna=True) <= max_unique:
            cats.append(c)
    # orden por cardinalidad ascendente
    cats = sorted(list(dict.fromkeys(cats)), key=lambda c: df[c].nunique(dropna=True))
    return cats

def _parse_pair_from_question(df: pd.DataFrame, question: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Trata de inferir un par de columnas (x,y) de la pregunta:
    - Busca "vs", "contra", "x", "versus" en el texto, pero
    - La detección real se basa en si esos trozos incluyen nombres de columnas.
    Si no encuentra, usa primeras 2 numéricas si aplica.
    """
    text = _normalize(question)
    # Separadores comunes
    seps = [" vs ", " versus ", " contra ", " x "]
    parts = None
    for sep in seps:
        if sep in text:
            parts = text.split(sep, 1)
            break
    if parts and len(parts) == 2:
        left, right = parts[0], parts[1]
        # Buscar columnas cuyo normalizado aparezca a la izquierda/derecha
        norm_map = _map_norm_cols(df)
        x, y = None, None
        for norm, real in norm_map.items():
            if norm in left:
                x = real
            if norm in right:
                y = real
        if x and y:
            return x, y
    # Fallback: primeras dos numéricas
    nums = _auto_numeric(df, 2)
    if len(nums) >= 2:
        return nums[0], nums[1]
    return None, None

# -------------------------- Intenciones -------------------------------

INTENT_KEYWORDS = {
    # Tipos / esquema / nulos
    "schema": ["tipos de datos", "tipos de dado", "dtypes", "tipo de columna", "esquema", "schema", "info columnas"],
    "memory_usage": ["memoria", "uso de memoria", "tamanho", "memory usage", "peso"],
    # Distribución / Frecuencias
    "distribution": ["histograma", "distribucion", "distribuição", "kde", "boxplot", "violin"],
    "frequencies": ["frecuencias", "frequencias", "valores mas frecuentes", "menos frecuentes", "top", "bottom", "moda"],
    # Medidas y variabilidad
    "numeric_summary": ["resumen numerico", "resumo numerico", "minimo", "maximo", "rango", "intervalo", "quartis", "quantis"],
    "central_tendency": ["media", "mediana", "tendencia central", "promedio"],
    "variability": ["desvio", "desvio padrao", "desviacion estandar", "varianza", "iqr", "coeficiente de variacion"],
    # Relaciones
    "correlation": ["correlacion", "correlacao", "heatmap", "relacion entre variables"],
    "crosstab": ["tabla cruzada", "tabela cruzada", "crosstab", "entre", "vs", "versus", "contra"],
    # Conclusiones
    "insights": ["conclusiones", "insights", "resumen", "sumario"],
    # (Omitidos por ahora)
    "trends": ["tendencia temporal", "tendencias", "serie temporal", "temporal"],
    "outliers": ["outlier", "valor atipico", "valores atipicos", "anomalia", "anomalas"],
    "clusters": ["cluster", "agrupamiento", "kmeans", "agrupamentos"],
}

def _detect_intent(question: str) -> str:
    q = _normalize(question)
    for intent, keywords in INTENT_KEYWORDS.items():
        for kw in keywords:
            if _normalize(kw) in q:
                return intent
    # Heurísticas:
    if " vs " in q or " versus " in q or " contra " in q or " x " in q:
        return "crosstab"
    return "schema"  # por defecto

# ---------------------- Respuesta a la pregunta ------------------------

def answer_question(df: Optional[pd.DataFrame], question: str, fig_size=(7.4)) -> Dict[str, object]:
    """
    Procesa la pregunta y devuelve un dict con:
    - title: str
    - intent: str
    - text: list[str] (mensajes / explicaciones)
    - tables: list[ (title, pd.DataFrame) ]
    - figs: list[ (title, matplotlib.figure.Figure) ]
    - warnings: list[str]
    - error: Optional[str]
    """
    result = {
        "title": "Respuesta",
        "intent": "",
        "text": [],
        "tables": [],
        "figs": [],
        "warnings": [],
        "error": None,
    }

    intent = _detect_intent(question)
    result["intent"] = intent

    if not _df_ready(df):
        result["error"] = "Aún no se ha subido un archivo."
        return result

    # --- Ruteo por intención ---
    try:
        if intent == "schema":
            tbl = eda.schema_table(df)
            result["tables"].append(("Tipos de dados por colmna", tbl))
            result["text"].append("Mostrando esquema de colunas, tipos y nulos.")
            return result

        if intent == "memory_usage":
            total_mb, mem_tbl = eda.memory_report(df)
            result["text"].append(f"Memoria total estimada: {total_mb:.3f} MB.")
            result["tables"].append(("Memoria por columna (MB)", mem_tbl))
            return result

        if intent == "distribution":
            cols_found = _extract_columns(df, question, max_cols=1)
            if cols_found:
                col = cols_found[0]
            else:
                # automático: numérica->histograma, categórica->barras
                num_cols = _auto_numeric(df, 1)
                col = num_cols[0] if num_cols else None
                if not col:
                    cats = _auto_categorical(df, 30)
                    col = cats[0] if cats else None
                    if not col:
                        result["error"] = "Nenhuma coluna adequada para distribuição encontrada."
                        return result

            # decidir tipo de gráfico según dtype
            if pd.api.types.is_numeric_dtype(df[col]):
                fig = charts.histogram(df, col, bins=30, kde=True, figsize=fig_size)
                result["figs"].append((f"Histograma – {col}", fig))
                # pequeño resumen numérico del col
                num_tbl = eda.numeric_summary(df, cols=[col])
                result["tables"].append((f"Estatísticos – {col}", num_tbl))
            else:
                fig = charts.bar_counts(df, col, top_n=20, normalize=False, figsize=fig_size)
                result["figs"].append((f"Frequencias – {col}", fig))
                cat_freqs = eda.categorical_summary(df, cols=[col], top_n=10).get(col)
                if isinstance(cat_freqs, pd.DataFrame):
                    result["tables"].append((f"Top/Bottom – {col}", cat_freqs))
            return result

        if intent == "frequencies":
            cols = _extract_columns(df, question, max_cols=1)
            if not cols:
                cats = _auto_categorical(df, max_unique=40)
                if not cats:
                    result["error"] = "No hay columnas categóricas adecuadas."
                    return result
                cols = [cats[0]]
            col = cols[0]
            fig = charts.bar_counts(df, col, top_n=20, normalize=False, figsize=fig_size)
            result["figs"].append((f"Frecuencias – {col}", fig))
            cat_tbl = eda.categorical_summary(df, cols=[col], top_n=10).get(col)
            if isinstance(cat_tbl, pd.DataFrame):
                result["tables"].append((f"Top/Bottom – {col}", cat_tbl))
            return result

        if intent == "numeric_summary":
            cols = _extract_columns(df, question, max_cols=5)
            tbl = eda.numeric_summary(df, cols=cols if cols else None)
            if tbl.empty:
                result["error"] = "No hay columnas numéricas para resumir."
                return result
            result["tables"].append(("Resumen numérico", tbl))
            return result

        if intent == "central_tendency":
            cols = _extract_columns(df, question, max_cols=5)
            tbl = eda.central_tendency(df, cols=cols if cols else None)
            if tbl.empty:
                result["error"] = "No hay columnas numéricas para calcular media/mediana/moda."
                return result
            result["tables"].append(("Tendencia central", tbl))
            return result

        if intent == "variability":
            cols = _extract_columns(df, question, max_cols=5)
            tbl = eda.variability(df, cols=cols if cols else None)
            if tbl.empty:
                result["error"] = "No hay columnas numéricas para variabilidad."
                return result
            result["tables"].append(("Variabilidad", tbl))
            return result

        if intent == "correlation":
            num_cols = df.select_dtypes(include="number").columns.tolist()
            if len(num_cols) < 2:
                result["error"] = "Se requieren al menos 2 columnas numéricas para correlación."
                return result
            # matriz y top pares
            fig = charts.heatmap_corr_auto(df, method="spearman", annot=False, figsize=fig_size)
            result["figs"].append(("Correlación (Spearman)", fig))
            pairs = eda.top_correlations(df, method="spearman", k=15, min_abs=0.3, max_cols=40)
            if isinstance(pairs, pd.DataFrame) and not pairs.empty and "r" in pairs.columns:
                result["tables"].append(("Pares más asociados (|ρ| ≥ 0.3)", pairs))
            return result

        if intent == "crosstab":
            x, y = _parse_pair_from_question(df, question)
            if not x or not y:
                cats = _auto_categorical(df, max_unique=30)
                if len(cats) >= 2:
                    x, y = cats[0], cats[1]
                else:
                    result["error"] = "Se requieren dos columnas categóricas para tabla cruzada."
                    return result
            tab = eda.cross_tab(df, x, y, normalize="index")
            if isinstance(tab, dict) and "mensaje" in tab:
                result["error"] = tab["mensaje"]
                return result
            result["tables"].append((f"Crosstab – {x} vs {y} (por fila)", tab))
            fig = charts.crosstab_heatmap(df, x, y, normalize="index", figsize=fig_size)
            result["figs"].append((f"Heatmap crosstab – {x} vs {y}", fig))
            return result

        if intent == "insights":
            from utils.insights import generate_auto_insights_pt
            lines = generate_auto_insights_pt(df, tone=("tecnico" if "tecnic" in question.lower() else "claro"), max_items=8)
            result["text"].extend(lines)
            return result

        if intent in ("trends", "outliers", "clusters"):
            if intent == "trends" and not ENABLE_TRENDS:
                result["warnings"].append("La funcionalidad de tendencias temporales está deshabilitada por ahora.")
            elif intent == "outliers" and not ENABLE_OUTLIERS:
                result["warnings"].append("La funcionalidad de outliers está deshabilitada por ahora.")
            elif intent == "clusters":
                result["warnings"].append("La funcionalidad de clusters se activará en el Paso 4.")
            else:
                result["warnings"].append("Funcionalidad no disponible.")
            return result

        # Fallback si nada calzó
        tbl = eda.schema_table(df)
        result["tables"].append(("Tipos de datos por columna", tbl))
        result["warnings"].append("No reconocí la intención exacta; mostrando el esquema del dataset.")
        return result

    except Exception as ex:
        result["error"] = f"Error procesando la pregunta: {ex}"
        return result


# ------------------- Sugerencias de preguntas -------------------------

def standard_questions(df: Optional[pd.DataFrame]) -> List[str]:
    """
    Devuelve una lista de preguntas útiles, adaptadas al dataset cuando es posible.
    """
    base = [
        "Quais são os tipos de dados (schema)?",
        "Qual é o uso de memória por coluna?",
        "Mostre um histograma (auto).",
        "Quais os valores mais frequentes?",
        "Dê o resumo numérico (mín, máx, média...).",
        "Qual é a média e a mediana?",
        "Como é a variabilidade (desvio, variância, IQR)?",
        "Mostre a correlação entre variáveis.",
        "Faça uma tabela cruzada (auto).",
        "Gere conclusões automáticas.",
    ]
    if not _df_ready(df):
        return base

    # personalização simples
    num = _auto_numeric(df, 2)
    cats = _auto_categorical(df, 15)
    qs = base[:]
    if num:
        qs.insert(2, f"Histograma de {num[0]}")
    if len(cats) >= 1:
        qs.insert(4, f"Quais as categorias mais frequentes em {cats[0]}?")
    if len(num) >= 2:
        qs.insert(8, f"Qual é a correlação entre {num[0]} e {num[1]}?")
    if len(cats) >= 2:
        qs.insert(9, f"Tabela cruzada {cats[0]} vs {cats[1]}")
    return qs
