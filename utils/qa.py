from __future__ import annotations

import unicodedata
from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np

from utils import charts
from utils import eda
from utils.insights import generate_auto_insights_pt
from utils.llm import route_question_llm  # LLM como planner/roteador

ENABLE_TRENDS = False
ENABLE_OUTLIERS = False

# === Config do planner (LLM roteador) ===
# "off"   -> nunca usa LLM; só heurística
# "auto"  -> usa LLM se confidence >= PLANNER_CONF_THRESHOLD
# "force" -> sempre segue a LLM (ignore confidence)
PLANNER_MODE = "auto"          # "off" | "auto" | "force"
PLANNER_CONF_THRESHOLD = 0.55  # usado apenas no modo "auto"

# ----------------------- Normalização & helpers ------------------------

def _normalize(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.lower()
    s = "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")
    return s

def _df_ready(df) -> bool:
    return isinstance(df, pd.DataFrame) and not df.empty

def _map_norm_cols(df: pd.DataFrame) -> Dict[str, str]:
    m = {}
    for c in df.columns:
        m[_normalize(str(c))] = c
    return m

def _extract_columns(df: pd.DataFrame, question: str, max_cols: int = 3) -> List[str]:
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
    cats = df.select_dtypes(exclude="number").columns.tolist()
    for c in df.select_dtypes(include="number").columns.tolist():
        if df[c].nunique(dropna=True) <= max_unique:
            cats.append(c)
    cats = sorted(list(dict.fromkeys(cats)), key=lambda c: df[c].nunique(dropna=True))
    return cats

def _parse_pair_from_question(df: pd.DataFrame, question: str) -> Tuple[Optional[str], Optional[str]]:
    text = _normalize(question)
    seps = [" vs ", " versus ", " contra ", " x "]
    parts = None
    for sep in seps:
        if sep in text:
            parts = text.split(sep, 1)
            break
    if parts and len(parts) == 2:
        left, right = parts[0], parts[1]
        norm_map = _map_norm_cols(df)
        x, y = None, None
        for norm, real in norm_map.items():
            if norm in left:
                x = real
            if norm in right:
                y = real
        if x and y:
            return x, y
    nums = _auto_numeric(df, 2)
    if len(nums) >= 2:
        return nums[0], nums[1]
    return None, None

# -------------------------- Intenções (heurística local) ----------------

INTENT_KEYWORDS = {
    "schema": ["tipos de datos", "tipos de dado", "dtypes", "tipo de coluna", "esquema", "schema", "info columnas"],
    "memory_usage": ["memoria", "uso de memoria", "tamanho", "memory usage", "peso"],
    "distribution": ["histograma", "distribucion", "distribuição", "kde", "boxplot", "violin"],
    "frequencies": ["frecuencias", "frequencias", "valores mas frecuentes", "menos frecuentes", "top", "bottom", "moda"],
    "numeric_summary": ["resumen numerico", "resumo numerico", "minimo", "maximo", "rango", "intervalo", "quartis", "quantis"],
    "central_tendency": ["media", "mediana", "tendencia central", "promedio"],
    "variability": ["desvio", "desvio padrao", "desviacion estandar", "varianza", "iqr", "coeficiente de variacion"],
    "correlation": ["correlacion", "correlacao", "heatmap", "relacion entre variables"],
    "crosstab": ["tabla cruzada", "tabela cruzada", "crosstab", "entre", "vs", "versus", "contra"],
    "insights": ["conclusiones", "insights", "resumen", "sumario"],
    "trends": ["tendencia temporal", "tendencias", "serie temporal", "temporal"],
    "outliers": ["outlier", "valor atipico", "valores atipicos", "anomalia", "anomalas"],
    "clusters": ["cluster", "agrupamento", "kmeans", "agrupamentos"],
}

def _detect_intent(question: str) -> str:
    q = _normalize(question)
    for intent, keywords in INTENT_KEYWORDS.items():
        for kw in keywords:
            if _normalize(kw) in q:
                return intent
    if " vs " in q or " versus " in q or " contra " in q or " x " in q:
        return "crosstab"
    return "schema"

# ---------------------- Resposta principal -----------------------------

def answer_question(df: Optional[pd.DataFrame], question: str, fig_size=(7.0, 4.0)) -> Dict[str, object]:
    result = {
        "title": "Resposta",
        "intent": "",
        "text": [],
        "tables": [],
        "figs": [],
        "warnings": [],
        "error": None,
    }

    if not _df_ready(df):
        result["error"] = "Ainda não foi enviado um arquivo."
        return result

    # 1) Heurística local rápida
    heuristic_intent = _detect_intent(question)

    # 2) Roteamento por LLM (dependendo do modo)
    routed_intent, routed_cols, confidence = heuristic_intent, [], 0.0
    planner_used = False

    if PLANNER_MODE in ("auto", "force"):
        try:
            router = route_question_llm(question, df)
            routed_intent = router.get("intent", heuristic_intent)
            routed_cols   = router.get("columns", [])
            confidence    = float(router.get("confidence", 0.0))
            planner_used  = True
        except Exception:
            # em caso de erro (rede/parse), fica só com heurística
            routed_intent, routed_cols, confidence = heuristic_intent, [], 0.0
            planner_used = False

    # 3) Política de decisão
    if PLANNER_MODE == "off":
        intent = heuristic_intent
        planner_chosen = False
    elif PLANNER_MODE == "force":
        intent = routed_intent
        planner_chosen = True
    else:  # "auto"
        if confidence >= PLANNER_CONF_THRESHOLD:
            intent = routed_intent
            planner_chosen = True
        else:
            intent = heuristic_intent
            planner_chosen = False

    result["intent"] = intent

    # --- meta para a interface saber o papel da LLM (planner) ---
    result["meta"] = {
        "routing": {
            "mode": PLANNER_MODE,
            "used": planner_used,               # se a LLM foi chamada
            "chosen": planner_chosen,           # se seguimos a decisão da LLM
            "confidence": float(confidence),    # confiança reportada pela LLM
            "intent_llm": routed_intent,        # intenção sugerida pela LLM
            "columns_llm": routed_cols,         # colunas sugeridas pela LLM
            "heuristic_intent": heuristic_intent,  # intenção da heurística local
            "threshold": PLANNER_CONF_THRESHOLD,
        }
    }

    try:
        # ----------------- Execução determinística pelo agente -----------------
        def _note_if_planner_chosen():
            if planner_chosen:
                result["warnings"].append("Intenção roteada pela LLM (planner). Cálculo feito pelo agente.")

        if intent == "schema":
            tbl = eda.schema_table(df)
            result["tables"].append(("Tipos de dados por coluna", tbl))
            result["text"].append("Mostrando esquema de colunas, tipos e nulos.")
            _note_if_planner_chosen()
            return result

        if intent == "memory_usage":
            total_mb, mem_tbl = eda.memory_report(df)
            result["text"].append(f"Memória total estimada: {total_mb:.3f} MB.")
            result["tables"].append(("Memória por coluna (MB)", mem_tbl))
            _note_if_planner_chosen()
            return result

        if intent == "distribution":
            cols_found = _extract_columns(df, question, max_cols=1)
            col = (routed_cols[0] if routed_cols else None) or (cols_found[0] if cols_found else None)
            if not col:
                nums = _auto_numeric(df, 1)
                col = nums[0] if nums else None
            if not col:
                cats = _auto_categorical(df, 30)
                col = cats[0] if cats else None
            if not col:
                result["error"] = "Nenhuma coluna adequada para distribuição encontrada."
                return result

            if pd.api.types.is_numeric_dtype(df[col]):
                fig = charts.histogram(df, col, bins=30, kde=True, figsize=fig_size)
                result["figs"].append((f"Histograma – {col}", fig))
                num_tbl = eda.numeric_summary(df, cols=[col])
                result["tables"].append((f"Estatísticos – {col}", num_tbl))
            else:
                fig = charts.bar_counts(df, col, top_n=20, normalize=False, figsize=fig_size)
                result["figs"].append((f"Frequências – {col}", fig))
            _note_if_planner_chosen()
            return result

        if intent == "frequencies":
            col = (routed_cols[0] if routed_cols else None)
            if not col:
                cols = _extract_columns(df, question, max_cols=1)
                col = cols[0] if cols else None
            if not col:
                cats = _auto_categorical(df, 40)
                col = cats[0] if cats else None
            if not col:
                result["error"] = "Não há coluna categórica adequada."
                return result
            fig = charts.bar_counts(df, col, top_n=20, normalize=False, figsize=fig_size)
            result["figs"].append((f"Frequências – {col}", fig))
            _note_if_planner_chosen()
            return result

        if intent == "numeric_summary":
            cols = routed_cols or _extract_columns(df, question, max_cols=5) or None
            tbl = eda.numeric_summary(df, cols=cols)
            if tbl.empty:
                result["error"] = "Não há colunas numéricas para resumir."
                return result
            result["tables"].append(("Resumo numérico", tbl))
            _note_if_planner_chosen()
            return result

        if intent == "central_tendency":
            cols = routed_cols or _extract_columns(df, question, max_cols=5) or None
            tbl = eda.central_tendency(df, cols=cols)
            if tbl.empty:
                result["error"] = "Não há colunas numéricas para média/mediana/moda."
                return result
            result["tables"].append(("Tendência central", tbl))
            _note_if_planner_chosen()
            return result

        if intent == "variability":
            cols = routed_cols or _extract_columns(df, question, max_cols=5) or None
            tbl = eda.variability(df, cols=cols)
            if tbl.empty:
                result["error"] = "Não há colunas numéricas para variabilidade."
                return result
            result["tables"].append(("Variabilidade", tbl))
            _note_if_planner_chosen()
            return result

        if intent == "correlation":
            num_cols = df.select_dtypes(include="number").columns.tolist()
            if len(num_cols) < 2:
                result["error"] = "São necessárias pelo menos 2 colunas numéricas para correlação."
                return result
            # requer utils/charts.py com heatmap_corr_auto
            fig = charts.heatmap_corr_auto(df, method="spearman", annot=False, figsize=fig_size)
            result["figs"].append(("Correlação (Spearman)", fig))
            pairs = eda.top_correlations(df, method="spearman", k=15, min_abs=0.3, max_cols=40)
            if isinstance(pairs, pd.DataFrame) and not pairs.empty and "r" in pairs.columns:
                result["tables"].append(("Pares mais associados (|ρ| ≥ 0.3)", pairs))
            _note_if_planner_chosen()
            return result

        if intent == "crosstab":
            x, y = None, None
            if len(routed_cols) >= 2:
                x, y = routed_cols[0], routed_cols[1]
            if not (x and y):
                x, y = _parse_pair_from_question(df, question)
            if not (x and y):
                cats = _auto_categorical(df, max_unique=30)
                if len(cats) >= 2:
                    x, y = cats[0], cats[1]
                else:
                    result["error"] = "São necessárias duas colunas categóricas para tabela cruzada."
                    return result
            tab = eda.cross_tab(df, x, y, normalize="index")
            if isinstance(tab, dict) and "mensaje" in tab:
                result["error"] = tab["mensaje"]
                return result
            result["tables"].append((f"Crosstab – {x} vs {y} (por linha)", tab))
            fig = charts.crosstab_heatmap(df, x, y, normalize="index", figsize=fig_size)
            result["figs"].append((f"Heatmap crosstab – {x} vs {y}", fig))
            _note_if_planner_chosen()
            return result

        if intent == "insights":
            lines = generate_auto_insights_pt(
                df,
                tone=("tecnico" if "tecnic" in question.lower() else "claro"),
                max_items=8
            )
            result["text"].extend(lines)
            _note_if_planner_chosen()
            return result

        # ------------- Se nada casar mesmo, cai num schema básico -------------
        tbl = eda.schema_table(df)
        result["tables"].append(("Tipos de dados por coluna", tbl))
        result["warnings"].append("Não reconheci a intenção; mostrando o esquema do dataset.")
        return result

    except Exception as ex:
        result["error"] = f"Erro processando a pergunta: {ex}"
        return result


# ------------------- Sugestões de perguntas ----------------------------

def standard_questions(df: Optional[pd.DataFrame]) -> List[str]:
    base = [
        "Quais são os tipos de dados (schema)?",
        "Qual é o uso de memória por coluna?",
        "Mostre um histograma (auto).",
        "Quais os valores mais frequentes?",
        "Dê o resumo numérico (mín, máx, média...).",
        "Qual é a média e a mediana?",
        "Como é a variabilidade (desvio, variância, IQR)?",
        "Mostre a correlação entre variáveis.",
    ]
    if not _df_ready(df):
        return base
    num = _auto_numeric(df, 2)
    cats = _auto_categorical(df, 15)
    qs = base[:]
    if num:
        qs.insert(2, f"Histograma de {num[0]}")
    if len(cats) >= 1:
        qs.insert(4, f"Quais as categorias mais frequentes em {cats[0]}?")
    if len(num) >= 2:
        qs.append(f"Qual é a correlação entre {num[0]} e {num[1]}?")
    return qs
