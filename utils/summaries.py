# utils/summaries.py
from __future__ import annotations
from typing import Dict, Any, List, Tuple
import pandas as pd
import numpy as np

def _fmt_float(x: float, nd=3):
    try:
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)

def _top_n_series_counts(s: pd.Series, n: int = 3) -> List[str]:
    vc = s.value_counts(dropna=True).head(n)
    parts = [f"{idx} ({cnt})" for idx, cnt in vc.items()]
    return parts

def _dtype_overview(df: pd.DataFrame) -> str:
    dtypes = df.dtypes.astype(str).value_counts()
    total = len(df.columns)
    chunks = [f"`{dt}` ({cnt})" for dt, cnt in dtypes.items()]
    return f"Foram encontrados **{dtypes.shape[0]}** tipos de dados em **{total}** colunas: " + ", ".join(chunks) + "."

def _memory_overview(df: pd.DataFrame) -> str:
    try:
        mem_total_mb = df.memory_usage(deep=True).sum() / (1024**2)
        return f"Uso de memória estimado: **{_fmt_float(mem_total_mb)} MB** para {len(df)} linhas × {len(df.columns)} colunas."
    except Exception:
        return "Não foi possível estimar o uso de memória."

def _numeric_summary_line(df: pd.DataFrame, cols: List[str]) -> str:
    cols = [c for c in cols if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if not cols:
        return "Não há colunas numéricas adequadas."
    lines = []
    for c in cols:
        s = df[c].dropna()
        if s.empty:
            lines.append(f"- `{c}`: sem valores válidos.")
            continue
        parts = [
            f"min={_fmt_float(s.min())}",
            f"Q1={_fmt_float(s.quantile(0.25))}",
            f"mediana={_fmt_float(s.median())}",
            f"média={_fmt_float(s.mean())}",
            f"Q3={_fmt_float(s.quantile(0.75))}",
            f"máx={_fmt_float(s.max())}",
            f"na={df[c].isna().sum()}",
        ]
        lines.append(f"- `{c}`: " + ", ".join(parts))
    return "Resumo numérico por coluna:\n" + "\n".join(lines)

def _distribution_summary(df: pd.DataFrame, col: str) -> str:
    if col not in df.columns:
        return "Coluna não encontrada para distribuição."
    if pd.api.types.is_numeric_dtype(df[col]):
        s = df[col].dropna()
        if s.empty:
            return f"`{col}` sem valores válidos."
        return (
            f"Distribuição de `{col}` (numérica): "
            f"min={_fmt_float(s.min())}, Q1={_fmt_float(s.quantile(0.25))}, "
            f"mediana={_fmt_float(s.median())}, média={_fmt_float(s.mean())}, "
            f"Q3={_fmt_float(s.quantile(0.75))}, máx={_fmt_float(s.max())}, "
            f"na={df[col].isna().sum()}."
        )
    else:
        parts = _top_n_series_counts(df[col].dropna(), 5)
        total_uniq = df[col].nunique(dropna=True)
        return (
            f"Distribuição de `{col}` (categórica): {total_uniq} categorias, "
            f"top valores: " + (", ".join(parts) if parts else "—")
        )

def _frequencies_summary(df: pd.DataFrame, col: str) -> str:
    if col not in df.columns:
        return "Coluna não encontrada para frequências."
    if pd.api.types.is_numeric_dtype(df[col]) and df[col].nunique(dropna=True) > 40:
        return f"`{col}` parece numérica de alta cardinalidade; considere um histograma."
    parts = _top_n_series_counts(df[col].dropna(), 5)
    tot = df[col].nunique(dropna=True)
    return f"Frequências em `{col}`: {tot} valores distintos; top: " + (", ".join(parts) if parts else "—")

def _top_correlations_summary(df: pd.DataFrame, k: int = 3) -> str:
    nums = df.select_dtypes(include="number")
    if nums.shape[1] < 2:
        return "Menos de duas colunas numéricas para correlação."
    # usar Spearman (mais robusto a monotonia)
    corr = nums.corr(method="spearman").abs()
    tril = corr.where(~np.tril(np.ones_like(corr, dtype=bool)))
    pairs = (
        tril.stack()
        .sort_values(ascending=False)
        .head(k)
    )
    if pairs.empty:
        return "Não foram identificadas correlações relevantes."
    parts = [f"`{a}` × `{b}` (|ρ|={_fmt_float(v, 2)})" for (a, b), v in pairs.items()]
    return "Top correlações (valor absoluto): " + ", ".join(parts) + "."

def _crosstab_summary(df: pd.DataFrame, x: str, y: str) -> str:
    if x not in df.columns or y not in df.columns:
        return "Colunas não encontradas para crosstab."
    # normaliza por linha (índice)
    tab = pd.crosstab(df[x], df[y], normalize="index")
    # pega a classe dominante por linha e a média da dominância
    dominant = tab.idxmax(axis=1)
    strength = tab.max(axis=1).mean() if not tab.empty else np.nan
    top_rows = dominant.value_counts().head(3)
    parts = [f"`{cls}` ({cnt})" for cls, cnt in top_rows.items()]
    base = f"Crosstab `{x}` vs `{y}`: dominância média por linha ≈ {_fmt_float(strength if pd.notna(strength) else 0.0, 2)}."
    if parts:
        base += " Classes dominantes mais frequentes: " + ", ".join(parts) + "."
    return base

def build_deterministic_summary(df: pd.DataFrame, res: Dict[str, Any], question: str = "") -> str:
    """
    Gera um parágrafo curto e objetivo, dependente da intenção executada.
    Não usa LLM. Deriva apenas de df/res.
    """
    intent = (res or {}).get("intent") or ""
    # tentar inferências de colunas a partir do que já foi executado
    # para distribution/frequencies: recupera do título do gráfico/tabela, se houver
    try:
        if intent == "schema":
            return _dtype_overview(df)

        if intent == "memory_usage":
            return _memory_overview(df)

        if intent == "numeric_summary":
            cols = []
            for title, _ in (res.get("tables") or []):
                # “Resumo numérico” já tem as colunas; mas reconstruímos do df (seguro)
                pass
            # pega primeiras 5 numéricas só para relatar (o resultado já foi exibido em tabela)
            cols = df.select_dtypes(include="number").columns.tolist()[:5]
            return _numeric_summary_line(df, cols)

        if intent == "distribution":
            col = None
            for title, _ in (res.get("figs") or []):
                # títulos como “Histograma – <col>” ou “Frequências – <col>”
                if "–" in title:
                    maybe = title.split("–", 1)[1].strip()
                    col = maybe or col
            if not col:
                # fallback: 1ª col numérica ou categórica de baixa cardinalidade
                num = df.select_dtypes(include="number").columns.tolist()
                col = num[0] if num else df.columns[0]
            return _distribution_summary(df, col)

        if intent == "frequencies":
            col = None
            for title, _ in (res.get("figs") or []):
                if "–" in title:
                    maybe = title.split("–", 1)[1].strip()
                    col = maybe or col
            if not col:
                # fallback a uma categórica
                cats = df.select_dtypes(exclude="number").columns.tolist()
                col = cats[0] if cats else df.columns[0]
            return _frequencies_summary(df, col)

        if intent == "correlation":
            return _top_correlations_summary(df, k=3)

        if intent == "crosstab":
            # tentar recuperar x,y do título
            x = y = None
            for title, _ in (res.get("tables") or []):
                # “Crosstab – x vs y (por linha)”
                if "Crosstab" in title and "vs" in title:
                    mid = title.split("Crosstab", 1)[1]
                    if "–" in mid:
                        pair = mid.split("–", 1)[1].split("(por")[0].strip()
                        if "vs" in pair:
                            xs, ys = pair.split("vs", 1)
                            x, y = xs.strip(), ys.strip()
                            break
            if not (x and y):
                # fallback: pega duas categóricas
                cats = df.select_dtypes(exclude="number").columns.tolist()
                if len(cats) >= 2:
                    x, y = cats[0], cats[1]
                else:
                    return "Não foi possível construir um resumo para crosstab."
            return _crosstab_summary(df, x, y)

        if intent == "central_tendency":
            cols = df.select_dtypes(include="number").columns.tolist()[:5]
            return _numeric_summary_line(df, cols)

        if intent == "variability":
            cols = df.select_dtypes(include="number").columns.tolist()[:5]
            # reutiliza numeric_summary_line, pois contém std/IQR indiretamente (Q1/Q3)
            return _numeric_summary_line(df, cols)

        if intent == "insights":
            return "Resumo das conclusões geradas automaticamente foi exibido acima."

        if intent == "llm":
            # quando LLM (conteúdo) for acionada (se você mantiver esse fluxo)
            text = "\n".join([t for t in (res.get("text") or []) if t]).strip()
            return text if text else "Resposta gerada pela LLM foi exibida acima."

        # fallback
        return "Resumo automático: exibição do esquema do dataset e métricas básicas."
    except Exception:
        return "Não foi possível construir um resumo automático para esta resposta."
