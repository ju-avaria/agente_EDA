# utils/charts.py
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Iterable, Optional, List

DEFAULT_FIGSIZE = (7, 4)

sns.set_theme(context="notebook", style="whitegrid")


# ---------------- helpers ----------------
def _cols_exist(df: pd.DataFrame, cols: Iterable[str]) -> List[str]:
    """Devuelve solo las columnas que existen en df."""
    return [c for c in cols if c in df.columns]

def _dropna(df: pd.DataFrame, cols: Iterable[str]) -> pd.DataFrame:
    cols_ok = _cols_exist(df, cols)
    if not cols_ok:
        return df.iloc[0:0]  # vacío
    return df.dropna(subset=cols_ok)

def _maybe_sample(df: pd.DataFrame, max_points: Optional[int]) -> pd.DataFrame:
    if max_points is not None and max_points > 0 and len(df) > max_points:
        return df.sample(n=max_points, random_state=42)
    return df

def _ensure_numeric(df: pd.DataFrame, cols: Iterable[str]) -> List[str]:
    return [c for c in cols if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]

def _empty_fig(title: str = "Sem dados", figsize=None):
    fig, ax = plt.subplots(figsize=figsize or DEFAULT_FIGSIZE)
    ax.text(0.5, 0.5, title, ha="center", va="center")
    ax.axis("off")
    fig.tight_layout()
    return fig


# ---------------- básicos ----------------
def histogram(df: pd.DataFrame, col: str, bins: int = 30, kde: bool = True,figsize=None ):
    """Histograma (opcionalmente con KDE) para una columna numérica."""
    if col not in df.columns or not pd.api.types.is_numeric_dtype(df[col]):
        return _empty_fig(f"Não numérico ou não existe: {col}")
    data = df[col].dropna()
    if data.empty:
        return _empty_fig(f"Sem dados em {col}")
    fig, ax = plt.subplots(figsize=figsize or DEFAULT_FIGSIZE)
    sns.histplot(data, bins=bins, kde=kde, ax=ax)
    ax.set_title(f"Histograma – {col}")
    ax.set_xlabel(col)
    ax.set_ylabel("Frequência")
    fig.tight_layout()
    return fig


def bar_counts(df: pd.DataFrame, col: str, top_n: int = 20, normalize: bool = False, ascending: bool = False,figsize=None):
    """Gráfico de barras con las categorías más/menos frecuentes."""
    if col not in df.columns:
        return _empty_fig(f"A coluna não existe: {col}")
    s = df[col].dropna().astype("object")
    if s.empty:
        return _empty_fig(f"Sem dados em {col}")
    vc = s.value_counts(normalize=normalize)
    vc = vc.tail(top_n) if ascending else vc.head(top_n)
    # Convertir índices a str para evitar errores con tipos mixtos
    y_labels = vc.index.astype(str)
    fig, ax = plt.subplots(figsize=figsize or DEFAULT_FIGSIZE)
    sns.barplot(x=vc.values, y=y_labels, ax=ax, orient="h")
    ax.set_title(f"Frequências – {col} ({'%' if normalize else 'conteo'})")
    ax.set_xlabel("%" if normalize else "Conteo")
    ax.set_ylabel(col)
    fig.tight_layout()
    return fig


def boxplot(df: pd.DataFrame, col: str, by: Optional[str] = None, figsize=None):
    """Boxplot para una columna numérica; opcionalmente segmentado por una categórica."""
    if col not in df.columns or not pd.api.types.is_numeric_dtype(df[col]):
        return _empty_fig(f"Não numérico ou não existe: {col}")
    cols = [col] + ([by] if by else [])
    data = _dropna(df, cols)
    if data.empty:
        return _empty_fig("Sem dados")
    fig, ax = plt.subplots(figsize=figsize or DEFAULT_FIGSIZE)
    if by and by in data.columns:
        sns.boxplot(data=data, x=by, y=col, ax=ax)
        ax.set_title(f"Boxplot – {col} por {by}")
        ax.set_xlabel(by)
        ax.set_ylabel(col)
        ax.tick_params(axis="x", rotation=30)
    else:
        sns.boxplot(data=data[col], ax=ax, orient="h")
        ax.set_title(f"Boxplot – {col}")
        ax.set_xlabel(col)
    fig.tight_layout()
    return fig


def violinplot(df: pd.DataFrame, col: str, by: Optional[str] = None, figsize=None):
    """Violin plot similar al boxplot, útil para ver densidades por grupo."""
    if col not in df.columns or not pd.api.types.is_numeric_dtype(df[col]):
        return _empty_fig(f"Não numérico ou não existe: {col}")
    cols = [col] + ([by] if by else [])
    data = _dropna(df, cols)
    if data.empty:
        return _empty_fig("Sem dados")
    fig, ax = plt.subplots(figsize=figsize or DEFAULT_FIGSIZE)
    if by and by in data.columns:
        sns.violinplot(data=data, x=by, y=col, ax=ax, cut=0)
        ax.set_title(f"Violin – {col} por {by}")
        ax.set_xlabel(by)
        ax.set_ylabel(col)
        ax.tick_params(axis="x", rotation=30)
    else:
        sns.violinplot(data=data[col], ax=ax, orient="h", cut=0)
        ax.set_title(f"Violin – {col}")
        ax.set_xlabel(col)
    fig.tight_layout()
    return fig


def scatter(df: pd.DataFrame, x: str, y: str, hue: Optional[str] = None, max_points: Optional[int] = 5000, figsize=None):
    """Dispersión para dos numéricas; hue opcional; muestrea para datasets grandes."""
    for c in (x, y):
        if c not in df.columns or not pd.api.types.is_numeric_dtype(df[c]):
            return _empty_fig(f"Coluna não numérica ou não existe: {c}")
    cols = [x, y] + ([hue] if hue and hue in df.columns else [])
    data = _dropna(df, cols)
    data = _maybe_sample(data, max_points)
    if data.empty:
        return _empty_fig("Sem dados")
    fig, ax = plt.subplots(figsize=figsize or DEFAULT_FIGSIZE)
    sns.scatterplot(data=data, x=x, y=y, hue=hue if hue in data.columns else None, ax=ax, s=25, alpha=0.7)
    ax.set_title(f"Dispersão – {x} vs {y}")
    fig.tight_layout()
    return fig


def heatmap_corr(df: pd.DataFrame, cols: Optional[List[str]] = None, method: str = "pearson", annot: bool = False, figsize=None):
    """Matriz de correlación para columnas numéricas."""

    if cols is None:
        cols = df.select_dtypes(include="number").columns.tolist()
    cols = _ensure_numeric(df, cols)
    if len(cols) < 2:
        return _empty_fig("≥ 2 colunas numéricas necessárias")
    corr = df[cols].corr(method=method)
    # fig_w = max(6, 0.5 * len(cols) + 2)
    # fig_h = max(5, 0.5 * len(cols) + 2)
    fig, ax = plt.subplots(figsize=figsize or (max(6, 0.5*len(cols)+2), max(5, 0.5*len(cols)+2)))
    sns.heatmap(corr, ax=ax, cmap="coolwarm", center=0, annot=annot, fmt=".2f", square=False)
    ax.set_title(f"Correlação ({method})")
    fig.tight_layout()
    return fig


def line_time(df: pd.DataFrame, date_col: str, value_col: str, freq: Optional[str] = None, agg: str = "mean", figsize=None):
    """
    Serie temporal:
    - freq: 'D','W','M','Q','Y' para reamostrar.
    - agg: 'mean','sum','median', etc.
    """
    if date_col not in df.columns or value_col not in df.columns:
        return _empty_fig("Colunas não encontradas")
    if not pd.api.types.is_numeric_dtype(df[value_col]):
        return _empty_fig(f"'{value_col}' deve ser numérico")
    data = df[[date_col, value_col]].copy()
    data[date_col] = pd.to_datetime(data[date_col], errors="coerce")
    data = data.dropna(subset=[date_col, value_col]).sort_values(date_col)
    if data.empty:
        return _empty_fig("Sem dados de data/valor")
    if freq:
        try:
            data = data.set_index(date_col).resample(freq)[value_col].agg(agg).reset_index()
        except Exception:
            return _empty_fig("Frequência/agg inválidos")
    fig, ax = plt.subplots(figsize=figsize or DEFAULT_FIGSIZE)
    sns.lineplot(data=data, x=date_col, y=value_col, ax=ax)
    ax.set_title(f"Serie temporal – {value_col} por {date_col}{' ('+freq+' '+agg+')' if freq else ''}")
    ax.set_xlabel(date_col)
    ax.set_ylabel(value_col)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def pairplot(df: pd.DataFrame, cols: Optional[List[str]] = None, hue: Optional[str] = None, max_points: Optional[int] = 2000):
    """
    Pairplot para un subconjunto de columnas numéricas (muestra si es grande).
    Devuelve fig listo para st.pyplot.
    """
    if cols is None:
        cols = df.select_dtypes(include="number").columns.tolist()
    cols = _ensure_numeric(df, cols)[:6]  # limitar por defecto
    if len(cols) < 2:
        return _empty_fig("≥ 2 colunas numéricas necessárias")
    used = cols + ([hue] if hue and hue in df.columns else [])
    data = _dropna(df, used)
    data = _maybe_sample(data, max_points)
    if data.empty:
        return _empty_fig("Sem dados")
    g = sns.pairplot(data=data, vars=cols, hue=hue if hue in data.columns else None,
                     diag_kind="hist", plot_kws={"s": 20, "alpha": 0.7})
    g.fig.suptitle("Pairplot", y=1.02)
    return g.fig


def cluster_scatter(df: pd.DataFrame, x: str, y: str, labels, centroids: Optional[np.ndarray] = None):
    """
    Scatter coloreado por etiquetas de cluster; opcionalmente dibuja centroides.
    - labels puede ser pd.Series o array; se reindexa para alinear.
    - centroids: array shape (k, 2) opcional.
    """
    for c in (x, y):
        if c not in df.columns or not pd.api.types.is_numeric_dtype(df[c]):
            return _empty_fig(f"Coluna não numérica ou não existe: {c}")
    data = _dropna(df, [x, y]).copy()
    if data.empty:
        return _empty_fig("Sem dados")
    lab = pd.Series(labels, index=df.index).reindex(data.index)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.scatterplot(x=data[x], y=data[y], hue=lab.astype("category"), ax=ax, s=25, alpha=0.8, palette="tab10", legend=True)
    if centroids is not None:
        centroids = np.asarray(centroids)
        # Validar forma (k, 2)
        if centroids.ndim == 2 and centroids.shape[1] == 2:
            ax.scatter(centroids[:, 0], centroids[:, 1], marker="X", s=160, edgecolor="black")
    ax.set_title(f"Clusters – {x} vs {y}")
    fig.tight_layout()
    return fig


# def elbow_plot(df_metrics: pd.DataFrame):
#     """
#     df_metrics: DataFrame con columnas ['k','inertia'] (y opcional 'silhouette')
#     """
#     if df_metrics is None or df_metrics.empty or "k" not in df_metrics.columns or "inertia" not in df_metrics.columns:
#         return _empty_fig("Sin métricas para elbow")
#     fig, ax = plt.subplots(figsize=(6, 4))
#     ax.plot(df_metrics["k"], df_metrics["inertia"], marker="o")
#     ax.set_xlabel("k")
#     ax.set_ylabel("Inercia")
#     ax.set_title("Método del codo (Elbow)")
#     ax.grid(True, linestyle="--", alpha=0.4)
#     fig.tight_layout()
#     return fig

# --- Gráficos para Paso 6 ---

def heatmap_from_matrix(matrix_df: pd.DataFrame, title: str = "Matriz"):
    """
    Recibe un DataFrame cuadrado (p. ej., Cramér's V o correlación) y renderiza un heatmap.
    """
    if matrix_df is None or isinstance(matrix_df, dict) or matrix_df.empty:
        return _empty_fig("Sem dados para heatmap")
    fig_w = max(6, 0.5 * len(matrix_df.columns) + 2)
    fig_h = max(5, 0.5 * len(matrix_df.index) + 2)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    sns.heatmap(matrix_df, ax=ax, cmap="coolwarm", center=0 if (matrix_df.values.min() < 0) else None, annot=False, fmt=".2f")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def crosstab_heatmap(df: pd.DataFrame, x: str, y: str, normalize: str = "index", figsize=None):
    """
    Heatmap a partir de crosstab normalizado (por fila por defecto).
    """
    if x not in df.columns or y not in df.columns:
        return _empty_fig("Colunas não encontradas")
    tab = pd.crosstab(df[x], df[y], normalize=normalize)
    if tab.empty:
        return _empty_fig("Sem dados para crosstab")
    fig, ax = plt.subplots(figsize=(max(6, 0.5 * tab.shape[1] + 2), max(5, 0.5 * tab.shape[0] + 2)))
    sns.heatmap(tab, ax=ax, annot=True, fmt=".2f")
    ax.set_title(f"Crosstab – {x} vs {y} (norm={normalize})")
    ax.set_xlabel(y)
    ax.set_ylabel(x)
    fig.tight_layout()
    return fig