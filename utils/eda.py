from __future__ import annotations

import pandas as pd
from pandas.api.types import (
    is_numeric_dtype, is_datetime64_any_dtype, is_bool_dtype
)
import numpy as np
from typing import Iterable, Optional, Dict, List, Tuple
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA


# ----------------------------------------------------------------------
# 1) Inferencia de tipos / esquema
# ----------------------------------------------------------------------
def infer_types(df: pd.DataFrame) -> Dict[str, List[str]]:
    """
    Separa columnas por rol: numéricas, categóricas/texto, fecha/hora, booleanas.
    """
    numerical, categorical, datetime_cols, boolean = [], [], [], []
    for c in df.columns:
        s = df[c]
        if is_bool_dtype(s):
            boolean.append(c)
        elif is_datetime64_any_dtype(s):
            datetime_cols.append(c)
        elif is_numeric_dtype(s):
            numerical.append(c)
        else:
            categorical.append(c)
    return {
        "numerical": numerical,
        "categorical": categorical,
        "datetime": datetime_cols,
        "boolean": boolean,
    }


def schema_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tabla con dtype de pandas, rol inferido, nulos/no nulos y cardinalidad.
    """
    roles = infer_types(df)
    def _role(c: str) -> str:
        if c in roles["boolean"]: return "booleano"
        if c in roles["datetime"]: return "data/hora"
        if c in roles["numerical"]: return "numérico"
        return "categórico/texto"

    return pd.DataFrame({
        "coluna": df.columns,
        "type": df.dtypes.astype(str).values,
        "rol_inferido": [ _role(c) for c in df.columns ],
        "no_nulos": df.notna().sum().values,
        "nulos": df.isna().sum().values,
        "porc_nulos": (df.isna().sum() / len(df) * 100).round(2).values,
        "unicos": df.nunique(dropna=True).values,
    })


# ----------------------------------------------------------------------
# 2) Estadísticas descriptivas: rango, tendencia central, variabilidad
# ----------------------------------------------------------------------
def numeric_summary(
    df: pd.DataFrame,
    cols: Optional[Iterable[str]] = None,
    percentiles: Iterable[float] = (0.05, 0.25, 0.5, 0.75, 0.95),
    dropna: bool = True,
) -> pd.DataFrame:
    """
    Devuelve una tabla con estadísticas por columna numérica:
    count, nulos, min, max, rango, media, mediana, std, var, Q1, Q3, IQR, asimetría, curtosis, CV.
    """
    if cols is None:
        cols = df.select_dtypes(include="number").columns
    cols = [c for c in cols if c in df.columns]
    if not cols:
        return pd.DataFrame(columns=[
            "coluna","count","nulos","min","Q05","Q25","Q50","Q75","Q95","max",
            "rango","media","mediana","std","var","IQR","asimetria","curtosis","cv"
        ])

    out_rows = []
    for c in cols:
        s = df[c]
        if dropna:
            s = s.dropna()
        if s.empty:
            out_rows.append({
                "coluna": c, "count": 0, "nulos": df[c].isna().sum(),
                "min": np.nan, "Q05": np.nan, "Q25": np.nan, "Q50": np.nan,
                "Q75": np.nan, "Q95": np.nan, "max": np.nan, "rango": np.nan,
                "media": np.nan, "mediana": np.nan, "std": np.nan, "var": np.nan,
                "IQR": np.nan, "asimetria": np.nan, "curtosis": np.nan, "cv": np.nan
            })
            continue

        q = s.quantile(percentiles)
        q05 = q.get(0.05, np.nan)
        q25 = q.get(0.25, np.nan)
        q50 = q.get(0.50, np.nan)
        q75 = q.get(0.75, np.nan)
        q95 = q.get(0.95, np.nan)

        std = s.std(ddof=1)
        mean = s.mean()
        cv = (std / mean) if pd.notna(std) and mean not in (0, np.nan) else np.nan

        out_rows.append({
            "coluna": c,
            "count": int(s.shape[0]),
            "nulos": int(df[c].isna().sum()),
            "min": s.min(),
            "Q05": q05, "Q25": q25, "Q50": q50, "Q75": q75, "Q95": q95,
            "max": s.max(),
            "rango": s.max() - s.min(),
            "media": mean,
            "mediana": s.median(),
            "std": std,
            "var": s.var(ddof=1),
            "IQR": (q75 - q25) if pd.notna(q75) and pd.notna(q25) else np.nan,
            "asimetria": s.skew(),
            "curtosis": s.kurt(),
            "cv": cv,
        })

    df_out = pd.DataFrame(out_rows)
    # Orden amigable de columnas
    order = [
        "coluna","count","nulos","min","Q05","Q25","Q50","Q75","Q95","max",
        "rango","media","mediana","std","var","IQR","asimetria","curtosis","cv"
    ]
    return df_out[order]


def categorical_summary(
    df: pd.DataFrame,
    cols: Optional[Iterable[str]] = None,
    top_n: int = 10,
) -> Dict[str, pd.DataFrame]:
    """
    Para columnas categóricas/texto:
    - Frecuencias TOP N
    - Frecuencias BOTTOM N (los menos frecuentes, excluyendo nulos)
    Devuelve un dict {columna: df_frecuencias}
    """
    if cols is None:
        # todo lo no numérico ni datetime ni booleano lo tratamos como categórico/texto
        roles = infer_types(df)
        cols = roles["categorical"]

    result: Dict[str, pd.DataFrame] = {}
    for c in cols:
        s = df[c].astype("object")
        vc = s.value_counts(dropna=True)
        top = vc.head(top_n).rename_axis(c).reset_index(name="frecuencia")
        bottom = vc.tail(top_n).rename_axis(c).reset_index(name="frecuencia")
        result[c] = pd.concat(
            [
                top.assign(tipo="top"),
                bottom.assign(tipo="bottom")
            ],
            ignore_index=True
        )
    return result


def central_tendency(
    df: pd.DataFrame,
    cols: Optional[Iterable[str]] = None
) -> pd.DataFrame:
    """
    Resumen de tendencia central para columnas numéricas: media, mediana y moda (primera).
    """
    if cols is None:
        cols = df.select_dtypes(include="number").columns

    rows = []
    for c in cols:
        s = df[c].dropna()
        if s.empty:
            rows.append({"coluna": c, "media": np.nan, "mediana": np.nan, "moda": np.nan})
            continue

        # pandas.Series.mode() puede devolver varias; nos quedamos con la primera
        mode_vals = s.mode(dropna=True)
        moda = mode_vals.iloc[0] if not mode_vals.empty else np.nan

        rows.append({
            "coluna": c,
            "media": s.mean(),
            "mediana": s.median(),
            "moda": moda
        })
    return pd.DataFrame(rows, columns=["coluna", "media", "mediana", "moda"])


def variability(
    df: pd.DataFrame,
    cols: Optional[Iterable[str]] = None
) -> pd.DataFrame:
    """
    Variabilidad: desviación estándar, varianza, rango, IQR y coeficiente de variación.
    """
    if cols is None:
        cols = df.select_dtypes(include="number").columns

    rows = []
    for c in cols:
        s = df[c].dropna()
        if s.empty:
            rows.append({"coluna": c, "std": np.nan, "var": np.nan, "rango": np.nan, "IQR": np.nan, "cv": np.nan})
            continue
        q25, q75 = s.quantile(0.25), s.quantile(0.75)
        std = s.std(ddof=1)
        mean = s.mean()
        cv = (std / mean) if pd.notna(std) and mean not in (0, np.nan) else np.nan
        rows.append({
            "coluna": c,
            "std": std,
            "var": s.var(ddof=1),
            "rango": s.max() - s.min(),
            "IQR": q75 - q25,
            "cv": cv
        })
    return pd.DataFrame(rows, columns=["coluna", "std", "var", "rango", "IQR", "cv"])


# ----------------------------------------------------------------------
# 3) Memoria
# ----------------------------------------------------------------------
def memory_report(df: pd.DataFrame) -> Tuple[float, pd.DataFrame]:
    """
    (total_MB, tabla_por_columna)
    """
    mem_raw = df.memory_usage(index=False, deep=True)
    total_mb = float(mem_raw.sum() / (1024 ** 2))
    mem_df = mem_raw.to_frame("bytes").reset_index().rename(columns={"index": "columna"})
    mem_df["MB"] = (mem_df["bytes"] / (1024 ** 2)).round(3)
    return total_mb, mem_df


# ----------------------------------------------------------------------
# 4) Paquetes de conveniencia para mostrar todo de golpe
# ----------------------------------------------------------------------
def describe_dataset(df: pd.DataFrame, top_n_categ: int = 10) -> Dict[str, object]:
    """
    Devuelve un paquete con:
      - schema (tabla)
      - numeric_summary (tabla)
      - central_tendency (tabla)
      - variability (tabla)
      - categorical_freqs (dict[columna -> df frecuencias])
      - memory (total_mb, df_mem)
    Útil para alimentar pestañas en Streamlit.
    """
    schema = schema_table(df)
    num_sum = numeric_summary(df)
    center = central_tendency(df)
    var = variability(df)
    cat = categorical_summary(df, top_n=top_n_categ)
    total_mb, mem = memory_report(df)
    return {
        "schema": schema,
        "numeric_summary": num_sum,
        "central_tendency": center,
        "variability": var,
        "categorical_freqs": cat,
        "memory_total_mb": total_mb,
        "memory_table": mem,
    }

# #

# ------------------ Correlaciones (numérico–numérico) ------------------
def corr_matrices(
    df: pd.DataFrame,
    methods: Iterable[str] = ("pearson", "spearman"),
    max_cols: int = 50
) -> Dict[str, pd.DataFrame] | Dict[str, str]:
    """
    Devuelve dict {método: DataFrame de correlación} para columnas numéricas.
    Limita a las primeras max_cols numéricas para mantener legibilidad.
    Si no hay >=2 numéricas devuelve {"mensaje": "..."}.
    """
    num_cols = df.select_dtypes(include="number").columns.tolist()
    if len(num_cols) < 2:
        return {"mensagem": "≥ 2 colunas numéricas necessárias para calcular correlações."}
    num_cols = num_cols[:max_cols]
    out: Dict[str, pd.DataFrame] = {}
    for m in methods:
        try:
            out[m] = df[num_cols].corr(method=m)
        except Exception:
            # método no soportado o error de cálculo
            continue
    if not out:
        return {"mensagem": "Não foi possível calcular correlações com os métodos solicitados."}
    return out


def top_correlations(
    df: pd.DataFrame,
    method: str = "pearson",
    k: int = 20,
    min_abs: float = 0.0,
    max_cols: int = 50
) -> pd.DataFrame:
    """
    Ranking de pares (numéricos) por |r| descendente.
    """
    num_cols = df.select_dtypes(include="number").columns.tolist()
    if len(num_cols) < 2:
        return pd.DataFrame({"mensagem": ["≥ 2 colunas numéricas necessárias."]})
    num_cols = num_cols[:max_cols]
    corr = df[num_cols].corr(method=method)
    # tomar solo triángulo inferior sin diagonal
    mask = np.tril(np.ones_like(corr, dtype=bool), k=-1)
    pairs = corr.where(mask).stack().reset_index()
    pairs.columns = ["var1", "var2", "r"]
    pairs["abs_r"] = pairs["r"].abs()
    if min_abs > 0:
        pairs = pairs[pairs["abs_r"] >= min_abs]
    return pairs.sort_values("abs_r", ascending=False).head(k).reset_index(drop=True)


# ------------------ Categórico–categórico (Cramér’s V) ------------------
def _cramers_v_from_crosstab(tab: pd.DataFrame) -> float:
    """
    Cramér's V simple (sin corrección), robusto a ceros.
    """
    if tab.empty:
        return np.nan
    n = tab.values.sum()
    if n == 0:
        return np.nan
    row_sum = tab.sum(axis=1).values[:, None]
    col_sum = tab.sum(axis=0).values[None, :]
    expected = (row_sum @ col_sum) / n
    # evitar divisiones por cero
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2 = np.where(expected > 0, (tab.values - expected) ** 2 / expected, 0.0).sum()
    r, k = tab.shape
    denom = n * max(1, min(r - 1, k - 1))
    v = np.sqrt(chi2 / denom) if denom > 0 else np.nan
    return float(v)


def cramers_v_matrix(
    df: pd.DataFrame,
    max_cat_uniques: int = 50,
    include_na: bool = False
) -> pd.DataFrame | Dict[str, str]:
    """
    Matriz de Cramér’s V para columnas categóricas (o texto) de baja cardinalidad.
    Si no hay ≥2 categóricas válidas, devuelve {"mensaje": "..."}.
    """
    # candidatas: no numéricas o numéricas con baja cardinalidad
    cats = df.select_dtypes(exclude="number").columns.tolist()
    for c in df.select_dtypes(include="number").columns.tolist():
        if df[c].nunique(dropna=True) <= max_cat_uniques:
            cats.append(c)
    # filtrar por cardinalidad
    cats = [c for c in cats if df[c].nunique(dropna=True) <= max_cat_uniques]
    # quitar duplicados preservando orden
    seen = set(); cats = [c for c in cats if not (c in seen or seen.add(c))]
    if len(cats) < 2:
        return {"mensagem": "≥ 2 colunas categóricas/de baixa cardinalidade necessárias para Cramér’s V."}

    m = pd.DataFrame(np.eye(len(cats)), index=cats, columns=cats, dtype=float)
    for i, ci in enumerate(cats):
        for j, cj in enumerate(cats):
            if j <= i:
                continue
            tab = pd.crosstab(df[ci], df[cj], dropna=not include_na)
            v = _cramers_v_from_crosstab(tab)
            m.loc[ci, cj] = v
            m.loc[cj, ci] = v
    return m


# ------------------ Numérico–categórico (η² tipo ANOVA) ------------------
def eta_squared_anova(
    df: pd.DataFrame,
    num_cols: Optional[Iterable[str]] = None,
    cat_cols: Optional[Iterable[str]] = None,
    max_cat_uniques: int = 30,
    min_groups: int = 2
) -> pd.DataFrame:
    """
    Para cada par (numérico, categórico baja cardinalidad) calcula η² = SSB/SST.
    Devuelve tabla con magnitud (small/medium/large) según umbrales comunes.
    """
    if num_cols is None:
        num_cols = df.select_dtypes(include="number").columns.tolist()
    if cat_cols is None:
        # no numéricas + numéricas discretas de baja cardinalidad
        cat_cols = df.select_dtypes(exclude="number").columns.tolist()
        for c in df.select_dtypes(include="number").columns:
            if df[c].nunique(dropna=True) <= max_cat_uniques:
                cat_cols.append(c)

    num_cols = [c for c in num_cols if c in df.columns]
    cat_cols = [c for c in cat_cols if c in df.columns and df[c].nunique(dropna=True) <= max_cat_uniques]

    if not num_cols or not cat_cols:
        return pd.DataFrame({"mensagem": ["Colunas numéricas/categóricas insuficientes para η²."]})

    rows = []
    for y in num_cols:
        s = df[y].dropna()
        if s.empty or s.var(ddof=1) == 0:
            continue
        y_mean = s.mean()
        SST = ((s - y_mean) ** 2).sum()
        for gcol in cat_cols:
            # agrupar por categoría (dropna por consistencia)
            data = df[[y, gcol]].dropna()
            if data.empty:
                continue
            groups = data.groupby(gcol)[y]
            k = groups.ngroups
            if k < min_groups:
                continue
            # SSB: sum(n_g * (mean_g - mean)^2)
            means = groups.mean()
            sizes = groups.size()
            SSB = ((sizes * (means - y_mean) ** 2)).sum()
            eta2 = float(SSB / SST) if SST > 0 else np.nan
            if np.isnan(eta2):
                continue
            # magnitud (reglas orientativas para η² de Cohen)
            if eta2 >= 0.14:
                mag = "grande"
            elif eta2 >= 0.06:
                mag = "media"
            elif eta2 >= 0.01:
                mag = "pequeña"
            else:
                mag = "muy pequeña"
            rows.append({
                "numerica": y,
                "categorica": gcol,
                "grupos": int(k),
                "eta2": eta2,
                "magnitud": mag
            })
    if not rows:
        return pd.DataFrame({"mensagem": ["Não foi possível calcular η² com as colunas disponíveis."]})
    out = pd.DataFrame(rows).sort_values("eta2", ascending=False).reset_index(drop=True)
    return out


# ------------------ Tablas cruzadas (para conteos y % ) ------------------
def cross_tab(
    df: pd.DataFrame,
    x: str,
    y: str,
    normalize: Optional[str] = None,
    dropna: bool = True
    ) -> pd.DataFrame | Dict[str, str]:
    """
    Tabla cruzada entre dos columnas categóricas.
    normalize: None | 'index' | 'columns' | 'all'
    """
    if x not in df.columns or y not in df.columns:
        return {"mensagem": "Colunas não encontradas para crosstab."}
    tab = pd.crosstab(df[x], df[y], dropna=dropna, normalize=normalize)
    return tab





























# import pandas as pd

# class EDAAgent:
#     def __init__(self,
#                  csv_path,
#                  sep=",",
#                  encoding="utf-8",  
#                  na_values=None,
#                  tratar_como_categorico = None
#                   ):
#         self.df = pd.read_csv(csv_path, sep=sep, encoding=encoding, na_values=na_values)
#         self.tratar_como_categorico = set(tratar_como_categorico or [])

#         for col in self.tratar_como_categorico:
#             if col in self.df.columns:
#                 self.df[col] = self.df[col].astype('category')

    
#     def tipo_dados(self):
#         tipos = self.df.dtypes.apply(lambda x: x.name).to_dict()
#         return tipos
    

#     def count_class(self):
        
#         count = self.df["Class"].value_counts().to_dict()
#         return {
#             "Sem Fraudes": count.get(0, 0),
#             "Com Fraudes": count.get(1, 0)
#         }
    
#     def intervalos(self) -> pd.DataFrame:
#         """
#         Devuelve min, max y rango (max - min) para columnas numéricas.
#         """
#         num = self._cols_numericas()
#         if not num:
#             return pd.DataFrame(columns=["columna", "min", "max", "rango"])

#         df_stats = self.df[num].agg(["min", "max"]).T
#         df_stats["rango"] = df_stats["max"] - df_stats["min"]
#         df_stats.insert(0, "columna", df_stats.index)
#         return df_stats.reset_index(drop=True)
    
#     def _cols_numericas(self):
#         tipos = self.df.dtypes
#         num = tipos[(tipos == "int64") | (tipos == "float64")].index.tolist()
#         return num
    

#     def medidas_tendencia_central(df: pd.DataFrame) -> pd.DataFrame:
#         """
#         Retorna um DataFrame com média e mediana
#         para todas as colunas numéricas do DataFrame.
#         """
#         # Seleciona apenas colunas numéricas
#         num_cols = df.select_dtypes(include=["number"]).columns

#         if len(num_cols) == 0:
#             return pd.DataFrame(columns=["coluna", "media", "mediana"])

#         # Calcula média e mediana
#         resultado = pd.DataFrame({
#             "coluna": num_cols,
#             "media": df[num_cols].mean().values,
#             "mediana": df[num_cols].median().values
#         })

#         return resultado
    
#     def variabilidade(df: pd.DataFrame) -> pd.DataFrame:
#         """
#         Retorna um DataFrame com desvio padrão e variância
#         para todas as colunas numéricas do DataFrame.
#         """
#         # Seleciona apenas colunas numéricas
#         num_cols = df.select_dtypes(include=["number"]).columns

#         if len(num_cols) == 0:
#             return pd.DataFrame(columns=["coluna", "desvio_padrao", "variancia"])

#         resultado = pd.DataFrame({
#             "coluna": num_cols,
#             "desvio_padrao": df[num_cols].std(ddof=1).values,  # ddof=1 → amostral
#             "variancia": df[num_cols].var(ddof=1).values
#         })

#         return resultado