# --- Conclusões em Português ---

from typing import List, Optional
import numpy as np
import pandas as pd
from utils.eda import (
    infer_types, numeric_summary, categorical_summary,
    top_correlations, cramers_v_matrix, eta_squared_anova
)


def _fmt(x, nd=2):
    try:
        if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
            return "NA"
        return f"{x:.{nd}f}"
    except Exception:
        return str(x)

def _pct(x, nd=1):
    try:
        if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
            return "NA"
        return f"{x:.{nd}f}%"
    except Exception:
        return "NA"

def _forca_correl(abs_r: float) -> str:
    if abs_r >= 0.8: return "muito forte"
    if abs_r >= 0.6: return "forte"
    if abs_r >= 0.4: return "moderada"
    if abs_r >= 0.2: return "fraca"
    return "muito fraca"

def _magnitude_eta2(eta2: float) -> str:
    if eta2 >= 0.14: return "grande"
    if eta2 >= 0.06: return "média"
    if eta2 >= 0.01: return "pequena"
    return "muito pequena"

def _cv_label(cv: float) -> str:
    if cv >= 1.0:   return "variação alta"
    if cv >= 0.5:   return "variação moderada"
    return "variação baixa"

def _skew_label(skew: float) -> Optional[str]:
    if np.isnan(skew): return None
    if skew >= 1.0:
        return "cauda à direita (valores altos pouco frequentes)"
    if skew <= -1.0:
        return "cauda à esquerda (valores baixos pouco frequentes)"
    return None

def generate_auto_insights_pt(
    df: Optional[pd.DataFrame],
    tone: str = "claro",  # "claro" | "tecnico"
    max_items: int = 8
) -> List[str]:
    """
    Conclusões em português, evitando jargão em 'claro' e adicionando termos no modo 'tecnico'.
    """
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return ["Ainda não foi enviado um arquivo."]

    insights: List[str] = []
    roles = infer_types(df)
    n_rows, n_cols = df.shape

    # 1) Tamanho e tipos
    insights.append(
        f"Seu arquivo tem **{n_rows} linhas** e **{n_cols} colunas** "
        f"({len(roles['numerical'])} numéricas, {len(roles['categorical'])} categóricas, "
        f"{len(roles['datetime'])} de data/tempo, {len(roles['boolean'])} booleanas)."
    )

    # 2) Faltantes
    nulls_pct = (df.isna().sum() / len(df) * 100).sort_values(ascending=False)
    top_nulls = [(c, p) for c, p in nulls_pct.head(3).items() if p > 0]
    if top_nulls:
        itens = ", ".join([f"**{c}** ({_pct(p)})" for c, p in top_nulls])
        insights.append(f"Colunas com mais valores vazios: {itens}. Considere imputar ou excluir conforme o caso.")

    # 3) Numéricas: assimetria e variação
    num_tbl = numeric_summary(df)
    if not num_tbl.empty:
        skewed = num_tbl.loc[num_tbl["asimetria"].abs() >= 1.0, ["columna","asimetria"]]
        if not skewed.empty:
            itens = []
            for r in skewed.itertuples():
                detalhe = _skew_label(float(r.asimetria))
                rot = f"**{r.columna}**"
                if tone == "tecnico":
                    rot += f" [skew={_fmt(float(r.asimetria))}]"
                if detalhe:
                    rot += f" — {detalhe}"
                itens.append(rot)
            insights.append(f"Distribuições muito assimétricas: {', '.join(itens)}.")

        if "cv" in num_tbl.columns:
            cvs = num_tbl.loc[num_tbl["cv"].notna(), ["columna","cv"]].sort_values("cv", ascending=False).head(5)
            if not cvs.empty:
                itens = [f"**{r.columna}** ({_cv_label(float(r.cv))}{(f', CV={_fmt(float(r.cv))}' if tone=='tecnico' else '')})"
                         for r in cvs.itertuples()]
                insights.append(f"Colunas com variação alta: {', '.join(itens)}.")

    # 4) Categóricas: dominância
    cats = roles["categorical"]
    if cats:
        cat_freqs = categorical_summary(df, cols=cats, top_n=1)
        doms = []
        for c, t in cat_freqs.items():
            top = t[t["tipo"]=="top"].head(1)
            if not top.empty:
                val = str(top.iloc[0][c]); freq = float(top.iloc[0]["frecuencia"])
                doms.append((c, val, freq))
        doms = sorted(doms, key=lambda z: z[2], reverse=True)[:3]
        if doms:
            itens = [f"**{c}** → '{v}' ({_fmt(f)})" for c, v, f in doms]
            insights.append(f"Categorias dominantes: {', '.join(itens)}.")

    # 5) Num–num (Spearman)
    pares = top_correlations(df, method="spearman", k=3, min_abs=0.3, max_cols=40)
    if isinstance(pares, pd.DataFrame) and not pares.empty and "r" in pares.columns:
        itens = []
        for r in pares.itertuples():
            label = f"**{r.var1}–{r.var2}** ({_forca_correl(abs(float(r.r)))}"
            if tone == "tecnico":
                label += f", |ρ|={_fmt(abs(float(r.r)))}"
            label += ")"
            itens.append(label)
        insights.append(f"Relações mais fortes entre variáveis (Spearman): {', '.join(itens)}.")

    # 6) Cat–cat (Cramér’s V)
    cv = cramers_v_matrix(df, max_cat_uniques=40)
    if isinstance(cv, pd.DataFrame) and cv.size > 0:
        vals = []
        for i, a in enumerate(cv.index):
            for j, b in enumerate(cv.columns):
                if j <= i: continue
                val = float(cv.loc[a, b])
                if not np.isnan(val):
                    vals.append((a, b, val))
        vals = sorted(vals, key=lambda z: abs(z[2]), reverse=True)[:2]
        if vals and abs(vals[0][2]) >= 0.2:
            itens = []
            for a,b,v in vals:
                label = f"**{a}–{b}** ({_forca_correl(abs(v))}"
                if tone == "tecnico":
                    label += f", V={_fmt(v)}"
                label += ")"
                itens.append(label)
            insights.append(f"Associações entre categorias (V de Cramér): {', '.join(itens)}.")

    # 7) Num ~ cat (η²)
    eta_tbl = eta_squared_anova(df, max_cat_uniques=30)
    if isinstance(eta_tbl, pd.DataFrame) and not eta_tbl.empty and "eta2" in eta_tbl.columns:
        top_eta = eta_tbl.sort_values("eta2", ascending=False).head(2)
        itens = []
        for r in top_eta.itertuples():
            eta2 = float(r.eta2)
            itens.append(
                f"**{r.categorica} → {r.numerica}** "
                f"(explica ~{_pct(eta2*100 if eta2 <= 1 else eta2, 1)}, {_magnitude_eta2(eta2)}"
                f"{(f', η²={_fmt(eta2)}' if tone=='tecnico' else '')})"
            )
        if itens:
            insights.append(f"Diferenças entre grupos: {', '.join(itens)}.")

    if len(insights) > max_items:
        insights = insights[:max_items]
    return insights
