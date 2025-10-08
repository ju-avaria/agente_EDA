import streamlit as st
import pandas as pd

from utils.qa import answer_question, standard_questions
from utils.summaries import build_deterministic_summary
from utils.memory import (
    init_session_state, add_insight_with_meta,
    load_insights_persisted, summarize_insights,
    generate_conclusions_from_insights
)

# ------------------------ Configurações da página ------------------------
st.set_page_config(page_title="Agente EDA CSV", layout="wide")
st.title("Agente de Análise Exploratória de Dados")

# Inicializa memória (carrega insights persistidos para a sessão)
init_session_state(st)

# ------------------- Sidebar: leitura do CSV e opções -------------------
st.sidebar.header("▶️ Configurações de leitura do CSV")
sep = st.sidebar.selectbox("Separador", [",", ";", "\t", "Auto"], index=0)
encoding = st.sidebar.selectbox("Codificação", ["utf-8", "latin-1", "cp1252"], index=0)
na_values = st.sidebar.text_input(
    "Valores a serem considerados como NA (separados por vírgula)",
    "NA,NaN,null"
)
na_list = [v.strip() for v in na_values.split(",")] if na_values.strip() else None
uploaded_file = st.sidebar.file_uploader("📤 Faça upload de um arquivo CSV", type="csv")

st.sidebar.header("📐 Tamanho dos gráficos")
w_in = st.sidebar.number_input("Largo (pol.)", min_value=3.0, max_value=20.0, value=7.0, step=0.5)
h_in = st.sidebar.number_input("Alto (pol.)", min_value=2.0, max_value=15.0, value=4.0, step=0.5)
fig_size = (float(w_in), float(h_in))

# Status da LLM (informativo)
with st.sidebar:
    st.markdown("---")
    st.markdown("### 🔗 LLM / Status")
    st.markdown("- Papel: **Planner/Roteador** (decide intenção e colunas)")
    st.markdown("- Plataforma: **Hugging Face Inference API**")
    st.markdown("- Chave: `HF_API_KEY` via **secrets/ambiente**")

# ------------------------ Função de leitura do CSV ----------------------
def _read_csv(file, sep, encoding, na_list):
    if sep == "Auto":
        sample = file.read(2048).decode(encoding, errors="ignore")
        file.seek(0)
        if sample.count(";") > sample.count(",") and sample.count(";") > sample.count("\t"):
            sep = ";"
        elif sample.count("\t") > sample.count(","):
            sep = "\t"
        else:
            sep = ","
    return pd.read_csv(file, sep=sep, encoding=encoding, na_values=na_list)

# ------------------------------ Carregar DF -----------------------------
df = None
if uploaded_file:
    try:
        df = _read_csv(uploaded_file, sep, encoding, na_list)
        st.success(f"✅ Arquivo carregado com sucesso! {df.shape[0]} linhas × {df.shape[1]} colunas.")
    except Exception as e:
        st.error(f"❌ Erro ao ler o arquivo: {e}")

# Preview opcional
if isinstance(df, pd.DataFrame):
    with st.expander("👀 Visualização (opcional)"):
        n_prev = st.slider("Linhas para mostrar", 5, min(50, len(df)), 10)
        st.dataframe(df.head(n_prev), use_container_width=True)

# ------------------------------ Q&A -------------------------------------
st.header("💬 Perguntas")

# Tom das conclusões (mantido p/ compatibilidade futura; não afeta EDA)
st.sidebar.header("🗣️ Tom das conclusões")
tone = st.sidebar.radio("Selecione o tom", ["claro", "técnico"], index=0)
tone_key = "claro" if tone == "claro" else "tecnico"

if df is None or not isinstance(df, pd.DataFrame) or df.empty:
    st.info("Envie um arquivo CSV para começar.")
else:
    # --------- Sugestões com filtro (remove crosstab e conclusões automáticas) ---------
    st.caption("Sugestões rápidas (clique para usar)")
    forbidden = ["tabela cruzada", "conclusões automáticas"]
    all_suggs = standard_questions(df)
    suggs = [q for q in all_suggs if not any(f in q.lower() for f in forbidden)]

    cols = st.columns(min(4, len(suggs)))
    picked = st.session_state.get("qa_picked", "")

    for i, q in enumerate(suggs):
        if i % 4 == 0:
            cols = st.columns(min(4, len(suggs) - i))
        if cols[i % 4].button(q, key=f"qa_btn_{i}"):
            picked = q
    st.session_state["qa_picked"] = picked

    qtext = st.text_input(
        "Escreva sua pergunta",
        value=picked or "",
        placeholder="Ex.: Quais são os tipos de dados? Histograma de preço. Mostre a correlação entre variáveis...",
    )

    if st.button("Responder", type="primary"):
        res = answer_question(df, qtext, fig_size=fig_size)

        # Título (se houver)
        if res.get("title"):
            st.subheader(res["title"])

        # --- Mostrar papel e momento da LLM (planner) — ---
        meta = (res.get("meta") or {}).get("routing") or {}
        used = bool(meta.get("used", False))
        intent_llm = meta.get("intent_llm")
        cols_llm = meta.get("columns_llm") or []
        heuristic_intent = meta.get("heuristic_intent")

        with st.expander("🔎 Entenda o fluxo do agente (LLM como Planner)", expanded=True):
            st.markdown("""
                         **Papel da LLM:** _Planner/Roteador_.  
                        Ela interpreta a pergunta e sugere **intenção** e **colunas**; o cálculo é feito pelo agente.
                        """)
            status = "🟢 LLM acionada" if used else "⚪ LLM não acionada (heurística)"
            st.markdown(f"**Status:** {status}")
            if used:
                st.markdown(f"- **Intenção sugerida pela LLM:** `{intent_llm or '—'}`")
                if cols_llm:
                    st.markdown(f"- **Colunas sugeridas:** `{', '.join(map(str, cols_llm))}`")
                # Exibe JSON sem o campo de confiança
                st.json({"used": used, "intent_llm": intent_llm, "columns_llm": cols_llm})
            elif heuristic_intent:
                st.markdown(f"- **Intenção (heurística local):** `{heuristic_intent}`")

        # Erros / avisos
        if res.get("error"):
            st.error(res["error"])
        for w in res.get("warnings", []):
            st.warning(w)

        # Texto (EDA usa bullets; modo 'llm' mantém formatação livre se existir)
        if res.get("intent") == "llm":
            for line in res.get("text", []):
                if line:
                    st.markdown(line)
        else:
            for line in res.get("text", []):
                if line:
                    st.markdown(f"- {line}")

        # Tabelas
        for title, tbl in res.get("tables", []):
            st.subheader(title)
            st.dataframe(tbl, use_container_width=True)

        # Figuras
        for title, fig in res.get("figs", []):
            st.subheader(title)
            st.pyplot(fig)

        # -------------------- Resumo automático (determinístico) --------------------
        summary_text = build_deterministic_summary(df, res, qtext or "")
        st.subheader("📝 Resumo automático")
        st.markdown(summary_text)

        # -------------------- Salvar insight AUTOMATICAMENTE -------------------
        if res.get("text") or res.get("tables") or res.get("figs"):
            add_insight_with_meta(
                st,
                text=summary_text,                     # retrocompat
                tags=[res.get("intent", "qa")],
                dataset_info={
                    "name": getattr(uploaded_file, "name", "dataset.csv"),
                    "shape": f"{df.shape[0]}x{df.shape[1]}"
                },
                meta=res.get("meta"),                 # decisão do planner/LLM (sem exibir confiança no UI)
                question=qtext,                       # salva a PERGUNTA
                answer=summary_text                   # salva a RESPOSTA (resumo)
            )
            st.success("💾 Insight salvo automaticamente (pergunta + resposta).")

        # ---------------- Conclusões a partir do histórico (atualizadas) ------
        st.header("🧠 Conclusões a partir do histórico de insights")
        ins = load_insights_persisted()  # lê de memory/insights.json (inclui o que acabou de salvar)
        if not ins:
            st.info("Ainda não há insights salvos.")
        else:
            for line in generate_conclusions_from_insights(ins, max_items=6):
                st.markdown(line)

            # resumo agregado + últimos itens (opcional)
            with st.expander("Ver resumo agregado"):
                agg = summarize_insights(ins)
                c1, c2, c3 = st.columns(3)
                c1.metric("Total de insights", agg["count"])
                c2.metric("Tags distintas", len({t for t, _ in agg["top_tags"]}))
                c3.metric("Colunas distintas", len({c for c, _ in agg["top_columns"]}))
                st.markdown("**Top tags:** " + (", ".join(f"`{t}` ({n})" for t, n in agg["top_tags"]) or "—"))
                st.markdown("**Top colunas:** " + (", ".join(f"`{c}` ({n})" for c, n in agg["top_columns"]) or "—"))
                st.markdown("**Top datasets:** " + (", ".join(f"`{d}` ({n})" for d, n in agg["top_datasets"]) or "—"))

            with st.expander("Ver últimos insights"):
                import pandas as _pd
                df_ins = _pd.DataFrame(ins)
                # prioriza mostrar pergunta/resposta se existirem
                cols_show = [c for c in ["created_at", "question", "answer", "tags", "dataset"] if c in df_ins.columns]
                if not cols_show:
                    cols_show = [c for c in ["created_at", "text", "tags", "dataset"] if c in df_ins.columns]
                st.dataframe(df_ins[cols_show], use_container_width=True)
