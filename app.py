import streamlit as st
import pandas as pd

from utils.qa import answer_question, standard_questions
from utils.memory import  add_insight

st.set_page_config(page_title="Agente EDA CSV", layout="wide")
st.title("Agente de Análise Exploratória de Dados")

# --- Sidebar: carga del CSV + opciones de lectura
st.sidebar.header("▶️ Configurações de leitura do CSV")
sep = st.sidebar.selectbox("Separador", [",", ";", "\t", "Auto"], index=0)
encoding = st.sidebar.selectbox("Codificação", ["utf-8", "latin-1", "cp1252"], index=0)
na_values = st.sidebar.text_input("Valores a serem considerados como NA (separados por vírgula)", "NA,NaN,null")
na_list = [v.strip() for v in na_values.split(",")] if na_values.strip() else None
uploaded_file = st.sidebar.file_uploader("📤 Faça upload de um arquivo CSV", type="csv")

# --- Sidebar: tamaño de gráficos
st.sidebar.header("📐 Tamanho dos gráficos")
w_in = st.sidebar.number_input("Largo (pulgadas)", min_value=3.0, max_value=20.0, value=7.0, step=0.5)
h_in = st.sidebar.number_input("Alto (pulgadas)", min_value=2.0, max_value=15.0, value=4.0, step=0.5)
fig_size = (float(w_in), float(h_in))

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

df = None
if uploaded_file:
    try:
        df = _read_csv(uploaded_file, sep, encoding, na_list)
        st.success(f"✅ Arquivo carregado com sucesso! {df.shape[0]} linhas x {df.shape[1]} colunas.")
    except Exception as e:
        st.error(f"❌ Erro ao ler o arquivo: {e}")

# --- Opcional: vista previa en un expander (no mostrar todo por defecto)
if isinstance(df, pd.DataFrame):
    with st.expander("👀 Visualização (opcional)"):
        n_prev = st.slider("Linhas para mostrar", 5, min(50, len(df)), 10)
        st.dataframe(df.head(n_prev), use_container_width=True)

# --- Paso 7: Q&A (solo se muestra al preguntar)
st.header("💬 Perguntas")

# Tom das conclusões (apenas PT)
st.sidebar.header("🗣️ Tom das conclusões")
tone = st.sidebar.radio("Selecione o tom", ["claro", "técnico"], index=0)
tone_key = "claro" if tone == "claro" else "tecnico"

if df is None or not isinstance(df, pd.DataFrame) or df.empty:
    st.info("Envie um arquivo CSV para começar.")
else:
    st.caption("Sugestões rápidas (clique para usar)")
    suggs = standard_questions(df)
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
        placeholder="Ex.: Quais são os tipos de dados? Histograma de preço. Tabela cruzada cidade vs segmento...",
    )

    if st.button("Responder", type="primary"):
        # passe o tamanho (fig_size) como já configurado, e o tom PT
        res = answer_question(df, qtext, fig_size=fig_size)

        if res.get("error"):
            st.error(res["error"])
        for w in res.get("warnings", []):
            st.warning(w)

        for line in res.get("text", []):
            st.markdown(f"- {line}")

        for title, tbl in res.get("tables", []):
            st.subheader(title)
            st.dataframe(tbl, use_container_width=True)

        for title, fig in res.get("figs", []):
            st.subheader(title)
            st.pyplot(fig)

        # Guardar insight opcional
        if (res.get("text") or res.get("tables")) and st.checkbox("Salve esta resposta como insight"):
            add_insight(
                st,
                (qtext or f"Resposta ({res.get('intent','qa')})"),
                tags=[res.get("intent","qa")],
                dataset_info={"name": getattr(uploaded_file, "name", "dataset.csv"), "shape": f"{df.shape[0]}x{df.shape[1]}"},
            )
            st.success("Insight salvo.")
