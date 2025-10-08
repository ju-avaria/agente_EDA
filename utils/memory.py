# utils/memory.py
from __future__ import annotations
import os, json, uuid, datetime as dt
from typing import List, Dict, Optional
from collections import Counter
from datetime import datetime

INSIGHTS_KEY = "insights"
DEFAULT_DIR = "memory"
DEFAULT_PATH = os.path.join(DEFAULT_DIR, "insights.json")

def _now_iso() -> str:
    return dt.datetime.utcnow().replace(microsecond=0).isoformat() + "Z"

def _ensure_dir(path: str = DEFAULT_PATH):
    d = os.path.dirname(path)
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)

def _load_file(path: str = DEFAULT_PATH) -> List[Dict]:
    try:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, list) else []
    except Exception:
        pass
    return []

def _save_file(items: List[Dict], path: str = DEFAULT_PATH) -> None:
    _ensure_dir(path)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(items, f, ensure_ascii=False, indent=2)
    except Exception:
        # evitar romper a app se o FS não permite escrever
        pass

# ------------------------- Sessão / Estado -------------------------

def init_session_state(st) -> None:
    """Garante st.session_state[INSIGHTS_KEY] e sincroniza do disco se estiver vazio."""
    if INSIGHTS_KEY not in st.session_state:
        st.session_state[INSIGHTS_KEY] = []
        persisted = _load_file()
        if persisted:
            st.session_state[INSIGHTS_KEY].extend(persisted)

def list_insights(st, filter_tags: Optional[List[str]] = None) -> List[Dict]:
    """Lista os insights da sessão (carregados e futuros), com filtro opcional por tags."""
    items = st.session_state.get(INSIGHTS_KEY, [])
    if filter_tags:
        ft = set(t.strip().lower() for t in filter_tags)
        return [x for x in items if set([t.lower() for t in x.get("tags", [])]) & ft]
    return items

def clear_insights(st) -> None:
    st.session_state[INSIGHTS_KEY] = []
    _save_file([])

# --------------------- CRUD de insights (com Q/A) ---------------------

def add_insight(
    st,
    text: Optional[str] = None,
    tags: Optional[List[str]] = None,
    dataset_info: Optional[Dict] = None,
    question: Optional[str] = None,
    answer: Optional[str] = None,
) -> Dict:
    """
    Adiciona um insight (compatível com chamadas antigas).
    Agora pode receber 'question' e 'answer'.
    - Se 'text' não vier, ele recebe 'answer' por retrocompatibilidade.
    """
    if (not text or not str(text).strip()) and (not answer or not str(answer).strip()):
        return {}

    item = {
        "id": str(uuid.uuid4()),
        "created_at": _now_iso(),
        "text": (str(text).strip() if isinstance(text, str) else None) or (str(answer).strip() if answer is not None else ""),
        "tags": tags or [],
        "dataset": dataset_info or {},
    }
    if question is not None:
        item["question"] = str(question).strip()
    if answer is not None:
        item["answer"] = str(answer).strip()

    st.session_state.setdefault(INSIGHTS_KEY, []).append(item)
    _save_file(st.session_state[INSIGHTS_KEY])
    return item

def add_insight_with_meta(
    st,
    text: Optional[str] = None,
    tags: Optional[List[str]] = None,
    dataset_info: Optional[Dict] = None,
    meta: Optional[Dict] = None,
    question: Optional[str] = None,
    answer: Optional[str] = None,
) -> Dict:
    """Wrapper que salva também metadados (ex.: roteamento/LLM)."""
    item = add_insight(
        st,
        text=text,
        tags=tags,
        dataset_info=dataset_info,
        question=question,
        answer=answer,
    )
    if item:
        st.session_state[INSIGHTS_KEY][-1]["meta"] = meta or {}
        _save_file(st.session_state[INSIGHTS_KEY])
    return item

# --------------------- Exportações (MD / JSON) -----------------------

def export_markdown(st, title: str = "Conclusões da análise") -> str:
    items = list_insights(st)
    lines = [f"# {title}", "", f"Gerado: {_now_iso()}_", ""]
    if not items:
        lines.append("*(Sem insights salvos por agora)*")
        return "\n".join(lines)

    lines.append("## Insights")
    for it in items:
        ts = it.get("created_at", "")
        tags = ", ".join(it.get("tags", []))
        ds = it.get("dataset", {})
        ds_part = f' — **Dataset**: {ds.get("name","?")} ({ds.get("shape","?")})' if ds else ""
        tag_part = f' _(tags: {tags})_' if tags else ""

        q = (it.get("question") or "").strip()
        a = (it.get("answer") or "").strip()
        txt = (it.get("text") or "").strip()

        if q or a:
            lines.append(f"- **Q:** {q or '—'}")
            lines.append(f"  **A:** {a or txt or '—'}{tag_part} — _{ts}_{ds_part}")
        else:
            lines.append(f"- {txt}{tag_part} — _{ts}_{ds_part}")
    return "\n".join(lines)

def export_json(st) -> str:
    """Devolve uma string JSON do estado atual."""
    items = list_insights(st)
    try:
        return json.dumps(items, ensure_ascii=False, indent=2)
    except Exception:
        return "[]"

# --------------- Agregação & Conclusões determinísticas ---------------

def load_insights_persisted(path: str = DEFAULT_PATH) -> List[Dict]:
    """Lê diretamente do arquivo persistido (sem depender de st.session_state)."""
    return _load_file(path)

def summarize_insights(items: List[Dict]) -> Dict:
    """
    Agrega de forma determinística (sem LLM):
    - contagem total
    - top tags
    - top datasets
    - inferência simples de colunas a partir do texto (entre crases ou “A vs B”)
    """
    tags = Counter()
    datasets = Counter()
    columns = Counter()

    for it in items:
        # tags
        for t in (it.get("tags") or []):
            if t:
                tags[t] += 1

        # datasets
        ds = (it.get("dataset") or {}).get("name")
        if ds:
            datasets[ds] += 1

        # colunas (heurística leve, baseada no texto salvo)
        txt = (it.get("text") or "").strip()
        if not txt:
            continue
        import re
        # entre crases `col`
        for m in re.findall(r"`([^`]+)`", txt):
            c = m.strip()
            if c:
                columns[c] += 1
        # padrão “a vs b”
        m = re.search(r"(.+?)\s+vs\s+(.+)", txt, flags=re.I)
        if m:
            a, b = m.group(1).strip(), m.group(2).strip()
            if a: columns[a] += 1
            if b: columns[b] += 1

    return {
        "count": len(items),
        "top_tags": tags.most_common(8),
        "top_datasets": datasets.most_common(8),
        "top_columns": columns.most_common(10),
    }

def generate_conclusions_from_insights(items: List[Dict], max_items: int = 6) -> List[str]:
    """Produz frases-resumo curtas e determinísticas a partir do JSON (sem LLM)."""
    agg = summarize_insights(items)
    out: List[str] = []

    total = agg["count"]
    if total == 0:
        return ["Ainda não há insights salvos para gerar conclusões."]

    out.append(f"📌 Foram registrados **{total}** insights no histórico.")
    if agg["top_tags"]:
        tags_s = ", ".join(f"`{t}` ({c})" for t, c in agg["top_tags"][:6])
        out.append(f"🏷️ Temas mais recorrentes: {tags_s}.")
    if agg["top_columns"]:
        cols_s = ", ".join(f"`{c}` ({n})" for c, n in agg["top_columns"][:8])
        out.append(f"🧩 Colunas mais citadas: {cols_s}.")
    if agg["top_datasets"]:
        dss_s = ", ".join(f"`{d}` ({n})" for d, n in agg["top_datasets"][:5])
        out.append(f"🗂️ Datasets mais trabalhados: {dss_s}.")

    # Destaques recentes
    def _ts(it):
        ts = it.get("created_at") or it.get("timestamp") or ""
        try:
            return datetime.fromisoformat(ts.replace("Z", ""))
        except Exception:
            return datetime.min

    items_sorted = sorted(items, key=_ts, reverse=True)

    highlights = []
    for it in items_sorted[:max_items]:
        txt = (it.get("text") or "").strip()
        if txt:
            tags_s = (" — _tags: " + ", ".join(it.get("tags") or [])) if it.get("tags") else ""
            ds = it.get("dataset") or {}
            ds_s = f" — **Dataset:** {ds.get('name','?')} ({ds.get('shape','?')})" if ds else ""
            highlights.append(f"• {txt}{tags_s}{ds_s}")
    if highlights:
        out.append("✨ Destaques recentes:")
        out.extend(highlights)

    return out
