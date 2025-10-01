# utils/memory.py
from __future__ import annotations
import os, json, uuid, datetime as dt
from typing import List, Dict, Optional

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
        # evitar romper la app si el FS no permite escribir
        pass

def init_session_state(st) -> None:
    """Asegura st.session_state[INSIGHTS_KEY] y sincroniza desde disco si está vacío."""
    if INSIGHTS_KEY not in st.session_state:
        st.session_state[INSIGHTS_KEY] = []
        # opcional: cargar persistidos
        persisted = _load_file()
        if persisted:
            st.session_state[INSIGHTS_KEY].extend(persisted)

def list_insights(st, filter_tags: Optional[List[str]] = None) -> List[Dict]:
    items = st.session_state.get(INSIGHTS_KEY, [])
    if filter_tags:
        ft = set(t.strip().lower() for t in filter_tags)
        return [x for x in items if set([t.lower() for t in x.get("tags", [])]) & ft]
    return items

def add_insight(st, text: str, tags: Optional[List[str]] = None, dataset_info: Optional[Dict] = None) -> Dict:
    """Agrega insight con id, timestamp, tags y contexto opcional del dataset (nombre, shape, hash)."""
    if not text or not text.strip():
        return {}
    item = {
        "id": str(uuid.uuid4()),
        "created_at": _now_iso(),
        "text": text.strip(),
        "tags": tags or [],
        "dataset": dataset_info or {}
    }
    st.session_state.setdefault(INSIGHTS_KEY, []).append(item)
    # guardar a disco (es mejor guardar el conjunto completo)
    _save_file(st.session_state[INSIGHTS_KEY])
    return item

def clear_insights(st) -> None:
    st.session_state[INSIGHTS_KEY] = []
    _save_file([])

def export_markdown(st, title: str = "Conclusões da análise") -> str:
    items = list_insights(st)
    lines = [f"# {title}", "", f"Gerado: {_now_iso()}_", ""]
    if not items:
        lines.append("*(Sem insights salvos por agora)*")
        return "\n".join(lines)
    # agrupar opcional por tags
    lines.append("## Insights")
    for it in items:
        ts = it.get("created_at", "")
        txt = it.get("text", "")
        tags = ", ".join(it.get("tags", []))
        ds = it.get("dataset", {})
        ds_part = f' — **Dataset**: {ds.get("name","?")} ({ds.get("shape","?")})' if ds else ""
        tag_part = f' _(tags: {tags})_' if tags else ""
        lines.append(f"- {txt}{tag_part} — _{ts}_{ds_part}")
    return "\n".join(lines)

def export_json(st) -> str:
    """Devuelve una cadena JSON del estado actual."""
    items = list_insights(st)
    try:
        return json.dumps(items, ensure_ascii=False, indent=2)
    except Exception:
        return "[]"
