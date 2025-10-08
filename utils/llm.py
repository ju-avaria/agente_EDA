# utils/llm.py
import os, json, time, requests
import pandas as pd
from typing import Dict, Any, List

HF_API_KEY = os.getenv("HF_API_KEY", "chave-ausente")
MODEL_ID = os.getenv("HF_MODEL_ID", "google/flan-t5-base")  # pode trocar via env se quiser
API_URL = f"https://api-inference.huggingface.co/models/{MODEL_ID}"
HEADERS = {"Authorization": f"Bearer {HF_API_KEY}"}

_ALLOWED_INTENTS = [
    "schema","memory_usage","distribution","frequencies","numeric_summary",
    "central_tendency","variability","correlation","crosstab","insights"
]

def _compact_schema(df: pd.DataFrame, max_cols: int = 80) -> Dict[str, List[str]]:
    """Limita o schema para não estourar tokens; mantém listas coerentes."""
    cols = list(map(str, df.columns))
    # prioridade: manter algumas numéricas e categóricas no topo
    numeric = [c for c in df.select_dtypes(include="number").columns.astype(str)]
    categorical = [c for c in df.select_dtypes(exclude="number").columns.astype(str)]

    # se exceder max_cols, corta preservando diversidade
    if len(cols) > max_cols:
        take_num = min(len(numeric), max_cols // 2)
        take_cat = min(len(categorical), max_cols - take_num)
        keep = numeric[:take_num] + categorical[:take_cat]
        # se ainda faltar, completa com as demais (sem duplicar)
        if len(keep) < max_cols:
            for c in cols:
                if c not in keep:
                    keep.append(c)
                    if len(keep) >= max_cols:
                        break
        cols = keep
        # re-sincroniza numeric/categorical com base nos mantidos
        numeric = [c for c in numeric if c in cols]
        categorical = [c for c in categorical if c in cols]

    return {
        "columns": cols,
        "numeric": numeric,
        "categorical": categorical,
    }

def _post_hf(prompt: str, timeout: int = 25, max_retries: int = 2) -> str:
    """
    Chama a HF Inference API para um modelo text2text (ex.: flan-t5).
    Retorna a string do modelo (generated_text) ou mensagem de erro em JSON.
    """
    if HF_API_KEY == "chave-ausente":
        return json.dumps({
            "intent":"schema","columns":[],"params":{},"confidence":0.0,
            "reason":"HF_API_KEY ausente"
        }, ensure_ascii=False)

    payload = {"inputs": prompt}
    last_err = None
    for attempt in range(max_retries + 1):
        try:
            r = requests.post(API_URL, headers=HEADERS, json=payload, timeout=timeout)
            # caso modelo esteja carregando
            if r.status_code == 503:
                try:
                    info = r.json()
                except Exception:
                    info = {"error": "Service Unavailable"}
                # espera breve e tenta de novo
                time.sleep(1.2)
                last_err = info
                continue

            r.raise_for_status()
            data = r.json()
            # formatos comuns de retorno da HF text2text
            if isinstance(data, list) and data and isinstance(data[0], dict) and "generated_text" in data[0]:
                return data[0]["generated_text"]
            # fallback: devolve bruto como string
            return json.dumps(data, ensure_ascii=False)
        except Exception as e:
            last_err = {"error": str(e)}
            time.sleep(0.8)

    # se falhou todas, devolve um JSON informando a falha
    return json.dumps({
        "intent":"schema","columns":[],"params":{},"confidence":0.0,
        "reason":"hf_call_failed","detail": last_err
    }, ensure_ascii=False)

def route_question_llm(question: str, df: pd.DataFrame) -> dict:
    """
    Usa a LLM apenas como ROTEADOR/PLANNER.
    Retorna JSON: {intent, columns, params, confidence, ...}
    Nunca gera texto final de resposta — só metadados de planejamento.
    """
    # schema enxuto para prompt
    schema = _compact_schema(df, max_cols=80)

    system = (
        "Você é um roteador de EDA. Dado o SCHEMA e a PERGUNTA, escolha a MELHOR intenção "
        f"entre {_ALLOWED_INTENTS} e 0–3 colunas relevantes.\n"
        "Responda APENAS com JSON VÁLIDO no formato:\n"
        '{"intent":"<uma_das_intenções>","columns":["col1","col2"],"params":{},"confidence":0.0}\n'
        "Regras: 'columns' deve conter nomes exatos do SCHEMA; 'confidence' ∈ [0,1]; nada além do JSON."
    )
    prompt = (
        f"{system}\n\n"
        f"SCHEMA:\n{json.dumps(schema, ensure_ascii=False)}\n\n"
        f"PERGUNTA:\n{question}\n\n"
        "JSON:"
    )

    raw = _post_hf(prompt)
    text = raw.strip().strip("`").strip()
    # tenta isolar o JSON no retorno
    start = text.find("{")
    end = text.rfind("}")
    body = text[start:end+1] if start != -1 and end != -1 else text

    try:
        obj = json.loads(body)
    except Exception:
        # fallback seguro
        obj = {
            "intent":"schema","columns":[],"params":{},"confidence":0.0,
            "reason":"parse_fail","raw": text[:500]
        }

    # saneamento final
    intent = obj.get("intent")
    if intent not in _ALLOWED_INTENTS:
        obj["intent"] = "schema"

    # garante types e confiança ∈ [0,1]
    cols = obj.get("columns") or []
    if not isinstance(cols, list):
        cols = [str(cols)]
    cols = [str(c) for c in cols]

    # intersecta com o schema enviado (evita coluna inválida)
    allowed_cols = set(schema["columns"])
    cols = [c for c in cols if c in allowed_cols][:3]
    obj["columns"] = cols

    obj.setdefault("params", {})
    try:
        conf = float(obj.get("confidence", 0.0))
    except Exception:
        conf = 0.0
    obj["confidence"] = max(0.0, min(1.0, conf))

    return obj
