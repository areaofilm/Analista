import hashlib
import hmac
import io
import json
import os
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
SUPPORTED_TYPES = ["xlsx", "xls", "xlsm", "xlsb", "ods", "csv", "tsv", "txt"]
MAX_ANALYSIS_ROWS = 120000
MAX_ML_ROWS = 30000
MAX_EXPORT_ROWS = 20000
AUTH_SESSION_TIMEOUT_MINUTES = 30
AUTH_MAX_ATTEMPTS = 5
AUTH_LOCK_MINUTES = 10

ROLE_PERMISSIONS = {
    "admin": {"ml": True, "export": True, "rules": True},
    "analyst": {"ml": True, "export": True, "rules": True},
    "viewer": {"ml": False, "export": False, "rules": False},
}

APP_DIR = Path(__file__).resolve().parent
APP_DATA_DIR = APP_DIR / "app_data"
HISTORY_FILE = APP_DATA_DIR / "analysis_history.json"
RULES_FILE = APP_DATA_DIR / "rules_store.json"

st.set_page_config(page_title="AutoAnalista 2026", page_icon="📊", layout="wide")


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


DEMO_AUTH_USERS = {
    "admin": {"password_hash": hash_text("admin2026!"), "role": "admin"},
    "analista": {"password_hash": hash_text("analista2026!"), "role": "analyst"},
    "viewer": {"password_hash": hash_text("viewer2026!"), "role": "viewer"},
}


def ensure_data_storage() -> None:
    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not HISTORY_FILE.exists():
        HISTORY_FILE.write_text("[]", encoding="utf-8")
    if not RULES_FILE.exists():
        RULES_FILE.write_text("{}", encoding="utf-8")


def load_rules_store() -> dict:
    ensure_data_storage()
    try:
        data = json.loads(RULES_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_rules_store(data: dict) -> None:
    ensure_data_storage()
    RULES_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def auth_key_for_rules(username: str, area: str) -> str:
    return f"{username.lower()}::{area.lower()}"


def load_auth_users() -> Tuple[dict, bool]:
    env_raw = os.getenv("AUTOANALISTA_USERS_JSON")
    if env_raw:
        try:
            parsed = json.loads(env_raw)
            if isinstance(parsed, dict) and parsed:
                return parsed, False
        except Exception:
            pass

    try:
        if "auth_users" in st.secrets:
            sec = st.secrets["auth_users"]
            parsed = json.loads(sec) if isinstance(sec, str) else dict(sec)
            if isinstance(parsed, dict) and parsed:
                return parsed, False
    except Exception:
        pass

    return DEMO_AUTH_USERS, True


def get_domain_template_rules(area: str, columns: List[str]) -> List[dict]:
    def add_rule(out: List[dict], column: str, rule: str, priority: str, suggestion: str, params: Optional[dict] = None) -> None:
        out.append(
            {
                "column": column,
                "rule": rule,
                "priority": priority,
                "suggestion": suggestion,
                "params": params or {},
            }
        )

    rules: List[dict] = []
    normalized = {col: col.lower() for col in columns}

    if area == "Financeiro":
        for col, low in normalized.items():
            if any(t in low for t in ["valor", "preco", "total", "saldo", "receita", "despesa"]):
                add_rule(rules, col, "non_negative", "high", "Validar valores negativos inesperados.")
            if any(t in low for t in ["data", "venc", "pagamento", "emissao"]):
                add_rule(rules, col, "no_future_date", "medium", "Revisar datas futuras indevidas.")

    elif area == "Vendas":
        for col, low in normalized.items():
            if any(t in low for t in ["valor", "preco", "ticket", "total", "quantidade", "qtd"]):
                add_rule(rules, col, "non_negative", "high", "Garantir integridade dos indicadores de venda.")
            if "email" in low:
                add_rule(rules, col, "email", "medium", "Padronizar emails dos clientes.")

    elif area == "RH":
        for col, low in normalized.items():
            if "cpf" in low:
                add_rule(rules, col, "cpf", "high", "Corrigir CPFs invalidos no cadastro.")
            if "email" in low:
                add_rule(rules, col, "email", "medium", "Padronizar emails corporativos.")
            if any(t in low for t in ["data", "admiss", "demiss", "nascimento"]):
                add_rule(rules, col, "no_future_date", "high", "Revisar datas futuras em dados de pessoas.")

    elif area == "Operacoes":
        for col, low in normalized.items():
            if any(t in low for t in ["tempo", "sla", "duracao", "idade"]):
                add_rule(rules, col, "non_negative", "high", "Tempo/idade nao devem ser negativos.")
            if any(t in low for t in ["data", "abertura", "fechamento"]):
                add_rule(rules, col, "no_future_date", "medium", "Verificar coerencia temporal.")

    else:
        for col, low in normalized.items():
            if "email" in low:
                add_rule(rules, col, "email", "medium", "Padronizar formato de email.")
            if "cpf" in low:
                add_rule(rules, col, "cpf", "high", "Corrigir CPF invalido.")

    dedup = []
    seen = set()
    for item in rules:
        key = (item["column"], item["rule"], item["priority"])
        if key not in seen:
            dedup.append(item)
            seen.add(key)
    return dedup


def normalize_rules_for_columns(rules: List[dict], columns: List[str]) -> List[dict]:
    col_set = set(columns)
    out = []
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        col = rule.get("column")
        if col not in col_set:
            continue
        out.append(
            {
                "column": col,
                "rule": str(rule.get("rule", "")),
                "priority": str(rule.get("priority", "medium")),
                "suggestion": str(rule.get("suggestion", "Revisar inconsistencias.")),
                "params": dict(rule.get("params", {})) if isinstance(rule.get("params", {}), dict) else {},
            }
        )
    return out


def load_history() -> List[dict]:
    ensure_data_storage()
    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_history(entries: List[dict]) -> None:
    ensure_data_storage()
    HISTORY_FILE.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")


def next_report_version(history: List[dict], file_name: str, sheet_name: str) -> int:
    versions = [
        int(item.get("version", 0))
        for item in history
        if item.get("file_name") == file_name and item.get("sheet_name") == sheet_name
    ]
    return (max(versions) + 1) if versions else 1


def register_history(
    history: List[dict],
    *,
    user: str,
    role: str,
    file_name: str,
    sheet_name: str,
    rows: int,
    cols: int,
    score: float,
) -> dict:
    version = next_report_version(history, file_name, sheet_name)
    entry = {
        "id": datetime.now().strftime("%Y%m%d%H%M%S%f"),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "user": user,
        "role": role,
        "file_name": file_name,
        "sheet_name": sheet_name,
        "rows": int(rows),
        "cols": int(cols),
        "quality_score": round(float(score), 2),
        "version": int(version),
    }
    history.append(entry)
    save_history(history)
    return entry


def apply_theme(theme_mode: str) -> None:
    if theme_mode == "Claro":
        st.markdown(
            """
            <style>
            .stApp { background: linear-gradient(180deg, #F4F7FB 0%, #FFFFFF 80%); color: #0E1A2B; }
            [data-testid="stSidebar"] { background: #ECF2FA; }
            </style>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <style>
            .stApp { background: radial-gradient(circle at top, #0E2038 0%, #081220 70%); }
            [data-testid="stSidebar"] { background: #091A30; }
            </style>
            """,
            unsafe_allow_html=True,
        )


def login_panel() -> Optional[dict]:
    st.sidebar.subheader("Acesso")
    users, demo_mode = load_auth_users()
    now = datetime.now()

    if "auth" not in st.session_state:
        st.session_state.auth = None
    if "auth_last_activity" not in st.session_state:
        st.session_state.auth_last_activity = None
    if "auth_failed_attempts" not in st.session_state:
        st.session_state.auth_failed_attempts = 0
    if "auth_locked_until" not in st.session_state:
        st.session_state.auth_locked_until = None

    # Session timeout
    if st.session_state.auth is not None and st.session_state.auth_last_activity is not None:
        elapsed = now - st.session_state.auth_last_activity
        if elapsed > timedelta(minutes=AUTH_SESSION_TIMEOUT_MINUTES):
            st.session_state.auth = None
            st.session_state.auth_last_activity = None
            st.sidebar.warning("Sessao expirada por inatividade. Faca login novamente.")
            st.rerun()

    if st.session_state.auth is not None:
        auth = st.session_state.auth
        st.session_state.auth_last_activity = now
        st.sidebar.success(f"Logado: {auth['username']} ({auth['role']})")
        st.sidebar.caption(f"Timeout de sessao: {AUTH_SESSION_TIMEOUT_MINUTES} min")
        if st.sidebar.button("Sair", use_container_width=True):
            st.session_state.auth = None
            st.session_state.auth_last_activity = None
            st.rerun()
        return auth

    locked_until = st.session_state.auth_locked_until
    is_locked = locked_until is not None and locked_until > now
    if is_locked:
        remaining = int((locked_until - now).total_seconds() // 60) + 1
        st.sidebar.error(f"Login bloqueado temporariamente. Tente novamente em {remaining} min.")

    if demo_mode:
        st.sidebar.caption("Modo demo ativo (recomendado configurar usuarios via secrets/env).")
        st.sidebar.caption("admin / admin2026!  |  analista / analista2026!  |  viewer / viewer2026!")

    username = st.sidebar.text_input("Usuario", value="")
    password = st.sidebar.text_input("Senha", type="password", value="")

    if st.sidebar.button("Entrar", use_container_width=True, disabled=is_locked):
        rec = users.get(username)
        valid = False
        if rec and "password_hash" in rec and "role" in rec:
            incoming_hash = hash_text(password)
            valid = hmac.compare_digest(str(incoming_hash), str(rec["password_hash"]))

        if valid:
            st.session_state.auth = {"username": username, "role": rec["role"]}
            st.session_state.auth_last_activity = now
            st.session_state.auth_failed_attempts = 0
            st.session_state.auth_locked_until = None
            st.rerun()
        else:
            st.session_state.auth_failed_attempts += 1
            attempts = st.session_state.auth_failed_attempts
            if attempts >= AUTH_MAX_ATTEMPTS:
                st.session_state.auth_locked_until = now + timedelta(minutes=AUTH_LOCK_MINUTES)
                st.session_state.auth_failed_attempts = 0
                st.sidebar.error(f"Credenciais invalidas. Login bloqueado por {AUTH_LOCK_MINUTES} min.")
            else:
                remain = AUTH_MAX_ATTEMPTS - attempts
                st.sidebar.error(f"Credenciais invalidas. Tentativas restantes: {remain}.")

    return None


def sanitize_columns(df: pd.DataFrame) -> pd.DataFrame:
    clean = df.copy()
    clean.columns = [str(col).strip() if str(col).strip() else f"coluna_{i}" for i, col in enumerate(clean.columns)]
    return clean


def read_csv_like(file_bytes: bytes, extension: str) -> pd.DataFrame:
    errors = []
    for encoding in ["utf-8", "utf-8-sig", "latin-1", "cp1252"]:
        try:
            if extension == ".tsv":
                return pd.read_csv(io.BytesIO(file_bytes), sep="\t", encoding=encoding)
            return pd.read_csv(io.BytesIO(file_bytes), sep=None, engine="python", encoding=encoding)
        except Exception as exc:
            errors.append(f"{encoding}: {exc}")
    raise ValueError("Falha ao ler arquivo texto. " + " | ".join(errors[:2]))


@st.cache_data(show_spinner=False)
def read_workbook(file_bytes: bytes, file_name: str) -> Dict[str, pd.DataFrame]:
    extension = Path(file_name).suffix.lower()

    if extension in [".csv", ".tsv", ".txt"]:
        return {"Dados": sanitize_columns(read_csv_like(file_bytes, extension))}

    if extension == ".xls":
        engines: List[Optional[str]] = [None, "xlrd", "calamine"]
    elif extension in [".xlsx", ".xlsm", ".xltx", ".xltm"]:
        engines = [None, "openpyxl", "calamine"]
    elif extension in [".xlsb", ".ods"]:
        engines = [None, "calamine"]
    else:
        engines = [None, "calamine", "openpyxl", "xlrd"]

    errors: List[str] = []
    for engine in engines:
        try:
            data = pd.read_excel(io.BytesIO(file_bytes), sheet_name=None, engine=engine)
            return {name: sanitize_columns(df) for name, df in data.items()}
        except Exception as exc:
            engine_name = "auto" if engine is None else engine
            errors.append(f"{engine_name}: {exc}")

    if extension == ".xls":
        try:
            tables = pd.read_html(io.BytesIO(file_bytes))
            if tables:
                return {f"Tabela_{i + 1}": sanitize_columns(tbl) for i, tbl in enumerate(tables)}
        except Exception as exc:
            errors.append(f"html: {exc}")

    raise ValueError(
        "Falha ao ler planilha com os leitores disponiveis. "
        "Abra no Excel e salve como .xlsx. Detalhes: "
        + " | ".join(errors[:3])
    )


def best_numeric_parse(series: pd.Series) -> Tuple[pd.Series, float]:
    txt = series.astype(str).str.strip().replace({"": np.nan, "None": np.nan, "nan": np.nan, "NaN": np.nan, "-": np.nan})
    standard = pd.to_numeric(txt, errors="coerce")
    standard_ratio = float(standard.notna().mean())

    local = txt.str.replace(r"[R$\s%]", "", regex=True).str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    local_num = pd.to_numeric(local, errors="coerce")
    local_ratio = float(local_num.notna().mean())

    if local_ratio > standard_ratio:
        return local_num, local_ratio
    return standard, standard_ratio


@st.cache_data(show_spinner=False)
def coerce_data_types(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    converted = df.copy()
    notes: List[str] = []

    for col in converted.columns:
        if converted[col].dtype != "object":
            continue

        non_null = converted[col].dropna()
        if len(non_null) < 5:
            continue

        dt_ratio = float(pd.to_datetime(non_null, errors="coerce", dayfirst=True).notna().mean())
        _, num_ratio = best_numeric_parse(non_null)

        if dt_ratio >= 0.9:
            converted[col] = pd.to_datetime(converted[col], errors="coerce", dayfirst=True)
            notes.append(f"Coluna `{col}` convertida para data/hora.")
            continue

        if num_ratio >= 0.9:
            num_col, _ = best_numeric_parse(converted[col])
            converted[col] = num_col
            notes.append(f"Coluna `{col}` convertida para numerica.")

    return converted, notes


def get_column_groups(df: pd.DataFrame) -> dict[str, List[str]]:
    numeric = df.select_dtypes(include=np.number).columns.tolist()
    datetime_cols = df.select_dtypes(include=["datetime64[ns]", "datetime64[ns, UTC]"]).columns.tolist()
    categorical = [c for c in df.columns if c not in numeric + datetime_cols]
    return {"numeric": numeric, "datetime": datetime_cols, "categorical": categorical}


def detect_mixed_type_columns(df: pd.DataFrame) -> List[str]:
    mixed = []
    object_cols = df.select_dtypes(include=["object"]).columns.tolist()
    for col in object_cols:
        values = df[col].dropna().astype(str).str.strip()
        if len(values) < 20:
            continue
        num_ratio = best_numeric_parse(values)[1]
        dt_ratio = float(pd.to_datetime(values, errors="coerce", dayfirst=True).notna().mean())
        m = max(num_ratio, dt_ratio)
        if 0.2 < m < 0.85:
            mixed.append(col)
    return mixed


def detect_id_like_columns(df: pd.DataFrame) -> List[str]:
    if len(df) == 0:
        return []
    out = []
    for col in df.columns:
        non_null = df[col].dropna()
        if len(non_null) < 20:
            continue
        unique_ratio = non_null.nunique(dropna=True) / max(len(non_null), 1)
        if unique_ratio >= 0.95 and (pd.api.types.is_integer_dtype(df[col]) or df[col].dtype == "object"):
            out.append(col)
    return out


def outlier_ratio_iqr(df: pd.DataFrame, numeric_cols: List[str]) -> float:
    total_points = 0
    total_outliers = 0
    for col in numeric_cols:
        s = df[col].dropna()
        if len(s) < 8:
            continue
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        if iqr <= 0:
            continue
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        flags = (s < lower) | (s > upper)
        total_outliers += int(flags.sum())
        total_points += int(len(s))
    return (total_outliers / total_points) if total_points else 0.0


def is_valid_email(value: str) -> bool:
    return bool(re.match(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$", str(value).strip()))


def is_valid_cpf(value: str) -> bool:
    digits = re.sub(r"\D", "", str(value))
    if len(digits) != 11 or digits == digits[0] * 11:
        return False
    total = sum(int(digits[i]) * (10 - i) for i in range(9))
    d1 = (total * 10) % 11
    d1 = 0 if d1 == 10 else d1
    if d1 != int(digits[9]):
        return False
    total = sum(int(digits[i]) * (11 - i) for i in range(10))
    d2 = (total * 10) % 11
    d2 = 0 if d2 == 10 else d2
    return d2 == int(digits[10])


def append_violation_records(
    records: List[dict],
    df: pd.DataFrame,
    column: str,
    mask: pd.Series,
    *,
    rule_name: str,
    priority: str,
    message: str,
    suggestion: str,
    source: str,
    max_records: int = 2000,
) -> None:
    idxs = df.index[mask.fillna(False)].tolist()
    for idx in idxs[:max_records]:
        val = df.at[idx, column] if column in df.columns else None
        records.append(
            {
                "row_index": int(idx),
                "excel_row": int(idx) + 2,
                "column": column,
                "rule": rule_name,
                "priority": priority,
                "value": str(val),
                "message": message,
                "suggestion": suggestion,
                "source": source,
            }
        )


def rule_mask(df: pd.DataFrame, column: str, rule: str, params: dict) -> pd.Series:
    if column not in df.columns:
        return pd.Series(False, index=df.index)

    s = df[column]

    if rule == "required":
        if s.dtype == "object":
            return s.isna() | (s.astype(str).str.strip() == "")
        return s.isna()

    if rule == "email":
        txt = s.astype(str).str.strip()
        return (~s.isna()) & (~txt.apply(is_valid_email))

    if rule == "cpf":
        txt = s.astype(str).str.strip()
        return (~s.isna()) & (~txt.apply(is_valid_cpf))

    if rule == "non_negative":
        num, _ = best_numeric_parse(s)
        return (~num.isna()) & (num < 0)

    if rule == "no_future_date":
        dt = pd.to_datetime(s, errors="coerce", dayfirst=True)
        return (~dt.isna()) & (dt > pd.Timestamp.now())

    if rule == "min_value":
        num, _ = best_numeric_parse(s)
        v = params.get("min_value")
        return (~num.isna()) & (num < float(v)) if v is not None else pd.Series(False, index=df.index)

    if rule == "max_value":
        num, _ = best_numeric_parse(s)
        v = params.get("max_value")
        return (~num.isna()) & (num > float(v)) if v is not None else pd.Series(False, index=df.index)

    return pd.Series(False, index=df.index)


def render_custom_rules_editor(columns: List[str], can_edit: bool, username: str, area: str) -> List[dict]:
    st.sidebar.markdown("---")
    st.sidebar.subheader("Regras por Coluna")

    if "custom_rules" not in st.session_state:
        st.session_state.custom_rules = []
    if "custom_rules_context" not in st.session_state:
        st.session_state.custom_rules_context = None

    context_key = f"{username}::{area}::{len(columns)}"
    store = load_rules_store()
    user_area_key = auth_key_for_rules(username, area)

    # Load persisted rules when context changes
    if st.session_state.custom_rules_context != context_key:
        persisted = store.get(user_area_key, [])
        st.session_state.custom_rules = normalize_rules_for_columns(persisted, columns)
        st.session_state.custom_rules_context = context_key

    if not columns:
        st.sidebar.caption("Sem colunas para regras.")
        return st.session_state.custom_rules

    def persist_rules() -> None:
        latest = load_rules_store()
        latest[user_area_key] = normalize_rules_for_columns(st.session_state.custom_rules, columns)
        save_rules_store(latest)

    if can_edit:
        top1, top2 = st.sidebar.columns(2)
        if top1.button("Template Area", use_container_width=True):
            st.session_state.custom_rules = normalize_rules_for_columns(get_domain_template_rules(area, columns), columns)
            persist_rules()
            st.sidebar.success("Template aplicado e salvo.")
        if top2.button("Regras Salvas", use_container_width=True):
            persisted = store.get(user_area_key, [])
            st.session_state.custom_rules = normalize_rules_for_columns(persisted, columns)
            st.sidebar.success("Regras salvas carregadas.")

        with st.sidebar.form("rule_form", clear_on_submit=True):
            col = st.selectbox("Coluna", options=columns)
            rule = st.selectbox(
                "Regra",
                options=["required", "email", "cpf", "non_negative", "no_future_date", "min_value", "max_value"],
            )
            min_value = None
            max_value = None
            if rule == "min_value":
                min_value = st.number_input("Valor minimo", value=0.0)
            if rule == "max_value":
                max_value = st.number_input("Valor maximo", value=0.0)
            priority = st.selectbox("Prioridade", options=["critical", "high", "medium", "low"], index=2)
            suggestion = st.text_input("Acao sugerida", value="Revisar e corrigir os registros fora do padrao.")
            submitted = st.form_submit_button("Adicionar regra")
            if submitted:
                params = {}
                if min_value is not None:
                    params["min_value"] = float(min_value)
                if max_value is not None:
                    params["max_value"] = float(max_value)
                st.session_state.custom_rules.append(
                    {
                        "column": col,
                        "rule": rule,
                        "priority": priority,
                        "suggestion": suggestion,
                        "params": params,
                    }
                )
                persist_rules()
                st.sidebar.success("Regra adicionada.")

        if st.session_state.custom_rules:
            rules_df = pd.DataFrame(
                [{"#": i, "column": r["column"], "rule": r["rule"], "priority": r["priority"]} for i, r in enumerate(st.session_state.custom_rules)]
            )
            st.sidebar.dataframe(rules_df, use_container_width=True, height=180)
            idx = st.sidebar.number_input("Indice para remover", min_value=0, max_value=max(0, len(st.session_state.custom_rules) - 1), value=0)
            c1, c2 = st.sidebar.columns(2)
            if c1.button("Remover", use_container_width=True) and st.session_state.custom_rules:
                st.session_state.custom_rules.pop(int(idx))
                persist_rules()
                st.sidebar.success("Regra removida.")
            if c2.button("Limpar", use_container_width=True):
                st.session_state.custom_rules = []
                persist_rules()
                st.sidebar.success("Regras limpas.")

        if st.sidebar.button("Salvar Regras", use_container_width=True):
            persist_rules()
            st.sidebar.success("Regras salvas para este usuario/area.")
    else:
        st.sidebar.caption("Perfil viewer sem permissao para editar regras.")
        if st.session_state.custom_rules:
            preview = pd.DataFrame(
                [{"column": r["column"], "rule": r["rule"], "priority": r["priority"]} for r in st.session_state.custom_rules]
            )
            st.sidebar.dataframe(preview, use_container_width=True, height=170)

    return st.session_state.custom_rules


def run_auto_validations(df: pd.DataFrame, groups: dict[str, List[str]]) -> pd.DataFrame:
    records: List[dict] = []

    for col in [c for c in df.columns if "email" in c.lower()]:
        mask = (~df[col].isna()) & (~df[col].astype(str).str.strip().apply(is_valid_email))
        append_violation_records(
            records,
            df,
            col,
            mask,
            rule_name="email",
            priority="high",
            message="Formato de email invalido.",
            suggestion="Corrigir para usuario@dominio.",
            source="auto",
            max_records=1000,
        )

    for col in [c for c in df.columns if "cpf" in c.lower()]:
        mask = (~df[col].isna()) & (~df[col].astype(str).str.strip().apply(is_valid_cpf))
        append_violation_records(
            records,
            df,
            col,
            mask,
            rule_name="cpf",
            priority="high",
            message="CPF invalido.",
            suggestion="Corrigir digitos verificadores.",
            source="auto",
            max_records=1000,
        )

    for col in groups["datetime"]:
        dt = pd.to_datetime(df[col], errors="coerce", dayfirst=True)
        mask = (~dt.isna()) & (dt > pd.Timestamp.now())
        append_violation_records(
            records,
            df,
            col,
            mask,
            rule_name="no_future_date",
            priority="medium",
            message="Data futura detectada.",
            suggestion="Revisar data acima da data atual.",
            source="auto",
            max_records=1000,
        )

    tokens = ["valor", "preco", "quantidade", "qtd", "saldo", "idade", "total"]
    for col in [c for c in groups["numeric"] if any(tok in c.lower() for tok in tokens)]:
        mask = (~df[col].isna()) & (df[col] < 0)
        append_violation_records(
            records,
            df,
            col,
            mask,
            rule_name="non_negative",
            priority="medium",
            message="Valor negativo inesperado.",
            suggestion="Verificar regra de negocio para negativos.",
            source="auto",
            max_records=1000,
        )

    return pd.DataFrame(records)


def run_custom_validations(df: pd.DataFrame, rules: List[dict]) -> pd.DataFrame:
    records: List[dict] = []
    for rule_item in rules:
        col = rule_item.get("column")
        rule = rule_item.get("rule")
        if col not in df.columns or not rule:
            continue
        mask = rule_mask(df, col, rule, rule_item.get("params", {}))
        append_violation_records(
            records,
            df,
            col,
            mask,
            rule_name=rule,
            priority=rule_item.get("priority", "medium"),
            message=f"Violacao da regra `{rule}`.",
            suggestion=rule_item.get("suggestion", "Revisar inconsistencias."),
            source="custom",
            max_records=3000,
        )
    return pd.DataFrame(records)


def compute_quality_report(df: pd.DataFrame, groups: dict[str, List[str]], violations: pd.DataFrame) -> dict:
    rows, cols = df.shape
    total_cells = rows * cols
    missing = int(df.isna().sum().sum())
    missing_ratio = (missing / total_cells) if total_cells else 0.0
    duplicates = int(df.duplicated().sum())
    duplicate_ratio = (duplicates / rows) if rows else 0.0
    constant_cols = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    constant_ratio = (len(constant_cols) / cols) if cols else 0.0
    mixed_cols = detect_mixed_type_columns(df)
    mixed_ratio = (len(mixed_cols) / cols) if cols else 0.0
    outlier_ratio = outlier_ratio_iqr(df, groups["numeric"])
    id_like_cols = detect_id_like_columns(df)
    violations_ratio = min(1.0, len(violations) / max(len(df), 1)) if len(violations) > 0 else 0.0

    completeness = max(0.0, 100.0 * (1.0 - missing_ratio))
    uniqueness = max(0.0, 100.0 * (1.0 - duplicate_ratio))
    consistency = max(0.0, 100.0 - (mixed_ratio * 60.0 + constant_ratio * 40.0))
    validity = max(0.0, 100.0 - (violations_ratio * 70.0 + outlier_ratio * 30.0))

    if groups["datetime"]:
        now = pd.Timestamp.now()
        scores = []
        for col in groups["datetime"]:
            dt = pd.to_datetime(df[col], errors="coerce", dayfirst=True).dropna()
            if len(dt) == 0:
                continue
            future_ratio = float((dt > now).mean())
            if (now - dt.max()).days <= 365:
                freshness = 1.0
            elif (now - dt.max()).days <= 730:
                freshness = 0.85
            else:
                freshness = 0.65
            scores.append(max(0.0, 100.0 * (1.0 - future_ratio)) * freshness)
        timeliness = float(np.mean(scores)) if scores else 80.0
    else:
        timeliness = 80.0

    score = completeness * 0.25 + validity * 0.25 + consistency * 0.20 + uniqueness * 0.15 + timeliness * 0.15
    score = float(max(0.0, min(100.0, score)))

    if score >= 85:
        level = "Excelente"
    elif score >= 70:
        level = "Boa"
    elif score >= 50:
        level = "Atencao"
    else:
        level = "Critica"

    actions = []
    if missing_ratio > 0.15:
        actions.append("Definir estrategia de imputacao nas colunas com maior ausencia.")
    if duplicate_ratio > 0.03:
        actions.append("Remover/consolidar duplicidades antes de analises preditivas.")
    if len(mixed_cols) > 0:
        actions.append("Padronizar tipos de dados em colunas mistas.")
    if outlier_ratio > 0.05:
        actions.append("Revisar outliers para separar erro operacional de evento real.")
    if len(id_like_cols) > 0:
        actions.append("Evitar usar identificadores puros como preditores.")
    if not actions:
        actions.append("Qualidade boa: manter monitoramento continuo por lote.")

    return {
        "score": score,
        "level": level,
        "missing_ratio": float(missing_ratio),
        "duplicates": int(duplicates),
        "duplicate_ratio": float(duplicate_ratio),
        "constant_cols": constant_cols,
        "mixed_cols": mixed_cols,
        "outlier_ratio": float(outlier_ratio),
        "id_like_cols": id_like_cols,
        "actions": actions,
        "pillars": {
            "Completude": float(completeness),
            "Consistencia": float(consistency),
            "Unicidade": float(uniqueness),
            "Validade": float(validity),
            "Atualidade": float(timeliness),
        },
    }


def strongest_correlations(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    if len(numeric_cols) < 2:
        return pd.DataFrame()
    corr = df[numeric_cols].corr(numeric_only=True)
    pairs = []
    for i, c1 in enumerate(corr.columns):
        for c2 in corr.columns[i + 1 :]:
            value = corr.loc[c1, c2]
            if pd.notna(value):
                pairs.append({"variavel_1": c1, "variavel_2": c2, "correlacao": float(value), "abs": abs(float(value))})
    if not pairs:
        return pd.DataFrame()
    return pd.DataFrame(pairs).sort_values("abs", ascending=False).head(top_n).drop(columns="abs")


def period_comparison(df: pd.DataFrame, date_col: str, value_col: str) -> Optional[dict]:
    base = df[[date_col, value_col]].dropna().sort_values(date_col)
    if len(base) < 10:
        return None
    span_days = int((base[date_col].max() - base[date_col].min()).days)
    if span_days > 365:
        freq, label = "M", "mes"
    elif span_days > 90:
        freq, label = "W", "semana"
    else:
        freq, label = "D", "dia"
    agg = base.set_index(date_col)[value_col].resample(freq).sum().dropna()
    if len(agg) < 2:
        return None
    current, previous = float(agg.iloc[-1]), float(agg.iloc[-2])
    if abs(previous) < 1e-9:
        delta_pct = None
        delta_txt = f"variacao absoluta de {current - previous:.2f}"
    else:
        delta_pct = ((current - previous) / abs(previous)) * 100.0
        direction = "alta" if delta_pct >= 0 else "queda"
        delta_txt = f"{direction} de {abs(delta_pct):.1f}%"
    return {"label": label, "delta_pct": delta_pct, "delta_txt": delta_txt, "series": agg.reset_index()}


def detect_kpis(df: pd.DataFrame, groups: dict[str, List[str]]) -> List[dict]:
    kpis = []
    numeric = [c for c in groups["numeric"] if df[c].notna().sum() > 0]
    if not numeric:
        return kpis
    candidates = sorted(
        numeric,
        key=lambda c: (df[c].notna().sum(), df[c].var(skipna=True) if pd.notna(df[c].var(skipna=True)) else -1),
        reverse=True,
    )[:3]
    date_col = max(groups["datetime"], key=lambda c: df[c].notna().sum()) if groups["datetime"] else None
    for col in candidates:
        item = {
            "name": col,
            "metric": float(df[col].mean(skipna=True)) if df[col].notna().sum() else 0.0,
            "delta_text": "",
            "alert": "",
            "comparison": None,
        }
        if date_col:
            comp = period_comparison(df, date_col, col)
            if comp:
                item["comparison"] = comp
                item["delta_text"] = comp["delta_txt"]
                if comp["delta_pct"] is not None and abs(comp["delta_pct"]) >= 15:
                    item["alert"] = "Variacao relevante detectada"
        kpis.append(item)
    return kpis


def generate_professional_insights(
    df: pd.DataFrame,
    groups: dict[str, List[str]],
    quality_report: dict,
    top_corr: pd.DataFrame,
    kpis: List[dict],
) -> List[str]:
    insights = [
        f"Base analisada com {len(df)} linhas e {df.shape[1]} colunas.",
        f"Indice de qualidade: {quality_report['score']:.1f}/100 ({quality_report['level']}).",
    ]

    missing_by_col = (df.isna().mean() * 100).sort_values(ascending=False)
    high_missing = missing_by_col[missing_by_col >= 30]
    if not high_missing.empty:
        detail = ", ".join([f"{i} ({v:.1f}%)" for i, v in high_missing.head(3).items()])
        insights.append(f"Colunas com ausencia elevada: {detail}.")

    if quality_report["duplicates"] > 0:
        insights.append(f"Foram detectadas {quality_report['duplicates']} linhas duplicadas.")

    if quality_report["mixed_cols"]:
        insights.append("Colunas com tipos mistos: " + ", ".join(quality_report["mixed_cols"][:3]) + ".")

    if not top_corr.empty:
        row = top_corr.iloc[0]
        direction = "positiva" if row["correlacao"] >= 0 else "negativa"
        insights.append(f"Maior correlacao {direction}: `{row['variavel_1']}` x `{row['variavel_2']}` = {row['correlacao']:.3f}.")

    for item in kpis:
        if item["delta_text"]:
            insights.append(f"KPI `{item['name']}` com {item['delta_text']} no periodo mais recente.")
            break

    for col in groups["categorical"][:8]:
        vc = df[col].fillna("NULO").astype(str).value_counts(normalize=True)
        if len(vc) > 0 and float(vc.iloc[0]) >= 0.6:
            insights.append(f"Concentracao alta em `{col}`: categoria principal representa {vc.iloc[0] * 100:.1f}%.")
            break

    return insights[:10]


def build_action_plan(area: str, quality_report: dict, issue_catalog: pd.DataFrame) -> List[str]:
    area_map = {
        "Geral": [
            "Instituir checklist de qualidade antes da publicacao de dados.",
            "Monitorar semanalmente os 5 pilares de qualidade.",
        ],
        "Financeiro": [
            "Validar limites de valor para prevenir lancamentos indevidos.",
            "Auditar datas futuras e negativos em metricas sensiveis.",
        ],
        "Vendas": [
            "Padronizar cadastro de clientes para reduzir duplicidade.",
            "Monitorar variacao de ticket medio por periodo.",
        ],
        "Operacoes": [
            "Controlar SLA com alertas por data e status inconsistente.",
            "Padronizar codigos de falha para reduzir ambiguidade.",
        ],
        "RH": [
            "Validar consistencia de datas de admissao/desligamento.",
            "Padronizar campos obrigatorios de cadastro de colaborador.",
        ],
    }
    plan = list(area_map.get(area, area_map["Geral"]))
    plan.extend(quality_report["actions"][:3])
    if len(issue_catalog) > 0:
        top = issue_catalog.sort_values(["priority_rank", "affected_rows"], ascending=[True, False]).iloc[0]
        plan.append(f"Priorizar correcao de `{top['issue']}` na coluna `{top['column']}`.")
    dedup = []
    seen = set()
    for p in plan:
        if p not in seen:
            dedup.append(p)
            seen.add(p)
    return dedup[:8]


def compute_column_quality(df: pd.DataFrame, violations: pd.DataFrame, mixed_cols: List[str]) -> pd.DataFrame:
    rows = max(len(df), 1)
    vio_map = violations.groupby("column").size().to_dict() if len(violations) > 0 else {}
    result = []
    for col in df.columns:
        missing_pct = float(df[col].isna().mean() * 100)
        unique_ratio = float(df[col].nunique(dropna=True) / max(df[col].notna().sum(), 1))
        constant_penalty = 25.0 if df[col].nunique(dropna=False) <= 1 else 0.0
        mixed_penalty = 20.0 if col in mixed_cols else 0.0
        vio = int(vio_map.get(col, 0))
        vio_pct = (vio / rows) * 100
        score = 100.0 - min(50.0, missing_pct * 0.5) - constant_penalty - mixed_penalty - min(30.0, vio_pct * 0.7)
        score -= 5.0 if unique_ratio >= 0.99 else 0.0
        score = max(0.0, min(100.0, score))
        status = "Verde" if score >= 85 else "Amarelo" if score >= 70 else "Vermelho"
        result.append({"column": col, "score": round(score, 2), "status": status, "missing_pct": round(missing_pct, 2), "violations": vio})
    return pd.DataFrame(result).sort_values("score")


def build_issue_catalog(df: pd.DataFrame, quality_report: dict, violations: pd.DataFrame, missing_by_col: pd.Series) -> pd.DataFrame:
    issues = []
    rank = {"critical": 0, "high": 1, "medium": 2, "low": 3}

    for col, pct in missing_by_col.items():
        if pct >= 30:
            issues.append(
                {
                    "category": "Completude",
                    "issue": "Alta ausencia",
                    "column": col,
                    "priority": "high",
                    "priority_rank": rank["high"],
                    "affected_rows": int(df[col].isna().sum()),
                    "affected_pct": round(float(pct), 2),
                    "suggestion": "Definir imputacao ou tornar campo obrigatorio na origem.",
                }
            )

    if quality_report["duplicates"] > 0:
        pri = "high" if quality_report["duplicate_ratio"] > 0.1 else "medium"
        issues.append(
            {
                "category": "Unicidade",
                "issue": "Duplicidade de linhas",
                "column": "(linha)",
                "priority": pri,
                "priority_rank": rank[pri],
                "affected_rows": int(quality_report["duplicates"]),
                "affected_pct": round(quality_report["duplicate_ratio"] * 100, 2),
                "suggestion": "Aplicar chave unica e deduplicacao.",
            }
        )

    for col in quality_report["mixed_cols"][:8]:
        issues.append(
            {
                "category": "Consistencia",
                "issue": "Tipo misto",
                "column": col,
                "priority": "medium",
                "priority_rank": rank["medium"],
                "affected_rows": int(df[col].notna().sum()),
                "affected_pct": None,
                "suggestion": "Padronizar formato em ETL e validacao de entrada.",
            }
        )

    if len(violations) > 0:
        grouped = (
            violations.groupby(["column", "rule", "priority"], dropna=False)
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
        )
        for _, row in grouped.head(50).iterrows():
            pri = str(row["priority"])
            issues.append(
                {
                    "category": "Validade",
                    "issue": f"Regra {row['rule']} violada",
                    "column": row["column"],
                    "priority": pri,
                    "priority_rank": rank.get(pri, 2),
                    "affected_rows": int(row["count"]),
                    "affected_pct": round((int(row["count"]) / max(len(df), 1)) * 100, 2),
                    "suggestion": "Corrigir registros invalidados pela regra configurada.",
                }
            )

    if not issues:
        issues.append(
            {
                "category": "Geral",
                "issue": "Nenhuma inconsistencia critica detectada",
                "column": "-",
                "priority": "low",
                "priority_rank": 3,
                "affected_rows": 0,
                "affected_pct": 0.0,
                "suggestion": "Manter monitoramento continuo.",
            }
        )

    return pd.DataFrame(issues)


def quality_status(score: float) -> str:
    if score >= 85:
        return "Verde"
    if score >= 70:
        return "Amarelo"
    return "Vermelho"


def render_quality_overview(quality_report: dict, groups: dict[str, List[str]]) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Score Qualidade", f"{quality_report['score']:.1f}/100")
    c2.metric("Semaforo", quality_status(quality_report["score"]))
    c3.metric("Duplicados", f"{quality_report['duplicates']:,}".replace(",", "."))
    c4.metric("Outlier Ratio", f"{quality_report['outlier_ratio'] * 100:.2f}%")

    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=quality_report["score"],
            title={"text": "Indice de Qualidade"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#16A34A" if quality_report["score"] >= 85 else "#D97706" if quality_report["score"] >= 70 else "#DC2626"},
                "steps": [
                    {"range": [0, 50], "color": "#FEE2E2"},
                    {"range": [50, 70], "color": "#FEF3C7"},
                    {"range": [70, 85], "color": "#DBEAFE"},
                    {"range": [85, 100], "color": "#DCFCE7"},
                ],
            },
        )
    )
    gauge.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=20))

    pillars_df = pd.DataFrame({"Pilar": list(quality_report["pillars"].keys()), "Score": list(quality_report["pillars"].values())})
    fig_pillars = px.bar(
        pillars_df,
        x="Pilar",
        y="Score",
        color="Score",
        title="Score por Pilar",
        range_color=[0, 100],
        color_continuous_scale=["#DC2626", "#D97706", "#16A34A"],
    )

    left, right = st.columns(2)
    with left:
        st.plotly_chart(gauge, use_container_width=True)
    with right:
        st.plotly_chart(fig_pillars, use_container_width=True)

    type_df = pd.DataFrame(
        {
            "Tipo": ["Numericas", "Categoricas", "Datas"],
            "Quantidade": [len(groups["numeric"]), len(groups["categorical"]), len(groups["datetime"])],
        }
    )
    fig_types = px.pie(type_df, names="Tipo", values="Quantidade", title="Composicao de Tipos")
    st.plotly_chart(fig_types, use_container_width=True)


def render_global_filters(df: pd.DataFrame, groups: dict[str, List[str]]) -> Tuple[pd.DataFrame, List[str]]:
    st.sidebar.markdown("---")
    st.sidebar.subheader("Filtros Globais")
    cols = st.sidebar.multiselect("Selecionar colunas para filtrar", options=df.columns.tolist(), default=[])
    filtered = df.copy()
    active = []

    for col in cols:
        if col in groups["numeric"]:
            non_null = filtered[col].dropna()
            if len(non_null) == 0:
                continue
            min_v = float(non_null.min())
            max_v = float(non_null.max())
            if min_v == max_v:
                continue
            chosen = st.sidebar.slider(f"{col} (intervalo)", min_value=min_v, max_value=max_v, value=(min_v, max_v), key=f"flt_num_{col}")
            filtered = filtered[(filtered[col].isna()) | ((filtered[col] >= chosen[0]) & (filtered[col] <= chosen[1]))]
            active.append(f"{col}: {chosen[0]:.2f} ate {chosen[1]:.2f}")
        elif col in groups["datetime"]:
            valid = pd.to_datetime(filtered[col], errors="coerce", dayfirst=True).dropna()
            if len(valid) == 0:
                continue
            dmin, dmax = valid.min().date(), valid.max().date()
            chosen = st.sidebar.date_input(f"{col} (periodo)", value=(dmin, dmax), key=f"flt_dt_{col}")
            if isinstance(chosen, tuple) and len(chosen) == 2:
                start, end = chosen
                dt = pd.to_datetime(filtered[col], errors="coerce", dayfirst=True)
                filtered = filtered[(dt.isna()) | ((dt.dt.date >= start) & (dt.dt.date <= end))]
                active.append(f"{col}: {start} ate {end}")
        else:
            values = filtered[col].fillna("NULO").astype(str)
            opts = values.value_counts().head(80).index.tolist()
            selected = st.sidebar.multiselect(f"{col} (categorias)", options=opts, default=opts, key=f"flt_cat_{col}")
            filtered = filtered[values.isin(selected)]
            active.append(f"{col}: {len(selected)} categorias")

    return filtered, active


def render_auto_charts(df: pd.DataFrame, groups: dict[str, List[str]], top_corr: pd.DataFrame) -> None:
    st.markdown("**Graficos automaticos por perfil de dados**")

    if groups["numeric"]:
        vars_ = df[groups["numeric"]].var(numeric_only=True).sort_values(ascending=False)
        top_nums = vars_.index[: min(3, len(vars_))].tolist()
        if top_nums:
            c = st.columns(len(top_nums))
            for i, col in enumerate(top_nums):
                fig = px.histogram(df, x=col, nbins=35, title=f"Distribuicao - {col}", marginal="box")
                c[i].plotly_chart(fig, use_container_width=True)
            fig_box = px.box(df[top_nums], y=top_nums, title="Comparativo de dispersao")
            st.plotly_chart(fig_box, use_container_width=True)

    if groups["categorical"]:
        chosen = []
        for col in groups["categorical"]:
            n = df[col].nunique(dropna=True)
            if 2 <= n <= 30:
                chosen.append((col, n))
        chosen = [x[0] for x in sorted(chosen, key=lambda t: t[1], reverse=True)[:3]]
        if chosen:
            c = st.columns(len(chosen))
            for i, col in enumerate(chosen):
                counts = df[col].fillna("NULO").astype(str).value_counts().head(12).reset_index()
                counts.columns = [col, "quantidade"]
                fig = px.bar(counts, x=col, y="quantidade", title=f"Top categorias - {col}", text="quantidade")
                c[i].plotly_chart(fig, use_container_width=True)

    if groups["datetime"] and groups["numeric"]:
        date_col = max(groups["datetime"], key=lambda x: df[x].notna().sum())
        metric_col = max(groups["numeric"], key=lambda x: df[x].var(skipna=True) if pd.notna(df[x].var(skipna=True)) else -1)
        comp = period_comparison(df, date_col, metric_col)
        if comp:
            fig = px.line(comp["series"], x=date_col, y=metric_col, markers=True, title=f"Serie temporal de {metric_col}")
            st.plotly_chart(fig, use_container_width=True)

    if not top_corr.empty:
        c1 = top_corr.iloc[0]["variavel_1"]
        c2 = top_corr.iloc[0]["variavel_2"]
        base = df[[c1, c2]].dropna().head(5000)
        if len(base) >= 10:
            fig = px.scatter(base, x=c1, y=c2, title=f"Relacao entre {c1} e {c2}", opacity=0.7)
            st.plotly_chart(fig, use_container_width=True)


def suggest_best_k(x_scaled: np.ndarray) -> Optional[Tuple[int, float]]:
    max_k = min(8, len(x_scaled) - 1)
    if max_k < 2:
        return None
    best_k = 2
    best_score = -1.0
    for k in range(2, max_k + 1):
        model = KMeans(n_clusters=k, random_state=SEED, n_init="auto")
        labels = model.fit_predict(x_scaled)
        if len(np.unique(labels)) < 2:
            continue
        score = silhouette_score(x_scaled, labels)
        if score > best_score:
            best_k, best_score = k, score
    return (best_k, float(best_score)) if best_score >= 0 else None


def run_unsupervised_ml(df: pd.DataFrame, numeric_cols: List[str], contamination: float = 0.05) -> Tuple[Optional[dict], pd.DataFrame]:
    st.subheader("Machine Learning Sem Alvo")
    if len(numeric_cols) < 2:
        st.info("ML sem alvo requer pelo menos 2 colunas numericas.")
        return None, pd.DataFrame()
    ml_base = df[numeric_cols].copy().dropna(how="all")
    if len(ml_base) < 20:
        st.info("Use ao menos 20 linhas para clusterizacao/anomalias.")
        return None, pd.DataFrame()
    if len(ml_base) > MAX_ML_ROWS:
        ml_base = ml_base.sample(MAX_ML_ROWS, random_state=SEED)
        st.caption(f"ML sem alvo executado em amostra de {MAX_ML_ROWS} linhas.")

    x = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(ml_base))
    k_res = suggest_best_k(x)
    if k_res is None:
        st.warning("Nao foi possivel estimar clusters estaveis.")
        return None, pd.DataFrame()
    best_k, best_score = k_res
    clusters = KMeans(n_clusters=best_k, random_state=SEED, n_init="auto").fit_predict(x)
    st.markdown(f"**Clusterizacao automatica:** melhor k = `{best_k}` (silhouette = `{best_score:.3f}`).")

    counts = pd.Series(clusters, name="cluster").value_counts().sort_index().reset_index()
    counts.columns = ["Cluster", "Quantidade"]
    st.plotly_chart(px.bar(counts, x="Cluster", y="Quantidade", text="Quantidade", title="Distribuicao por Cluster"), use_container_width=True)

    pca = PCA(n_components=2, random_state=SEED).fit_transform(x)
    proj_df = pd.DataFrame({"PCA 1": pca[:, 0], "PCA 2": pca[:, 1], "Cluster": clusters.astype(str)})
    st.plotly_chart(px.scatter(proj_df, x="PCA 1", y="PCA 2", color="Cluster", title="Mapa de Clusters (PCA 2D)"), use_container_width=True)

    anom_model = IsolationForest(contamination=contamination, random_state=SEED)
    flags = anom_model.fit_predict(x)
    scores = anom_model.decision_function(x)
    out = ml_base.copy()
    out["cluster"] = clusters
    out["anomalia"] = np.where(flags == -1, "Sim", "Nao")
    out["score_anomalia"] = scores
    anomalias_df = out[out["anomalia"] == "Sim"].sort_values("score_anomalia")
    st.metric("Registros potencialmente anomalos", int(len(anomalias_df)))
    if len(anomalias_df):
        st.dataframe(anomalias_df.head(20), use_container_width=True)
    else:
        st.success("Nenhuma anomalia relevante detectada.")
    return {
        "best_k": int(best_k),
        "silhouette": float(best_score),
        "anomalias": int(len(anomalias_df)),
        "contamination": float(contamination),
    }, anomalias_df


def infer_problem_type(target: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(target) and target.nunique(dropna=True) > 10:
        return "regression"
    return "classification"


def detect_leakage(x: pd.DataFrame, y: pd.Series, target_col: str) -> List[dict]:
    flags = []
    y_non_null = y.dropna()
    t = target_col.lower()
    for col in x.columns:
        cl = col.lower()
        if cl == t or t in cl:
            flags.append({"column": col, "reason": "Nome da feature sugere leakage.", "severity": "high"})
        joined = pd.concat([x[col], y], axis=1).dropna()
        if len(joined) >= 30:
            same_ratio = float((joined.iloc[:, 0].astype(str) == joined.iloc[:, 1].astype(str)).mean())
            if same_ratio >= 0.98:
                flags.append({"column": col, "reason": "Feature quase identica ao alvo.", "severity": "critical"})
        if pd.api.types.is_numeric_dtype(x[col]) and pd.api.types.is_numeric_dtype(y_non_null):
            joined_num = pd.concat([x[col], y], axis=1).dropna()
            if len(joined_num) >= 30:
                corr = joined_num.iloc[:, 0].corr(joined_num.iloc[:, 1])
                if pd.notna(corr) and abs(float(corr)) >= 0.98:
                    flags.append({"column": col, "reason": f"Correlacao extrema com alvo ({corr:.3f}).", "severity": "high"})
    dedup = []
    seen = set()
    for item in flags:
        key = (item["column"], item["reason"])
        if key not in seen:
            dedup.append(item)
            seen.add(key)
    return dedup


def run_supervised_ml(df: pd.DataFrame, target_col: str) -> Optional[dict]:
    st.subheader("Modelo Preditivo (Opcional)")
    if df.shape[1] < 2:
        st.info("Necessario pelo menos duas colunas para modelo supervisionado.")
        return None
    if target_col == "(nao usar)":
        st.caption("Selecione uma coluna alvo para ativar o treinamento.")
        return None

    features = [c for c in df.columns if c != target_col]
    model_df = df[features + [target_col]].copy().dropna(subset=[target_col])
    if len(model_df) < 30:
        st.warning("Poucos registros com alvo preenchido (minimo recomendado: 30).")
        return None
    if len(model_df) > MAX_ML_ROWS:
        model_df = model_df.sample(MAX_ML_ROWS, random_state=SEED)
        st.caption(f"Treinamento supervisionado executado em amostra de {MAX_ML_ROWS} linhas.")

    x = model_df[features]
    y = model_df[target_col]
    leakage = detect_leakage(x, y, target_col)
    leak_cols = sorted(list({item["column"] for item in leakage}))
    if leakage:
        st.warning("Possivel leakage detectado. Colunas abaixo removidas automaticamente:")
        st.dataframe(pd.DataFrame(leakage), use_container_width=True)
        x = x.drop(columns=[c for c in leak_cols if c in x.columns])
    if x.shape[1] == 0:
        st.error("Todas as features foram removidas por risco de leakage.")
        return None

    num = x.select_dtypes(include=np.number).columns.tolist()
    cat = [c for c in x.columns if c not in num]
    preprocess = ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num),
            ("cat", Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat),
        ],
        remainder="drop",
    )

    kind = infer_problem_type(y)
    if kind == "classification":
        if y.nunique(dropna=True) < 2:
            st.warning("Alvo para classificacao precisa ter pelo menos 2 classes.")
            return None
        class_counts = y.value_counts(dropna=True)
        min_count = int(class_counts.min()) if len(class_counts) else 1
        cv_folds = int(max(2, min(5, min_count)))
        strat = y if min_count >= 2 and y.nunique(dropna=True) <= 30 else None
        model = RandomForestClassifier(n_estimators=300, random_state=SEED, class_weight="balanced_subsample")
        pipe = Pipeline(steps=[("preprocess", preprocess), ("model", model)])
        cv = cross_validate(pipe, x, y, cv=cv_folds, scoring={"acc": "accuracy", "f1": "f1_weighted"}, error_score="raise")
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=SEED, stratify=strat)
        pipe.fit(x_train, y_train)
        pred = pipe.predict(x_test)
        hold_acc = accuracy_score(y_test, pred)
        hold_f1 = f1_score(y_test, pred, average="weighted")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("CV Acuracia", f"{np.mean(cv['test_acc']):.3f}")
        c2.metric("CV F1", f"{np.mean(cv['test_f1']):.3f}")
        c3.metric("Holdout Acuracia", f"{hold_acc:.3f}")
        c4.metric("Holdout F1", f"{hold_f1:.3f}")
        sample_x = x_test.sample(min(len(x_test), 1200), random_state=SEED) if len(x_test) > 1200 else x_test
        sample_y = y_test.loc[sample_x.index]
        imp = permutation_importance(pipe, sample_x, sample_y, scoring="f1_weighted", n_repeats=5, random_state=SEED)
        imp_df = pd.DataFrame({"feature": sample_x.columns, "importance": imp.importances_mean}).sort_values("importance", ascending=False)
        st.plotly_chart(px.bar(imp_df.head(12), x="feature", y="importance", title="Top features (permutation importance)"), use_container_width=True)
        st.success("Classificacao treinada com validacao cruzada e explicabilidade.")
        return {
            "problem_type": "classification",
            "target_col": target_col,
            "cv_accuracy": float(np.mean(cv["test_acc"])),
            "cv_f1": float(np.mean(cv["test_f1"])),
            "holdout_accuracy": float(hold_acc),
            "holdout_f1": float(hold_f1),
            "removed_leakage_features": leak_cols,
        }

    cv_folds = 5 if len(x) >= 100 else 3
    model = RandomForestRegressor(n_estimators=300, random_state=SEED)
    pipe = Pipeline(steps=[("preprocess", preprocess), ("model", model)])
    cv = cross_validate(
        pipe,
        x,
        y,
        cv=cv_folds,
        scoring={"r2": "r2", "rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error"},
        error_score="raise",
    )
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=SEED)
    pipe.fit(x_train, y_train)
    pred = pipe.predict(x_test)
    hold_mae = mean_absolute_error(y_test, pred)
    hold_rmse = mean_squared_error(y_test, pred) ** 0.5
    hold_r2 = r2_score(y_test, pred)
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("CV R2", f"{np.mean(cv['test_r2']):.3f}")
    c2.metric("CV RMSE", f"{-np.mean(cv['test_rmse']):.3f}")
    c3.metric("CV MAE", f"{-np.mean(cv['test_mae']):.3f}")
    c4.metric("Holdout R2", f"{hold_r2:.3f}")
    c5.metric("Holdout RMSE", f"{hold_rmse:.3f}")
    c6.metric("Holdout MAE", f"{hold_mae:.3f}")
    sample_x = x_test.sample(min(len(x_test), 1200), random_state=SEED) if len(x_test) > 1200 else x_test
    sample_y = y_test.loc[sample_x.index]
    imp = permutation_importance(pipe, sample_x, sample_y, scoring="r2", n_repeats=5, random_state=SEED)
    imp_df = pd.DataFrame({"feature": sample_x.columns, "importance": imp.importances_mean}).sort_values("importance", ascending=False)
    st.plotly_chart(px.bar(imp_df.head(12), x="feature", y="importance", title="Top features (permutation importance)"), use_container_width=True)
    st.success("Regressao treinada com validacao cruzada e explicabilidade.")
    return {
        "problem_type": "regression",
        "target_col": target_col,
        "cv_r2": float(np.mean(cv["test_r2"])),
        "cv_rmse": float(-np.mean(cv["test_rmse"])),
        "cv_mae": float(-np.mean(cv["test_mae"])),
        "holdout_r2": float(hold_r2),
        "holdout_rmse": float(hold_rmse),
        "holdout_mae": float(hold_mae),
        "removed_leakage_features": leak_cols,
    }


def generate_excel_export(
    df: pd.DataFrame,
    quality_report: dict,
    column_quality: pd.DataFrame,
    issue_catalog: pd.DataFrame,
    violations: pd.DataFrame,
    anomalias_df: pd.DataFrame,
    insights: List[str],
    recommendations: List[str],
) -> bytes:
    buffer = io.BytesIO()
    pillars_df = pd.DataFrame({"Pilar": list(quality_report["pillars"].keys()), "Score": list(quality_report["pillars"].values())})
    summary_df = pd.DataFrame(
        [
            {"Metrica": "Score geral", "Valor": quality_report["score"]},
            {"Metrica": "Nivel", "Valor": quality_report["level"]},
            {"Metrica": "Duplicados", "Valor": quality_report["duplicates"]},
            {"Metrica": "Outlier ratio", "Valor": quality_report["outlier_ratio"]},
        ]
    )
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="dados_filtrados", index=False)
        summary_df.to_excel(writer, sheet_name="resumo_qualidade", index=False)
        pillars_df.to_excel(writer, sheet_name="pilares", index=False)
        column_quality.to_excel(writer, sheet_name="qualidade_colunas", index=False)
        issue_catalog.to_excel(writer, sheet_name="catalogo_problemas", index=False)
        if len(violations) > 0:
            violations.head(MAX_EXPORT_ROWS).to_excel(writer, sheet_name="violacoes_regras", index=False)
        if len(anomalias_df) > 0:
            anomalias_df.head(MAX_EXPORT_ROWS).to_excel(writer, sheet_name="anomalias_ml", index=False)
        pd.DataFrame({"insight": insights}).to_excel(writer, sheet_name="insights", index=False)
        pd.DataFrame({"acao_recomendada": recommendations}).to_excel(writer, sheet_name="recomendacoes", index=False)
    buffer.seek(0)
    return buffer.getvalue()


def build_pdf_report(
    *,
    source_name: str,
    sheet_name: str,
    quality_report: dict,
    insights: List[str],
    recommendations: List[str],
    top_corr: pd.DataFrame,
    issue_catalog: pd.DataFrame,
    ml_unsup: Optional[dict],
    ml_sup: Optional[dict],
    version: int,
) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=36, rightMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("Relatorio Profissional AutoAnalista 2026", styles["Title"]))
    story.append(Paragraph(f"Arquivo: {source_name}", styles["Normal"]))
    story.append(Paragraph(f"Aba/Tabela: {sheet_name}", styles["Normal"]))
    story.append(Paragraph(f"Versao: v{version}", styles["Normal"]))
    story.append(Paragraph(f"Gerado em: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}", styles["Normal"]))
    story.append(Spacer(1, 10))

    story.append(Paragraph("Qualidade por pilares", styles["Heading2"]))
    quality_table = Table([["Pilar", "Score"]] + [[k, f"{v:.1f}"] for k, v in quality_report["pillars"].items()], colWidths=[230, 210])
    quality_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E79")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ]
        )
    )
    story.append(quality_table)
    story.append(Spacer(1, 10))

    story.append(Paragraph("Insights principais", styles["Heading2"]))
    for i in insights[:8]:
        story.append(Paragraph(f"- {i}", styles["Normal"]))
    story.append(Spacer(1, 8))

    story.append(Paragraph("Plano de acao", styles["Heading2"]))
    for r in recommendations[:8]:
        story.append(Paragraph(f"- {r}", styles["Normal"]))
    story.append(Spacer(1, 8))

    story.append(Paragraph("Correlacoes de destaque", styles["Heading2"]))
    if len(top_corr) > 0:
        data = [["Variavel 1", "Variavel 2", "Correlacao"]]
        for _, row in top_corr.head(8).iterrows():
            data.append([str(row["variavel_1"]), str(row["variavel_2"]), f"{row['correlacao']:.3f}"])
        table = Table(data, colWidths=[170, 170, 100])
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#3A6EA5")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ]
            )
        )
        story.append(table)
    else:
        story.append(Paragraph("Sem correlacoes calculaveis.", styles["Normal"]))
    story.append(Spacer(1, 8))

    story.append(Paragraph("Catalogo de problemas (top)", styles["Heading2"]))
    if len(issue_catalog) > 0:
        data = [["Prioridade", "Problema", "Coluna", "Afetados"]]
        for _, row in issue_catalog.sort_values(["priority_rank", "affected_rows"], ascending=[True, False]).head(8).iterrows():
            data.append([str(row["priority"]), str(row["issue"]), str(row["column"]), str(row["affected_rows"])])
        table = Table(data, colWidths=[90, 180, 120, 70])
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#7A4EAB")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ]
            )
        )
        story.append(table)
    else:
        story.append(Paragraph("Sem problemas catalogados.", styles["Normal"]))
    story.append(Spacer(1, 8))

    story.append(Paragraph("Resumo de Machine Learning", styles["Heading2"]))
    if ml_unsup:
        story.append(
            Paragraph(
                f"Sem alvo: k={ml_unsup['best_k']}, silhouette={ml_unsup['silhouette']:.3f}, anomalias={ml_unsup['anomalias']} (taxa={ml_unsup['contamination']:.2f}).",
                styles["Normal"],
            )
        )
    else:
        story.append(Paragraph("Sem resultado de ML sem alvo.", styles["Normal"]))
    if ml_sup:
        if ml_sup["problem_type"] == "classification":
            story.append(
                Paragraph(
                    f"Com alvo ({ml_sup['target_col']}): CV Acuracia={ml_sup['cv_accuracy']:.3f}, CV F1={ml_sup['cv_f1']:.3f}, Holdout Acuracia={ml_sup['holdout_accuracy']:.3f}.",
                    styles["Normal"],
                )
            )
        else:
            story.append(
                Paragraph(
                    f"Com alvo ({ml_sup['target_col']}): CV R2={ml_sup['cv_r2']:.3f}, CV RMSE={ml_sup['cv_rmse']:.3f}, Holdout R2={ml_sup['holdout_r2']:.3f}.",
                    styles["Normal"],
                )
            )
    else:
        story.append(Paragraph("Sem resultado supervisionado.", styles["Normal"]))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


def main() -> None:
    ensure_data_storage()
    st.sidebar.title("AutoAnalista 2026")
    theme = st.sidebar.selectbox("Tema visual", options=["Escuro", "Claro"], index=0)
    apply_theme(theme)

    auth = login_panel()
    if auth is None:
        st.title("AutoAnalista de Dados 2026")
        st.info("Faca login para iniciar as analises.")
        st.stop()

    role = auth["role"]
    perms = ROLE_PERMISSIONS[role]
    area = st.sidebar.selectbox("Area de negocio", options=["Geral", "Financeiro", "Vendas", "Operacoes", "RH"], index=0)

    st.title("AutoAnalista de Dados 2026")
    st.caption("Analista profissional com qualidade, insights executivos, ML explicavel e governanca de historico.")

    uploaded = st.file_uploader("Envie sua planilha", type=SUPPORTED_TYPES)
    if uploaded is None:
        hist = load_history()
        if hist:
            st.subheader("Historico recente")
            st.dataframe(pd.DataFrame(hist).tail(20).sort_values("timestamp", ascending=False), use_container_width=True)
        else:
            st.info("Aguardando arquivo para iniciar.")
        st.stop()

    prog = st.progress(0, text="Iniciando leitura do arquivo...")
    try:
        file_bytes = uploaded.getvalue()
        workbook = read_workbook(file_bytes, uploaded.name)
    except Exception as exc:
        st.error("Nao foi possivel abrir o arquivo.")
        st.markdown("**Como corrigir:**")
        st.markdown("- Abra o arquivo no Excel/LibreOffice e salve como `.xlsx`.")
        st.markdown("- Verifique se o arquivo nao esta protegido por senha.")
        st.markdown("- Se for CSV, confirme separador e codificacao UTF-8.")
        st.code(str(exc))
        st.stop()

    prog.progress(20, text="Arquivo lido. Preparando abas...")
    if not workbook:
        st.warning("O arquivo nao contem abas/tabelas legiveis.")
        st.stop()

    if len(workbook) == 1:
        sheet = list(workbook.keys())[0]
        st.caption(f"Tabela detectada automaticamente: `{sheet}`")
    else:
        sheet = st.selectbox("Selecione a aba/tabela", options=list(workbook.keys()))

    raw_df = workbook[sheet].copy()
    if raw_df.empty:
        st.warning("A aba selecionada esta vazia.")
        st.stop()

    prog.progress(35, text="Convertendo tipos e preparando perfil...")
    df_coerced, notes = coerce_data_types(raw_df)
    groups_coerced = get_column_groups(df_coerced)

    custom_rules = render_custom_rules_editor(
        df_coerced.columns.tolist(),
        perms["rules"],
        username=auth["username"],
        area=area,
    )
    filtered_df, active_filters = render_global_filters(df_coerced, groups_coerced)
    if filtered_df.empty:
        st.warning("Os filtros removeram todos os registros. Ajuste os filtros.")
        st.stop()

    if "analysis_ready" not in st.session_state:
        st.session_state.analysis_ready = False
    if "analysis_key" not in st.session_state:
        st.session_state.analysis_key = None
    if "analysis_bundle" not in st.session_state:
        st.session_state.analysis_bundle = None
    if "ml_cache" not in st.session_state:
        st.session_state.ml_cache = {}
    if "export_cache" not in st.session_state:
        st.session_state.export_cache = {}

    file_hash = hashlib.sha256(file_bytes).hexdigest()
    analysis_payload = {
        "file_hash": file_hash,
        "file_name": uploaded.name,
        "sheet": sheet,
        "area": area,
        "filters": active_filters,
        "rules": custom_rules,
        "rows": len(filtered_df),
    }
    analysis_key = hash_text(json.dumps(analysis_payload, ensure_ascii=False, sort_keys=True))

    if st.session_state.analysis_key != analysis_key:
        st.session_state.analysis_ready = False

    run_analysis = st.sidebar.button("Executar Analise", type="primary", use_container_width=True)
    st.sidebar.caption("A analise so recalcula quando voce clica no botao acima.")

    if run_analysis:
        prog.progress(50, text="Executando diagnostico de qualidade...")
        analysis_df = filtered_df
        sampled = False
        if len(analysis_df) > MAX_ANALYSIS_ROWS:
            analysis_df = analysis_df.sample(MAX_ANALYSIS_ROWS, random_state=SEED)
            sampled = True

        groups = get_column_groups(analysis_df)
        v_auto = run_auto_validations(analysis_df, groups)
        v_custom = run_custom_validations(analysis_df, custom_rules)
        violations = pd.concat([v_auto, v_custom], ignore_index=True) if len(v_auto) + len(v_custom) > 0 else pd.DataFrame()
        quality = compute_quality_report(analysis_df, groups, violations)
        top_corr = strongest_correlations(analysis_df, top_n=10)
        kpis = detect_kpis(analysis_df, groups)
        insights = generate_professional_insights(analysis_df, groups, quality, top_corr, kpis)
        missing_by_col = (analysis_df.isna().mean() * 100).sort_values(ascending=False)
        issue_catalog = build_issue_catalog(analysis_df, quality, violations, missing_by_col)
        column_quality = compute_column_quality(analysis_df, violations, quality["mixed_cols"])
        recommendations = build_action_plan(area, quality, issue_catalog)

        prog.progress(70, text="Registrando historico/versionamento...")
        history = load_history()
        fingerprint = f"{auth['username']}|{analysis_key}"
        if st.session_state.get("last_logged_fingerprint") != fingerprint:
            hist_entry = register_history(
                history,
                user=auth["username"],
                role=auth["role"],
                file_name=uploaded.name,
                sheet_name=sheet,
                rows=len(analysis_df),
                cols=analysis_df.shape[1],
                score=quality["score"],
            )
            st.session_state.last_logged_fingerprint = fingerprint
        else:
            same = [h for h in history if h.get("file_name") == uploaded.name and h.get("sheet_name") == sheet]
            hist_entry = same[-1] if same else {"version": 1}

        st.session_state.analysis_bundle = {
            "analysis_df": analysis_df,
            "sampled": sampled,
            "groups": groups,
            "violations": violations,
            "quality": quality,
            "top_corr": top_corr,
            "kpis": kpis,
            "insights": insights,
            "missing_by_col": missing_by_col,
            "issue_catalog": issue_catalog,
            "column_quality": column_quality,
            "recommendations": recommendations,
            "version": int(hist_entry.get("version", 1)),
        }
        st.session_state.analysis_key = analysis_key
        st.session_state.analysis_ready = True
        prog.progress(100, text="Analise concluida.")

    if not st.session_state.analysis_ready or st.session_state.analysis_bundle is None or st.session_state.analysis_key != analysis_key:
        prog.empty()
        st.info("Configure filtros/regras e clique em `Executar Analise` para processar a base.")
        st.dataframe(filtered_df.head(40), use_container_width=True)
        st.stop()

    bundle = st.session_state.analysis_bundle
    analysis_df = bundle["analysis_df"]
    sampled = bundle["sampled"]
    groups = bundle["groups"]
    violations = bundle["violations"]
    quality = bundle["quality"]
    top_corr = bundle["top_corr"]
    kpis = bundle["kpis"]
    insights = bundle["insights"]
    missing_by_col = bundle["missing_by_col"]
    issue_catalog = bundle["issue_catalog"]
    column_quality = bundle["column_quality"]
    recommendations = bundle["recommendations"]
    version = bundle["version"]

    prog.empty()
    if sampled:
        st.info(
            f"Base grande detectada: analises avancadas executadas em amostra de {MAX_ANALYSIS_ROWS} linhas para performance."
        )
    if active_filters:
        st.caption("Filtros ativos: " + " | ".join(active_filters))
    if notes:
        st.caption("Conversoes automaticas: " + " | ".join(notes[:8]))

    tabs = st.tabs(["Resumo", "Qualidade", "Insights", "ML", "Relatorio"])

    with tabs[0]:
        st.subheader("Resumo Executivo")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Linhas", f"{len(analysis_df):,}".replace(",", "."))
        c2.metric("Colunas", f"{analysis_df.shape[1]:,}".replace(",", "."))
        c3.metric("Ausencia", f"{quality['missing_ratio'] * 100:.2f}%")
        c4.metric("Score", f"{quality['score']:.1f}")
        c5.metric("Semaforo", quality_status(quality["score"]))
        render_quality_overview(quality, groups)
        st.subheader("Preview")
        st.dataframe(analysis_df.head(80), use_container_width=True)

    with tabs[1]:
        st.subheader("Qualidade de Dados Profissional")
        st.markdown("**Catalogo de problemas (prioridade)**")
        st.dataframe(issue_catalog.sort_values(["priority_rank", "affected_rows"], ascending=[True, False]), use_container_width=True)
        st.markdown("**Semaforo por coluna**")
        st.dataframe(column_quality, use_container_width=True)
        if (missing_by_col > 0).any():
            miss_df = missing_by_col.reset_index()
            miss_df.columns = ["coluna", "percentual_ausente"]
            st.plotly_chart(
                px.bar(miss_df.head(20), x="coluna", y="percentual_ausente", title="Percentual de ausencia por coluna (Top 20)"),
                use_container_width=True,
            )

    with tabs[2]:
        st.subheader("Insights e Visualizacoes")
        st.markdown("**Insights automaticos**")
        for i in insights:
            st.markdown(f"- {i}")
        st.markdown("**Plano de acao recomendado**")
        for r in recommendations:
            st.markdown(f"- {r}")
        st.markdown("**KPIs detectados automaticamente**")
        if kpis:
            cols = st.columns(len(kpis))
            for i, item in enumerate(kpis):
                delta = item["delta_text"] if item["delta_text"] else None
                cols[i].metric(item["name"], f"{item['metric']:.2f}", delta=delta)
                if item["alert"]:
                    cols[i].caption(item["alert"])
        else:
            st.info("Sem KPIs suficientes para deteccao automatica.")
        render_auto_charts(analysis_df, groups, top_corr)
        if len(top_corr) > 0:
            st.markdown("**Correlacoes de destaque**")
            st.dataframe(top_corr, use_container_width=True)
            corr_matrix = analysis_df[groups["numeric"]].corr(numeric_only=True)
            st.plotly_chart(px.imshow(corr_matrix, text_auto=True, aspect="auto", title="Matriz de correlacao"), use_container_width=True)

    ml_unsup = None
    ml_sup = None
    anomalias_df = pd.DataFrame()
    with tabs[3]:
        if perms["ml"]:
            st.caption("Execucao sob demanda: rode ML apenas quando necessario.")
            contamination = st.slider(
                "Taxa de anomalias (ML sem alvo)",
                min_value=0.01,
                max_value=0.20,
                value=0.05,
                step=0.01,
                key=f"contamination_{analysis_key}",
            )
            target_col = st.selectbox(
                "Coluna alvo (ML supervisionado)",
                options=["(nao usar)"] + analysis_df.columns.tolist(),
                key=f"target_{analysis_key}",
            )

            c1, c2 = st.columns(2)
            run_unsup = c1.button("Executar ML Sem Alvo", use_container_width=True, key=f"run_unsup_{analysis_key}")
            run_sup = c2.button("Executar ML Supervisionado", use_container_width=True, key=f"run_sup_{analysis_key}")

            unsup_cache_key = f"{analysis_key}::unsup::{contamination:.2f}"
            sup_cache_key = f"{analysis_key}::sup::{target_col}"

            if run_unsup:
                ml_unsup, anomalias_df = run_unsupervised_ml(analysis_df, groups["numeric"], contamination=contamination)
                st.session_state.ml_cache[unsup_cache_key] = {"summary": ml_unsup, "anomalias": anomalias_df}
            elif unsup_cache_key in st.session_state.ml_cache:
                cached = st.session_state.ml_cache[unsup_cache_key]
                ml_unsup = cached["summary"]
                anomalias_df = cached["anomalias"]
                st.info("Resultado de ML sem alvo carregado do cache desta configuracao.")
                if ml_unsup:
                    st.metric("Anomalias detectadas (cache)", ml_unsup["anomalias"])

            if run_sup:
                ml_sup = run_supervised_ml(analysis_df, target_col=target_col)
                st.session_state.ml_cache[sup_cache_key] = {"summary": ml_sup}
            elif sup_cache_key in st.session_state.ml_cache:
                cached_sup = st.session_state.ml_cache[sup_cache_key]
                ml_sup = cached_sup["summary"]
                if ml_sup:
                    st.info("Resultado de ML supervisionado carregado do cache desta configuracao.")
                    st.json(ml_sup)
        else:
            st.info("Perfil viewer sem permissao para executar ML.")

    with tabs[4]:
        st.subheader("Relatorios e Historico")
        st.markdown(f"Versao atual do relatorio: **v{version}**")
        if perms["export"]:
            export_key = f"{analysis_key}::exports"
            build_exports = st.button("Preparar Exportacoes", type="primary", use_container_width=True, key=f"prep_export_{analysis_key}")
            if build_exports:
                with st.spinner("Gerando pacotes de exportacao..."):
                    excel_bytes = generate_excel_export(
                        analysis_df, quality, column_quality, issue_catalog, violations, anomalias_df, insights, recommendations
                    )
                    csv_bytes = (
                        violations.head(MAX_EXPORT_ROWS).to_csv(index=False).encode("utf-8")
                        if len(violations) > 0
                        else "".encode("utf-8")
                    )
                    pdf_bytes = build_pdf_report(
                        source_name=uploaded.name,
                        sheet_name=sheet,
                        quality_report=quality,
                        insights=insights,
                        recommendations=recommendations,
                        top_corr=top_corr,
                        issue_catalog=issue_catalog,
                        ml_unsup=ml_unsup,
                        ml_sup=ml_sup,
                        version=version,
                    )
                    st.session_state.export_cache[export_key] = {
                        "excel_bytes": excel_bytes,
                        "csv_bytes": csv_bytes,
                        "pdf_bytes": pdf_bytes,
                    }
                    st.success("Exportacoes prontas para download.")

            export_bundle = st.session_state.export_cache.get(export_key)
            safe_sheet = "".join(ch if ch.isalnum() or ch in ["_", "-"] else "_" for ch in sheet)[:60]
            base_name = Path(uploaded.name).stem
            st.download_button(
                "Baixar Relatorio PDF",
                data=export_bundle["pdf_bytes"] if export_bundle else b"",
                file_name=f"relatorio_{base_name}_{safe_sheet}_v{version}.pdf",
                mime="application/pdf",
                use_container_width=True,
                disabled=(export_bundle is None),
            )
            st.download_button(
                "Baixar Pacote Excel de Evidencias",
                data=export_bundle["excel_bytes"] if export_bundle else b"",
                file_name=f"evidencias_{base_name}_{safe_sheet}_v{version}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
                disabled=(export_bundle is None),
            )
            st.download_button(
                "Baixar CSV de Violacoes",
                data=export_bundle["csv_bytes"] if export_bundle else b"",
                file_name=f"violacoes_{base_name}_{safe_sheet}_v{version}.csv",
                mime="text/csv",
                use_container_width=True,
                disabled=(export_bundle is None or len(violations) == 0),
            )
        else:
            st.info("Perfil viewer sem permissao de exportacao.")

        st.markdown("**Historico de analises**")
        hist_df = pd.DataFrame(load_history())
        if len(hist_df) > 0:
            st.dataframe(hist_df.sort_values("timestamp", ascending=False).head(50), use_container_width=True)
        else:
            st.caption("Sem registros no historico ainda.")


if __name__ == "__main__":
    main()
