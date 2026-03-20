import io
import os
import re
import sqlite3
import unicodedata
from datetime import datetime
from functools import wraps

import numpy as np
import pandas as pd
from flask import Flask, flash, jsonify, redirect, render_template, request, send_file, url_for
from flask_login import LoginManager, UserMixin, current_user, login_required, login_user, logout_user
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads", "excels")
PROCESSED_FOLDER = os.path.join(BASE_DIR, "processed", "pickle")
DATA_FOLDER = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(DATA_FOLDER, "app.db")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)
os.makedirs(DATA_FOLDER, exist_ok=True)

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["SECRET_KEY"] = "IND_CONTROL_PERSONA_SECRET_2026"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

MB = 1024 * 1024
app.config["MAX_CONTENT_LENGTH"] = 100 * MB
app.config["MAX_FORM_MEMORY_SIZE"] = 100 * MB
app.config["MAX_FORM_PARTS"] = 10000

ALLOWED_EXTENSIONS = {"xlsx", "xls"}

login_manager = LoginManager()
login_manager.login_view = "login"
login_manager.init_app(app)


class AppUser(UserMixin):
    def __init__(self, user_id, username, password_hash, role, display_name):
        self.id = user_id
        self.username = username
        self.password_hash = password_hash
        self.role = role
        self.display_name = display_name

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)


USERS = {
    "admin": AppUser("1", "admin", generate_password_hash("admin123"), "admin", "Administrador"),
    "usuario": AppUser("2", "usuario", generate_password_hash("usuario123"), "viewer", "Visualizador"),
}
USERS_BY_ID = {u.id: u for u in USERS.values()}

MONTHS = {
    1: "Ene", 2: "Feb", 3: "Mar", 4: "Abr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Ago", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dic"
}

DATAFRAME_CACHE = {
    "df": None,
    "period_df": None,
    "numeric_cache": {},
    "current_dataset_id": None,
    "current_dataset_ids": [],
    "current_dataset_key": "",
    "info": {
        "loaded": False,
        "filename": "",
        "rows": 0,
        "cols": 0,
        "loaded_at": "",
        "date_from": "",
        "date_to": "",
        "selected_count": 0,
        "counts": {
            "base": 0,
            "indicador": 0,
            "totales": 0,
            "haber_permanante": 0,
            "haber_no_permanante": 0,
            "value_usable": 0
        },
        "anios": [],
        "meses": [{"value": i, "label": MONTHS[i]} for i in range(1, 13)],
        "value_columns": [],
        "group_columns": [],
        "default_value_col": "",
        "default_group_col": ""
    }
}


def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def table_exists(conn, table_name):
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,)
    ).fetchone()
    return row is not None


def get_table_columns(conn, table_name):
    if not table_exists(conn, table_name):
        return []
    rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    return [r["name"] for r in rows]


def ensure_column(conn, table_name, column_name, column_def):
    columns = get_table_columns(conn, table_name)
    if column_name not in columns:
        conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_def}")


def init_db():
    conn = get_conn()

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS datasets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            original_name TEXT NOT NULL DEFAULT '',
            stored_excel_name TEXT NOT NULL DEFAULT '',
            stored_pickle_name TEXT NOT NULL DEFAULT '',
            parquet_name TEXT NOT NULL DEFAULT '',
            uploaded_by TEXT,
            uploaded_at TEXT NOT NULL DEFAULT '',
            rows_count INTEGER DEFAULT 0,
            cols_count INTEGER DEFAULT 0,
            date_from TEXT DEFAULT '',
            date_to TEXT DEFAULT '',
            is_active INTEGER DEFAULT 1
        )
        """
    )

    ensure_column(conn, "datasets", "original_name", "TEXT NOT NULL DEFAULT ''")
    ensure_column(conn, "datasets", "stored_excel_name", "TEXT NOT NULL DEFAULT ''")
    ensure_column(conn, "datasets", "stored_pickle_name", "TEXT NOT NULL DEFAULT ''")
    ensure_column(conn, "datasets", "parquet_name", "TEXT NOT NULL DEFAULT ''")
    ensure_column(conn, "datasets", "uploaded_by", "TEXT")
    ensure_column(conn, "datasets", "uploaded_at", "TEXT NOT NULL DEFAULT ''")
    ensure_column(conn, "datasets", "rows_count", "INTEGER DEFAULT 0")
    ensure_column(conn, "datasets", "cols_count", "INTEGER DEFAULT 0")
    ensure_column(conn, "datasets", "date_from", "TEXT DEFAULT ''")
    ensure_column(conn, "datasets", "date_to", "TEXT DEFAULT ''")
    ensure_column(conn, "datasets", "is_active", "INTEGER DEFAULT 1")

    rows = conn.execute("SELECT * FROM datasets").fetchall()
    for row in rows:
        row = dict(row)
        stored_excel_name = row.get("stored_excel_name", "") or ""
        stored_pickle_name = row.get("stored_pickle_name", "") or ""
        parquet_name = row.get("parquet_name", "") or ""

        if not stored_pickle_name and stored_excel_name:
            guessed_pickle = os.path.splitext(os.path.basename(stored_excel_name.rstrip("\\/")))[0] + ".pkl"
            conn.execute(
                "UPDATE datasets SET stored_pickle_name = ? WHERE id = ?",
                (guessed_pickle, row["id"])
            )

        if not parquet_name and stored_excel_name:
            guessed_parquet = os.path.splitext(os.path.basename(stored_excel_name.rstrip("\\/")))[0] + ".parquet"
            conn.execute(
                "UPDATE datasets SET parquet_name = ? WHERE id = ?",
                (guessed_parquet, row["id"])
            )

    conn.commit()
    conn.close()


def deactivate_all_datasets():
    conn = get_conn()
    conn.execute("UPDATE datasets SET is_active = 0")
    conn.commit()
    conn.close()


def unique_keep_order(values):
    result = []
    seen = set()
    for item in values:
        if item not in seen:
            result.append(item)
            seen.add(item)
    return result


def normalize_dataset_ids(dataset_ids):
    clean = []
    for item in dataset_ids or []:
        try:
            clean.append(int(item))
        except Exception:
            pass
    return unique_keep_order(clean)


def build_dataset_key(dataset_ids):
    return ",".join(str(x) for x in normalize_dataset_ids(dataset_ids))


def activate_datasets(dataset_ids):
    dataset_ids = normalize_dataset_ids(dataset_ids)
    if not dataset_ids:
        return

    conn = get_conn()
    conn.execute("UPDATE datasets SET is_active = 0")
    placeholders = ",".join(["?"] * len(dataset_ids))
    conn.execute(
        f"UPDATE datasets SET is_active = 1 WHERE id IN ({placeholders})",
        tuple(dataset_ids)
    )
    conn.commit()
    conn.close()


def insert_dataset_meta(
    original_name,
    stored_excel_name,
    stored_pickle_name,
    uploaded_by,
    rows_count,
    cols_count,
    date_from,
    date_to
):
    legacy_parquet_name = os.path.splitext(os.path.basename(stored_excel_name.rstrip("\\/")))[0] + ".parquet"

    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO datasets (
            original_name,
            stored_excel_name,
            stored_pickle_name,
            parquet_name,
            uploaded_by,
            uploaded_at,
            rows_count,
            cols_count,
            date_from,
            date_to,
            is_active
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
        """,
        (
            original_name,
            stored_excel_name,
            stored_pickle_name,
            legacy_parquet_name,
            uploaded_by,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            int(rows_count),
            int(cols_count),
            date_from,
            date_to
        )
    )
    dataset_id = cur.lastrowid
    conn.commit()
    conn.close()
    return dataset_id


def get_active_dataset():
    conn = get_conn()
    row = conn.execute(
        """
        SELECT * FROM datasets
        WHERE is_active = 1
        ORDER BY id DESC
        LIMIT 1
        """
    ).fetchone()
    conn.close()
    return row


def get_active_datasets():
    conn = get_conn()
    rows = conn.execute(
        """
        SELECT * FROM datasets
        WHERE is_active = 1
        ORDER BY id DESC
        """
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def list_datasets():
    conn = get_conn()
    rows = conn.execute(
        """
        SELECT * FROM datasets
        ORDER BY id DESC
        """
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_datasets_by_ids(dataset_ids):
    dataset_ids = normalize_dataset_ids(dataset_ids)
    if not dataset_ids:
        return []

    placeholders = ",".join(["?"] * len(dataset_ids))
    conn = get_conn()
    rows = conn.execute(
        f"SELECT * FROM datasets WHERE id IN ({placeholders}) ORDER BY id DESC",
        tuple(dataset_ids)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@login_manager.user_loader
def load_user(user_id):
    return USERS_BY_ID.get(user_id)


@app.errorhandler(RequestEntityTooLarge)
def handle_large_file(e):
    flash("El archivo o conjunto de archivos supera el tamaño permitido. Máximo total: 100 MB.", "danger")
    return redirect(url_for("upload"))


def role_required(*roles):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            if not current_user.is_authenticated:
                return redirect(url_for("login"))
            if current_user.role not in roles:
                flash("No tienes permisos para acceder a esta sección.", "warning")
                return redirect(url_for("dashboard"))
            return func(*args, **kwargs)
        return wrapper
    return decorator


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def normalize_text(text):
    text = str(text or "")
    text = text.replace("\xa0", " ")
    text = text.strip()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return text


def normalize_key(text):
    text = normalize_text(text).upper()
    text = text.replace("Ñ", "N")
    text = text.replace("%", " PORC ")
    text = text.replace("Nº", "NUM")
    text = text.replace("N°", "NUM")
    text = text.replace("/", " ")
    text = re.sub(r"[^\w]+", "_", text)
    text = re.sub(r"_+", "_", text)
    return text.strip("_")


def parse_int(value):
    try:
        if value is None or value == "":
            return None
        return int(float(value))
    except Exception:
        return None


def parse_month(value):
    if pd.isna(value):
        return None

    txt = str(value).strip()
    if not txt:
        return None

    try:
        n = int(float(txt))
        return n if 1 <= n <= 12 else None
    except Exception:
        pass

    key = normalize_key(txt)

    names = {
        "ENERO": 1, "ENE": 1,
        "FEBRERO": 2, "FEB": 2,
        "MARZO": 3, "MAR": 3,
        "ABRIL": 4, "ABR": 4,
        "MAYO": 5, "MAY": 5,
        "JUNIO": 6, "JUN": 6,
        "JULIO": 7, "JUL": 7,
        "AGOSTO": 8, "AGO": 8,
        "SEPTIEMBRE": 9, "SEP": 9, "SETIEMBRE": 9, "SET": 9,
        "OCTUBRE": 10, "OCT": 10,
        "NOVIEMBRE": 11, "NOV": 11,
        "DICIEMBRE": 12, "DIC": 12
    }
    return names.get(key)


def to_numeric_series(series):
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    def convert(value):
        if pd.isna(value):
            return np.nan

        txt = str(value).strip()
        if not txt:
            return np.nan

        txt = re.sub(r"[^\d,.\-]", "", txt)

        if "," in txt and "." in txt:
            if txt.rfind(",") > txt.rfind("."):
                txt = txt.replace(".", "").replace(",", ".")
            else:
                txt = txt.replace(",", "")
        elif "," in txt:
            txt = txt.replace(".", "").replace(",", ".")

        return pd.to_numeric(txt, errors="coerce")

    return series.map(convert)


def find_column(columns, aliases):
    alias_keys = {normalize_key(a) for a in aliases}

    for col in columns:
        if normalize_key(col) in alias_keys:
            return col

    for col in columns:
        key = normalize_key(col)
        for alias in alias_keys:
            if alias in key or key in alias:
                return col

    return None


def classify_columns(columns):
    groups = {
        "base": [],
        "indicador": [],
        "totales": [],
        "haber_permanante": [],
        "haber_no_permanante": []
    }

    for col in columns:
        key = normalize_key(col)

        if "INDICADOR_" in key or key.startswith("INDICADOR"):
            groups["indicador"].append(col)
        elif "TOTALES_" in key or key.startswith("TOTALES"):
            groups["totales"].append(col)
        elif (
            "HABER_PERMANANTE_" in key
            or "HABER_PERMANENTE_" in key
            or key.startswith("HABER_PERMANANTE")
            or key.startswith("HABER_PERMANENTE")
        ):
            groups["haber_permanante"].append(col)
        elif (
            "HABER_NO_PERMANANTE_" in key
            or "HABER_NO_PERMANENTE_" in key
            or key.startswith("HABER_NO_PERMANANTE")
            or key.startswith("HABER_NO_PERMANENTE")
        ):
            groups["haber_no_permanante"].append(col)
        else:
            groups["base"].append(col)

    return groups


def choose_default_value(cols):
    if not cols:
        return ""

    priority = [
        "TOTALES_1_TOTAL_HABER",
        "TOTALES_6_LIQUIDO_PAGO",
        "TOTALES_2_TOTAL_IMPONIBLE",
        "HABER_PERMANANTE_21_SUELDO_BASE",
        "HABER_PERMANENTE_21_SUELDO_BASE"
    ]

    mapped = {normalize_key(c): c for c in cols}
    for p in priority:
        if p in mapped:
            return mapped[p]

    return cols[0]


def choose_default_group(cols):
    if not cols:
        return ""

    priority = [
        "INDICADOR_5_UNIDAD",
        "INDICADOR_11_CENTRO_DE_COSTO",
        "INDICADOR_1_CALIDAD_JURIDICA",
        "INDICADOR_6_CARGO",
        "ESTAB"
    ]

    mapped = {normalize_key(c): c for c in cols}
    for p in priority:
        if p in mapped:
            return mapped[p]

    return cols[0]


def build_period_df(df):
    year_col = find_column(df.columns, ["AÑO PAGO", "ANO PAGO", "__AÑO PAGO", "__ANO PAGO", "AÑO_PAGO", "ANO_PAGO"])
    month_col = find_column(df.columns, ["MES PAGO", "__MES PAGO", "MES_PAGO"])

    if not year_col or not month_col:
        return None

    temp = df.copy()
    temp["_YEAR"] = to_numeric_series(temp[year_col])
    temp["_MONTH"] = temp[month_col].map(parse_month)

    temp = temp.dropna(subset=["_YEAR", "_MONTH"]).copy()
    if temp.empty:
        return temp

    temp["_YEAR"] = temp["_YEAR"].astype(int)
    temp["_MONTH"] = temp["_MONTH"].astype(int)
    temp = temp[temp["_MONTH"].between(1, 12)].copy()
    if temp.empty:
        return temp

    temp["_DATE"] = pd.to_datetime(
        dict(year=temp["_YEAR"], month=temp["_MONTH"], day=1),
        errors="coerce"
    )
    temp = temp.dropna(subset=["_DATE"]).copy()
    if temp.empty:
        return temp

    temp["_LABEL"] = temp["_DATE"].dt.strftime("%Y-%m")
    return temp


def filter_period_df(df, anio=None, mes=None):
    work = df.copy()

    anio = parse_int(anio)
    mes = parse_int(mes)

    if anio:
        work = work[work["_YEAR"] == anio]
    if mes:
        work = work[work["_MONTH"] == mes]

    return work


def read_excel_file(path):
    df = pd.read_excel(path, dtype=object, na_filter=False)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def read_excel_sources(stored_excel_name):
    source_path = os.path.join(UPLOAD_FOLDER, stored_excel_name)

    if os.path.isdir(source_path):
        files = sorted([
            os.path.join(source_path, f)
            for f in os.listdir(source_path)
            if os.path.isfile(os.path.join(source_path, f)) and allowed_file(f)
        ])

        if not files:
            raise FileNotFoundError("La carpeta del dataset no contiene archivos Excel válidos.")

        frames = []
        for path in files:
            temp = read_excel_file(path)
            temp["__ORIGEN_ARCHIVO"] = os.path.basename(path)
            frames.append(temp)

        if len(frames) == 1:
            return frames[0]

        return pd.concat(frames, ignore_index=True, sort=False)

    if os.path.isfile(source_path):
        return read_excel_file(source_path)

    raise FileNotFoundError("No se encontró la fuente Excel del dataset.")


def get_pickle_path(stored_pickle_name):
    return os.path.join(PROCESSED_FOLDER, stored_pickle_name)


def save_processed_pickle(df, stored_pickle_name):
    pickle_path = get_pickle_path(stored_pickle_name)
    df.to_pickle(pickle_path)
    return pickle_path


def safe_unique_count(df, candidates):
    for col in candidates:
        if col in df.columns:
            series = df[col].fillna("").astype(str).str.strip()
            series = series[series != ""]
            return int(series.nunique())
    return 0


def format_money(value):
    try:
        return round(float(value), 2)
    except Exception:
        return 0.0


def format_clp(value):
    try:
        amount = int(round(float(value or 0)))
    except Exception:
        amount = 0

    sign = "- " if amount < 0 else ""
    return f"{sign}CLP $ {abs(amount):,}".replace(",", ".")


def human_number(value, decimals=0):
    try:
        text = f"{float(value):,.{decimals}f}"
    except Exception:
        text = f"{0:,.{decimals}f}"
    return text.replace(",", "X").replace(".", ",").replace("X", ".")


def get_main_group_summary(work, group_col, num_col):
    if work.empty or group_col not in work.columns or num_col not in work.columns:
        return {"name": "-", "value": 0}

    temp = work.copy()
    temp[group_col] = temp[group_col].fillna("Sin dato").astype(str).str.strip().replace("", "Sin dato")

    agg = (
        temp.groupby(group_col, as_index=False)[num_col]
        .sum()
        .sort_values(num_col, ascending=False)
    )

    if agg.empty:
        return {"name": "-", "value": 0}

    row = agg.iloc[0]
    return {"name": str(row[group_col]), "value": format_money(row[num_col])}


def build_variation_message(actual_total, previo_total):
    actual_clp = format_clp(actual_total)
    previo_clp = format_clp(previo_total)

    if previo_total in (0, 0.0):
        return {
            "level": "info",
            "message": f"No existe base suficiente en el período anterior para calcular variación. Monto actual total: {actual_clp}."
        }

    diff = actual_total - previo_total
    pct = round((diff / previo_total) * 100, 2)
    diff_clp = format_clp(diff)

    if pct >= 20:
        return {
            "level": "warning",
            "message": f"Alza importante detectada: {pct:.2f}% respecto al período anterior. Actual: {actual_clp}; previo: {previo_clp}; variación: {diff_clp}."
        }
    if pct <= -20:
        return {
            "level": "danger",
            "message": f"Caída importante detectada: {pct:.2f}% respecto al período anterior. Actual: {actual_clp}; previo: {previo_clp}; variación: {diff_clp}."
        }
    return {
        "level": "success",
        "message": f"Variación controlada: {pct:.2f}% respecto al período anterior. Actual: {actual_clp}; previo: {previo_clp}; variación: {diff_clp}."
    }


def refresh_cache(df, display_filename, dataset_ids=None, loaded_at=None):
    dataset_ids = normalize_dataset_ids(dataset_ids)
    groups = classify_columns(df.columns)

    value_cols = groups["totales"] + groups["haber_permanante"] + groups["haber_no_permanante"]
    group_cols = groups["indicador"]

    if not group_cols:
        group_cols = [
            c for c in df.columns
            if any(x in normalize_key(c) for x in ["UNIDAD", "CENTRO_DE_COSTO", "CARGO", "ESTAB", "CALIDAD_JURIDICA"])
        ]

    if not value_cols:
        value_cols = [
            c for c in df.columns
            if any(x in normalize_key(c) for x in ["TOTAL_HABER", "LIQUIDO_PAGO", "IMPONIBLE", "SUELDO_BASE", "HABER"])
        ]

    period_df = build_period_df(df)
    numeric_cache = {}

    for col in value_cols:
        try:
            numeric_cache[col] = to_numeric_series(df[col]).fillna(0)
        except Exception:
            numeric_cache[col] = pd.Series([0] * len(df), index=df.index)

    date_from = ""
    date_to = ""
    anios = []

    if period_df is not None and not period_df.empty:
        for col in value_cols:
            if col in period_df.columns:
                try:
                    period_df[f"__NUM__{col}"] = to_numeric_series(period_df[col]).fillna(0)
                except Exception:
                    period_df[f"__NUM__{col}"] = 0

        date_from = period_df["_DATE"].min().strftime("%Y-%m")
        date_to = period_df["_DATE"].max().strftime("%Y-%m")
        anios = sorted(period_df["_YEAR"].dropna().astype(int).unique().tolist())

    DATAFRAME_CACHE["df"] = df
    DATAFRAME_CACHE["period_df"] = period_df
    DATAFRAME_CACHE["numeric_cache"] = numeric_cache
    DATAFRAME_CACHE["current_dataset_ids"] = dataset_ids
    DATAFRAME_CACHE["current_dataset_id"] = dataset_ids[0] if len(dataset_ids) == 1 else None
    DATAFRAME_CACHE["current_dataset_key"] = build_dataset_key(dataset_ids)
    DATAFRAME_CACHE["info"] = {
        "loaded": True,
        "filename": display_filename,
        "rows": int(len(df)),
        "cols": int(len(df.columns)),
        "loaded_at": loaded_at or datetime.now().strftime("%d-%m-%Y %H:%M"),
        "date_from": date_from,
        "date_to": date_to,
        "selected_count": len(dataset_ids),
        "counts": {
            "base": len(groups["base"]),
            "indicador": len(group_cols),
            "totales": len(groups["totales"]),
            "haber_permanante": len(groups["haber_permanante"]),
            "haber_no_permanante": len(groups["haber_no_permanante"]),
            "value_usable": len(value_cols)
        },
        "anios": anios,
        "meses": [{"value": i, "label": MONTHS[i]} for i in range(1, 13)],
        "value_columns": value_cols,
        "group_columns": group_cols,
        "default_value_col": choose_default_value(value_cols),
        "default_group_col": choose_default_group(group_cols)
    }


def load_single_dataset_frame(row):
    stored_excel_name = row.get("stored_excel_name", "") or ""
    stored_pickle_name = row.get("stored_pickle_name", "") or ""

    if not stored_pickle_name and stored_excel_name:
        stored_pickle_name = os.path.splitext(os.path.basename(stored_excel_name.rstrip("\\/")))[0] + ".pkl"

    pickle_path = get_pickle_path(stored_pickle_name) if stored_pickle_name else ""

    if pickle_path and os.path.exists(pickle_path):
        df = pd.read_pickle(pickle_path)
    else:
        df = read_excel_sources(stored_excel_name)
        if stored_pickle_name:
            save_processed_pickle(df, stored_pickle_name)
            conn = get_conn()
            conn.execute(
                "UPDATE datasets SET stored_pickle_name = ? WHERE id = ?",
                (stored_pickle_name, row["id"])
            )
            conn.commit()
            conn.close()

    df = df.copy()
    df["__DATASET_ID"] = row["id"]
    df["__DATASET_NAME"] = row.get("original_name") or f"Dataset {row['id']}"
    return df


def build_display_name(rows):
    if not rows:
        return ""

    names = [r.get("original_name") or f"Dataset {r['id']}" for r in rows]
    if len(names) == 1:
        return names[0]

    preview = " | ".join(names[:3])
    suffix = f" | +{len(names) - 3} más" if len(names) > 3 else ""
    return f"{len(names)} datasets activos: {preview}{suffix}"


def load_datasets_into_cache(dataset_ids=None, force=False):
    if dataset_ids:
        rows = get_datasets_by_ids(dataset_ids)
    else:
        rows = get_active_datasets()

    if not rows:
        return False

    ids = [int(r["id"]) for r in rows]
    key = build_dataset_key(ids)

    if (
        not force
        and DATAFRAME_CACHE["df"] is not None
        and DATAFRAME_CACHE["current_dataset_key"] == key
    ):
        return True

    try:
        frames = [load_single_dataset_frame(row) for row in rows]
        merged = pd.concat(frames, ignore_index=True, sort=False) if len(frames) > 1 else frames[0]
        refresh_cache(
            df=merged,
            display_filename=build_display_name(rows),
            dataset_ids=ids,
            loaded_at=datetime.now().strftime("%d-%m-%Y %H:%M")
        )
        return True
    except Exception:
        return False


def ensure_cache_loaded():
    if DATAFRAME_CACHE["df"] is not None:
        return True
    return load_datasets_into_cache()


def get_group_col(group_col):
    options = DATAFRAME_CACHE["info"].get("group_columns", [])
    if group_col in options:
        return group_col
    return DATAFRAME_CACHE["info"].get("default_group_col", "")


def get_selected_value_cols(raw_requested=None):
    options = DATAFRAME_CACHE["info"].get("value_columns", [])
    default_col = DATAFRAME_CACHE["info"].get("default_value_col", "")
    requested = []

    if raw_requested is None:
        requested.extend(request.args.getlist("value_cols"))
        single = request.args.get("value_col") or request.args.get("valuecol")
        if single:
            requested.append(single)
    else:
        if isinstance(raw_requested, str):
            requested.append(raw_requested)
        else:
            requested.extend(raw_requested)

    valid = [c for c in unique_keep_order(requested) if c in options]

    if not valid and default_col:
        valid = [default_col]

    return valid


def build_value_label(value_cols):
    value_cols = unique_keep_order(value_cols or [])
    if not value_cols:
        return "Sin columna"
    if len(value_cols) == 1:
        return value_cols[0]
    preview = " + ".join(value_cols[:3])
    suffix = f" + {len(value_cols) - 3} más" if len(value_cols) > 3 else ""
    return f"Suma de {len(value_cols)} columnas ({preview}{suffix})"


def build_period_sum_frame(df, value_cols, target_col="__VALUE_SUM__"):
    temp = df.copy()
    total = pd.Series(0.0, index=temp.index)
    applied = []

    for col in value_cols:
        num_col = f"__NUM__{col}"
        if num_col in temp.columns:
            total = total.add(pd.to_numeric(temp[num_col], errors="coerce").fillna(0), fill_value=0)
            applied.append(col)

    temp[target_col] = total
    return temp, applied


def build_base_sum_frame(df, value_cols, target_col="__VALUE_SUM__"):
    temp = df.copy()
    total = pd.Series(0.0, index=temp.index)
    applied = []

    for col in value_cols:
        series = DATAFRAME_CACHE["numeric_cache"].get(col)
        if series is None and col in temp.columns:
            series = to_numeric_series(temp[col]).fillna(0)

        if series is not None:
            total = total.add(series.reindex(temp.index, fill_value=0), fill_value=0)
            applied.append(col)

    temp[target_col] = total
    return temp, applied


def get_analysis_work(value_cols, anio=None, mes=None):
    value_cols = get_selected_value_cols(value_cols)
    if not value_cols:
        return pd.DataFrame(), "", False, []

    period_df = DATAFRAME_CACHE["period_df"]
    df = DATAFRAME_CACHE["df"]

    if period_df is not None and not period_df.empty:
        work = filter_period_df(period_df, anio, mes).copy()
        if work.empty:
            return work, "__VALUE_SUM__", True, []
        work, applied = build_period_sum_frame(work, value_cols)
        return work, "__VALUE_SUM__", True, applied

    if df is None:
        return pd.DataFrame(), "", False, []

    work, applied = build_base_sum_frame(df.copy(), value_cols)
    return work, "__VALUE_SUM__", False, applied


def find_person_columns(columns):
    rut_col = find_column(columns, ["RUT-DV", "__RUT-DV", "RUT_DV", "RUT", "RUN"])
    name_col = find_column(columns, ["NOMBRE", "__NOMBRE", "NOMBRES", "APELLIDOS Y NOMBRES", "FUNCIONARIO", "NOMBRE COMPLETO"])
    grado_col = find_column(columns, ["GRADO", "__GRADO", "INDICADOR 7 GRADO", "INDICADOR_7_GRADO", "GRADO EUS"])
    return rut_col, name_col, grado_col


def build_funcionario_label(row, rut_col, name_col, grado_col=None):
    rut = str(row[rut_col]).strip() if rut_col and rut_col in row and pd.notna(row[rut_col]) else ""
    nombre = str(row[name_col]).strip() if name_col and name_col in row and pd.notna(row[name_col]) else ""
    grado = str(row[grado_col]).strip() if grado_col and grado_col in row and pd.notna(row[grado_col]) else ""

    parts = [p for p in [nombre, rut, grado] if p]
    return " | ".join(parts) if parts else "Sin identificar"


def find_horas_extras_columns(columns):
    horas_125_col = find_column(columns, [
        "N° HORAS 125%",
        "Nº HORAS 125%",
        "N HORAS 125%",
        "HORAS 125%",
        "INDICADOR N° HORAS 125%",
        "INDICADOR Nº HORAS 125%",
        "INDICADOR_ N° HORAS 125%",
        "INDICADOR_ N HORAS 125%",
        "INDICADOR_N_HORAS_125",
        "INDICADOR_8_N_HORAS_125",
        "INDICADOR_9_N_HORAS_125"
    ])

    horas_150_col = find_column(columns, [
        "N° HORAS 150%",
        "Nº HORAS 150%",
        "N HORAS 150%",
        "HORAS 150%",
        "INDICADOR N° HORAS 150%",
        "INDICADOR Nº HORAS 150%",
        "INDICADOR_ N° HORAS 150%",
        "INDICADOR_ N HORAS 150%",
        "INDICADOR_N_HORAS_150",
        "INDICADOR_9_N_HORAS_150",
        "INDICADOR_10_N_HORAS_150"
    ])

    return horas_125_col, horas_150_col


def build_top_horas_funcionarios_df(anio=None, mes=None, limit=10):
    df = DATAFRAME_CACHE["df"]
    period_df = DATAFRAME_CACHE["period_df"]

    if df is None:
        return pd.DataFrame()

    if period_df is not None and not period_df.empty:
        work = filter_period_df(period_df, anio, mes).copy()
    else:
        work = df.copy()

    if work.empty:
        return pd.DataFrame()

    rut_col, name_col, grado_col = find_person_columns(work.columns)
    horas_125_col, horas_150_col = find_horas_extras_columns(work.columns)

    if not rut_col and not name_col:
        return pd.DataFrame()

    if not horas_125_col and not horas_150_col:
        return pd.DataFrame()

    group_cols = [c for c in [rut_col, name_col] if c and c in work.columns]
    if not group_cols:
        return pd.DataFrame()

    temp = work.copy()

    for col in group_cols:
        temp[col] = temp[col].fillna("").astype(str).str.strip()

    if grado_col and grado_col in temp.columns:
        temp[grado_col] = temp[grado_col].fillna("").astype(str).str.strip()

    temp = temp[temp[group_cols].replace("", np.nan).notna().any(axis=1)].copy()
    if temp.empty:
        return pd.DataFrame()

    temp["__HORAS_125__"] = (
        to_numeric_series(temp[horas_125_col]).fillna(0)
        if horas_125_col and horas_125_col in temp.columns else 0
    )
    temp["__HORAS_150__"] = (
        to_numeric_series(temp[horas_150_col]).fillna(0)
        if horas_150_col and horas_150_col in temp.columns else 0
    )
    temp["__HORAS_TOTAL__"] = temp["__HORAS_125__"] + temp["__HORAS_150__"]

    agg_map = {
        "__HORAS_125__": "sum",
        "__HORAS_150__": "sum",
        "__HORAS_TOTAL__": "sum"
    }

    if grado_col and grado_col in temp.columns:
        agg_map[grado_col] = lambda s: next(
            (str(v).strip() for v in s if pd.notna(v) and str(v).strip()),
            ""
        )

    agg = (
        temp.groupby(group_cols, dropna=False, as_index=False)
        .agg(agg_map)
        .sort_values("__HORAS_TOTAL__", ascending=False)
        .head(limit)
        .reset_index(drop=True)
    )

    agg["rut"] = agg[rut_col].astype(str).str.strip() if rut_col and rut_col in agg.columns else ""
    agg["nombre"] = agg[name_col].astype(str).str.strip() if name_col and name_col in agg.columns else ""
    agg["grado"] = agg[grado_col].astype(str).str.strip() if grado_col and grado_col in agg.columns else ""
    agg["funcionario"] = agg.apply(
        lambda row: build_funcionario_label(row, rut_col, name_col, grado_col),
        axis=1
    )
    agg["horas_125"] = agg["__HORAS_125__"].astype(float).round(2)
    agg["horas_150"] = agg["__HORAS_150__"].astype(float).round(2)
    agg["total_horas"] = agg["__HORAS_TOTAL__"].astype(float).round(2)
    agg["posicion"] = np.arange(1, len(agg) + 1)

    return agg[[
        "posicion", "funcionario", "rut", "nombre", "grado",
        "horas_125", "horas_150", "total_horas"
    ]]


def build_top_funcionarios_df(value_cols, anio=None, mes=None, limit=10):
    work, num_col, _, applied = get_analysis_work(value_cols, anio, mes)

    if work.empty or not applied or num_col not in work.columns:
        return pd.DataFrame()

    rut_col, name_col, grado_col = find_person_columns(work.columns)
    if not rut_col and not name_col:
        return pd.DataFrame()

    group_cols = [c for c in [rut_col, name_col] if c and c in work.columns]
    if not group_cols:
        return pd.DataFrame()

    temp = work.copy()

    for col in group_cols:
        temp[col] = temp[col].fillna("").astype(str).str.strip()

    if grado_col and grado_col in temp.columns:
        temp[grado_col] = temp[grado_col].fillna("").astype(str).str.strip()

    temp = temp[temp[group_cols].replace("", np.nan).notna().any(axis=1)].copy()
    if temp.empty:
        return pd.DataFrame()

    agg_map = {num_col: "sum"}
    if grado_col and grado_col in temp.columns:
        agg_map[grado_col] = lambda s: next(
            (str(v).strip() for v in s if pd.notna(v) and str(v).strip()),
            ""
        )

    agg = (
        temp.groupby(group_cols, dropna=False, as_index=False)
        .agg(agg_map)
        .sort_values(num_col, ascending=False)
        .head(limit)
        .reset_index(drop=True)
    )

    agg["rut"] = agg[rut_col].astype(str).str.strip() if rut_col and rut_col in agg.columns else ""
    agg["nombre"] = agg[name_col].astype(str).str.strip() if name_col and name_col in agg.columns else ""
    agg["grado"] = agg[grado_col].astype(str).str.strip() if grado_col and grado_col in agg.columns else ""
    agg["funcionario"] = agg.apply(
        lambda row: build_funcionario_label(row, rut_col, name_col, grado_col),
        axis=1
    )
    agg["total"] = agg[num_col].astype(float).round(2)
    agg["posicion"] = np.arange(1, len(agg) + 1)

    return agg[["posicion", "funcionario", "rut", "nombre", "grado", "total"]]


@app.route("/")
def index():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        username = request.form.get("username", "").strip().lower()
        password = request.form.get("password", "")

        user = USERS.get(username)
        if user and user.check_password(password):
            login_user(user)
            ensure_cache_loaded()
            flash(f"Bienvenido, {user.display_name}.", "success")
            return redirect(url_for("dashboard"))

        flash("Usuario o contraseña incorrectos.", "danger")

    return render_template("login.html")


@app.route("/logout")
@login_required
def logout():
    logout_user()
    flash("Sesión cerrada correctamente.", "info")
    return redirect(url_for("login"))


@app.route("/dashboard")
@login_required
def dashboard():
    ensure_cache_loaded()
    return render_template("dashboard.html", info=DATAFRAME_CACHE["info"])


@app.route("/upload", methods=["GET", "POST"])
@login_required
@role_required("admin")
def upload():
    ensure_cache_loaded()

    if request.method == "POST":
        files = request.files.getlist("files")
        files = [f for f in files if f and f.filename]

        if not files:
            flash("Debes seleccionar una o varias planillas Excel.", "warning")
            return redirect(url_for("upload"))

        invalid_files = [f.filename for f in files if not allowed_file(f.filename)]
        if invalid_files:
            flash("Solo se permiten archivos .xlsx o .xls.", "danger")
            return redirect(url_for("upload"))

        dataset_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dataset_folder_name = f"dataset_{dataset_stamp}"
        dataset_folder_path = os.path.join(UPLOAD_FOLDER, dataset_folder_name)
        os.makedirs(dataset_folder_path, exist_ok=True)

        stored_pickle_name = f"{dataset_folder_name}.pkl"

        try:
            frames = []
            display_names = []

            for idx, file in enumerate(files, start=1):
                clean_name = secure_filename(file.filename)
                saved_name = f"{idx:03d}_{clean_name}"
                saved_path = os.path.join(dataset_folder_path, saved_name)
                file.save(saved_path)

                temp_df = read_excel_file(saved_path)
                temp_df["__ORIGEN_ARCHIVO"] = clean_name
                frames.append(temp_df)
                display_names.append(clean_name)

            if not frames:
                flash("No fue posible leer las planillas seleccionadas.", "danger")
                return redirect(url_for("upload"))

            if len(frames) == 1:
                df = frames[0].copy()
                display_title = display_names[0]
            else:
                df = pd.concat(frames, ignore_index=True, sort=False)
                preview = ", ".join(display_names[:3])
                suffix = "" if len(display_names) <= 3 else f" + {len(display_names) - 3} más"
                display_title = f"{len(display_names)} planillas fusionadas: {preview}{suffix}"

            temp_period = build_period_df(df)
            date_from = ""
            date_to = ""
            if temp_period is not None and not temp_period.empty:
                date_from = temp_period["_DATE"].min().strftime("%Y-%m")
                date_to = temp_period["_DATE"].max().strftime("%Y-%m")

            save_processed_pickle(df, stored_pickle_name)

            deactivate_all_datasets()
            dataset_id = insert_dataset_meta(
                original_name=display_title,
                stored_excel_name=dataset_folder_name,
                stored_pickle_name=stored_pickle_name,
                uploaded_by=current_user.username,
                rows_count=len(df),
                cols_count=len(df.columns),
                date_from=date_from,
                date_to=date_to
            )

            load_datasets_into_cache([dataset_id], force=True)

            if not DATAFRAME_CACHE["info"]["group_columns"]:
                flash("No se detectaron columnas INDICADOR en las planillas.", "warning")
            if not DATAFRAME_CACHE["info"]["value_columns"]:
                flash("No se detectaron columnas de valores en las planillas.", "warning")

            if len(display_names) == 1:
                flash("Planilla cargada y guardada correctamente.", "success")
            else:
                flash(f"Se fusionaron {len(display_names)} planillas y quedaron guardadas como un solo dataset.", "success")

            return redirect(url_for("dashboard"))

        except Exception as e:
            flash(f"Error al procesar el Excel: {e}", "danger")
            return redirect(url_for("upload"))

    datasets = list_datasets()
    return render_template(
        "upload.html",
        info=DATAFRAME_CACHE["info"],
        datasets=datasets,
        current_dataset_id=DATAFRAME_CACHE["current_dataset_id"]
    )


@app.route("/datasets")
@login_required
def datasets_page():
    ensure_cache_loaded()
    datasets = list_datasets()
    return render_template(
        "datasets.html",
        datasets=datasets,
        current_dataset_id=DATAFRAME_CACHE["current_dataset_id"],
        current_dataset_ids=DATAFRAME_CACHE["current_dataset_ids"],
        info=DATAFRAME_CACHE["info"]
    )


@app.route("/datasets/activate/<int:dataset_id>", methods=["POST"])
@login_required
def activate_dataset_route(dataset_id):
    activate_datasets([dataset_id])
    ok = load_datasets_into_cache([dataset_id], force=True)

    if ok:
        flash("Dataset cargado correctamente desde almacenamiento interno.", "success")
    else:
        flash("No fue posible cargar el dataset seleccionado.", "danger")

    return redirect(url_for("datasets_page"))


@app.route("/datasets/activate_selected", methods=["POST"])
@login_required
def activate_selected_datasets_route():
    dataset_ids = normalize_dataset_ids(request.form.getlist("dataset_ids"))

    if not dataset_ids:
        flash("Debes seleccionar al menos un dataset.", "warning")
        return redirect(url_for("datasets_page"))

    activate_datasets(dataset_ids)
    ok = load_datasets_into_cache(dataset_ids, force=True)

    if ok:
        if len(dataset_ids) == 1:
            flash("Se cargó 1 dataset correctamente.", "success")
        else:
            flash(f"Se cargaron {len(dataset_ids)} datasets y fueron consolidados para el análisis.", "success")
    else:
        flash("No fue posible cargar la selección de datasets.", "danger")

    return redirect(url_for("dashboard"))


@app.route("/api/datasets")
@login_required
def api_datasets():
    ensure_cache_loaded()
    return jsonify({
        "current_dataset_id": DATAFRAME_CACHE["current_dataset_id"],
        "current_dataset_ids": DATAFRAME_CACHE["current_dataset_ids"],
        "datasets": list_datasets()
    })


@app.route("/api/resumen")
@login_required
def api_resumen():
    ensure_cache_loaded()
    payload = dict(DATAFRAME_CACHE["info"])
    payload["current_dataset_id"] = DATAFRAME_CACHE["current_dataset_id"]
    payload["current_dataset_ids"] = DATAFRAME_CACHE["current_dataset_ids"]
    return jsonify(payload)


@app.route("/api/inteligencia")
@login_required
def api_inteligencia():
    ensure_cache_loaded()

    df = DATAFRAME_CACHE["df"]
    period_df = DATAFRAME_CACHE["period_df"]
    info = DATAFRAME_CACHE["info"]

    if df is None:
        return jsonify({"loaded": False, "kpis": [], "insights": []})

    selected_value_cols = get_selected_value_cols()
    if not selected_value_cols:
        return jsonify({"loaded": True, "kpis": [], "insights": ["No se detectó una columna principal de valores."]})

    work, num_col, has_period, applied = get_analysis_work(
        selected_value_cols,
        request.args.get("anio"),
        request.args.get("mes")
    )

    if work.empty or not applied or num_col not in work.columns:
        return jsonify({"loaded": True, "kpis": [], "insights": ["No hay datos para los filtros seleccionados."]})

    value_label = build_value_label(applied)

    total_monto = format_money(work[num_col].sum())
    total_registros = int(len(work))
    total_personas = safe_unique_count(work, ["RUT-DV", "__RUT-DV", "RUT_DV", "RUT", "RUN", "NOMBRE", "__NOMBRE", "FUNCIONARIO"])

    if has_period and "_DATE" in work.columns and not work.empty and period_df is not None and not period_df.empty:
        fecha_max = work["_DATE"].max()
        fecha_min = work["_DATE"].min()

        actual_period = work[work["_DATE"] == fecha_max].copy()

        global_period = period_df.copy()
        global_period, global_applied = build_period_sum_frame(global_period, applied)
        previo_fecha = fecha_max - pd.DateOffset(months=1)
        previo_period = global_period[global_period["_DATE"] == previo_fecha].copy() if global_applied else pd.DataFrame()

        actual_total = format_money(actual_period[num_col].sum()) if not actual_period.empty else 0.0
        previo_total = format_money(previo_period["__VALUE_SUM__"].sum()) if not previo_period.empty else 0.0
        variacion_abs = actual_total - previo_total
        variacion_pct = round((variacion_abs / previo_total) * 100, 2) if previo_total not in (0, 0.0) else 0.0

        top_group = {"name": "-", "value": 0}
        group_col = get_group_col(request.args.get("group_col") or request.args.get("groupcol"))
        if group_col and group_col in work.columns:
            top_group = get_main_group_summary(actual_period if not actual_period.empty else work, group_col, num_col)

        kpis = [
            {"title": "Monto total analizado", "value": format_clp(total_monto), "subtitle": f"Moneda CLP · {value_label}"},
            {"title": "Registros", "value": human_number(total_registros, 0), "subtitle": "Filas del filtro actual"},
            {"title": "Funcionarios", "value": human_number(total_personas, 0), "subtitle": "Conteo único aproximado"},
            {"title": "Período cargado", "value": f"{fecha_min.strftime('%Y-%m')} a {fecha_max.strftime('%Y-%m')}", "subtitle": "Rango detectado"},
        ]

        insights = []

        if actual_period.empty:
            insights.append("No hay un período actual válido para construir hallazgos.")
        else:
            insights.append(
                f"El último período cargado es {fecha_max.strftime('%Y-%m')} y acumula un monto total de {format_clp(actual_total)} en {value_label}."
            )

        if previo_total > 0:
            tendencia = "sube" if variacion_abs > 0 else "baja" if variacion_abs < 0 else "se mantiene"
            insights.append(
                f"Frente al mes anterior, el indicador {tendencia} {abs(variacion_pct):.2f}% y la variación monetaria es {format_clp(variacion_abs)}."
            )
        else:
            insights.append("No existe base suficiente en el mes anterior para calcular variación porcentual.")

        if top_group["name"] != "-":
            insights.append(
                f"La categoría líder en el filtro actual es {top_group['name']} con un monto total de {format_clp(top_group['value'])}."
            )

        if info.get("selected_count", 0) > 1:
            insights.append(f"El análisis actual consolida {info['selected_count']} datasets almacenados.")

        if len(applied) > 1:
            insights.append(f"Se están sumando {len(applied)} columnas de valor en una sola métrica.")

        if info.get("counts", {}).get("indicador", 0) == 0:
            insights.append("El dataset cargado no trae columnas INDICADOR detectables.")
        if info.get("counts", {}).get("totales", 0) == 0:
            insights.append("El dataset cargado no trae columnas TOTALES detectables.")

        return jsonify({"loaded": True, "kpis": kpis, "insights": insights})

    kpis = [
        {"title": "Monto total analizado", "value": format_clp(total_monto), "subtitle": f"Moneda CLP · {value_label}"},
        {"title": "Registros", "value": human_number(total_registros, 0), "subtitle": "Filas disponibles"},
        {"title": "Funcionarios", "value": human_number(total_personas, 0), "subtitle": "Conteo único aproximado"},
        {"title": "Período cargado", "value": "-", "subtitle": "No se detectó período"},
    ]
    insights = [
        "El dataset está cargado, pero no fue posible detectar columnas válidas de año y mes.",
        "Puedes usar rankings, funcionarios, agrupaciones y exportación CSV igualmente."
    ]
    return jsonify({"loaded": True, "kpis": kpis, "insights": insights})


@app.route("/api/alertas")
@login_required
def api_alertas():
    ensure_cache_loaded()

    selected_value_cols = get_selected_value_cols()
    if not selected_value_cols:
        return jsonify({"alerts": [{"level": "warning", "message": "No hay columna de valor principal seleccionada."}]})

    work, num_col, has_period, applied = get_analysis_work(
        selected_value_cols,
        request.args.get("anio"),
        request.args.get("mes")
    )

    if work.empty or not applied or num_col not in work.columns:
        return jsonify({"alerts": [{"level": "info", "message": "No hay datos para los filtros seleccionados."}]})

    alerts = []

    if has_period and "_DATE" in work.columns and not work.empty:
        fecha_max = work["_DATE"].max()
        actual_period = work[work["_DATE"] == fecha_max].copy()

        global_period = DATAFRAME_CACHE["period_df"].copy()
        global_period, global_applied = build_period_sum_frame(global_period, applied)
        previo_fecha = fecha_max - pd.DateOffset(months=1)
        previo_period = global_period[global_period["_DATE"] == previo_fecha].copy() if global_applied else pd.DataFrame()

        actual_total = format_money(actual_period[num_col].sum()) if not actual_period.empty else 0.0
        previo_total = format_money(previo_period["__VALUE_SUM__"].sum()) if not previo_period.empty else 0.0
        alerts.append(build_variation_message(actual_total, previo_total))
    else:
        alerts.append({"level": "info", "message": "No hay suficiente información temporal para comparar períodos."})

    if DATAFRAME_CACHE["info"].get("counts", {}).get("indicador", 0) == 0:
        alerts.append({"level": "warning", "message": "No se detectaron columnas tipo indicador; el agrupamiento puede ser limitado."})

    group_col = get_group_col(request.args.get("group_col") or request.args.get("groupcol"))
    if group_col and group_col in work.columns:
        resumen = get_main_group_summary(work, group_col, num_col)
        if resumen["name"] != "-":
            alerts.append({
                "level": "info",
                "message": f"Mayor concentración actual en {resumen['name']} con monto total {format_clp(resumen['value'])}."
            })

    if len(applied) > 1:
        alerts.append({"level": "success", "message": f"Se está usando la suma de {len(applied)} columnas de valor."})

    return jsonify({"alerts": alerts})


@app.route("/api/tabla_indicadores")
@login_required
def api_tabla_indicadores():
    ensure_cache_loaded()

    selected_value_cols = get_selected_value_cols()
    group_col = get_group_col(request.args.get("group_col") or request.args.get("groupcol"))

    if not selected_value_cols or not group_col:
        return jsonify({"rows": []})

    work, num_col, _, applied = get_analysis_work(
        selected_value_cols,
        request.args.get("anio"),
        request.args.get("mes")
    )

    if work.empty or not applied or group_col not in work.columns or num_col not in work.columns:
        return jsonify({"rows": []})

    temp = work[[group_col, num_col]].copy()
    temp[group_col] = temp[group_col].fillna("Sin dato").astype(str).str.strip().replace("", "Sin dato")

    agg = (
        temp.groupby(group_col)
        .agg(total=(num_col, "sum"), promedio=(num_col, "mean"), registros=(num_col, "count"))
        .reset_index()
        .sort_values("total", ascending=False)
        .head(15)
    )

    total_general = float(agg["total"].sum()) if not agg.empty else 0.0

    rows = []
    for _, row in agg.iterrows():
        participacion = round(float(row["total"]) / total_general * 100, 2) if total_general else 0.0
        rows.append({
            "grupo": str(row[group_col]),
            "total": round(float(row["total"]), 2),
            "promedio": round(float(row["promedio"]), 2),
            "registros": int(row["registros"]),
            "participacion": participacion
        })

    return jsonify({"rows": rows})


@app.route("/api/tendencia")
@login_required
def api_tendencia():
    ensure_cache_loaded()

    selected_value_cols = get_selected_value_cols()
    if not selected_value_cols:
        return jsonify({"labels": [], "values": [], "title": "Tendencia"})

    work, num_col, has_period, applied = get_analysis_work(
        selected_value_cols,
        request.args.get("anio"),
        request.args.get("mes")
    )

    if not has_period or work.empty or not applied or num_col not in work.columns:
        return jsonify({"labels": [], "values": [], "title": "Tendencia"})

    agg = (
        work.groupby(["_DATE", "_LABEL"], as_index=False)[num_col]
        .sum()
        .sort_values("_DATE")
    )

    return jsonify({
        "labels": agg["_LABEL"].tolist(),
        "values": [round(float(v), 2) for v in agg[num_col].tolist()],
        "title": f"Tendencia mensual - {build_value_label(applied)}"
    })


@app.route("/api/ranking")
@login_required
def api_ranking():
    ensure_cache_loaded()

    selected_value_cols = get_selected_value_cols()
    group_col = get_group_col(request.args.get("group_col") or request.args.get("groupcol"))

    if not selected_value_cols or not group_col:
        return jsonify({"labels": [], "values": [], "title": "Ranking"})

    work, num_col, _, applied = get_analysis_work(
        selected_value_cols,
        request.args.get("anio"),
        request.args.get("mes")
    )

    if work.empty or not applied or group_col not in work.columns or num_col not in work.columns:
        return jsonify({"labels": [], "values": [], "title": "Ranking"})

    work[group_col] = work[group_col].fillna("Sin dato").astype(str).str.strip().replace("", "Sin dato")

    agg = (
        work.groupby(group_col, as_index=False)[num_col]
        .sum()
        .sort_values(num_col, ascending=False)
        .head(10)
    )

    return jsonify({
        "labels": agg[group_col].tolist(),
        "values": [round(float(v), 2) for v in agg[num_col].tolist()],
        "title": f"Top 10 - {group_col} por {build_value_label(applied)}"
    })


@app.route("/api/top_funcionarios")
@login_required
def api_top_funcionarios():
    ensure_cache_loaded()

    top_df = build_top_horas_funcionarios_df(
        anio=request.args.get("anio"),
        mes=request.args.get("mes"),
        limit=10
    )

    if top_df.empty:
        return jsonify({
            "labels": [],
            "values": [],
            "horas_125": [],
            "horas_150": [],
            "title": "Top 10 funcionarios por horas extras"
        })

    return jsonify({
        "labels": top_df["funcionario"].tolist(),
        "values": [round(float(v), 2) for v in top_df["total_horas"].tolist()],
        "horas_125": [round(float(v), 2) for v in top_df["horas_125"].tolist()],
        "horas_150": [round(float(v), 2) for v in top_df["horas_150"].tolist()],
        "title": "Top 10 funcionarios por N° HORAS 125% + N° HORAS 150%"
    })


@app.route("/api/top_funcionarios_tabla")
@login_required
def api_top_funcionarios_tabla():
    ensure_cache_loaded()

    selected_value_cols = get_selected_value_cols()
    top_df = build_top_funcionarios_df(
        value_cols=selected_value_cols,
        anio=request.args.get("anio"),
        mes=request.args.get("mes"),
        limit=10
    )

    if top_df.empty:
        return jsonify({"rows": []})

    rows = []
    for _, row in top_df.iterrows():
        rows.append({
            "posicion": int(row["posicion"]),
            "funcionario": str(row["funcionario"]),
            "rut": str(row["rut"]),
            "nombre": str(row["nombre"]),
            "grado": str(row["grado"]),
            "total": round(float(row["total"]), 2)
        })

    return jsonify({"rows": rows})


@app.route("/export/top_funcionarios.csv")
@app.route("/export_top_funcionarios.csv")
@login_required
def export_top_funcionarios_csv():
    ensure_cache_loaded()

    selected_value_cols = get_selected_value_cols()
    top_df = build_top_funcionarios_df(
        value_cols=selected_value_cols,
        anio=request.args.get("anio"),
        mes=request.args.get("mes"),
        limit=2000
    )

    if top_df.empty:
        flash("No hay datos para exportar con los filtros actuales.", "warning")
        return redirect(url_for("dashboard"))

    csv_buffer = io.StringIO()
    export_df = top_df.copy()
    export_df.columns = ["Posicion", "Funcionario", "RUT", "Nombre", "Grado", "Total"]
    export_df.to_csv(csv_buffer, index=False, encoding="utf-8-sig")

    mem = io.BytesIO()
    mem.write(csv_buffer.getvalue().encode("utf-8-sig"))
    mem.seek(0)

    filename = f"top_funcionarios_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    return send_file(
        mem,
        mimetype="text/csv",
        as_attachment=True,
        download_name=filename
    )


@app.route("/api/comparacion")
@login_required
def api_comparacion():
    ensure_cache_loaded()

    period_df = DATAFRAME_CACHE["period_df"]
    selected_value_cols = get_selected_value_cols()

    if period_df is None or period_df.empty or not selected_value_cols:
        return jsonify({
            "labels": [],
            "current_values": [],
            "previous_values": [],
            "current_year": None,
            "previous_year": None,
            "title": "Comparación anual"
        })

    period_df, applied = build_period_sum_frame(period_df, selected_value_cols)
    if not applied:
        return jsonify({
            "labels": [],
            "current_values": [],
            "previous_values": [],
            "current_year": None,
            "previous_year": None,
            "title": "Comparación anual"
        })

    years = sorted(period_df["_YEAR"].dropna().astype(int).unique().tolist())
    if not years:
        return jsonify({
            "labels": [],
            "current_values": [],
            "previous_values": [],
            "current_year": None,
            "previous_year": None,
            "title": "Comparación anual"
        })

    requested_year = parse_int(request.args.get("anio"))
    current_year = requested_year if requested_year in years else max(years)
    prev_years = [y for y in years if y < current_year]
    previous_year = max(prev_years) if prev_years else current_year - 1

    current_s = period_df[period_df["_YEAR"] == current_year].groupby("_MONTH")["__VALUE_SUM__"].sum()
    previous_s = period_df[period_df["_YEAR"] == previous_year].groupby("_MONTH")["__VALUE_SUM__"].sum()

    labels = [MONTHS[i] for i in range(1, 13)]

    return jsonify({
        "labels": labels,
        "current_values": [round(float(current_s.get(i, 0)), 2) for i in range(1, 13)],
        "previous_values": [round(float(previous_s.get(i, 0)), 2) for i in range(1, 13)],
        "current_year": current_year,
        "previous_year": previous_year,
        "title": f"Comparación {current_year} vs {previous_year} - {build_value_label(applied)}"
    })


@app.route("/api/proyeccion")
@login_required
def api_proyeccion():
    ensure_cache_loaded()

    selected_value_cols = get_selected_value_cols()
    if not selected_value_cols:
        return jsonify({
            "actual_labels": [],
            "actual_values": [],
            "forecast_labels": [],
            "forecast_values": [],
            "title": "Proyección"
        })

    work, num_col, has_period, applied = get_analysis_work(
        selected_value_cols,
        request.args.get("anio"),
        request.args.get("mes")
    )

    if not has_period or work.empty or not applied or num_col not in work.columns:
        return jsonify({
            "actual_labels": [],
            "actual_values": [],
            "forecast_labels": [],
            "forecast_values": [],
            "title": "Proyección"
        })

    agg = (
        work.groupby("_DATE", as_index=False)[num_col]
        .sum()
        .sort_values("_DATE")
    )

    if agg.empty:
        return jsonify({
            "actual_labels": [],
            "actual_values": [],
            "forecast_labels": [],
            "forecast_values": [],
            "title": "Proyección"
        })

    actual_labels = agg["_DATE"].dt.strftime("%Y-%m").tolist()
    actual_values = [round(float(v), 2) for v in agg[num_col].tolist()]

    n = len(actual_values)
    last_date = agg["_DATE"].max()

    if n <= 1:
        forecast_values = [
            actual_values[-1] if actual_values else 0,
            actual_values[-1] if actual_values else 0,
            actual_values[-1] if actual_values else 0
        ]
    else:
        x = np.arange(n)
        y = np.array(actual_values, dtype=float)
        slope, intercept = np.polyfit(x, y, 1)
        future_x = np.arange(n, n + 3)
        forecast_values = np.maximum(slope * future_x + intercept, 0).tolist()

    forecast_labels = [(last_date + pd.DateOffset(months=i)).strftime("%Y-%m") for i in range(1, 4)]

    return jsonify({
        "actual_labels": actual_labels,
        "actual_values": actual_values,
        "forecast_labels": forecast_labels,
        "forecast_values": [round(float(v), 2) for v in forecast_values],
        "title": f"Proyección 3 meses - {build_value_label(applied)}"
    })


with app.app_context():
    init_db()
    active_rows = get_active_datasets()
    if active_rows:
        load_datasets_into_cache([r["id"] for r in active_rows], force=True)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False, threaded=True)
