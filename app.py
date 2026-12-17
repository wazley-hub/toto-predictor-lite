import base64
from collections import Counter
from datetime import datetime
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components


APP_DIR = Path(__file__).resolve().parent
LOCAL_DATA = APP_DIR / "TotoHistoryAll.xlsx"
GITHUB_OWNER = "wazley-hub"
GITHUB_REPO = "toto-predictor-lite"
GITHUB_BRANCH = "main"
GITHUB_DATA_PATH = "TotoHistoryAll.xlsx"
GITHUB_CONTENTS_API = (
    f"https://api.github.com/repos/{GITHUB_OWNER}/{GITHUB_REPO}/contents/"
    f"{GITHUB_DATA_PATH}"
)


st.set_page_config(page_title="Toto Predictor", page_icon="🎯", layout="wide")
st.markdown(
    """
    <style>
    :root {--lite-ink:#172b4d; --lite-muted:#64748b; --lite-line:#334155;
           --lite-blue:#1769e0; --lite-cyan:#08a6b5; --lite-bg:#f4f7fb;}
    .stApp {background:#ffffff !important; color:var(--lite-ink);}
    [data-testid="stHeader"] {background:#ffffff !important;}
    [data-testid="stToolbar"] {right:1rem;}
    .block-container {padding-top:3.2rem !important; padding-bottom:4rem; max-width:1320px;}
    h1,h2,h3,h4 {color:var(--lite-ink) !important; letter-spacing:-.025em; font-weight:750;}
    h1 {font-size:2.15rem !important;} h2 {font-size:1.5rem !important; margin-top:.45rem;}
    h3 {font-size:1.12rem !important;}
    p, label, [data-testid="stCaptionContainer"], [data-testid="stMarkdownContainer"] p {color:var(--lite-muted);}
    [data-testid="stMetric"] {background:#fff; border:2px solid #263445; border-radius:17px;
      padding:17px 19px; min-height:112px; box-shadow:0 5px 18px rgba(28,54,91,.055);}
    [data-testid="stMetricLabel"] {color:#64748b !important; font-size:.82rem; font-weight:600;}
    [data-testid="stMetricValue"] {color:#173b70 !important; font-weight:800;}
    [data-testid="stMetricDelta"] {font-size:.78rem;}
    [data-testid="stExpander"] {background:#fff; border:1.5px solid #475569; border-radius:14px;
      box-shadow:0 3px 12px rgba(28,54,91,.035);}
    [data-testid="stExpander"] summary {color:var(--lite-ink); font-weight:650;}
    .stButton > button, .stDownloadButton > button {border-radius:11px; border:1px solid #1769e0;
      background:linear-gradient(100deg,#1769e0,#078eae); color:#fff; font-weight:700;
      min-height:2.65rem; padding:.45rem 1.05rem; transition:all .18s ease;}
    .stButton > button:hover, .stDownloadButton > button:hover {border-color:#0c559f; color:#fff;
      box-shadow:0 7px 18px rgba(23,105,224,.18); transform:translateY(-1px);}
    .stButton > button[kind="secondary"] {background:#fff; color:#1769e0; border:1px solid #cbd9eb;}
    [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
    [data-testid="stDateInput"] input {background:#fff !important; color:#172b4d !important;
      border-color:#d6dfeb !important; border-radius:10px;}
    [data-testid="stDataFrame"] {border:1.5px solid #475569; border-radius:12px; overflow:hidden;}
    [data-testid="stCode"] {background:#f8fafc; border:1.5px solid #475569; border-radius:12px;}
    [data-testid="stAlert"] {border-radius:12px;}
    hr {border-color:#e4eaf2; margin:1.55rem 0;}
    [data-testid="stSidebar"] {background:#fff; border-right:1px solid var(--lite-line);}
    [data-testid="stSidebar"] * {color:var(--lite-ink);}
    #MainMenu, footer {visibility:hidden;}
    .lite-hero {position:relative; overflow:hidden; padding:29px 32px; margin:0 0 27px;
      border:1px solid #dce8f5; border-radius:22px;
      background:linear-gradient(112deg,#ffffff 0%,#edf7ff 58%,#e9f8f8 100%);
      box-shadow:0 10px 28px rgba(30,73,120,.075);}
    .lite-hero:after {content:""; position:absolute; width:250px; height:250px; right:-62px; top:-145px;
      border-radius:50%; border:1px solid rgba(23,105,224,.13);
      box-shadow:0 0 0 28px rgba(23,105,224,.035),0 0 0 58px rgba(8,166,181,.025);}
    .lite-eyebrow {font-size:.7rem; font-weight:800; letter-spacing:.18em; color:#087f9b; text-transform:uppercase;}
    .lite-title {font-size:2.05rem; line-height:1.16; font-weight:850; color:#173b70; margin:.38rem 0 .48rem;}
    .lite-subtitle {font-size:.94rem; color:#60738e; max-width:700px;}
    .lite-chip {display:inline-block; margin-top:15px; padding:6px 11px; border-radius:99px;
      background:#e4f3ff; border:1px solid #c8e4fa; color:#1769a6;
      font-size:.7rem; font-weight:750; letter-spacing:.04em;}
    /* High-contrast readability overrides */
    .stApp, .stApp [data-testid="stAppViewContainer"],
    .stApp [data-testid="stMain"] {color:#101828 !important;}
    .stApp p, .stApp li, .stApp label, .stApp small,
    .stApp [data-testid="stMarkdownContainer"],
    .stApp [data-testid="stMarkdownContainer"] p,
    .stApp [data-testid="stCaptionContainer"],
    .stApp [data-testid="stWidgetLabel"] p,
    .stApp [data-testid="stExpander"] summary,
    .stApp [data-testid="stDataFrame"] * {color:#182433 !important;}
    .stApp h1, .stApp h2, .stApp h3, .stApp h4,
    .stApp [data-testid="stSubheader"] {color:#102a43 !important;}
    [data-testid="stMetricLabel"] * {color:#334155 !important; opacity:1 !important;}
    [data-testid="stMetricValue"] *, [data-testid="stMetricValue"] {
      color:#102a43 !important; opacity:1 !important; font-weight:850 !important;}
    [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
    [data-testid="stDateInput"] input {color:#101828 !important; -webkit-text-fill-color:#101828 !important;
      font-weight:650 !important; caret-color:#1769e0 !important;}
    [data-testid="stSelectbox"] *, [data-testid="stMultiSelect"] * {
      color:#172b4d !important;}
    .stButton > button, .stDownloadButton > button,
    [data-testid="stBaseButton-primary"],
    [data-testid="stBaseButton-primary"] * {
      color:#ffffff !important; -webkit-text-fill-color:#ffffff !important;
      font-weight:800 !important; opacity:1 !important;}
    .stButton > button[kind="secondary"],
    .stButton > button[kind="secondary"] * {
      color:#124b91 !important; -webkit-text-fill-color:#124b91 !important;}
    [data-testid="stExpander"] summary *,
    [data-testid="stExpander"] summary svg {color:#172b4d !important; fill:#172b4d !important;}
    [data-testid="stDataFrame"] {color:#172b4d !important;}
    [data-testid="stAlert"] * {color:#182433 !important;}
    [data-testid="stCode"] pre, [data-testid="stCode"] code {color:#182433 !important;}
    @media(max-width:700px) {.block-container{padding:4.5rem .8rem 3rem !important;}
      .lite-hero{padding:22px 19px; margin-top:.25rem}.lite-title{font-size:1.65rem}}

    /* V4: stronger outlines and readable contrast across the whole app */
    :root {
      --lite-ink:#101828;
      --lite-muted:#344054;
      --lite-line:#344054;
    }
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
      background:#ffffff !important;
      color:#101828 !important;
    }
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"] {
      background:#ffffff !important;
    }
    /* Clearly separated cards and sections */
    [data-testid="stMetric"],
    [data-testid="stExpander"],
    [data-testid="stDataFrame"],
    [data-testid="stTable"],
    [data-testid="stCode"],
    [data-testid="stVerticalBlockBorderWrapper"],
    [data-testid="stForm"] {
      border:2px solid #344054 !important;
      border-radius:14px !important;
      background:#ffffff !important;
      box-shadow:0 2px 7px rgba(16,24,40,.07) !important;
    }
    [data-testid="stMetric"] {padding:17px 19px !important;}
    [data-testid="stExpander"] {overflow:hidden;}
    [data-testid="stExpander"] summary {background:#fff !important;}
    /* Strong, dark text */
    .stApp h1,.stApp h2,.stApp h3,.stApp h4,
    .stApp p,.stApp li,.stApp label,.stApp small,
    .stApp [data-testid="stMarkdownContainer"],
    .stApp [data-testid="stMarkdownContainer"] *,
    .stApp [data-testid="stCaptionContainer"],
    .stApp [data-testid="stWidgetLabel"] *,
    [data-testid="stMetricLabel"] *,
    [data-testid="stMetricValue"] *,
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary * {
      color:#101828 !important;
      opacity:1 !important;
    }
    [data-testid="stMetricValue"] * {
      color:#102a43 !important;
      font-weight:850 !important;
    }
    /* Inputs and dropdowns: visible dark border */
    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input,
    [data-testid="stDateInput"] input,
    [data-testid="stSelectbox"] [role="combobox"],
    [data-testid="stMultiSelect"] [role="combobox"],
    [data-testid="stTextArea"] textarea {
      background:#fff !important;
      color:#101828 !important;
      -webkit-text-fill-color:#101828 !important;
      border:2px solid #475467 !important;
      border-radius:9px !important;
      box-shadow:none !important;
      opacity:1 !important;
    }
    [data-testid="stTextInput"] input::placeholder,
    [data-testid="stNumberInput"] input::placeholder,
    [data-testid="stTextArea"] textarea::placeholder {
      color:#667085 !important;
      -webkit-text-fill-color:#667085 !important;
      opacity:1 !important;
    }
    /* Primary Generate button and all action buttons */
    .stButton > button,
    .stDownloadButton > button,
    [data-testid="stBaseButton-primary"] {
      background:#1457c5 !important;
      border:2px solid #0b2f70 !important;
      border-radius:10px !important;
      color:#fff !important;
      -webkit-text-fill-color:#fff !important;
      font-weight:800 !important;
      opacity:1 !important;
      min-height:44px !important;
      box-shadow:0 2px 5px rgba(16,24,40,.18) !important;
    }
    .stButton > button *,
    .stDownloadButton > button *,
    [data-testid="stBaseButton-primary"] * {
      color:#fff !important;
      -webkit-text-fill-color:#fff !important;
      opacity:1 !important;
    }
    .stButton > button:hover,
    .stDownloadButton > button:hover {
      background:#0b3f99 !important;
      border-color:#071f4a !important;
    }
    .stButton > button[kind="secondary"] {
      background:#fff !important;
      border:2px solid #344054 !important;
      color:#102a43 !important;
      -webkit-text-fill-color:#102a43 !important;
    }
    /* Table text and separators */
    [data-testid="stDataFrame"] * {
      color:#101828 !important;
    }
    [data-testid="stDataFrame"] canvas {
      border-color:#344054 !important;
    }
    hr {border-top:2px solid #c2cad5 !important;}
    .lite-hero {
      border:2px solid #344054 !important;
    }
    @media(max-width:700px) {
      [data-testid="stMetric"],[data-testid="stExpander"],
      [data-testid="stVerticalBlockBorderWrapper"] {
        border-width:2px !important;
      }
    }


    /* V13: clean white page background */
    /* V5: one unified, premium latest-results card */
    .latest-result-card {
      background:#ffffff;
      border:2px solid #263445;
      border-radius:18px;
      overflow:hidden;
      margin:0 0 1.15rem 0;
      box-shadow:0 5px 18px rgba(16,24,40,.09);
    }
    .latest-result-heading {
      display:flex;
      align-items:center;
      justify-content:space-between;
      gap:12px;
      padding:15px 20px;
      background:#eaf2fc;
      border-bottom:2px solid #344054;
    }
    .latest-result-title-wrap {
      display:flex;
      align-items:center;
      flex-wrap:wrap;
      gap:10px;
      min-width:0;
    }
    .latest-result-heading strong {
      color:#102a43;
      font-size:1.08rem;
      font-weight:850;
      letter-spacing:-.01em;
    }
    .latest-result-drawno {
      color:#344054;
      font-size:.86rem;
      font-weight:700;
      white-space:nowrap;
    }
    .latest-result-date {
      color:#344054;
      font-size:.86rem;
      font-weight:700;
      white-space:nowrap;
    }
    .latest-result-grid {
      display:grid;
      grid-template-columns:repeat(3,minmax(0,1fr));
      gap:0;
    }
    .latest-result-item {
      min-width:0;
      padding:20px 18px 22px;
      background:#fff;
      border-right:1.5px solid #98a2b3;
    }
    .latest-result-item:last-child {border-right:0;}
    .latest-result-label {
      display:block;
      color:#475467;
      font-size:.78rem;
      font-weight:800;
      letter-spacing:.055em;
      text-transform:uppercase;
      margin-bottom:10px;
    }
    .latest-result-number {
      display:block;
      color:#102a43;
      font-size:clamp(1.55rem,2.4vw,2.05rem);
      line-height:1.12;
      font-weight:900;
      letter-spacing:.025em;
      font-variant-numeric:tabular-nums;
      white-space:nowrap;
    }
    .latest-result-item.is-draw {background:#f7f9fc;}
    .latest-result-item.is-first {
      background:#eef6ff;
      box-shadow:inset 0 4px 0 #1769e0;
    }
    .latest-result-item.is-first .latest-result-number {color:#0754b8;}
    .latest-result-item.is-second {box-shadow:inset 0 4px 0 #08a6b5;}
    .latest-result-item.is-third {box-shadow:inset 0 4px 0 #64748b;}
    @media(max-width:700px) {
      .latest-result-heading {align-items:flex-start;flex-direction:column;gap:5px;padding:13px 15px;}
      .latest-result-title-wrap {gap:9px;}
      .latest-result-grid {grid-template-columns:minmax(0,1fr);}
      .latest-result-item {
        display:flex;
        align-items:center;
        justify-content:space-between;
        gap:14px;
        padding:13px 15px;
        border-right:0;
        border-bottom:1px solid #98a2b3;
      }
      .latest-result-item:last-child {border-bottom:0;}
      .latest-result-label {margin:0;font-size:.76rem;}
      .latest-result-number {font-size:1.55rem;}
    }

    /* V21: one consistent style for every action button */
    .stButton > button,
    .stDownloadButton > button,
    [data-testid="stBaseButton-primary"],
    [data-testid="stBaseButton-secondary"] {
      box-sizing:border-box !important;
      min-height:44px !important;
      height:44px !important;
      padding:0 16px !important;
      border:2px solid #0b2f70 !important;
      border-radius:10px !important;
      background:#1457c5 !important;
      color:#ffffff !important;
      -webkit-text-fill-color:#ffffff !important;
      font-family:'Source Sans Pro', sans-serif !important;
      font-size:15px !important;
      font-weight:700 !important;
      line-height:1.2 !important;
      letter-spacing:0 !important;
      box-shadow:0 2px 5px rgba(16,24,40,.18) !important;
      opacity:1 !important;
      transition:background .15s ease,border-color .15s ease,box-shadow .15s ease !important;
    }
    .stButton > button *,
    .stDownloadButton > button *,
    [data-testid="stBaseButton-primary"] *,
    [data-testid="stBaseButton-secondary"] * {
      color:#ffffff !important;
      -webkit-text-fill-color:#ffffff !important;
      font-family:'Source Sans Pro', sans-serif !important;
      font-size:15px !important;
      font-weight:700 !important;
      line-height:1.2 !important;
      opacity:1 !important;
    }
    .stButton > button:hover,
    .stDownloadButton > button:hover,
    [data-testid="stBaseButton-primary"]:hover,
    [data-testid="stBaseButton-secondary"]:hover {
      background:#0b3f99 !important;
      border-color:#071f4a !important;
      color:#ffffff !important;
      box-shadow:0 3px 8px rgba(16,24,40,.2) !important;
      transform:none !important;
    }
    .stButton > button:focus,
    .stDownloadButton > button:focus {
      outline:2px solid #8bbcff !important;
      outline-offset:2px !important;
    }

    /* V22: neutral, understated Generate button and consistent left alignment */
    div[data-testid="stButton"] {
      display:flex !important;
      justify-content:flex-start !important;
      align-items:flex-start !important;
      align-self:flex-start !important;
      width:100% !important;
      margin:0 !important;
      padding:0 !important;
    }
    div[data-testid="stButton"] > button {
      margin-left:0 !important;
      align-self:flex-start !important;
      background:#ffffff !important;
      color:#243447 !important;
      -webkit-text-fill-color:#243447 !important;
      border:1.5px solid #64748b !important;
      box-shadow:none !important;
    }
    div[data-testid="stButton"] > button * {
      color:#243447 !important;
      -webkit-text-fill-color:#243447 !important;
    }
    div[data-testid="stButton"] > button:hover {
      background:#f3f6fa !important;
      border-color:#334155 !important;
      box-shadow:none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def pad4(value):
    try:
        if pd.isna(value):
            return "0000"
    except Exception:
        pass
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text.zfill(4)[-4:]


def family4(value):
    return "".join(sorted(pad4(value)))


def normalize_history(df):
    aliases = {
        "DrawNo": "draw_no",
        "DrawDate": "draw_date",
        "1stPrizeNo": "first",
        "2ndPrizeNo": "second",
        "3rdPrizeNo": "third",
    }
    missing = [column for column in aliases if column not in df.columns]
    if missing:
        raise ValueError("Format data tidak lengkap.")
    out = df[list(aliases)].rename(columns=aliases).copy()
    for column in ("first", "second", "third"):
        out[column] = out[column].map(pad4)
    return out.reset_index(drop=True)


def get_secret(name):
    try:
        return str(st.secrets.get(name, "")).strip()
    except Exception:
        return ""


def github_headers(token=""):
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def fetch_github_workbook(token=""):
    response = requests.get(
        GITHUB_CONTENTS_API,
        params={"ref": GITHUB_BRANCH},
        headers=github_headers(token),
        timeout=15,
    )
    response.raise_for_status()
    payload = response.json()
    encoded = str(payload.get("content", "")).replace("\n", "")
    if not encoded:
        raise RuntimeError("Kandungan fail GitHub tidak dapat dibaca.")
    return base64.b64decode(encoded), str(payload.get("sha", ""))


@st.cache_data(ttl=60, show_spinner=False)
def load_history():
    try:
        workbook_bytes, _ = fetch_github_workbook(get_secret("LITE_GITHUB_TOKEN"))
        return (
            normalize_history(pd.read_excel(BytesIO(workbook_bytes))),
            "GitHub Toto Predictor Lite",
        )
    except Exception:
        if not LOCAL_DATA.exists():
            raise RuntimeError("Data GitHub tidak dapat dibaca dan fail fallback tiada.")
        return normalize_history(pd.read_excel(LOCAL_DATA)), "Fail fallback (read-only)"


def validate_update(raw_df, draw_no, draw_date, first, second, third):
    values = (first, second, third)
    if not draw_no.isdigit():
        return "Draw No mesti mengandungi nombor sahaja."
    if not draw_date.isdigit() or len(draw_date) != 8:
        return "Tarikh mesti dalam format YYYYMMDD, contohnya 20260725."
    try:
        datetime.strptime(draw_date, "%Y%m%d")
    except ValueError:
        return "Tarikh tidak sah."
    if not all(value.isdigit() and len(value) == 4 for value in values):
        return "1st, 2nd dan 3rd Prize mesti tepat empat digit."

    existing_draws = raw_df["DrawNo"].astype(str).str.replace(r"\.0$", "", regex=True)
    if draw_no in set(existing_draws):
        return f"Draw {draw_no} sudah wujud. Kemas kini dibatalkan."

    dates = pd.to_numeric(raw_df["DrawDate"], errors="coerce").dropna()
    if not dates.empty and int(draw_date) <= int(dates.max()):
        return "Tarikh baharu mesti selepas tarikh keputusan terakhir."
    return ""


def update_github_history(draw_no, draw_date, first, second, third):
    token = get_secret("LITE_GITHUB_TOKEN")
    if not token:
        raise RuntimeError("LITE_GITHUB_TOKEN belum ditetapkan dalam Streamlit Secrets.")

    workbook_bytes, current_sha = fetch_github_workbook(token)
    raw_df = pd.read_excel(BytesIO(workbook_bytes))
    required = ["DrawNo", "DrawDate", "1stPrizeNo", "2ndPrizeNo", "3rdPrizeNo"]
    if any(column not in raw_df.columns for column in required):
        raise RuntimeError("Format TotoHistoryAll.xlsx dalam repo tidak sah.")

    validation_error = validate_update(
        raw_df, draw_no, draw_date, first, second, third
    )
    if validation_error:
        raise ValueError(validation_error)

    new_row = {
        "DrawNo": int(draw_no),
        "DrawDate": int(draw_date),
        "1stPrizeNo": int(first),
        "2ndPrizeNo": int(second),
        "3rdPrizeNo": int(third),
    }
    updated = pd.concat([raw_df, pd.DataFrame([new_row])], ignore_index=True)
    output = BytesIO()
    updated.to_excel(output, index=False, engine="openpyxl")

    response = requests.put(
        GITHUB_CONTENTS_API,
        headers=github_headers(token),
        json={
            "message": f"Update Toto Predictor Lite Draw {draw_no}",
            "content": base64.b64encode(output.getvalue()).decode("ascii"),
            "sha": current_sha,
            "branch": GITHUB_BRANCH,
        },
        timeout=30,
    )
    response.raise_for_status()


def copy_button(label, value, key):
    import json

    payload = json.dumps(str(value))
    components.html(
        f"""
        <style>
          html, body {{ margin:0 !important; padding:0 !important; width:100%; }}
          .copy-row {{ display:flex; justify-content:flex-start; align-items:center;
                       width:100%; margin:0 !important; padding:0 !important; }}
          .copy-btn {{ box-sizing:border-box; display:inline-flex; align-items:center;
                       justify-content:center; height:44px; min-height:44px;
                       margin:0 !important; border:1.5px solid #64748b;
                       border-radius:10px; background:#ffffff; color:#243447;
                       padding:0 16px; font-family:'Source Sans Pro', sans-serif;
                       font-size:15px; font-weight:700; line-height:1.2;
                       letter-spacing:0; box-shadow:none; cursor:pointer; }}
          .copy-btn:hover {{ background:#f3f6fa; border-color:#334155; }}
          .copy-msg {{ margin-left:8px; color:#15803d; font-family:'Source Sans Pro', sans-serif;
                       font-size:14px; font-weight:600; }}
        </style>
        <div class="copy-row">
          <button class="copy-btn" onclick='navigator.clipboard.writeText({payload}).then(() => {{
              const msg = document.getElementById("msg_{key}");
              msg.innerText = "Disalin";
              setTimeout(() => msg.innerText = "", 1500);
          }})'>{label}</button>
          <span class="copy-msg" id="msg_{key}"></span>
        </div>
        """,
        height=58,
    )


def build_bridge_v1(first, second, third):
    numbers = [pad4(first), pad4(second), pad4(third)]
    existing = sorted(set("".join(numbers)))
    missing = sorted(set("0123456789") - set(existing))
    pair_rows = []
    base_pairs = []
    for source, number in zip(("1st", "2nd", "3rd"), numbers):
        for position, pair in zip(
            ("Front", "Middle", "Back"),
            (number[:2], number[1:3], number[2:4]),
        ):
            pair_rows.append(
                {"Source": source, "Pair Position": position, "Pair": pair}
            )
            base_pairs.append(pair)
    base_pairs = list(dict.fromkeys(base_pairs))

    rows = []
    seen = set()
    for pair in base_pairs:
        for missing_digit in missing:
            for existing_digit in existing:
                number = f"{pair}{missing_digit}{existing_digit}"
                family = family4(number)
                if family in seen:
                    continue
                seen.add(family)
                rows.append({"No": number, "Family": family, "Base Pair": pair})
    bridge_df = pd.DataFrame(rows, columns=["No", "Family", "Base Pair"])
    text = (
        "🧪 Toto Predictor - Bridge V1\n\n"
        f"Base Pairs:\n{' / '.join(base_pairs)}\n\n"
        f"Missing Digits:\n{' / '.join(missing)}\n\n"
        f"Existing Digits:\n{' / '.join(existing)}\n\n"
        f"Bridge Numbers (Total: {len(bridge_df)}):\n"
    )
    values = bridge_df["No"].tolist()
    text += "\n".join(
        " / ".join(values[index:index + 10])
        for index in range(0, len(values), 10)
    ) or "Tiada output."
    return pd.DataFrame(pair_rows), bridge_df, text


def build_bridge_v2(first, second, third):
    """Bridge V2: base pair + dua digit missing atau dua digit existing."""
    numbers = [pad4(first), pad4(second), pad4(third)]
    existing = sorted(set("".join(numbers)))
    missing = sorted(set("0123456789") - set(existing))
    pair_rows = []
    base_pairs = []
    for source, number in zip(("1st", "2nd", "3rd"), numbers):
        for position, pair in zip(
            ("Front", "Middle", "Back"),
            (number[:2], number[1:3], number[2:4]),
        ):
            pair_rows.append(
                {"Source": source, "Pair Position": position, "Pair": pair}
            )
            base_pairs.append(pair)
    base_pairs = list(dict.fromkeys(base_pairs))

    records = {}
    for pair in base_pairs:
        for pool, mode in ((missing, "2 Missing"), (existing, "2 Existing")):
            for digit_1 in pool:
                for digit_2 in pool:
                    if digit_1 == digit_2:
                        continue
                    number = f"{pair}{digit_1}{digit_2}"
                    record = records.setdefault(
                        number,
                        {"No": number, "Mode": set(), "Base Pair": set()},
                    )
                    record["Mode"].add(mode)
                    record["Base Pair"].add(pair)

    rows = [
        {
            "No": record["No"],
            "Mode": " / ".join(sorted(record["Mode"])),
            "Base Pair": " / ".join(sorted(record["Base Pair"])),
        }
        for record in records.values()
    ]
    bridge_df = pd.DataFrame(rows, columns=["No", "Mode", "Base Pair"])
    text = (
        "🧪 Toto Predictor - Bridge V2\n\n"
        f"Base Pairs:\n{' / '.join(base_pairs)}\n\n"
        f"Missing Digits:\n{' / '.join(missing)}\n\n"
        f"Existing Digits:\n{' / '.join(existing)}"
    )
    for mode in ("2 Missing", "2 Existing"):
        values = (
            bridge_df.loc[
                bridge_df["Mode"].str.contains(mode, regex=False), "No"
            ].tolist()
            if not bridge_df.empty
            else []
        )
        text += f"\n\n{mode} Numbers (Total: {len(values)}):\n"
        text += "\n".join(
            " / ".join(values[index:index + 10])
            for index in range(0, len(values), 10)
        ) or "Tiada output."
    return pd.DataFrame(pair_rows), bridge_df, text


@st.cache_data(show_spinner=False)
def run_lite_backtest(history, draw_count):
    """Uji Bridge V1 dan V2 sahaja pada peralihan draw sejarah."""
    test_history = history.tail(min(int(draw_count), len(history))).reset_index(drop=True)
    quick_rows = []
    detail_rows = []

    for index, source in test_history.iterrows():
        first = pad4(source["first"])
        second = pad4(source["second"])
        third = pad4(source["third"])
        pair_v1, bridge_v1, _ = build_bridge_v1(first, second, third)
        pair_v2, bridge_v2, _ = build_bridge_v2(first, second, third)

        has_next = index + 1 < len(test_history)
        next_row = test_history.iloc[index + 1] if has_next else None
        next_numbers = (
            [pad4(next_row[column]) for column in ("first", "second", "third")]
            if has_next
            else []
        )
        v1_families = set(bridge_v1["Family"].astype(str))
        v2_families = set(bridge_v2["No"].map(family4))
        v1_hits = [number for number in next_numbers if family4(number) in v1_families]
        v2_hits = [number for number in next_numbers if family4(number) in v2_families]

        source_result = " / ".join((first, second, third))
        next_result = " / ".join(next_numbers) if has_next else "Belum ada next draw"
        quick_rows.append(
            {
                "Source Draw": str(source["draw_no"]),
                "Source Result": source_result,
                "Next Draw": str(next_row["draw_no"]) if has_next else "Belum ada next draw",
                "Next Result": next_result,
                "Bridge V1 Hit No": " / ".join(v1_hits),
                "Bridge V2 Hit No": " / ".join(v2_hits),
            }
        )

        base_pairs = list(dict.fromkeys(pair_v1["Pair"].astype(str).tolist()))
        existing = sorted(set(first + second + third))
        missing = sorted(set("0123456789") - set(existing))
        detail_rows.append(
            {
                "Source Draw": str(source["draw_no"]),
                "Source Date": str(source["draw_date"]),
                "Source 1st": first,
                "Source 2nd": second,
                "Source 3rd": third,
                "Base Pairs": " / ".join(base_pairs),
                "Missing Digits": " / ".join(missing),
                "Existing Digits": " / ".join(existing),
                "Bridge V1 Count": len(bridge_v1),
                "Bridge V1 Numbers": " / ".join(bridge_v1["No"].astype(str)),
                "Bridge V2 Count": len(bridge_v2),
                "Bridge V2 Numbers": " / ".join(bridge_v2["No"].astype(str)),
                "Next Draw": str(next_row["draw_no"]) if has_next else "",
                "Next Result": " / ".join(next_numbers),
                "Bridge V1 Hit": "YES" if v1_hits else "NO",
                "Bridge V1 Hit No": " / ".join(v1_hits),
                "Bridge V2 Hit": "YES" if v2_hits else "NO",
                "Bridge V2 Hit No": " / ".join(v2_hits),
            }
        )

    quick_df = pd.DataFrame(quick_rows)
    detail_df = pd.DataFrame(detail_rows)
    completed = max(len(quick_df) - 1, 0)
    v1_hit_count = int(quick_df.iloc[:completed]["Bridge V1 Hit No"].ne("").sum())
    v2_hit_count = int(quick_df.iloc[:completed]["Bridge V2 Hit No"].ne("").sum())
    unique_hit_count = int(
        (
            quick_df.iloc[:completed]["Bridge V1 Hit No"].ne("")
            | quick_df.iloc[:completed]["Bridge V2 Hit No"].ne("")
        ).sum()
    )
    rate = lambda value: round((value / completed * 100), 1) if completed else 0.0
    summary_df = pd.DataFrame(
        {
            "Metric": [
                "Jumlah Draw", "Draw Selesai", "Draw Pending",
                "Bridge V1 Hit", "Bridge V1 Hit Rate %",
                "Bridge V2 Hit", "Bridge V2 Hit Rate %",
                "Bridge V1 atau V2 Hit", "Total Unique Hit Rate %",
            ],
            "Value": [
                len(quick_df), completed, len(quick_df) - completed,
                v1_hit_count, rate(v1_hit_count), v2_hit_count,
                rate(v2_hit_count), unique_hit_count, rate(unique_hit_count),
            ],
        }
    )
    return quick_df, summary_df, detail_df


@st.cache_data(show_spinner=False)
def build_lite_backtest_excel(quick_df, summary_df, detail_df):
    """Bina fail Excel Lite dengan tiga tab sahaja."""
    from openpyxl.styles import Alignment, Font, PatternFill

    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        quick_df.to_excel(writer, sheet_name="Quick Review", index=False)
        summary_df.to_excel(writer, sheet_name="Summary", index=False)
        detail_df.to_excel(writer, sheet_name="Detail", index=False)
        workbook = writer.book
        header_fill = PatternFill("solid", fgColor="17365D")
        header_font = Font(color="FFFFFF", bold=True)
        fills = {
            "v1": PatternFill("solid", fgColor="E2F0D9"),
            "v2": PatternFill("solid", fgColor="DDEBF7"),
        }

        for sheet in workbook.worksheets:
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            sheet.sheet_view.showGridLines = False
            for cell in sheet[1]:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            sheet.row_dimensions[1].height = 32

        quick = workbook["Quick Review"]
        quick.sheet_properties.pageSetUpPr.fitToPage = True
        quick.page_setup.orientation = "landscape"
        quick.page_setup.fitToWidth = 1
        quick.column_dimensions["A"].width = 14
        quick.column_dimensions["B"].width = 24
        quick.column_dimensions["C"].width = 18
        quick.column_dimensions["D"].width = 24
        quick.column_dimensions["E"].width = 20
        quick.column_dimensions["F"].width = 20
        for row in range(2, quick.max_row + 1):
            quick.cell(row, 5).fill = fills["v1"]
            quick.cell(row, 6).fill = fills["v2"]
            for column in range(1, 7):
                quick.cell(row, column).alignment = Alignment(vertical="center", wrap_text=True)

        summary = workbook["Summary"]
        summary.column_dimensions["A"].width = 30
        summary.column_dimensions["B"].width = 18
        for row in range(2, summary.max_row + 1):
            summary.cell(row, 2).font = Font(bold=True)

        detail = workbook["Detail"]
        for column in detail.columns:
            letter = column[0].column_letter
            header = str(column[0].value)
            detail.column_dimensions[letter].width = 55 if "Numbers" in header else min(max(len(header) + 3, 13), 24)
        for row in range(2, detail.max_row + 1):
            for column in range(1, detail.max_column + 1):
                detail.cell(row, column).alignment = Alignment(vertical="top", wrap_text=True)
            detail.row_dimensions[row].height = 45

    output.seek(0)
    return output.getvalue()


def bridge_state(first, second, third):
    numbers = [pad4(first), pad4(second), pad4(third)]
    digit_counts = Counter("".join(numbers))
    unique_pairs = set()
    for number in numbers:
        unique_pairs.update((number[:2], number[1:3], number[2:4]))
    _, bridge_v1, _ = build_bridge_v1(*numbers)
    _, bridge_v2, _ = build_bridge_v2(*numbers)
    return {
        "missing": 10 - len(digit_counts),
        "max_repeat": max(digit_counts.values()),
        "repeat_digits": sum(value >= 2 for value in digit_counts.values()),
        "pairs": len(unique_pairs),
        "v1_count": len(bridge_v1),
        "v2_count": len(bridge_v2),
    }


@st.cache_data(show_spinner=False)
def choose_bridge_route(history, first, second, third, lookback=100):
    """Pilih tahap Bridge sahaja mengikut dasar Route Signal app utama."""
    current = bridge_state(first, second, third)
    samples = []
    start = max(0, len(history) - int(lookback) - 1)
    for index in range(start, len(history) - 1):
        source = history.iloc[index]
        target = history.iloc[index + 1]
        source_numbers = [pad4(source[column]) for column in ("first", "second", "third")]
        target_numbers = [pad4(target[column]) for column in ("first", "second", "third")]
        state = bridge_state(*source_numbers)
        _, v1_df, _ = build_bridge_v1(*source_numbers)
        _, v2_df, _ = build_bridge_v2(*source_numbers)
        target_families = {family4(number) for number in target_numbers}
        v1_hit = bool(set(v1_df["Family"].astype(str)) & target_families)
        v2_hit = bool(set(v2_df["No"].map(family4)) & target_families)
        distance = (
            abs(state["missing"] - current["missing"]) * 3
            + abs(state["max_repeat"] - current["max_repeat"]) * 2
            + abs(state["repeat_digits"] - current["repeat_digits"])
            + abs(state["pairs"] - current["pairs"])
            + abs(state["v1_count"] - current["v1_count"]) / 30
            + abs(state["v2_count"] - current["v2_count"]) / 60
        )
        samples.append(
            {
                "distance": float(distance),
                "recency": index,
                "v1_hit": v1_hit,
                "v2_hit": v2_hit,
            }
        )

    # App utama membandingkan lapan keadaan sejarah terdekat. Pada tahap Bridge,
    # V1 hanya dipilih apabila sokongannya mengatasi V2 dengan margin yang jelas;
    # selain itu pilihan kekal V2. Aras Match tidak dipaparkan dalam app Lite.
    nearest = sorted(samples, key=lambda row: (row["distance"], -row["recency"]))[:8]
    if not nearest:
        return {"route": "Bridge V2", "support": 0, "v1_rate": 0.0, "v2_rate": 0.0}
    weights = [1 / (1 + row["distance"]) for row in nearest]
    total_weight = sum(weights)
    v1_rate = sum(weight * row["v1_hit"] for weight, row in zip(weights, nearest)) / total_weight
    v2_rate = sum(weight * row["v2_hit"] for weight, row in zip(weights, nearest)) / total_weight
    route = "Bridge V1" if v1_rate > v2_rate + 0.25 else "Bridge V2"
    return {
        "route": route,
        "support": len(nearest),
        "v1_rate": round(v1_rate * 100, 1),
        "v2_rate": round(v2_rate * 100, 1),
    }


@st.cache_data(show_spinner=False)
def build_pair_priority(history, first, second, third):
    slots = [
        ("1st", "Front", 0, "first"),
        ("1st", "Middle", 1, "first"),
        ("1st", "Back", 2, "first"),
        ("2nd", "Front", 0, "second"),
        ("2nd", "Middle", 1, "second"),
        ("2nd", "Back", 2, "second"),
        ("3rd", "Front", 0, "third"),
        ("3rd", "Middle", 1, "third"),
        ("3rd", "Back", 2, "third"),
    ]
    v1_hits = Counter()
    transitions = len(history) - 1
    for index in range(transitions):
        source_numbers = [
            pad4(history.iloc[index][column])
            for column in ("first", "second", "third")
        ]
        existing = sorted(set("".join(source_numbers)))
        missing = sorted(set("0123456789") - set(existing))
        targets = {
            family4(history.iloc[index + 1][column])
            for column in ("first", "second", "third")
        }
        for source, position, start, column in slots:
            pair = pad4(history.iloc[index][column])[start:start + 2]
            v1_families = {
                family4(f"{pair}{missing_digit}{existing_digit}")
                for missing_digit in missing
                for existing_digit in existing
            }
            if v1_families & targets:
                v1_hits[(source, position)] += 1

    current = {"first": pad4(first), "second": pad4(second), "third": pad4(third)}
    rows = []
    for order, (source, position, start, column) in enumerate(slots):
        v1 = int(v1_hits[(source, position)])
        rows.append(
            {
                "Source": source,
                "Pair Position": position,
                "Current Pair": current[column][start:start + 2],
                "Historical Hit": v1,
                "Transitions": transitions,
                "_Order": order,
            }
        )
    ranked = pd.DataFrame(rows).sort_values(
        ["Historical Hit", "_Order"], ascending=[False, True], kind="stable"
    ).reset_index(drop=True)
    ranked.insert(0, "Priority", range(1, len(ranked) + 1))
    return ranked.drop(columns="_Order")


def build_pair_numbers(pair, audit_row, first, second, third):
    current = [pad4(first), pad4(second), pad4(third)]
    existing = sorted(set("".join(current)))
    missing = sorted(set("0123456789") - set(existing))
    pair = str(pair).zfill(2)[-2:]
    records = {}

    def add(number, route):
        family = family4(number)
        records.setdefault(
            (route, family),
            {"Pair": pair, "No": number, "Family": family, "Route": route},
        )

    for missing_digit in missing:
        for existing_digit in existing:
            add(f"{pair}{missing_digit}{existing_digit}", "Bridge V1")
    frame = pd.DataFrame(
        records.values(), columns=["Pair", "No", "Family", "Route"]
    )
    lines = [
        "🧭 Toto Predictor - Pilihan Mengikut Pair",
        "",
        f"Pair Pilihan: {pair}",
    ]
    values = frame["No"].tolist()
    lines.extend(["", f"Bridge V1 (Pilihan Unik: {len(values)}):"])
    lines.extend(
        " / ".join(values[index:index + 10])
        for index in range(0, len(values), 10)
    )
    return frame, "\n".join(lines)


def build_pair_numbers_v2(pair, first, second, third):
    current = [pad4(first), pad4(second), pad4(third)]
    existing = sorted(set("".join(current)))
    missing = sorted(set("0123456789") - set(existing))
    pair = str(pair).zfill(2)[-2:]
    records = {}
    for pool, mode in ((missing, "2 Missing"), (existing, "2 Existing")):
        for digit_1 in pool:
            for digit_2 in pool:
                if digit_1 == digit_2:
                    continue
                number = f"{pair}{digit_1}{digit_2}"
                record = records.setdefault(
                    number, {"Pair": pair, "No": number, "Mode": set()}
                )
                record["Mode"].add(mode)
    rows = [
        {
            "Pair": record["Pair"],
            "No": record["No"],
            "Mode": " / ".join(sorted(record["Mode"])),
        }
        for record in records.values()
    ]
    frame = pd.DataFrame(rows, columns=["Pair", "No", "Mode"])
    values = frame["No"].tolist()
    lines = [
        "🧭 Toto Predictor - Pilihan Pair Bridge V2",
        "",
        f"Pair Pilihan: {pair}",
        "",
        f"Bridge V2 (Pilihan Unik: {len(values)}):",
    ]
    lines.extend(
        " / ".join(values[index:index + 10])
        for index in range(0, len(values), 10)
    )
    return frame, "\n".join(lines)


def render_pair_selection(priority_df, first, second, third):
    """Paparan nombor Bridge V1/V2 sebagai cip mendatar seperti Rumah A."""
    st.subheader("🧭 Pilihan Pair Bridge V1 & V2")

    pairs = list(dict.fromkeys(
        str(value).zfill(2)[-2:]
        for value in priority_df["Current Pair"].tolist()
    ))
    if not pairs:
        st.info("Tiada pair untuk dipaparkan.")
        return

    selected_pair = st.selectbox(
        "Pilih Pair",
        options=pairs,
        format_func=lambda pair: f"PAIR {pair}",
        key="unified_pair_selection",
    )
    same_pair = priority_df[
        priority_df["Current Pair"].astype(str).str.zfill(2).str[-2:]
        == selected_pair
    ]
    v1_row = same_pair.iloc[0]
    v1_df, v1_copy = build_pair_numbers(
        selected_pair, v1_row, first, second, third
    )
    v2_df, v2_copy = build_pair_numbers_v2(
        selected_pair, first, second, third
    )

    v1_tab, v2_tab = st.tabs([
        f"Bridge V1 ({len(v1_df)})",
        f"Bridge V2 ({len(v2_df)})",
    ])

    def show_number_chips(frame, copy_text, copy_key):
        numbers = frame["No"].astype(str).tolist()
        chips = []
        for index, number in enumerate(numbers):
            # Semua nombor menggunakan gaya cerah yang konsisten dan jelas.
            style = "background:#f3f6fa;color:#172b4d;border:1px solid #667085;"
            chips.append(
                f'<span style="display:inline-flex;align-items:center;justify-content:center;'
                f'min-width:78px;height:44px;padding:0 13px;box-sizing:border-box;'
                f'border-radius:13px;font-size:17px;font-weight:800;letter-spacing:1px;'
                f'white-space:nowrap;{style}">{number}</span>'
            )
        html = (
            '<div style="display:flex;flex-wrap:wrap;align-items:center;gap:9px;'
            'width:100%;padding:5px 0 13px;">'
            + "".join(chips)
            + "</div>"
        )
        st.markdown(html, unsafe_allow_html=True)
        copy_button("Copy", copy_text, copy_key)

    with v1_tab:
        show_number_chips(v1_df, v1_copy, f"unified_pair_v1_{selected_pair}")
    with v2_tab:
        show_number_chips(v2_df, v2_copy, f"unified_pair_v2_{selected_pair}")


def build_chart_3d(first, second, third, bridge_v1_df, bridge_v2_df):
    numbers = [pad4(first), pad4(second), pad4(third)]
    digit_sums = [sum(int(digit) for digit in number) for number in numbers]
    digit_roots = [0 if value == 0 else 1 + (value - 1) % 9 for value in digit_sums]
    total_sum = str(sum(digit_sums))
    root_sum = str(sum(digit_roots))
    cross_rows = [
        "".join(str(int(top) + int(bottom)) for bottom in root_sum)
        for top in total_sum
    ]
    final_row = str(sum(int(digit) for digit in total_sum)) + str(
        sum(int(digit) for digit in root_sum)
    )
    derived_rows = cross_rows + [final_row]
    chart_rows = [total_sum, root_sum] + derived_rows

    choices = []
    seen = set()
    max_width = max(len(row) for row in derived_rows)
    for column in range(max_width):
        if all(column < len(row) for row in derived_rows):
            value = "".join(row[column] for row in derived_rows)
            if len(value) == 3 and ("Menegak", value) not in seen:
                seen.add(("Menegak", value))
                choices.append({"Pilihan": "Menegak", "3D": value})
    for row_index in range(len(derived_rows) - 1):
        top_row = derived_rows[row_index]
        bottom_row = derived_rows[row_index + 1]
        for column in range(min(len(top_row), len(bottom_row)) - 1):
            variants = [
                ("L Kiri", top_row[column] + bottom_row[column] + bottom_row[column + 1]),
                ("L Kanan", top_row[column + 1] + bottom_row[column + 1] + bottom_row[column]),
            ]
            if row_index < len(cross_rows) - 1:
                variants.append(
                    ("L Atas", top_row[column] + bottom_row[column] + top_row[column + 1])
                )
            for label, value in variants:
                if label != "Menegak" and any(
                    old_label != "Menegak" and old_value == value
                    for old_label, old_value in seen
                ):
                    continue
                if (label, value) not in seen:
                    seen.add((label, value))
                    choices.append({"Pilihan": label, "3D": value})
    choices_df = pd.DataFrame(choices, columns=["Pilihan", "3D"])

    confirmed = []
    for _, choice in choices_df.iterrows():
        anchor = str(choice["3D"])
        for bridge, frame in (("V1", bridge_v1_df), ("V2", bridge_v2_df)):
            for number in frame.get("No", pd.Series(dtype=str)).astype(str):
                if not (Counter(anchor) - Counter(pad4(number))):
                    confirmed.append(
                        {
                            "Pilihan": choice["Pilihan"],
                            "3D": anchor,
                            "No": pad4(number),
                            "Bridge": bridge,
                        }
                    )
    confirmed_df = pd.DataFrame(
        confirmed, columns=["Pilihan", "3D", "No", "Bridge"]
    ).drop_duplicates()
    vertical = choices_df.loc[choices_df["Pilihan"] == "Menegak", "3D"].tolist()
    l_choices = choices_df.loc[choices_df["Pilihan"] != "Menegak", "3D"].tolist()
    text = (
        "🧩 Toto Predictor - Carta 3D\n\n"
        f"Top 3: {' / '.join(numbers)}\n"
        f"Jumlah Digit: {' / '.join(str(value) for value in digit_sums)}\n"
        f"Digital Root: {' / '.join(str(value) for value in digit_roots)}\n"
        f"Asas: {total_sum} / {root_sum}\n\n"
        + "\n".join(chart_rows)
        + f"\n\nPilihan Menegak: {' / '.join(vertical) or 'Tiada'}"
        + f"\nPilihan L: {' / '.join(l_choices) or 'Tiada'}"
    )
    return text, chart_rows, vertical, l_choices, confirmed_df


st.markdown(
    """
    <section class="lite-hero">
      <div class="lite-eyebrow">SMART NUMBER ANALYTICS</div>
      <div class="lite-title">Toto Predictor <span style="color:#08a6b5">Lite</span></div>
      <div class="lite-subtitle">Bridge Analysis • Pattern Exploration • Historical Backtest</div>
      <span class="lite-chip">● BRIDGE ANALYSIS SYSTEM</span>
    </section>
    """,
    unsafe_allow_html=True,
)

try:
    history, data_source = load_history()
except Exception as error:
    st.error(str(error))
    st.stop()

latest = history.iloc[-1]
draw_no_display = str(latest["draw_no"])
first_display = pad4(latest["first"])
second_display = pad4(latest["second"])
third_display = pad4(latest["third"])
date_display = str(latest["draw_date"])

st.markdown(
    f"""
    <section class="latest-result-card">
      <div class="latest-result-heading">
        <div class="latest-result-title-wrap">
          <strong>📅 KEPUTUSAN TERKINI</strong>
          <span class="latest-result-drawno">Draw No: {draw_no_display}</span>
        </div>
        <span class="latest-result-date">Tarikh: {date_display}</span>
      </div>
      <div class="latest-result-grid">
        <div class="latest-result-item is-first">
          <span class="latest-result-label">1st Prize</span>
          <span class="latest-result-number">{first_display}</span>
        </div>
        <div class="latest-result-item is-second">
          <span class="latest-result-label">2nd Prize</span>
          <span class="latest-result-number">{second_display}</span>
        </div>
        <div class="latest-result-item is-third">
          <span class="latest-result-label">3rd Prize</span>
          <span class="latest-result-number">{third_display}</span>
        </div>
      </div>
    </section>
    """,
    unsafe_allow_html=True,
)

with st.expander("📝 Update Keputusan", expanded=False):
    update_columns = st.columns(2)
    new_draw_no = update_columns[0].text_input(
        "Draw No baharu", key="lite_new_draw_no"
    ).strip()
    new_draw_date = update_columns[1].text_input(
        "Tarikh baharu (YYYYMMDD)", key="lite_new_draw_date", max_chars=8
    ).strip()
    prize_columns = st.columns(3)
    new_first = prize_columns[0].text_input(
        "1st Prize baharu", key="lite_new_first", max_chars=4
    ).strip()
    new_second = prize_columns[1].text_input(
        "2nd Prize baharu", key="lite_new_second", max_chars=4
    ).strip()
    new_third = prize_columns[2].text_input(
        "3rd Prize baharu", key="lite_new_third", max_chars=4
    ).strip()
    confirm_update = st.checkbox(
        "Saya telah menyemak dan mengesahkan keputusan ini.",
        key="lite_confirm_update",
    )

    if st.button("Simpan Keputusan", key="lite_save_result"):
        if not confirm_update:
            st.error("Tandakan kotak pengesahan sebelum menyimpan.")
        else:
            try:
                with st.spinner("Menyimpan keputusan ke repo Lite..."):
                    update_github_history(
                        new_draw_no,
                        new_draw_date,
                        new_first,
                        new_second,
                        new_third,
                    )
                load_history.clear()
                st.success(f"Draw {new_draw_no} berjaya disimpan.")
                st.rerun()
            except ValueError as error:
                st.error(str(error))
            except requests.HTTPError as error:
                status = getattr(error.response, "status_code", "")
                st.error(
                    f"GitHub menolak kemas kini ({status}). "
                    "Semak token dan akses repo Lite."
                )
            except Exception as error:
                st.error(f"Kemas kini gagal: {error}")

st.divider()
with st.expander("🧪 Backtest Bridge V1 + V2", expanded=False):
    draw_options = [value for value in (30, 50, 100, 200, 500) if value <= len(history)]
    if len(history) not in draw_options and len(history) < 30:
        draw_options.append(len(history))
    default_index = draw_options.index(100) if 100 in draw_options else len(draw_options) - 1
    backtest_draws = st.selectbox(
        "Jumlah source draw untuk test",
        draw_options,
        index=default_index,
        key="lite_backtest_draws",
    )
    if st.button("Run Backtest", key="run_lite_backtest"):
        with st.spinner("Backtest sedang berjalan..."):
            quick_review, summary, detail = run_lite_backtest(
                history, backtest_draws
            )
            workbook_bytes = build_lite_backtest_excel(
                quick_review, summary, detail
            )
            st.session_state["lite_backtest_result"] = {
                "draws": backtest_draws,
                "quick": quick_review,
                "summary": summary,
                "detail": detail,
                "excel": workbook_bytes,
            }

    backtest_result = st.session_state.get("lite_backtest_result")
    if backtest_result:
        completed = int(
            backtest_result["summary"].loc[
                backtest_result["summary"]["Metric"] == "Draw Selesai", "Value"
            ].iloc[0]
        )
        st.success(f"Backtest selesai: {completed} draw lengkap diuji.")
        with st.expander("Lihat Summary", expanded=False):
            st.dataframe(
                backtest_result["summary"],
                hide_index=True,
                use_container_width=True,
            )
        with st.expander("Lihat Quick Review", expanded=False):
            st.dataframe(
                backtest_result["quick"],
                hide_index=True,
                use_container_width=True,
                height=360,
            )
        with st.expander("Lihat Detail", expanded=False):
            st.dataframe(
                backtest_result["detail"],
                hide_index=True,
                use_container_width=True,
                height=360,
            )
        st.download_button(
            "📥 Download Backtest Excel",
            data=backtest_result["excel"],
            file_name=(
                f"Toto_Predictor_Lite_Backtest_"
                f"{backtest_result['draws']}_Draw.xlsx"
            ),
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="download_lite_backtest",
        )

st.divider()
st.subheader("🎲 Jana Analisis")
input_columns = st.columns(3)
first = input_columns[0].text_input("1st Prize", value=pad4(latest["first"]), max_chars=4)
second = input_columns[1].text_input("2nd Prize", value=pad4(latest["second"]), max_chars=4)
third = input_columns[2].text_input("3rd Prize", value=pad4(latest["third"]), max_chars=4)

if st.button("Generate", type="primary"):
    if not all(value.isdigit() and len(value) == 4 for value in (first, second, third)):
        st.error("Masukkan tepat empat digit untuk setiap keputusan.")
    else:
        st.session_state["generated_values"] = (first, second, third)

if "generated_values" not in st.session_state:
    st.stop()

first, second, third = st.session_state["generated_values"]
priority_df = build_pair_priority(history, first, second, third)
pair_df, bridge_df, bridge_text = build_bridge_v1(first, second, third)
bridge_v2_pair_df, bridge_v2_df, bridge_v2_text = build_bridge_v2(
    first, second, third
)

# Paparan analisis Bridge V1/V2 terperinci dibuang untuk ringkaskan UI.
# Data Bridge masih dijana kerana digunakan oleh carta 3D dan analisis lain.
render_pair_selection(priority_df, first, second, third)


st.divider()
st.subheader("🧩 Visualisasi Carta 3D")
chart_text, chart_rows, vertical, l_choices, confirmed_df = build_chart_3d(
    first, second, third, bridge_df, bridge_v2_df
)
st.code("\n".join(chart_rows), language=None)
st.markdown(
    f"**Pilihan Menegak:** {' / '.join(vertical) or 'Tiada'}  \n"
    f"**Pilihan L:** {' / '.join(l_choices) or 'Tiada'}  \n"
    f"**Carta 3D + Bridge:** {len(confirmed_df)}"
)
copy_button("Copy Carta 3D", chart_text, "chart_3d")
