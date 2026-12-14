"""ICS Guard - login + mobile-style dashboard for the hybrid anomaly detector.

Run from the project folder:
    streamlit run app.py

Demo logins (change them in USERS below):
    admin / admin123
    operator / operator123
"""
import base64
import hashlib
import hmac
import io
import wave
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.detect import DEFAULT_FEATURES, DEFAULT_RAW, NORMAL_NAMES, align, detect

# ------------------------------------------------------------------ settings
APP_NAME = "ICS Guard"
PLANT_NAME = "Water Treatment Plant - Tank Unit 01"
POSTER_IMAGE = Path("assets") / "login.jpg"  # optional: put your own photo here


def _hash(password):
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


# username -> (sha256 of password, display name, role)
USERS = {
    "admin": (_hash("admin123"), "Administrator", "Security Engineer"),
    "operator": (_hash("operator123"), "Plant Operator", "Control Room"),
}

SENSORS = {
    "level": ("Tank level", "%"),
    "inlet_flow": ("Inlet flow", "L/s"),
    "outlet_flow": ("Outlet flow", "L/s"),
    "pressure": ("Pressure", "bar"),
}

ATTACK_INFO = {
    "command_injection": ("Command injection", "Attacker sends false ON/OFF commands to the pump or valve."),
    "flatline": ("Flatline", "A sensor gets stuck and keeps reporting the same value."),
    "sensor_spoofing": ("Sensor spoofing", "A sensor reports fake readings that hide the real state."),
    "slow_drift": ("Slow drift", "Readings are pushed off very slowly so no single step looks wrong."),
}

REASON_COLORS = {"rules": "#d9a03f", "pca": "#4a8fd4", "rules + pca": "#d0504a"}
PAGES = [
    ("home", "Home", ":material/home:"),
    ("monitor", "Monitor", ":material/monitoring:"),
    ("analysis", "Analysis", ":material/analytics:"),
    ("alarms", "Alarms", ":material/notifications:"),
]

st.set_page_config(page_title=APP_NAME, page_icon=":material/shield:", layout="wide")

# ------------------------------------------------------------------ styling
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root {
  --bg: #0f1215; --panel: #161a1f; --panel-2: #1b2026; --line: #272d35;
  --text: #e3e7ec; --muted: #8b95a1; --accent: #4a8fd4;
  --ok: #3fa877; --warn: #d9a03f; --alarm: #d0504a;
}
.stApp { background: var(--bg); color: var(--text); }
.stApp, .stApp p, .stApp label, .stApp input, .stApp button { font-family: 'IBM Plex Sans', 'Segoe UI', sans-serif; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none; }
.block-container { max-width: 1180px; padding-top: 1.4rem; padding-bottom: 6.5rem; }
h1, h2, h3, h4, p, label, span, div { color: inherit; }

.card { background: var(--panel); border: 1px solid var(--line); border-radius: 6px; padding: 14px 16px; margin-bottom: 10px; }
.kpi-label { font-size: .72rem; color: var(--muted); text-transform: uppercase; letter-spacing: .08em; font-weight: 500; }
.kpi-value { font-family: 'IBM Plex Mono', Consolas, monospace; font-size: 1.65rem; font-weight: 500; margin-top: 4px; font-variant-numeric: tabular-nums; }
.kpi-sub { font-size: .78rem; color: var(--muted); margin-top: 2px; }
.muted { color: var(--muted); font-size: .88rem; }
.title { font-size: 1.35rem; font-weight: 600; line-height: 1.25; letter-spacing: -.01em; }
.eyebrow { font-size: .7rem; color: var(--muted); text-transform: uppercase; letter-spacing: .12em; margin-bottom: 2px; }
.chip { display: inline-block; padding: 1px 7px; border-radius: 3px; font-size: .72rem; font-weight: 500;
        margin-right: 5px; font-family: 'IBM Plex Mono', Consolas, monospace; }
.status { background: var(--panel); border: 1px solid var(--line); border-left-width: 3px; border-radius: 6px;
          padding: 11px 16px; margin-bottom: 12px; display: flex; align-items: center; gap: 12px; font-size: .92rem; }
.status .dot { width: 8px; height: 8px; border-radius: 50%; flex: none; }
.status.ok { border-left-color: var(--ok); } .status.ok .dot { background: var(--ok); }
.status.bad { border-left-color: var(--alarm); background: #1d1617; } .status.bad .dot { background: var(--alarm); }
.alarm-row { display: flex; justify-content: space-between; align-items: center; gap: 10px; font-size: .9rem; }
.mono { font-family: 'IBM Plex Mono', Consolas, monospace; }
.section { font-size: .78rem; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: .1em;
           margin: 20px 0 8px 0; padding-bottom: 6px; border-bottom: 1px solid var(--line); }
hr { border-color: var(--line); }

/* login */
.login-brand { font-size: 1.5rem; font-weight: 600; margin-bottom: 2px; letter-spacing: -.01em; }
.st-key-login_box { background: var(--panel); border: 1px solid var(--line); border-radius: 6px; padding: 28px 26px; }
.poster img { width: 100%; border-radius: 6px; border: 1px solid var(--line); display: block; }

/* widgets */
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] * { color: #aab3be !important; font-size: .82rem; }
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="base-input"] {
  background: var(--bg) !important; border-color: var(--line) !important; border-radius: 4px !important; }
[data-baseweb="input"] input, [data-baseweb="base-input"] input { color: var(--text) !important; -webkit-text-fill-color: var(--text); }
.stButton button, .stDownloadButton button, .stFormSubmitButton button, [data-testid="stPopover"] button {
  border-radius: 4px !important; font-weight: 500; }
.stButton button[kind="secondary"], [data-testid="stPopover"] button, .stDownloadButton button {
  background: var(--panel-2) !important; color: var(--text) !important; border: 1px solid var(--line) !important; }
.stButton button[kind="primary"], .stFormSubmitButton button {
  background: var(--accent) !important; color: #fff !important; border: 1px solid var(--accent) !important; }
.stTextInput input { background: transparent !important; }
.st-key-beeper { position: absolute; width: 1px; height: 1px; overflow: hidden; opacity: 0; }

/* bottom navigation bar (mobile-app style tab bar) */
.st-key-bottomnav {
  position: fixed; bottom: 0; left: 0; right: 0; z-index: 1000;
  background: var(--panel); border-top: 1px solid var(--line); padding: 6px max(12px, calc(50vw - 300px)) 8px;
}
.st-key-bottomnav [data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important; gap: .25rem; }
.st-key-bottomnav [data-testid="stColumn"], .st-key-bottomnav [data-testid="column"] {
  min-width: 0 !important; width: auto !important; flex: 1 1 0 !important; }
.st-key-bottomnav .stButton button, .st-key-bottomnav .stButton button[kind="secondary"] {
  background: transparent !important; border: none !important; border-top: 2px solid transparent !important;
  border-radius: 0 !important; color: var(--muted) !important; width: 100%; padding: 6px 2px; font-size: .78rem; }
.st-key-bottomnav .stButton button:hover { color: var(--text) !important; }
.st-key-bottomnav .stButton button[kind="primary"] {
  background: transparent !important; border: none !important; border-top: 2px solid var(--accent) !important;
  border-radius: 0 !important; color: var(--text) !important; }
</style>
""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ helpers
def card(html):
    st.markdown(f'<div class="card">{html}</div>', unsafe_allow_html=True)


def kpi(label, value, sub=""):
    card(
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
    )


def chip(text, color):
    return f'<span class="chip" style="background:{color}1f;color:{color};border:1px solid {color}66">{text}</span>'


def style_chart(chart, height=280):
    return (
        chart.properties(height=height)
        .configure(background="transparent", font="IBM Plex Sans")
        .configure_axis(
            labelColor="#8b95a1", titleColor="#8b95a1",
            gridColor="#ffffff0d", domainColor="#ffffff22", tickColor="#ffffff22",
        )
        .configure_legend(labelColor="#aab3be", titleColor="#8b95a1", orient="top")
        .configure_view(strokeWidth=0)
    )


def show_chart(chart, height=280):
    st.altair_chart(style_chart(chart, height), theme=None, width="stretch")


def go(page):
    st.session_state.page = page


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner="Running detection...")
def load_data(raw_path, features_path):
    raw = pd.read_csv(raw_path)
    features = pd.read_csv(features_path)
    out = detect(raw, features)
    raw_aligned, _ = align(raw, features)
    sensors = [c for c in list(SENSORS) + ["pump_state", "valve_state"] if c in raw_aligned.columns]
    data = pd.concat(
        [raw_aligned[sensors], out.drop(columns=["timestamp"], errors="ignore")], axis=1
    )
    if "timestamp" in raw_aligned.columns:
        data.insert(0, "timestamp", raw_aligned["timestamp"])
    data.insert(0, "step", np.arange(len(data)))
    if "attack_type" in data.columns:
        data["attack_type"] = data["attack_type"].fillna("normal").astype(str).str.lower()
    return data


def get_data():
    try:
        return load_data(str(DEFAULT_RAW), str(DEFAULT_FEATURES))
    except FileNotFoundError as error:
        st.error(f"{error}\n\nGenerate the data and train the models first:\n`python -m src.train`")
        st.stop()


def has_labels(data):
    return "label" in data.columns


def attack_table(data):
    rows = []
    for attack in sorted(t for t in data["attack_type"].unique() if t not in NORMAL_NAMES):
        mask = data["attack_type"] == attack
        rows.append({
            "attack": attack,
            "Rules": data.loc[mask, "rule_alarm"].mean(),
            "PCA": data.loc[mask, "pca_alarm"].mean(),
            "Hybrid": data.loc[mask, "alarm"].mean(),
            "rows": int(mask.sum()),
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ login page
def poster_html():
    if POSTER_IMAGE.exists():
        encoded = base64.b64encode(POSTER_IMAGE.read_bytes()).decode()
        return f'<div class="poster"><img src="data:image/jpeg;base64,{encoded}"></div>'
    svg = """<svg viewBox="0 0 640 720" xmlns="http://www.w3.org/2000/svg" font-family="IBM Plex Mono, Consolas, monospace">
  <defs>
    <pattern id="grid" width="20" height="20" patternUnits="userSpaceOnUse">
      <path d="M20 0H0V20" fill="none" stroke="#1b2128" stroke-width="1"/>
    </pattern>
    <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M0 0L10 5L0 10z" fill="#8995a3"/>
    </marker>
  </defs>
  <rect width="640" height="720" fill="#12161a"/>
  <rect width="640" height="720" fill="url(#grid)"/>

  <text x="40" y="58" font-size="11" letter-spacing="2" fill="#8b95a1">PROCESS &amp; INSTRUMENTATION DIAGRAM</text>
  <text x="40" y="86" font-family="IBM Plex Sans, Segoe UI, sans-serif" font-size="22" font-weight="600" fill="#e3e7ec">Tank Unit T-101 — Water Treatment</text>

  <g stroke="#8995a3" stroke-width="1.6" fill="none">
    <!-- inlet line -->
    <path d="M30 250 H120" marker-end="url(#arrow)"/>
    <path d="M150 250 H200"/>
    <!-- inlet control valve XV-101 -->
    <path d="M120 240 L150 260 L150 240 L120 260 Z" fill="#12161a"/>
    <path d="M135 250 V226"/><path d="M123 226 H147 A12 12 0 0 0 123 226"/>

    <!-- tank T-101 -->
    <path d="M200 190 Q270 150 340 190 V470 H200 Z" fill="#141a20"/>
    <path d="M200 330 H340" stroke-dasharray="6 5" stroke="#4a8fd4"/>
    <!-- outlet -->
    <path d="M270 470 V540 H398"/>
    <!-- pump P-101 -->
    <circle cx="420" cy="540" r="22" fill="#12161a"/>
    <path d="M405 528 L439 540 L405 552"/>
    <path d="M442 540 H520"/>
    <!-- outlet valve XV-102 -->
    <path d="M520 530 L550 550 L550 530 L520 550 Z" fill="#12161a"/>
    <path d="M550 540 H612" marker-end="url(#arrow)"/>
  </g>

  <!-- instrument bubbles -->
  <g font-size="10" fill="#c9d0d8" text-anchor="middle">
    <g stroke="#8995a3" stroke-width="1.4" fill="#12161a">
      <circle cx="80" cy="190" r="19"/><circle cx="395" cy="300" r="19"/>
      <circle cx="480" cy="460" r="19"/><circle cx="590" cy="470" r="19"/>
    </g>
    <path d="M80 209 V250" stroke="#8995a3" stroke-width="1.2"/>
    <path d="M340 300 H376" stroke="#8995a3" stroke-width="1.2"/>
    <path d="M480 479 V540" stroke="#8995a3" stroke-width="1.2"/>
    <path d="M590 489 V540" stroke="#8995a3" stroke-width="1.2"/>
    <text x="80" y="187">FT</text><text x="80" y="199">101</text>
    <text x="395" y="297">LT</text><text x="395" y="309">102</text>
    <text x="480" y="457">PT</text><text x="480" y="469">103</text>
    <text x="590" y="467">ZT</text><text x="590" y="479">104</text>
  </g>

  <!-- equipment tags -->
  <g font-size="11" fill="#c9d0d8">
    <text x="270" y="400" text-anchor="middle">T-101</text>
    <text x="270" y="415" text-anchor="middle" fill="#8b95a1" font-size="9">STORAGE TANK</text>
    <text x="350" y="326" fill="#4a8fd4" font-size="9">LAH</text>
    <text x="420" y="584" text-anchor="middle">P-101</text>
    <text x="135" y="282" text-anchor="middle">XV-101</text>
    <text x="535" y="572" text-anchor="middle">XV-102</text>
    <text x="34" y="240" fill="#8b95a1" font-size="9">RAW WATER IN</text>
    <text x="566" y="572" fill="#8b95a1" font-size="9"> </text>
  </g>

  <!-- control system -->
  <g>
    <rect x="430" y="140" width="170" height="64" fill="#161b21" stroke="#8995a3" stroke-width="1.4"/>
    <text x="515" y="166" font-size="12" fill="#e3e7ec" text-anchor="middle">PLC-01</text>
    <text x="515" y="184" font-size="9" fill="#8b95a1" text-anchor="middle">CONTROL LOGIC</text>
    <rect x="430" y="40" width="170" height="64" fill="#13202d" stroke="#4a8fd4" stroke-width="1.4"/>
    <text x="515" y="66" font-size="12" fill="#e3e7ec" text-anchor="middle">IDS-01</text>
    <text x="515" y="84" font-size="9" fill="#7fb0e0" text-anchor="middle">RULES + PCA MONITOR</text>
  </g>
  <g stroke="#6b7684" stroke-width="1.1" fill="none" stroke-dasharray="5 4">
    <path d="M515 104 V140" stroke="#4a8fd4"/>
    <path d="M430 172 H80 V171"/>
    <path d="M395 281 V172"/>
    <path d="M499 460 H560 V204"/>
    <path d="M609 470 H620 V172 H600"/>
    <path d="M135 214 V172"/>
  </g>

  <!-- title block -->
  <g font-size="9" fill="#8b95a1">
    <rect x="360" y="616" width="250" height="72" fill="#12161a" stroke="#3a424c"/>
    <path d="M360 640 H610 M360 664 H610 M490 616 V688" stroke="#3a424c"/>
    <text x="370" y="632">DRAWING</text><text x="500" y="632" fill="#c9d0d8">P&amp;ID-WTP-101</text>
    <text x="370" y="656">SYSTEM</text><text x="500" y="656" fill="#c9d0d8">ICS GUARD</text>
    <text x="370" y="680">REV</text><text x="500" y="680" fill="#c9d0d8">C</text>
  </g>
  <g font-size="9" fill="#8b95a1">
    <path d="M40 640 H70" stroke="#8995a3" stroke-width="1.6"/><text x="78" y="643">PROCESS LINE</text>
    <path d="M40 660 H70" stroke="#6b7684" stroke-width="1.1" stroke-dasharray="5 4"/><text x="78" y="663">SIGNAL LINE</text>
    <path d="M40 680 H70" stroke="#4a8fd4" stroke-width="1.1" stroke-dasharray="5 4"/><text x="78" y="683">MONITORING LINK</text>
  </g>
</svg>"""
    encoded = base64.b64encode(svg.encode("utf-8")).decode()
    return f'<div class="poster"><img src="data:image/svg+xml;base64,{encoded}" alt="Industrial plant"></div>'


def login_page():
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        st.markdown(poster_html(), unsafe_allow_html=True)
    with right:
        st.markdown("<div style='height:9vh'></div>", unsafe_allow_html=True)
        with st.container(key="login_box"):
            st.markdown(
                '<div class="eyebrow">Operator console</div>'
                f'<div class="login-brand">{APP_NAME}</div>'
                f'<div class="muted" style="margin-bottom:18px">{PLANT_NAME}</div>',
                unsafe_allow_html=True,
            )
            with st.form("login", border=False):
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Sign in", width="stretch")
            if submitted:
                user = USERS.get(username.strip().lower())
                if user and hmac.compare_digest(user[0], _hash(password)):
                    st.session_state.user = username.strip().lower()
                    st.session_state.page = "home"
                    st.rerun()
                else:
                    st.error("Invalid username or password.")
            st.markdown(
                '<div class="muted" style="margin-top:16px;font-size:.78rem;border-top:1px solid #272d35;padding-top:12px">'
                'Authorised personnel only. Access is logged.<br>'
                'Demo: <span class="mono">admin / admin123</span></div>',
                unsafe_allow_html=True,
            )


# ------------------------------------------------------------------ app chrome
def top_bar(title, subtitle):
    name, role = USERS[st.session_state.user][1:]
    left, right = st.columns([5, 1.3], vertical_alignment="center")
    with left:
        st.markdown(
            f'<div class="eyebrow">{APP_NAME} · T-101</div><div class="title">{title}</div>'
            f'<div class="muted">{subtitle}</div>',
            unsafe_allow_html=True,
        )
    with right:
        with st.popover(f":material/account_circle: {name.split()[0]}", width="stretch"):
            st.markdown(f"**{name}**  \n{role}")
            if st.button("Log out", icon=":material/logout:", width="stretch"):
                for key in ["user", "page"]:
                    st.session_state.pop(key, None)
                st.rerun()


def bottom_nav():
    current = st.session_state.get("page", "home")
    with st.container(key="bottomnav"):
        cols = st.columns(len(PAGES))
        for col, (key, label, icon) in zip(cols, PAGES):
            col.button(
                label, icon=icon, key=f"nav_{key}",
                type="primary" if key == current else "secondary",
                on_click=go, args=(key,), width="stretch",
            )


# ------------------------------------------------------------------ pages
def tank_gauge(level, low, high):
    pct = 0 if high == low else (level - low) / (high - low)
    pct = float(np.clip(pct, 0, 1))
    fill_h = 118 * pct
    ticks = "".join(
        f'<path d="M92 {20 + i * 29.5:.1f} H100" stroke="#3a424c"/>'
        f'<text x="104" y="{23 + i * 29.5:.1f}" font-size="8" fill="#8b95a1">{100 - i * 25}</text>'
        for i in range(5)
    )
    return f"""
<div class="card">
  <div class="kpi-label">LT-102 · Tank level</div>
  <div style="display:flex;align-items:center;gap:14px;margin-top:8px">
    <svg viewBox="0 0 125 150" width="125" height="150" font-family="IBM Plex Mono, Consolas, monospace">
      <rect x="30" y="18" width="58" height="122" fill="#0f1215" stroke="#3a424c"/>
      <rect x="32" y="{138 - fill_h:.1f}" width="54" height="{fill_h:.1f}" fill="#4a8fd4" opacity=".75"/>
      {ticks}
    </svg>
    <div>
      <div class="kpi-value">{pct:.0%}</div>
      <div class="kpi-sub mono">PV {level:.2f}</div>
    </div>
  </div>
</div>"""


def page_home(data):
    top_bar("Overview", PLANT_NAME)

    recent = data.tail(200)
    recent_alarms = int(recent["alarm"].sum())
    if recent_alarms:
        st.markdown(
            f'<div class="status bad"><div class="dot"></div><div><b>Alarm condition</b> &nbsp;'
            f'<span class="muted">{recent_alarms} alarms in the last 200 time steps</span></div></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="status ok"><div class="dot"></div><div><b>Normal operation</b> &nbsp;'
            '<span class="muted">No alarms in the last 200 time steps</span></div></div>',
            unsafe_allow_html=True,
        )

    cols = st.columns(4)
    with cols[0]:
        kpi("Time steps", f"{len(data):,}", "rows analysed")
    with cols[1]:
        kpi("Alarms", f"{int(data['alarm'].sum()):,}", "rules + PCA")
    if has_labels(data):
        is_attack = data["label"].astype(int) == 1
        with cols[2]:
            kpi("Detected", f"{data.loc[is_attack, 'alarm'].mean():.0%}", "of real attacks")
        with cols[3]:
            kpi("False alarms", f"{data.loc[~is_attack, 'alarm'].mean():.1%}", "of normal rows")

    st.markdown('<div class="section">Latest readings</div>', unsafe_allow_html=True)
    last = data.iloc[-1]
    gauge_col, reading_col = st.columns([1, 2.4])
    with gauge_col:
        st.markdown(tank_gauge(last["level"], data["level"].min(), data["level"].max()), unsafe_allow_html=True)
    with reading_col:
        row1 = st.columns(3)
        for col, key in zip(row1, ["inlet_flow", "outlet_flow", "pressure"]):
            if key in data.columns:
                label, unit = SENSORS[key]
                with col:
                    kpi(label, f"{last[key]:.2f}", unit)
        row2 = st.columns(3)
        with row2[0]:
            pump_on = int(last.get("pump_state", 0)) == 1
            kpi("Pump", "ON" if pump_on else "OFF", chip("running" if pump_on else "stopped", "#3fa877" if pump_on else "#64748b"))
        with row2[1]:
            valve_open = int(last.get("valve_state", 0)) == 1
            kpi("Valve", "OPEN" if valve_open else "CLOSED", chip("flowing" if valve_open else "shut", "#4a8fd4" if valve_open else "#64748b"))
        with row2[2]:
            kpi("PCA score", f"{last['pca_score']:.2f}", "alarm at 0.50")

    st.markdown('<div class="section">Recent alarms</div>', unsafe_allow_html=True)
    latest = data[data["alarm"] == 1].tail(5).iloc[::-1]
    if latest.empty:
        card('<span class="muted">No alarms raised.</span>')
    for _, row in latest.iterrows():
        when = row["timestamp"] if "timestamp" in row else f"step {row['step']}"
        rules = row["rules_fired"] or "no rule - pattern found by PCA"
        card(
            f'<div class="alarm-row"><div><b>Step {row["step"]}</b> <span class="muted">· {when}</span><br>'
            f'<span class="muted">{rules}</span></div>'
            f'<div>{chip(row["reason"], REASON_COLORS.get(row["reason"], "#94a3b8"))}</div></div>'
        )
    st.button("See all alarms", icon=":material/arrow_forward:", on_click=go, args=("alarms",))


def beep_sound(variant=0):
    """Two short beeps as a WAV file. 'variant' makes each file unique so it replays."""
    rate = 22050
    t = np.arange(int(rate * 0.45)) / rate
    tone = np.sin(2 * np.pi * 880 * t) * 0.6
    gate = ((t < 0.15) | ((t > 0.25) & (t < 0.40))).astype(float)
    samples = (tone * gate * 32767).astype("<i2")
    samples = np.concatenate([samples, np.zeros(int(variant) % 97 + 1, dtype="<i2")])
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(samples.tobytes())
    return buffer.getvalue()


def live_chart(window, sensor):
    label, unit = SENSORS[sensor]
    layers = []
    if has_labels(window):
        attacks = window[window["label"].astype(int) == 1]
        if not attacks.empty:
            layers.append(alt.Chart(attacks).mark_rule(color="#d0504a", opacity=0.08).encode(x="step:Q"))
    alarms = window[window["alarm"] == 1]
    if not alarms.empty:
        layers.append(
            alt.Chart(alarms).mark_rule(color="#d0504a", opacity=0.45, strokeWidth=1).encode(x="step:Q")
        )
    layers.append(
        alt.Chart(window).mark_line(color="#7fb0e0", strokeWidth=2).encode(
            x=alt.X("step:Q", title="Time step", scale=alt.Scale(nice=False)),
            y=alt.Y(f"{sensor}:Q", title=f"{label} ({unit})", scale=alt.Scale(zero=False)),
        )
    )
    if not alarms.empty:
        layers.append(
            alt.Chart(alarms).mark_point(size=70, filled=True, shape="triangle-up").encode(
                x="step:Q", y=f"{sensor}:Q",
                color=alt.Color("reason:N", title="Alarm from",
                                scale=alt.Scale(domain=list(REASON_COLORS), range=list(REASON_COLORS.values()))),
                tooltip=["step", sensor, "reason", "rules_fired", "pca_score"],
            )
        )
    return alt.layer(*layers)


def live_monitor(data, sensor):
    ss = st.session_state
    ss.setdefault("live_pos", 200)
    ss.setdefault("live_running", False)
    ss.setdefault("live_speed", 5)
    ss.setdefault("live_sound", True)
    ss.setdefault("beep_count", 0)

    c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.6, 1.3], vertical_alignment="bottom")
    if c1.button("Pause" if ss.live_running else "Start",
                 icon=":material/pause:" if ss.live_running else ":material/play_arrow:",
                 type="primary", width="stretch"):
        ss.live_running = not ss.live_running
        st.rerun()
    if c2.button("Restart", icon=":material/replay:", width="stretch"):
        ss.live_pos = 200
        ss.last_alarm = None
        st.rerun()
    ss.live_speed = c3.select_slider("Speed (steps / second)", [1, 2, 5, 10, 20], value=ss.live_speed)
    ss.live_sound = c4.toggle("Beep on alarm", value=ss.live_sound)
    st.caption("Audible alarm plays in this browser tab. Keep the tab open while streaming.")

    @st.fragment(run_every=1.0 if ss.live_running else None)
    def stream():
        previous = ss.live_pos
        if ss.live_running:
            ss.live_pos = min(len(data), ss.live_pos + ss.live_speed)
            if ss.live_pos >= len(data):
                ss.live_running = False
        new_rows = data.iloc[previous:ss.live_pos]
        new_alarms = new_rows[new_rows["alarm"] == 1]

        current = data.iloc[max(0, ss.live_pos - 1)]
        window = data.iloc[max(0, ss.live_pos - 300):ss.live_pos]

        if not new_alarms.empty:
            ss.last_alarm = new_alarms.iloc[-1].to_dict()
        last = ss.get("last_alarm")
        recent_alarm = last is not None and 0 <= ss.live_pos - last["step"] <= max(15, 3 * ss.live_speed)

        if recent_alarm:
            first = last
            st.markdown(
                f'<div class="status bad"><div class="dot"></div><div><b>ALARM at step {int(first["step"])}</b><br>'
                f'<span class="muted">Source: {first["reason"]} · {first["rules_fired"] or "PCA pattern"}</span></div></div>',
                unsafe_allow_html=True,
            )
        if not new_alarms.empty:
            hit = new_alarms.iloc[0]
            st.toast(f"Alarm at step {int(hit['step'])} ({hit['reason']})", icon=":material/warning:")
            if ss.live_sound:
                ss.beep_count += 1
                with st.container(key="beeper"):
                    st.audio(beep_sound(ss.beep_count), format="audio/wav", autoplay=True)
        if not recent_alarm:
            state = "Streaming" if ss.live_running else "Paused"
            st.markdown(
                f'<div class="status ok"><div class="dot"></div><div><b>{state} - no new alarms</b><br>'
                f'<span class="muted">Step {ss.live_pos} of {len(data)}</span></div></div>',
                unsafe_allow_html=True,
            )

        show_chart(live_chart(window, sensor), 300)

        cols = st.columns(4)
        for col, key in zip(cols, [k for k in SENSORS if k in data.columns]):
            with col:
                kpi(SENSORS[key][0], f"{current[key]:.2f}", SENSORS[key][1])
        recent = int(window["alarm"].sum())
        card(
            f"Alarms in this window: <b>{recent}</b> &nbsp; "
            f"{chip('▲ rules', REASON_COLORS['rules'])}{chip('▲ pca', REASON_COLORS['pca'])}"
            f"{chip('▲ rules + pca', REASON_COLORS['rules + pca'])}"
            "<br><span class='muted'>Red vertical lines = alarm (beep). Light red background = real attack period.</span>"
        )

    stream()


def page_monitor(data):
    top_bar("Monitor", "Live sensor stream with audible alarms")

    sensor_keys = [k for k in SENSORS if k in data.columns]
    mode = st.radio("Mode", ["Live", "History"], horizontal=True, label_visibility="collapsed")
    sensor = st.radio(
        "Sensor", sensor_keys, horizontal=True,
        format_func=lambda k: SENSORS[k][0], label_visibility="collapsed",
    )
    if mode == "Live":
        live_monitor(data, sensor)
        return
    st.session_state.live_running = False

    start, end = st.slider("Time window", 0, len(data) - 1, (0, min(len(data) - 1, 1200)))
    view = data.iloc[start:end + 1]
    label, unit = SENSORS[sensor]

    layers = []
    if has_labels(data):
        attacks = view[view["label"].astype(int) == 1]
        if not attacks.empty:
            layers.append(alt.Chart(attacks).mark_rule(color="#d0504a", opacity=0.10).encode(x="step:Q"))
    layers.append(
        alt.Chart(view).mark_line(color="#7fb0e0", strokeWidth=1.6).encode(
            x=alt.X("step:Q", title="Time step"), y=alt.Y(f"{sensor}:Q", title=f"{label} ({unit})")
        )
    )
    tooltip = ["step", sensor, "reason", "rules_fired", "pca_score"]
    layers.append(
        alt.Chart(view[view["alarm"] == 1]).mark_circle(size=45).encode(
            x="step:Q", y=f"{sensor}:Q",
            color=alt.Color("reason:N", title="Alarm from",
                            scale=alt.Scale(domain=list(REASON_COLORS), range=list(REASON_COLORS.values()))),
            tooltip=tooltip,
        )
    )
    card(f"<b>{label}</b> <span class='muted'>· red background = real attack period</span>")
    show_chart(alt.layer(*layers), 300)

    st.markdown('<div class="section">PCA anomaly score</div>', unsafe_allow_html=True)
    score = alt.Chart(view).mark_area(
        line={"color": "#4a8fd4"}, color="#4a8fd4", opacity=0.25
    ).encode(x=alt.X("step:Q", title="Time step"), y=alt.Y("pca_score:Q", title="Score", scale=alt.Scale(domain=[0, 1])))
    limit = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(color="#d0504a", strokeDash=[6, 4]).encode(y="y:Q")
    show_chart(score + limit, 200)

    st.markdown('<div class="section">Inspect one time step</div>', unsafe_allow_html=True)
    step = st.slider("Time step", start, end, start, label_visibility="collapsed")
    row = data.iloc[step]
    cols = st.columns(4)
    for col, key in zip(cols, sensor_keys):
        with col:
            kpi(SENSORS[key][0], f"{row[key]:.2f}", SENSORS[key][1])
    status = chip("ALARM - " + row["reason"], "#d0504a") if row["alarm"] else chip("normal", "#3fa877")
    truth = ""
    if has_labels(data):
        truth = " · real label: " + (chip(row["attack_type"], "#d9a03f") if int(row["label"]) else chip("normal", "#64748b"))
    card(f"Detector: {status}{truth}<br><span class='muted'>Rules fired: {row['rules_fired'] or 'none'} · PCA score {row['pca_score']:.2f}</span>")


def page_analysis(data):
    top_bar("Attack analysis", "How well rules, PCA and the hybrid catch each attack")

    if not (has_labels(data) and "attack_type" in data.columns):
        st.info("This page needs labelled test data (label and attack_type columns).")
        return

    table = attack_table(data)
    is_attack = data["label"].astype(int) == 1
    cols = st.columns(3)
    for col, (name, column) in zip(cols, [("Rules only", "rule_alarm"), ("PCA only", "pca_alarm"), ("Hybrid", "alarm")]):
        with col:
            kpi(name, f"{data.loc[is_attack, column].mean():.0%}",
                f"false alarms {data.loc[~is_attack, column].mean():.1%}")

    long = table.melt(id_vars=["attack"], value_vars=["Rules", "PCA", "Hybrid"], var_name="Detector", value_name="rate")
    long["attack"] = long["attack"].map(lambda a: ATTACK_INFO.get(a, (a, ""))[0])
    chart = alt.Chart(long).mark_bar().encode(
        y=alt.Y("attack:N", title=None),
        yOffset="Detector:N",
        x=alt.X("rate:Q", title="Share of attack rows detected", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Detector:N", scale=alt.Scale(domain=["Rules", "PCA", "Hybrid"], range=["#d9a03f", "#4a8fd4", "#3fa877"])),
        tooltip=["attack", "Detector", alt.Tooltip("rate:Q", format=".0%")],
    )
    st.markdown('<div class="section">Detection rate by attack type</div>', unsafe_allow_html=True)
    show_chart(chart, 320)

    st.markdown('<div class="section">Attack types</div>', unsafe_allow_html=True)
    grid = st.columns(2)
    for i, row in table.reset_index(drop=True).iterrows():
        title, text = ATTACK_INFO.get(row["attack"], (row["attack"], ""))
        with grid[i % 2]:
            card(
                f"<b>{title}</b><br><span class='muted'>{text}</span><br><br>"
                f"{chip(f'Rules {row.Rules:.0%}', '#d9a03f')}{chip(f'PCA {row.PCA:.0%}', '#4a8fd4')}"
                f"{chip(f'Hybrid {row.Hybrid:.0%}', '#3fa877')}"
            )

    st.markdown('<div class="section">Which rules fired</div>', unsafe_allow_html=True)
    fired = data["rules_fired"].fillna("").str.split(", ").explode()
    fired = fired[fired != ""].value_counts().rename_axis("rule").reset_index(name="rows")
    if fired.empty:
        card('<span class="muted">No rules fired.</span>')
    else:
        bars = alt.Chart(fired).mark_bar(color="#d9a03f").encode(
            x=alt.X("rows:Q", title="Rows flagged"), y=alt.Y("rule:N", sort="-x", title=None), tooltip=["rule", "rows"]
        )
        show_chart(bars, 36 * len(fired) + 20)


def page_alarms(data):
    top_bar("Alarm log", "Every row the hybrid detector flagged")

    alarms = data[data["alarm"] == 1]
    c1, c2 = st.columns(2)
    reasons = c1.multiselect("Alarm source", list(REASON_COLORS), default=list(REASON_COLORS))
    attack_filter = None
    if "attack_type" in data.columns:
        options = sorted(alarms["attack_type"].unique())
        attack_filter = c2.multiselect("Real label", options, default=options)
    search = st.text_input("Search rules", placeholder="e.g. pump_logic_violation", label_visibility="collapsed")

    log = alarms[alarms["reason"].isin(reasons)]
    if attack_filter is not None:
        log = log[log["attack_type"].isin(attack_filter)]
    if search:
        log = log[log["rules_fired"].fillna("").str.contains(search.strip(), case=False)]

    cols = st.columns(3)
    with cols[0]:
        kpi("Showing", f"{len(log):,}", f"of {len(alarms):,} alarms")
    if has_labels(data):
        with cols[1]:
            kpi("Real attacks", f"{int(log['label'].astype(int).sum()):,}", "true alarms")
        with cols[2]:
            kpi("False alarms", f"{int((log['label'].astype(int) == 0).sum()):,}", "on normal rows")

    columns = [c for c in ["step", "timestamp", "reason", "rules_fired", "pca_score", "level",
                           "inlet_flow", "outlet_flow", "pressure", "attack_type"] if c in log.columns]
    st.dataframe(
        log[columns], hide_index=True, width="stretch", height=420,
        column_config={
            "pca_score": st.column_config.ProgressColumn("PCA score", min_value=0.0, max_value=1.0, format="%.2f"),
            "rules_fired": st.column_config.TextColumn("Rules fired"),
            "reason": st.column_config.TextColumn("Source"),
        },
    )
    st.download_button(
        "Download CSV", log.to_csv(index=False).encode("utf-8"),
        file_name="alarms.csv", mime="text/csv", icon=":material/download:",
    )


# ------------------------------------------------------------------ main
def main():
    if "user" not in st.session_state:
        login_page()
        return

    data = get_data()
    page = st.session_state.get("page", "home")
    {"home": page_home, "monitor": page_monitor, "analysis": page_analysis, "alarms": page_alarms}.get(
        page, page_home
    )(data)
    bottom_nav()


main()