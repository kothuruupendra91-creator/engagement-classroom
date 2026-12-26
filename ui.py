import html
import time
import uuid
from datetime import datetime
from string import Template

import pandas as pd
import streamlit as st

import config

# ===== Palette "Chalkboard": deep board green, chalk white, pencil-yellow accent =====
# Change these values to re-theme the whole app (and edit .streamlit/config.toml to match).
BG, SIDE, CARD, CARD2 = "#0B1F19", "#07150F", "#12302A", "#0E2720"
BORDER, BORDER2 = "#234A40", "#2F5C50"
TEXT, TEXT2, TEXT3 = "#EEF5EF", "#CFE0D6", "#B4CBBF"
MUTED, DIM = "#8FB0A2", "#6F9285"
ACCENT, ACCENT_H, ON_ACCENT = "#FFD84D", "#FFE680", "#14210B"
NAV_BG, NAV_BD, GLOW = "#17483B", "#2F7A63", "#17463A"
GOOD, WARN, BAD = "#6EE7A8", "#FB923C", "#FF7B7B"          # engaged / partial / disengaged
HAND, PHONE, INFO, NEUTRAL = "#C4B5FD", "#F472B6", "#7DD3FC", "#B5C7BD"
SERIES = [ACCENT, INFO, HAND, PHONE, GOOD, WARN]            # colours for comparing several sessions
APP_NAME = getattr(config, "APP_NAME", "ClassInsight AI")   # placeholder name, change it freely

CSS = Template("""
<style>
.block-container{padding-top:1.1rem;max-width:1500px}
#MainMenu,footer{visibility:hidden}
header[data-testid="stHeader"]{background:transparent}
.stApp{background:radial-gradient(900px 480px at 88% -8%,$glow 0%,$bg 62%)}
section[data-testid="stSidebar"]{background:$side;border-right:1px solid $border}
[data-testid="stSidebarContent"]{display:flex;flex-direction:column}
[data-testid="stSidebarHeader"]{order:-2}
[data-testid="stSidebarUserContent"]{order:-1;padding-top:0;padding-bottom:0}
[data-testid="stSidebarNav"]{padding-top:0}
.brand{font-weight:700;font-size:1.05rem;color:$text;letter-spacing:-.01em;margin:-6px 0 8px}
.brand b{color:$accent}
.crumb{font-size:.74rem;color:$dim;letter-spacing:.04em;margin-bottom:2px}
[data-testid="stSidebarNav"] a{border-radius:8px;margin:1px 8px}
[data-testid="stSidebarNav"] a[aria-current="page"]{background:$nav_bg;border:1px solid $nav_bd}
[data-testid="stNavSectionHeader"]{font-size:.68rem;text-transform:uppercase;letter-spacing:.09em;color:$dim}
.pg{padding:2px 0 12px;border-bottom:2px dashed $border2;margin-bottom:16px}
.pg-t{font-size:1.45rem;font-weight:650;color:$text;letter-spacing:-.01em}
.pg-s{color:$muted;font-size:.9rem;margin-top:2px}
.sec{font-size:.76rem;font-weight:650;margin:20px 0 8px;color:$muted;text-transform:uppercase;letter-spacing:.08em}
.note{color:$muted;font-size:.82rem}
[data-testid="stMetric"]{background:$card;border:1px solid $border;border-radius:10px;padding:10px 14px}
[data-testid="stMetricValue"]{font-size:1.6rem;font-family:ui-monospace,Consolas,monospace}
[data-testid="stMetricLabel"]{color:$muted}
div.stButton>button,div.stDownloadButton>button,div.stFormSubmitButton>button{width:100%;border-radius:8px;
  font-weight:600;font-size:.88rem;border:1px solid $border2;background:$card;color:$text;transition:all .12s}
div.stButton>button:hover,div.stDownloadButton>button:hover,div.stFormSubmitButton>button:hover{border-color:$accent;color:$accent}
div.stButton>button[data-testid="stBaseButton-primary"],div.stFormSubmitButton>button[data-testid="stBaseButton-primaryFormSubmit"]{
  background:$accent;border:1px solid $accent;color:$on_accent}
div.stButton>button[data-testid="stBaseButton-primary"]:hover{background:$accent_h;color:$on_accent}
div.stButton>button:disabled{opacity:.4;cursor:not-allowed}
.chip{display:inline-block;padding:3px 9px;border-radius:6px;font-size:.74rem;font-weight:650;
  font-family:ui-monospace,Consolas,monospace;border:1px solid var(--c);color:var(--c);background:$card2;margin:0 6px 6px 0}
.kbig{background:$card;border:1px solid $border;border-radius:12px;padding:14px 16px;margin-bottom:10px}
.kbig .lbl{color:$muted;font-size:.8rem}
.kbig .row{display:flex;align-items:baseline;gap:10px}
.kbig .val{font-size:2.6rem;font-weight:650;line-height:1.1;font-family:ui-monospace,Consolas,monospace}
.kbig .dl{font-family:ui-monospace,Consolas,monospace;font-size:.85rem}
.kbig svg{width:100%;height:46px;margin-top:6px}
.kgrid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-bottom:8px}
.kt{background:$card;border:1px solid $border;border-left:3px solid var(--c);border-radius:8px;padding:8px 10px}
.kt .l{font-size:.68rem;color:$muted;text-transform:uppercase;letter-spacing:.06em}
.kt .v{font-size:1.3rem;font-weight:650;font-family:ui-monospace,Consolas,monospace;color:$text;line-height:1.25}
.ev{display:grid;grid-template-columns:54px 1fr auto;gap:10px;align-items:start;padding:8px 12px;margin-bottom:6px;
  background:$card;border:1px solid $border;border-left:3px solid var(--c);border-radius:8px}
.ev .t{font-family:ui-monospace,Consolas,monospace;font-size:.8rem;color:$text}
.ev .k{font-size:.68rem;color:var(--c);font-weight:700;text-transform:uppercase;letter-spacing:.06em}
.ev .d{color:$text2;font-size:.86rem}
.ev .p{font-family:ui-monospace,Consolas,monospace;font-size:.78rem;color:$muted}
.priv{background:$card;border:1px solid $border;border-radius:12px;padding:14px 16px;min-height:175px}
.priv h4{margin:0 0 6px;color:$text;font-size:.98rem}
.priv p{margin:0;color:$text3;font-size:.88rem;line-height:1.5}
.idle{display:flex;align-items:center;justify-content:center;min-height:300px;border:2px dashed $border2;
  border-radius:12px;color:$muted;background:$card2;text-align:center;padding:20px}
.home{padding:30px 4px 14px}
.home-k{font-size:.76rem;color:$accent;text-transform:uppercase;letter-spacing:.1em;font-weight:700}
.home-t{font-size:2.5rem;line-height:1.12;font-weight:700;color:$text;margin:8px 0 12px;letter-spacing:-.02em}
.home-s{max-width:640px;color:$text3;font-size:1.02rem}
[data-testid="stTabs"] button[role="tab"]{font-weight:600}
</style>
""")

EVENT_STYLE = {   # type: (label, glyph, colour)
    "session_start": ("Session started", "▶", NEUTRAL),
    "session_end": ("Session ended", "■", NEUTRAL),
    "question_asked": ("Question asked", "?", INFO),
    "hand_raised": ("Hand raised", "↑", HAND),
    "phone_detected": ("Phone detected", "!", PHONE),
    "phone_cleared": ("Phone cleared", "✓", GOOD),
    "engagement_drop": ("Engagement drop", "↓", BAD),
    "engagement_rise": ("Engagement rise", "↑", GOOD),
    "teacher_note": ("Teacher note", "✎", ACCENT),
}

ESTIMATE_NOTE = ("Engagement is an AI-estimated indicator from head direction, raised hands and phones. "
                 "It is not a measurement of attention or learning.")


def inject():
    st.markdown(CSS.substitute(bg=BG, side=SIDE, card=CARD, card2=CARD2, border=BORDER, border2=BORDER2, text=TEXT,
                               text2=TEXT2, text3=TEXT3, muted=MUTED, dim=DIM, accent=ACCENT, accent_h=ACCENT_H,
                               on_accent=ON_ACCENT, nav_bg=NAV_BG, nav_bd=NAV_BD, glow=GLOW), unsafe_allow_html=True)


def new_session_id():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def bootstrap():
    """Run once per rerun, before any page: styles, database, session defaults."""
    import database as db
    import session_store
    import settings
    db.init_db()
    session_store.init()
    inject()
    ss = st.session_state
    ss.setdefault("settings", settings.load())
    ss.setdefault("session_id", new_session_id())
    ss.setdefault("running", False)
    ss.setdefault("token", uuid.uuid4().hex)
    ss.setdefault("class_name", "All classes")


def hero(title, sub="", icon=None):
    crumb = f'<div class="crumb">{html.escape(str(st.session_state.get("class_name", "All classes")))} › {html.escape(title)}</div>'
    st.markdown(f'<div class="pg">{crumb}<div class="pg-t">{html.escape(title)}</div>'
                f'<div class="pg-s">{html.escape(sub)}</div></div>', unsafe_allow_html=True)


def chip(text, colour=ACCENT, dot="●"):
    return f'<span class="chip" style="--c:{colour}">{dot + " " if dot else ""}{text}</span>'


def pct_colour(p):
    return GOOD if p >= 70 else WARN if p >= 40 else BAD


def mmss(seconds):
    seconds = int(max(seconds, 0))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def sparkline_svg(values, colour=ACCENT, w=260, h=46):
    if len(values) < 2:
        return ""
    n, pts = len(values), []
    for i, v in enumerate(values):
        pts.append(f"{i * (w - 4) / (n - 1) + 2:.1f},{h - 2 - max(0, min(100, v)) / 100 * (h - 4):.1f}")
    return (f'<svg viewBox="0 0 {w} {h}" preserveAspectRatio="none"><polyline fill="none" stroke="{colour}" '
            f'stroke-width="2.2" stroke-linejoin="round" points="{" ".join(pts)}"/></svg>')


def big_kpi(label, value, colour, delta="", delta_colour=MUTED, spark=None):
    d = f'<span class="dl" style="color:{delta_colour}">{delta}</span>' if delta else ""
    s = sparkline_svg(spark) if spark else ""
    return (f'<div class="kbig"><div class="lbl">{label}</div><div class="row">'
            f'<span class="val" style="color:{colour}">{value}</span>{d}</div>{s}</div>')


def tile_grid(tiles):
    """tiles: list of (label, value, colour)."""
    return '<div class="kgrid">' + "".join(
        f'<div class="kt" style="--c:{c}"><div class="l">{l}</div><div class="v">{v}</div></div>'
        for l, v, c in tiles) + "</div>"


def feed_html(ev, t0=None, limit=None):
    """Event rows. t0=None shows clock time, otherwise elapsed mm:ss from t0."""
    if ev is None or len(ev) == 0:
        return '<div class="note">No events yet.</div>'
    rows = ev.tail(limit).iloc[::-1] if limit else ev
    out = []
    for e in rows.itertuples():
        label, _, col = EVENT_STYLE.get(e.event_type, (e.event_type, "•", NEUTRAL))
        when = str(e.ts)[11:19] if t0 is None else mmss((pd.to_datetime(e.ts) - t0).total_seconds())
        pct = "" if e.class_pct is None or pd.isna(e.class_pct) else f"{e.class_pct:.0f}%"
        out.append(f'<div class="ev" style="--c:{col}"><div class="t">{when}</div><div><div class="k">{label}</div>'
                   f'<div class="d">{html.escape(str(e.detail))}</div></div><div class="p">{pct}</div></div>')
    return "".join(out)


def idle_card(text):
    return f'<div class="idle">{html.escape(text)}</div>'


# ---------------- shared, cached resources (unchanged behaviour) ----------------
@st.cache_resource
def get_analyzer():
    from analyzer import Analyzer
    return Analyzer(config.MAX_STUDENTS)


@st.cache_resource
def get_recorder():
    from recorder import Recorder
    return Recorder()


@st.cache_resource
def get_camera_holder():
    return {"cap": None, "index": None}


def release_camera(holder):
    if holder["cap"] is not None:
        holder["cap"].release()
        holder["cap"] = None


def leave_live():
    """Camera light off and recording finished whenever the Live page is not open."""
    get_recorder().close()
    release_camera(get_camera_holder())


@st.cache_resource
def get_slots():
    return {}


def acquire_slot(token):
    """Allow only config.MAX_LIVE_SESSIONS live sessions at once (matters on a small server)."""
    slots, now = get_slots(), time.time()
    for k in [k for k, t in slots.items() if now - t > 30]:      # abandoned tabs free their slot
        slots.pop(k, None)
    if token in slots or len(slots) < config.MAX_LIVE_SESSIONS:
        slots[token] = now
        return True
    return False
