"""CXR Intelligence — minimalist purple-on-white Streamlit demo.

Design principles
-----------------
* Pure white background, single purple accent + its gradient.
* Inter font everywhere; no emojis in primary UI surfaces.
* Generous whitespace, subtle borders, no chunky pills.
* Cache-safe: image bytes are SHA1-hashed before storage; new uploads
  reset all per-image session state and bust stale results.

Run:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from PIL import Image

from src.models.registry import get_retriever, get_vlm, list_retrievers, list_vlms
from src.qa.index import FaissIndex
from src.qa.pipeline import QAPipeline
from src.report_generation.generator import ReportGenerator
from src.utils.config import PATHS
from src.utils.logging_utils import get_logger

log = get_logger("ui")


# =============================================================================
# Theme tokens
# =============================================================================

st.set_page_config(
    page_title="CXR Intelligence",
    page_icon="◐",
    layout="wide",
    initial_sidebar_state="collapsed",
)

C = {
    "bg":      "#FFFFFF",
    "surface": "#FFFFFF",
    "surface2":"#F9FAFB",
    "border":  "#E5E7EB",
    "border2": "#DDD6FE",   # light purple border
    "fg":      "#1F2937",
    "fg_dim":  "#6B7280",
    "fg_light":"#9CA3AF",
    "violet":  "#7C3AED",
    "violet_dark": "#5B21B6",
    "violet_50":   "#F5F3FF",
    "violet_100":  "#EDE9FE",
    "violet_200":  "#DDD6FE",
    "success": "#10B981",
    "warning": "#F59E0B",
    "error":   "#EF4444",
}

# A single global stylesheet. Keep one source of truth for everything visual.
STYLESHEET = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ---- Reset & base ---- */
html, body, [class*="css"], .stApp {{
    background: {C["bg"]} !important;
    color: {C["fg"]} !important;
    font-family: 'Inter', 'SF Pro Display', -apple-system, system-ui, sans-serif !important;
    -webkit-font-smoothing: antialiased;
    text-rendering: optimizeLegibility;
}}
code, pre, .mono {{
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace !important;
}}

/* Hide chrome */
#MainMenu, footer, header[data-testid="stHeader"] {{ visibility: hidden; }}
.block-container {{
    padding: 2rem 2.5rem 3rem 2.5rem !important;
    max-width: 1180px !important;
}}

/* ---- Typography ---- */
h1 {{ font-size: 32px; font-weight: 600; letter-spacing: -0.02em; color: {C["fg"]} !important; }}
h2 {{ font-size: 24px; font-weight: 600; letter-spacing: -0.02em; color: {C["fg"]} !important; }}
h3 {{ font-size: 18px; font-weight: 600; color: {C["fg"]} !important; }}
p, span, label, div {{ color: {C["fg"]}; font-weight: 400; line-height: 1.6; }}

/* ---- App header ---- */
.app-header {{
    margin: 0 0 2rem 0;
    padding-bottom: 1.25rem;
    position: relative;
}}
.app-header::after {{
    content: "";
    display: block;
    width: 64px;
    height: 3px;
    background: linear-gradient(135deg, #8B5CF6 0%, #6D28D9 100%);
    border-radius: 2px;
    margin-top: 0.9rem;
}}
.app-header h1 {{ margin: 0; }}
.app-header p {{
    margin: 0.4rem 0 0 0;
    color: {C["fg_dim"]};
    font-size: 15px;
}}

/* ---- Step indicator ---- */
.steps {{
    display: flex;
    align-items: center;
    gap: 8px;
    margin: 0 0 1.5rem 0;
    flex-wrap: wrap;
}}
.step {{
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 13px;
    color: {C["fg_dim"]};
}}
.step .num {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 26px; height: 26px;
    border-radius: 50%;
    background: {C["surface"]};
    border: 1.5px solid {C["violet_200"]};
    color: {C["violet"]};
    font-size: 13px;
    font-weight: 600;
}}
.step.active .num {{
    background: linear-gradient(135deg, #8B5CF6 0%, #6D28D9 100%);
    border-color: transparent;
    color: white;
    box-shadow: 0 2px 6px rgba(124, 58, 237, 0.25);
}}
.step.active .label {{
    color: {C["fg"]};
    font-weight: 600;
}}
.step-divider {{
    flex: 0 0 32px;
    height: 1.5px;
    background: {C["border"]};
}}

/* ---- Cards ---- */
.card {{
    background: {C["surface"]};
    border: 1px solid {C["border"]};
    border-radius: 12px;
    padding: 1.5rem 1.75rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    margin-bottom: 1.5rem;
}}
.card-section {{
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: {C["fg_dim"]};
    font-weight: 600;
    margin: 0 0 0.85rem 0;
}}

/* ---- File uploader ---- */
[data-testid="stFileUploader"] section {{
    background: {C["surface"]};
    border: 1.5px dashed {C["border"]};
    border-radius: 14px;
    padding: 1.5rem;
    transition: all 0.2s ease;
}}
[data-testid="stFileUploader"] section:hover {{
    border-color: {C["violet"]};
    background: {C["violet_50"]};
}}
[data-testid="stFileUploader"] section * {{ color: {C["fg"]} !important; }}
[data-testid="stFileUploader"] small {{ color: {C["fg_light"]} !important; }}
[data-testid="stFileUploader"] button {{
    background: {C["surface"]} !important;
    color: {C["violet"]} !important;
    border: 1px solid {C["border2"]} !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    padding: 0.4rem 1rem !important;
    transition: all 0.2s ease;
}}
[data-testid="stFileUploader"] button:hover {{
    background: {C["violet_50"]} !important;
    border-color: {C["violet"]} !important;
}}

/* ---- Sample chip buttons (pill style) ---- */
div[data-testid="column"] .stButton > button {{
    background: {C["surface"]} !important;
    color: {C["violet"]} !important;
    border: 1px solid {C["border2"]} !important;
    border-radius: 999px !important;
    padding: 0.4rem 1rem !important;
    font-weight: 500 !important;
    font-size: 13px !important;
    box-shadow: none !important;
    transition: all 0.15s ease;
}}
div[data-testid="column"] .stButton > button:hover {{
    background: {C["violet_50"]} !important;
    border-color: {C["violet"]} !important;
    transform: none !important;
}}

/* ---- Primary CTA button ---- */
.stButton > button[kind="primary"], .primary-cta .stButton > button {{
    background: linear-gradient(135deg, #8B5CF6 0%, #6D28D9 100%) !important;
    color: white !important;
    border: 0 !important;
    border-radius: 10px !important;
    padding: 0.7rem 1.5rem !important;
    font-weight: 600 !important;
    font-size: 15px !important;
    box-shadow: 0 4px 14px rgba(139, 92, 246, 0.25) !important;
    transition: all 0.2s ease;
}}
.stButton > button[kind="primary"]:hover, .primary-cta .stButton > button:hover {{
    transform: translateY(-1px);
    box-shadow: 0 6px 20px rgba(139, 92, 246, 0.35) !important;
}}
.stButton > button[kind="primary"]:disabled, .primary-cta .stButton > button:disabled {{
    background: {C["surface2"]} !important;
    color: {C["fg_light"]} !important;
    box-shadow: none !important;
}}

/* ---- Tabs (underline indicator) ---- */
.stTabs [data-baseweb="tab-list"] {{
    background: transparent !important;
    border: none !important;
    border-bottom: 1px solid {C["border"]} !important;
    border-radius: 0 !important;
    padding: 0 !important;
    gap: 1.5rem !important;
}}
.stTabs [data-baseweb="tab"] {{
    background: transparent !important;
    color: {C["fg_dim"]} !important;
    border-radius: 0 !important;
    padding: 0.6rem 0 !important;
    font-weight: 500 !important;
    border-bottom: 2px solid transparent !important;
}}
.stTabs [aria-selected="true"] {{
    background: transparent !important;
    color: {C["violet"]} !important;
    border-bottom: 2px solid {C["violet"]} !important;
    font-weight: 600 !important;
}}
.stTabs [aria-selected="true"] * {{ color: {C["violet"]} !important; }}

/* ---- Segmented control (replaces radio for strategy) ---- */
div[role="radiogroup"] {{
    display: inline-flex !important;
    gap: 0 !important;
    border-radius: 10px;
    overflow: hidden;
    border: 1px solid {C["border"]};
    background: {C["surface"]};
    width: 100%;
}}
div[role="radiogroup"] > label {{
    flex: 1;
    background: transparent !important;
    border: none !important;
    border-right: 1px solid {C["border"]} !important;
    border-radius: 0 !important;
    margin: 0 !important;
    padding: 0.55rem 0.8rem !important;
    color: {C["fg_dim"]} !important;
    text-align: center;
    cursor: pointer;
    font-size: 14px !important;
    transition: all 0.15s ease;
}}
div[role="radiogroup"] > label:last-child {{ border-right: 0 !important; }}
div[role="radiogroup"] > label * {{ color: inherit !important; }}
div[role="radiogroup"] > label:hover {{ background: {C["surface2"]} !important; }}
div[role="radiogroup"] > label:has(input:checked) {{
    background: linear-gradient(135deg, #8B5CF6 0%, #6D28D9 100%) !important;
    color: white !important;
    box-shadow: 0 2px 6px rgba(124, 58, 237, 0.2);
}}
div[role="radiogroup"] > label:has(input:checked) * {{ color: white !important; }}
div[role="radiogroup"] [data-baseweb="radio"] {{ display: none !important; }}

/* ---- Inputs ---- */
.stTextArea textarea, .stTextInput input {{
    background: {C["surface"]} !important;
    color: {C["fg"]} !important;
    border: 1px solid {C["border"]} !important;
    border-radius: 10px !important;
    font-size: 15px !important;
}}
.stTextArea textarea:focus, .stTextInput input:focus {{
    border-color: {C["violet"]} !important;
    box-shadow: 0 0 0 3px {C["violet_100"]} !important;
}}

/* ---- Selectbox ---- */
[data-baseweb="select"] > div {{
    background: {C["surface"]} !important;
    border-color: {C["border"]} !important;
    border-radius: 10px !important;
}}
[data-baseweb="select"] * {{ color: {C["fg"]} !important; }}

/* ---- Slider thumb ---- */
[data-baseweb="slider"] [role="slider"] {{ background: {C["violet"]} !important; }}
[data-baseweb="slider"] div[style*="background"] {{ background: {C["violet"]} !important; }}

/* ---- Image card ---- */
[data-testid="stImage"] img {{
    border-radius: 12px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    border: 1px solid {C["border"]};
}}

/* ---- Result card ---- */
.result {{
    background: {C["surface"]};
    border: 1px solid {C["border"]};
    border-radius: 12px;
    padding: 1.5rem 1.75rem;
    font-size: 15px;
    color: {C["fg"]};
    line-height: 1.65;
    white-space: pre-wrap;
}}
.result strong, .result b {{ color: {C["violet"]}; font-weight: 600; }}
.result-label {{
    text-transform: uppercase;
    letter-spacing: 0.07em;
    font-size: 11px;
    color: {C["violet"]};
    font-weight: 600;
}}

/* ---- Confidence pill ---- */
.pill {{
    display: inline-block;
    padding: 0.18rem 0.65rem;
    background: {C["violet_50"]};
    border: 1px solid {C["border2"]};
    color: {C["violet"]};
    border-radius: 999px;
    font-size: 12px;
    font-weight: 500;
    margin-right: 0.4rem;
}}
.pill.success {{ background: #ECFDF5; color: {C["success"]}; border-color: #A7F3D0; }}
.pill.warn    {{ background: #FFFBEB; color: {C["warning"]}; border-color: #FDE68A; }}
.pill.mono    {{ font-family: 'JetBrains Mono', monospace; font-size: 11px; }}

/* ---- Image info bar ---- */
.image-info {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 13px;
    color: {C["fg_dim"]};
    margin-top: 0.75rem;
}}
.status-dot {{
    display: inline-block;
    width: 7px; height: 7px;
    border-radius: 50%;
    background: {C["success"]};
    margin-right: 6px;
    vertical-align: middle;
}}

/* ---- Evidence rows ---- */
.evidence {{
    background: {C["surface2"]};
    border: 1px solid {C["border"]};
    border-radius: 10px;
    padding: 0.8rem 1rem;
    margin-bottom: 0.55rem;
    font-size: 14px;
    color: {C["fg"]};
}}
.evidence .meta {{
    display: flex; gap: 0.6rem; align-items: center;
    margin-bottom: 0.35rem;
    font-size: 11px;
    color: {C["fg_dim"]};
}}
.evidence .score {{
    font-family: 'JetBrains Mono', monospace;
    background: {C["violet_50"]};
    color: {C["violet"]};
    padding: 0.1rem 0.45rem;
    border-radius: 5px;
    font-weight: 500;
}}

/* ---- Expander (collapsed evidence) ---- */
[data-testid="stExpander"] {{
    background: {C["surface"]} !important;
    border: 1px solid {C["border"]} !important;
    border-radius: 10px !important;
    box-shadow: none !important;
}}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {{
    color: {C["fg_dim"]} !important;
    font-weight: 500 !important;
    text-transform: uppercase;
    font-size: 11px !important;
    letter-spacing: 0.07em !important;
}}
[data-testid="stExpander"] summary:hover {{ color: {C["violet"]} !important; }}

/* ---- Alerts ---- */
.stAlert {{
    background: {C["surface2"]} !important;
    border: 1px solid {C["border"]} !important;
    border-radius: 10px !important;
    color: {C["fg"]} !important;
}}
.stAlert * {{ color: {C["fg"]} !important; }}

/* ---- Metric cards (comparison) ---- */
[data-testid="stMetric"] {{
    background: {C["surface"]};
    border: 1px solid {C["border"]};
    border-radius: 10px;
    padding: 0.85rem 1rem;
    box-shadow: none;
}}
[data-testid="stMetricLabel"] {{
    color: {C["fg_dim"]} !important;
    font-size: 11px !important;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    font-weight: 500 !important;
}}
[data-testid="stMetricValue"] {{
    color: {C["fg"]} !important;
    font-size: 28px !important;
    font-weight: 600 !important;
}}

/* ---- Sidebar (used for advanced settings only) ---- */
section[data-testid="stSidebar"] {{
    background: {C["surface2"]};
    border-right: 1px solid {C["border"]};
}}
section[data-testid="stSidebar"] * {{ color: {C["fg"]}; }}

/* ---- Footer ---- */
.app-footer {{
    margin-top: 3rem;
    padding-top: 1.25rem;
    border-top: 1px solid {C["border"]};
    text-align: center;
    color: {C["fg_light"]};
    font-size: 12px;
}}
</style>
"""

st.markdown(STYLESHEET, unsafe_allow_html=True)


# =============================================================================
# Cached loaders
# =============================================================================


@st.cache_resource(show_spinner="Loading generator…")
def load_vlm(name: str):
    try:
        return get_vlm(name)
    except OSError as e:
        st.error(
            f"Could not load `{name}` (gated or missing). Switch to `stub` "
            f"in Advanced settings.\n\n{type(e).__name__}: {str(e).splitlines()[0]}"
        )
        st.stop()


@st.cache_resource(show_spinner="Loading retriever…")
def load_retriever(name: str):
    try:
        return get_retriever(name)
    except OSError as e:
        st.error(
            f"Could not load retriever `{name}`. Switch to `stub` in Advanced "
            f"settings.\n\n{type(e).__name__}: {str(e).splitlines()[0]}"
        )
        st.stop()


@st.cache_resource(show_spinner="Loading index…")
def load_index(path: str) -> FaissIndex:
    return FaissIndex.load(path)


def list_indexes() -> list[Path]:
    if not PATHS.index_dir.exists():
        return []
    return sorted(p for p in PATHS.index_dir.iterdir() if p.is_dir())


# =============================================================================
# Image-state helpers (HASH-KEYED — fixes the cache/state stale-result bug)
# =============================================================================


def _hash_bytes(data: bytes) -> str:
    """Stable 12-char SHA1, used as cache key AND provenance display."""
    return hashlib.sha1(data).hexdigest()[:12]


def _set_selected_image(path: Path, image_hash: str, source: str) -> None:
    """Set the selected image AND wipe stale per-image session-state keys.

    Any key prefixed ``img_`` is cleared when the hash changes — this is
    how we prevent the previous run's report from being served against a
    newly-uploaded image.
    """
    prev_hash = st.session_state.get("img_hash")
    if prev_hash != image_hash:
        for k in list(st.session_state.keys()):
            if k.startswith("img_"):
                del st.session_state[k]
        st.session_state["img_hash"] = image_hash
        st.session_state["img_source"] = source
        log.info("New image bound: hash=%s source=%s", image_hash, source)
    st.session_state["selected_image"] = str(path)


def _select_sample(path: Path) -> None:
    _set_selected_image(path, _hash_bytes(path.read_bytes()), f"sample:{path.name}")


# =============================================================================
# Header
# =============================================================================

st.markdown(
    """
    <div class="app-header">
      <h1>CXR Intelligence</h1>
      <p>AI-powered chest X-ray analysis · retrieval-augmented generation + visual question answering</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# Step indicator
# =============================================================================


def render_steps(active: int) -> None:
    labels = ["Upload", "Review", "Analyze"]
    html = ['<div class="steps">']
    for i, lbl in enumerate(labels, 1):
        cls = "step active" if i <= active else "step"
        html.append(f'<div class="{cls}"><span class="num">{i}</span><span class="label">{lbl}</span></div>')
        if i < len(labels):
            html.append('<div class="step-divider"></div>')
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


have_image = bool(st.session_state.get("selected_image")) and Path(
    st.session_state.get("selected_image", "")
).exists()
active_step = 3 if have_image else 1
render_steps(active_step)


# =============================================================================
# Advanced settings (collapsed)
# =============================================================================

with st.expander("Advanced settings", expanded=False):
    a1, a2, a3 = st.columns(3)
    with a1:
        retrievers = list_retrievers()
        default_r = (
            retrievers.index("clip") if "clip" in retrievers
            else retrievers.index("stub") if "stub" in retrievers else 0
        )
        retriever_name = st.selectbox("Retriever", retrievers, index=default_r)
    with a2:
        vlms = list_vlms()
        default_v = vlms.index("stub") if "stub" in vlms else 0
        vlm_name = st.selectbox("Generator", vlms, index=default_v)
    with a3:
        idx_options = list_indexes()
        idx_strs = [str(p) for p in idx_options]
        # Prefer a CLIP-built real-corpus index when present.
        def _pref(s: str) -> int:
            score = 0
            if "real" in s.lower(): score += 2
            if "clip" in s.lower(): score += 1
            return score
        if idx_strs:
            best = max(range(len(idx_strs)), key=lambda i: _pref(idx_strs[i]))
        else:
            best = 0
        idx_choice = st.selectbox(
            "Evidence index",
            options=idx_strs or ["(none — run scripts/build_index.py)"],
            index=best if idx_strs else 0,
        )

    b1, b2 = st.columns(2)
    with b1:
        top_k = st.slider("Retrieved excerpts (top-K)", 1, 10, 5)
    with b2:
        temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)


# =============================================================================
# Step 1 — choose an X-ray
# =============================================================================

st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown('<div class="card-section">Try a sample case</div>', unsafe_allow_html=True)

# Clean labels — internal IDs hidden, surfaced only on hover.
SAMPLES = {
    "Pneumothorax":     PATHS.data_raw / "images" / "hf_000003.jpg",
    "Cardiomegaly":     PATHS.data_raw / "images" / "hf_000006.jpg",
    "Pleural Effusion": PATHS.data_raw / "images" / "hf_000010.jpg",
    "Pulmonary Edema":  PATHS.data_raw / "images" / "hf_000122.jpg",
}
available = {k: v for k, v in SAMPLES.items() if v.exists()}

if available:
    cols = st.columns(len(available))
    for col, (label, path) in zip(cols, available.items()):
        if col.button(label, key=f"sample_{label}", use_container_width=True, help=path.name):
            _select_sample(path)

st.markdown('<div class="card-section" style="margin-top:1.5rem">Or upload your own</div>', unsafe_allow_html=True)

uploaded = st.file_uploader(
    "X-ray upload",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed",
)
if uploaded is not None:
    raw = uploaded.getvalue()
    h = _hash_bytes(raw)
    suffix = Path(uploaded.name).suffix or ".jpg"
    path = PATHS.data_processed / f"_uploaded_{h}{suffix}"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size != len(raw):
        path.write_bytes(raw)
    _set_selected_image(path, h, f"upload:{uploaded.name}")

st.markdown("</div>", unsafe_allow_html=True)


image_path: Path | None = None
image: Image.Image | None = None
if st.session_state.get("selected_image"):
    image_path = Path(st.session_state["selected_image"])
    if image_path.exists():
        image = Image.open(image_path).convert("RGB")
        # Backfill hash if it's missing (e.g. first run where the file
        # came from the disk side-channel).
        if "img_hash" not in st.session_state:
            _set_selected_image(image_path,
                                _hash_bytes(image_path.read_bytes()),
                                f"path:{image_path.name}")


# =============================================================================
# Step 2 / 3 — review + analyze
# =============================================================================

col_l, col_r = st.columns([0.46, 0.54], gap="large")


def render_evidence(hits) -> None:
    if not hits:
        return
    with st.expander(f"Retrieved Evidence ({len(hits)})"):
        for i, h in enumerate(hits, 1):
            st.markdown(
                f"""
                <div class="evidence">
                  <div class="meta">
                    <span class="score">#{i} · {h.score:.3f}</span>
                    <span>case · {h.record_id}</span>
                  </div>
                  {h.text}
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_provenance() -> None:
    """The pill that proves which image these results belong to."""
    h = st.session_state.get("img_hash", "—")
    src = st.session_state.get("img_source", "—")
    st.markdown(
        f"""
        <div style="margin: 0 0 1rem 0;">
          <span class="pill mono">img · {h}</span>
          <span class="pill">{src}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


with col_l:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-section">Radiograph</div>', unsafe_allow_html=True)
    if image is not None:
        st.image(image, use_container_width=True)
        st.markdown(
            f"""
            <div class="image-info">
              <span>{image.size[0]} × {image.size[1]}</span>
              <span><span class="status-dot"></span>Ready</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"<p style='color:{C['fg_dim']}; font-size:14px; margin:0.5rem 0'>"
            "Choose a sample or upload a chest X-ray to begin.</p>",
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)


with col_r:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-section">Analyze</div>', unsafe_allow_html=True)

    tab_report, tab_qa = st.tabs(["Generate report", "Ask a question"])

    # -------- Report tab ---------------------------------------------------
    with tab_report:
        report_strategy = st.radio(
            "Strategy",
            ["RAG", "Direct", "Structured"],
            label_visibility="collapsed",
            horizontal=True,
        )

        # Pre-flight warning when picking Direct + stub (stub has no vision).
        if report_strategy == "Direct" and vlm_name == "stub":
            st.warning(
                "The `stub` generator has no vision tower; Direct mode will "
                "decline. Switch the generator in Advanced settings to "
                "`openai-vision` or `medgemma`."
            )

        st.markdown('<div class="primary-cta">', unsafe_allow_html=True)
        run_report = st.button(
            "Generate Report",
            use_container_width=True,
            disabled=image is None,
            key="run_report",
        )
        st.markdown("</div>", unsafe_allow_html=True)

        if run_report and image_path is not None:
            with st.spinner("Generating…"):
                vlm = load_vlm(vlm_name)
                retriever = idx = None
                if report_strategy != "Direct":
                    retriever = load_retriever(retriever_name)
                    if not idx_options:
                        st.error("No index. Run `scripts/build_index.py` first.")
                        st.stop()
                    idx = load_index(idx_choice)
                gen = ReportGenerator(vlm, retriever=retriever, index=idx, top_k=top_k)
                strategy = (
                    "direct" if report_strategy == "Direct"
                    else "structured" if report_strategy == "Structured"
                    else "rag"
                )
                res = gen.generate(image_path, mode=strategy, temperature=temperature)

                # Diagnostic logging
                log.info(
                    "report | img=%s mode=%s retrieved=%s cases=%s",
                    st.session_state.get("img_hash"),
                    strategy,
                    len(res.retrieved),
                    [h.record_id for h in res.retrieved],
                )

                st.session_state["img_report_text"] = res.text
                st.session_state["img_report_struct"] = res.structured
                st.session_state["img_report_hits"] = res.retrieved
                st.session_state["img_report_mode"] = strategy

        # Persisted result rendering (so it doesn't vanish on rerun)
        if st.session_state.get("img_report_text"):
            st.markdown(" ", unsafe_allow_html=True)
            render_provenance()
            struct = st.session_state.get("img_report_struct")
            if struct:
                st.json(struct)
            else:
                st.markdown(
                    f'<div class="result">{st.session_state["img_report_text"]}</div>',
                    unsafe_allow_html=True,
                )
            render_evidence(st.session_state.get("img_report_hits") or [])

    # -------- QA tab -------------------------------------------------------
    with tab_qa:
        suggested = [
            "Is there pleural effusion?",
            "Is the heart enlarged?",
            "Is there a pneumothorax?",
            "Are there any support devices?",
        ]
        st.markdown(
            f'<div class="card-section" style="margin-bottom:0.5rem">Suggested questions</div>',
            unsafe_allow_html=True,
        )
        sc = st.columns(2)
        for i, q in enumerate(suggested):
            if sc[i % 2].button(q, key=f"sq_{i}", use_container_width=True):
                st.session_state["qa_question"] = q

        question = st.text_input(
            "Your question",
            value=st.session_state.get("qa_question", "Is there pleural effusion?"),
            label_visibility="collapsed",
            placeholder="Type a clinical question…",
        )

        st.markdown('<div class="primary-cta">', unsafe_allow_html=True)
        run_qa = st.button(
            "Ask",
            use_container_width=True,
            disabled=image is None,
            key="run_qa",
        )
        st.markdown("</div>", unsafe_allow_html=True)

        if run_qa and image_path is not None:
            with st.spinner("Retrieving evidence and answering…"):
                vlm = load_vlm(vlm_name)
                retriever = load_retriever(retriever_name)
                if not idx_options:
                    st.error("No index. Run `scripts/build_index.py` first.")
                    st.stop()
                idx = load_index(idx_choice)
                pipe = QAPipeline(vlm, retriever, idx, top_k=top_k)
                res = pipe.answer(image_path, question, temperature=temperature)

                log.info(
                    "qa | img=%s q=%r retrieved=%s cases=%s",
                    st.session_state.get("img_hash"),
                    question,
                    len(res.retrieved),
                    [h.record_id for h in res.retrieved],
                )

                st.session_state["img_qa_answer"] = res.answer
                st.session_state["img_qa_question"] = question
                st.session_state["img_qa_hits"] = res.retrieved

        if st.session_state.get("img_qa_answer"):
            st.markdown(" ", unsafe_allow_html=True)
            render_provenance()
            st.markdown(
                f"<div class='card-section'>Answer · "
                f"<span style='text-transform:none; color:{C['fg_dim']}'>"
                f"{st.session_state['img_qa_question']}</span></div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="result">{st.session_state["img_qa_answer"]}</div>',
                unsafe_allow_html=True,
            )
            render_evidence(st.session_state.get("img_qa_hits") or [])

    st.markdown("</div>", unsafe_allow_html=True)


# =============================================================================
# Model comparison (collapsed)
# =============================================================================

with st.expander("Model comparison", expanded=False):
    comp_path = PATHS.data_processed / "retriever_comparison.json"
    mode_path = PATHS.data_processed / "mode_comparison.json"

    t1, t2 = st.tabs(["Retrieval", "Generation"])

    def metric_grid(rows: list[dict], cols: list[str]) -> None:
        if not rows:
            return
        grid = st.columns(len(rows))
        for col, row in zip(grid, rows):
            with col:
                name = row.get("retriever") or row.get("name") or "system"
                pretty = "Baseline" if name == "stub" else "CLIP" if name == "clip" else name
                st.markdown(f"##### {pretty}")
                for c in cols:
                    v = row.get(c)
                    if v is None or (isinstance(v, float) and v != v):
                        continue
                    st.metric(c, f"{v:.3f}" if isinstance(v, float) else str(v))

    with t1:
        if comp_path.exists():
            metric_grid(
                json.loads(comp_path.read_text()),
                ["recall@1", "recall@5", "recall@10", "mrr", "mean_query_latency_s"],
            )
        else:
            st.caption("Run `scripts/compare_retrievers.py` to populate.")

    with t2:
        if mode_path.exists():
            raw = json.loads(mode_path.read_text())
            metric_grid([{"name": k, **v} for k, v in raw.items()],
                        ["bleu_1", "bleu_4", "rouge_l", "bertscore", "clinical_f1"])
        else:
            st.caption("Run `scripts/compare_modes.py` to populate.")


# =============================================================================
# Footer
# =============================================================================

st.markdown(
    """
    <div class="app-footer">
      CXR Intelligence · DSAI-413
    </div>
    """,
    unsafe_allow_html=True,
)
