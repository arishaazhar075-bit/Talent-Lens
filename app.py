import streamlit as st
import streamlit.components.v1 as components
import pandas as pd

from data.skills_list import KNOWN_SKILLS
from data.sample_data import SAMPLE_JD, SAMPLE_QA
from analyzer.extractor import extract_known_skills
from analyzer.scorer import evaluate_qa_list
from utils.storage import load_candidates, save_candidate, clear_candidates
from utils.transcript_reader import read_transcript_file
from utils.audio_recorder import transcribe_audio, get_audio_duration_seconds, estimate_transcription_time

# ---------------------------------------------------------------------------
# Page routing state (must be set before set_page_config uses it)
# ---------------------------------------------------------------------------
if "app_page" not in st.session_state:
    st.session_state.app_page = "login"

st.set_page_config(
    page_title="TalentLens",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded" if st.session_state.app_page == "main" else "collapsed",
)

# ---------------------------------------------------------------------------
# Global styling — dark theme with warm orange accent
# ---------------------------------------------------------------------------
st.html("""
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<link href="https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:opsz,wght,FILL,GRAD@20,500,0,0" rel="stylesheet">
<style>
    :root {
        --bg: #0B0B0F;
        --panel: #17171D;
        --panel-border: #27272F;
        --text: #EDEDF0;
        --text-muted: #96969F;
        --accent: #FF6A3D;
        --accent-hover: #E8542A;
        --accent-soft: #2B1D16;
    }

    .material-symbols-outlined {
        font-variation-settings: 'FILL' 0, 'wght' 500, 'GRAD' 0, 'opsz' 20;
        vertical-align: middle;
    }
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; color: var(--text); }

    .stApp {
        background:
            radial-gradient(ellipse 900px 500px at 50% 0%, rgba(255,106,61,0.16), transparent 70%),
            var(--bg);
    }

    header[data-testid="stHeader"] {
        background: transparent !important;
        border-bottom: none !important;
        box-shadow: none !important;
    }
    div[data-testid="stToolbar"] { background: transparent !important; }
    div[data-testid="stToolbar"] button, div[data-testid="stToolbar"] svg { color: var(--text-muted) !important; fill: var(--text-muted) !important; }
    div[data-testid="stDecoration"] { background: transparent !important; }
    #MainMenu { visibility: hidden; }
    div[data-testid="stAppDeployButton"] button {
        background-color: transparent !important;
        border: 1px solid var(--panel-border) !important;
        color: var(--text-muted) !important;
        border-radius: 999px !important;
        padding: 0.15rem 0.7rem !important;
        font-size: 12px !important;
        min-height: unset !important;
        height: auto !important;
        box-shadow: none !important;
    }
    div[data-testid="stAppDeployButton"] button p {
        color: var(--text-muted) !important;
        font-size: 12px !important;
        font-weight: 500 !important;
    }
    div[data-testid="stAppDeployButton"] button:hover {
        border-color: var(--accent) !important;
        color: var(--accent) !important;
    }
    div[data-testid="stAppDeployButton"] button:hover p { color: var(--accent) !important; }

    .block-container { padding-top: 2rem; }

    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; color: var(--text) !important; }
    p, span, label, div { color: var(--text); }

    /* Sidebar */
    section[data-testid="stSidebar"] { background-color: #0E0E12; border-right: 1px solid var(--panel-border); }
    section[data-testid="stSidebar"] * { color: var(--text) !important; }
    section[data-testid="stSidebar"] .stButton > button {
        background-color: var(--accent); color: #0B0B0F; border: none; border-radius: 999px; width: 100%;
        font-weight: 700;
    }
    section[data-testid="stSidebar"] .stButton > button:hover { background-color: var(--accent-hover); }

    .sidebar-logo { display: flex; align-items: center; gap: 10px; margin-bottom: 6px; }
    .sidebar-logo .mark {
        width: 36px; height: 36px; border-radius: 9px; background: var(--accent); color: #0B0B0F;
        display: flex; align-items: center; justify-content: center;
        font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 14px;
    }
    .sidebar-logo .name { font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 18px; letter-spacing: -0.2px; }
    .sidebar-tag { color: var(--text-muted) !important; font-size: 12px; margin-bottom: 20px; letter-spacing: 0.3px; }

    /* Main header (app page) */
    .main-header { display: flex; align-items: center; gap: 12px; margin-bottom: 2px; }
    .main-header .mark {
        width: 40px; height: 40px; border-radius: 10px; background: var(--accent); color: #0B0B0F;
        display: flex; align-items: center; justify-content: center;
        font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 15px;
    }
    .main-header h1 { font-size: 26px !important; margin: 0 !important; }
    .main-subtitle { color: var(--text-muted); font-size: 14px; margin: 2px 0 20px 52px; }

    /* Panels */
    .panel {
        background: var(--panel); border-radius: 16px; padding: 24px 26px;
        border: 1px solid var(--panel-border); margin-bottom: 18px;
        box-shadow: 0 4px 24px rgba(0,0,0,0.25);
    }
    .panel-title {
        font-family: 'Space Grotesk', sans-serif; font-size: 17px; color: var(--text);
        margin-bottom: 4px; display: flex; align-items: center; gap: 8px;
    }
    .panel-title .material-symbols-outlined { font-size: 20px; color: var(--accent); }
    .panel-sub { color: var(--text-muted); font-size: 13px; margin-bottom: 16px; }

    /* Text inputs / areas */
    .stTextInput input, .stTextArea textarea {
        background-color: #1C1C22 !important; color: var(--text) !important;
        border: 1px solid var(--panel-border) !important; border-radius: 10px !important;
    }
    .stTextInput input:focus, .stTextArea textarea:focus {
        border-color: var(--accent) !important; box-shadow: 0 0 0 1px var(--accent) !important;
    }
    .stTextInput input::placeholder, .stTextArea textarea::placeholder { color: var(--text-muted) !important; }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] { gap: 4px; background: #1C1C22; padding: 4px; border-radius: 10px; }
    .stTabs [data-baseweb="tab"] { border-radius: 8px; padding: 8px 18px; font-weight: 600; color: var(--text-muted); }
    .stTabs [aria-selected="true"] {
        background: var(--panel) !important; color: var(--text) !important;
        box-shadow: inset 0 0 0 1px var(--panel-border);
    }
    .stTabs [aria-selected="true"] p { color: var(--accent) !important; }

    /* Radio */
    div[role="radiogroup"] label { color: var(--text) !important; }

    /* Buttons */
    .stButton:not(.st-key-nav_home):not(.st-key-nav_about):not(.st-key-nav_contact):not(.st-key-nav_help) > button {
        background-color: var(--accent); color: #0B0B0F; border: none; border-radius: 999px;
        font-weight: 700; padding: 0.5rem 1.3rem;
    }
    .stButton:not(.st-key-nav_home):not(.st-key-nav_about):not(.st-key-nav_contact):not(.st-key-nav_help) > button:hover { background-color: var(--accent-hover); color: #0B0B0F; }
    .stButton:not(.st-key-nav_home):not(.st-key-nav_about):not(.st-key-nav_contact):not(.st-key-nav_help) > button p { color: #0B0B0F !important; font-weight: 700; }

    /* Metrics */
    div[data-testid="stMetric"] {
        background: #1C1C22; border: 1px solid var(--panel-border); border-radius: 10px; padding: 14px 12px;
    }
    div[data-testid="stMetricValue"] { color: var(--text) !important; }
    div[data-testid="stMetricLabel"] { color: var(--text-muted) !important; }

    /* Scorecard */
    .scorecard {
        background: var(--panel); border-radius: 14px; padding: 18px 22px;
        border: 1px solid var(--panel-border); margin-bottom: 14px;
        display: flex; align-items: center; justify-content: space-between;
    }
    .scorecard .left { display: flex; align-items: center; gap: 12px; }
    .scorecard .dot { width: 10px; height: 10px; border-radius: 50%; flex-shrink: 0; }
    .dot.tier-good { background: #35D68C; }
    .dot.tier-mid { background: #F2B23D; }
    .dot.tier-low { background: #F0594F; }
    .scorecard .name { font-family: 'Space Grotesk', sans-serif; font-size: 19px; color: var(--text); }
    .scorecard .score-line { color: var(--text-muted); font-size: 13px; }
    .scorecard .tag { font-size: 11px; font-weight: 700; letter-spacing: 0.04em; padding: 4px 10px; border-radius: 20px; }
    .tag.tier-good { background: rgba(53,214,140,0.15); color: #35D68C; }
    .tag.tier-mid { background: rgba(242,178,61,0.15); color: #F2B23D; }
    .tag.tier-low { background: rgba(240,89,79,0.15); color: #F0594F; }

    /* Score bars */
    .score-bar-row { margin-bottom: 10px; }
    .score-bar-label { display: flex; justify-content: space-between; font-size: 13px; color: var(--text-muted); margin-bottom: 4px; font-weight: 500; }
    .score-bar-track { background: #26262E; border-radius: 6px; height: 7px; overflow: hidden; }
    .score-bar-fill { height: 100%; border-radius: 6px; }

    /* Skill chips */
    .chip {
        background: var(--accent-soft); color: var(--accent); padding: 4px 11px; border-radius: 20px;
        font-size: 12px; margin-right: 6px; display: inline-block; margin-bottom: 6px; font-weight: 600;
        border: 1px solid rgba(255,106,61,0.25);
    }
    .field-label { font-size: 13px; color: var(--text-muted); font-weight: 600; margin: 12px 0 6px 0; }

    div[data-testid="stExpander"] { background: var(--panel); border: 1px solid var(--panel-border); border-radius: 10px; }
    div[data-testid="stExpander"] summary p { color: var(--text) !important; }

    div[data-testid="stFileUploader"] section { background: #1C1C22; border: 1px dashed var(--panel-border); }

    hr { border-color: var(--panel-border) !important; }
    .stAlert { background: #1C1C22 !important; }

    /* Login / Intro screens */
    .center-wrap { max-width: 460px; margin: 60px auto 0 auto; text-align: center; position: relative; z-index: 1; }
    .brand-mark {
        width: 64px; height: 64px; border-radius: 16px; background: var(--accent); color: #0B0B0F;
        display: flex; align-items: center; justify-content: center; margin: 0 auto 18px auto;
        font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 24px;
    }
    .brand-title { font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 30px; color: var(--text); margin-bottom: 6px; }
    .brand-tagline { color: var(--text-muted); font-size: 14px; margin-bottom: 30px; }

    .login-card {
        background: var(--panel); border: 1px solid var(--panel-border); border-radius: 16px;
        padding: 32px 30px; text-align: left; position: relative; z-index: 1;
    }

    .intro-wrap { max-width: 720px; margin: 40px auto 0 auto; text-align: center; }
    .feature-grid { display: flex; gap: 16px; margin: 34px 0 30px 0; }
    .feature-card {
        flex: 1; background: var(--panel); border: 1px solid var(--panel-border); border-radius: 14px;
        padding: 22px 18px; text-align: left;
    }
    .feature-card .icon {
        width: 40px; height: 40px; border-radius: 10px; background: var(--accent-soft);
        display: flex; align-items: center; justify-content: center; margin-bottom: 12px;
    }
    .feature-card .icon .material-symbols-outlined { color: var(--accent); font-size: 22px; }
    .feature-card .f-title { font-family: 'Space Grotesk', sans-serif; font-weight: 600; font-size: 15px; color: var(--text); margin-bottom: 4px; }
    .feature-card .f-desc { color: var(--text-muted); font-size: 12.5px; line-height: 1.4; }

    /* Native Streamlit bordered containers styled as panels (reliable wrapping) */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--panel) !important; border: 1px solid var(--panel-border) !important;
        border-radius: 16px !important; box-shadow: 0 4px 24px rgba(0,0,0,0.25);
        margin-bottom: 16px;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] > div { background: transparent !important; }

    /* Minimal nav link buttons (Home / About / Contact / Help) */
    .st-key-nav_home button, .st-key-nav_about button, .st-key-nav_contact button, .st-key-nav_help button {
        background-color: var(--accent) !important;
        border: 1px solid var(--accent) !important;
        color: #0B0B0F !important;
        font-weight: 700 !important;
        font-size: 15px !important;
        padding: 0.45rem 1.1rem !important;
        border-radius: 999px !important;
        box-shadow: 0 2px 10px rgba(0,0,0,0.3) !important;
        transition: background-color 0.2s ease, color 0.2s ease, border-color 0.2s ease;
    }
    .st-key-nav_home button p, .st-key-nav_about button p, .st-key-nav_contact button p, .st-key-nav_help button p {
        color: #0B0B0F !important;
        font-weight: 700 !important;
        font-size: 15px !important;
    }
    .st-key-nav_home button:hover, .st-key-nav_about button:hover, .st-key-nav_contact button:hover, .st-key-nav_help button:hover {
        background-color: var(--accent-hover) !important;
        border-color: var(--accent-hover) !important;
    }
    .st-key-nav_home button:hover p, .st-key-nav_about button:hover p, .st-key-nav_contact button:hover p, .st-key-nav_help button:hover p {
        color: #0B0B0F !important;
    }
</style>
""")


def score_color(value):
    if value >= 65:
        return "#35D68C"
    elif value >= 40:
        return "#F2B23D"
    return "#F0594F"


def score_tier(value):
    if value >= 65:
        return "tier-good", "Strong match"
    elif value >= 40:
        return "tier-mid", "Partial match"
    return "tier-low", "Weak match"


def render_score_bar(label, value):
    color = score_color(value)
    st.markdown(f"""
    <div class="score-bar-row">
        <div class="score-bar-label"><span>{label}</span><span>{value}%</span></div>
        <div class="score-bar-track"><div class="score-bar-fill" style="width:{value}%; background:{color};"></div></div>
    </div>
    """, unsafe_allow_html=True)


# =============================================================================
# PAGE 1: LOGIN
# =============================================================================
def render_login_page():
    col1, col2, col3 = st.columns([1, 1.4, 1])
    with col2:
        st.markdown("""
        <div class="center-wrap">
            <div class="brand-mark">TL</div>
            <div class="brand-title">TalentLens</div>
            <div class="brand-tagline">Candidate response analyzer</div>
        </div>
        """, unsafe_allow_html=True)

        with st.container(border=True):
            name = st.text_input("Your Name", placeholder="e.g. Hadia Afzal")
            email = st.text_input("Email", placeholder="you@example.com")
            if st.button(":material/login: Login", type="primary", use_container_width=True):
                st.session_state.user_name = name if name else "Guest"
                st.session_state.app_page = "intro"
                st.rerun()


# =============================================================================
# PAGE 2: INTRODUCTION
# =============================================================================
def render_intro_page():
    if "intro_view" not in st.session_state:
        st.session_state.intro_view = None

    # --- Top nav bar ---
    nav_col1, nav_col2, nav_col3 = st.columns([1.4, 2, 1.4])
    with nav_col1:
        st.markdown("""
        <div style="display:flex; align-items:center; gap:10px; padding-top:6px;">
            <div style="width:30px;height:30px;border-radius:8px;background:var(--accent);color:#0B0B0F;
                        display:flex;align-items:center;justify-content:center;font-family:'Space Grotesk',sans-serif;
                        font-weight:700;font-size:12px;">TL</div>
            <div style="font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:16px;">TalentLens</div>
        </div>
        """, unsafe_allow_html=True)
    with nav_col2:
        nc0, nc1, nc2, nc3 = st.columns(4)
        with nc0:
            if st.button("Home", key="nav_home", use_container_width=True):
                st.session_state.intro_view = None
                st.rerun()
        with nc1:
            if st.button("About", key="nav_about", use_container_width=True):
                st.session_state.intro_view = "about" if st.session_state.intro_view != "about" else None
                st.rerun()
        with nc2:
            if st.button("Contact", key="nav_contact", use_container_width=True):
                st.session_state.intro_view = "contact" if st.session_state.intro_view != "contact" else None
                st.rerun()
        with nc3:
            if st.button("Help", key="nav_help", use_container_width=True):
                st.session_state.intro_view = "help" if st.session_state.intro_view != "help" else None
                st.rerun()

    st.markdown('<hr style="margin-top:10px;">', unsafe_allow_html=True)

    # --- About / Contact / Help panels ---
    if st.session_state.intro_view == "about":
        if st.button(":material/arrow_back: Back", key="back_about"):
            st.session_state.intro_view = None
            st.rerun()
        st.markdown("""
        <div class="intro-wrap">
        <div class="panel" style="text-align:left;">
        <div class="panel-title">About TalentLens</div>
        <div class="panel-sub" style="margin-bottom:14px;">
        TalentLens helps interviewers evaluate candidates objectively and consistently. Instead of relying on
        memory or gut feeling after a long day of interviews, TalentLens compares each candidate's answers directly
        against the job description and produces a structured, comparable score.
        </div>
        <div class="field-label">What problem it solves</div>
        <div class="panel-sub">When an interviewer conducts many interviews in a day, it becomes hard to track,
        compare, and recall how each candidate performed. TalentLens automatically scores every candidate's answers
        against the job requirements and produces a ranked comparison report at the end.</div>
        <div class="field-label">Technologies used</div>
        <div class="panel-sub">
        Python · Streamlit · Sentence-Transformers (semantic similarity) · faster-whisper (speech-to-text) ·
        PyPDF2 (transcript parsing) · pandas (data & reporting)
        </div>
        </div>
        </div>
        """, unsafe_allow_html=True)

    elif st.session_state.intro_view == "contact":
        if st.button(":material/arrow_back: Back", key="back_contact"):
            st.session_state.intro_view = None
            st.rerun()
        st.markdown("""
        <div class="intro-wrap">
        <div class="panel" style="text-align:left; max-width:420px; margin:0 auto;">
        <div class="panel-title">Contact</div>
        <div class="panel-sub" style="margin-bottom:10px;">Have questions or feedback? Reach out.</div>
        <div style="margin-bottom:8px;">support@talentlens.app</div>
        <div>+92 300 1234567</div>
        </div>
        </div>
        """, unsafe_allow_html=True)

    elif st.session_state.intro_view == "help":
        bcol1, bcol2 = st.columns([1, 1])
        with bcol1:
            if st.button(":material/arrow_back: Back", key="back_help"):
                st.session_state.intro_view = None
                st.rerun()
        st.markdown("""
        <div class="intro-wrap">
        <div class="panel" style="text-align:left;">
        <div class="panel-title">How to use TalentLens</div>
        <div class="panel-sub">
        <b>1. Paste the job description</b> — go to the Job description tab and paste the role requirements.
        Required skills are detected automatically.<br><br>
        <b>2. Enter candidate details</b> — go to the Evaluate candidate tab and enter the candidate's name.<br><br>
        <b>3. Add the candidate's answers</b> — type them question by question, upload a transcript file,
        or record the live interview audio.<br><br>
        <b>4. Evaluate</b> — click Evaluate candidate to see the score breakdown: coverage, logical strength,
        and completeness.<br><br>
        <b>5. Check the report</b> — go to the Report tab to see all evaluated candidates ranked by overall score.
        </div>
        </div>
        </div>
        """, unsafe_allow_html=True)

    else:
        if st.button(":material/arrow_back: Back", key="back_intro"):
            st.session_state.app_page = "login"
            st.rerun()
        st.markdown("""
        <div class="intro-wrap">
            <div class="brand-mark">TL</div>
            <div class="brand-title">Welcome to TalentLens</div>
            <div class="brand-tagline">Match candidate answers against a job description — instantly.</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="intro-wrap">
            <div class="feature-grid">
                <div class="feature-card">
                    <div class="icon" style="font-size:22px;">📄</div>
                    <div class="f-title">JD-based scoring</div>
                    <div class="f-desc">Paste any job description and required skills are detected automatically.</div>
                </div>
                <div class="feature-card">
                    <div class="icon" style="font-size:22px;">🎙️</div>
                    <div class="f-title">Type, upload, or record</div>
                    <div class="f-desc">Bring in candidate answers by typing, uploading a transcript, or recording audio.</div>
                </div>
                <div class="feature-card">
                    <div class="icon" style="font-size:22px;">🏆</div>
                    <div class="f-title">Ranked reports</div>
                    <div class="f-desc">Compare all candidates side by side, ranked by overall score.</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="intro-wrap" style="margin-top:10px;">
            <div class="panel-title" style="justify-content:center; font-size:19px; margin-bottom:18px;">How it works</div>
        </div>
        """, unsafe_allow_html=True)

        how_it_works_html = """
        <div style="font-family:'Inter',sans-serif; max-width:640px; margin:0 auto;">
            <style>
                .hiw-viewport { position: relative; height: 180px; overflow: hidden; border-radius:16px; }
                .hiw-track {
                    position: absolute; top:0; left:0; height:100%;
                    display:flex;
                    width:300%;
                    transition: transform 0.5s cubic-bezier(0.65,0,0.35,1);
                }
                .hiw-slide {
                    width:33.3333%; height:100%; flex-shrink:0;
                    background:#17171D; border:1px solid #27272F; border-radius:16px;
                    padding:26px 30px; box-sizing:border-box;
                    display:flex; flex-direction:column; align-items:center; justify-content:center; text-align:center;
                }
                .hiw-num {
                    width:34px; height:34px; border-radius:50%; background:#FF6A3D; color:#0B0B0F;
                    display:flex; align-items:center; justify-content:center; font-family:'Space Grotesk',sans-serif;
                    font-weight:700; font-size:15px; margin-bottom:12px;
                }
                .hiw-title { font-family:'Space Grotesk',sans-serif; font-weight:600; font-size:17px; color:#EDEDF0; margin-bottom:6px; }
                .hiw-desc { color:#96969F; font-size:13.5px; line-height:1.5; max-width:420px; }
                .hiw-nav { display:flex; align-items:center; justify-content:center; gap:18px; margin-top:16px; }
                .hiw-arrow {
                    background:#1C1C22; border:1px solid #27272F; color:#EDEDF0; width:34px; height:34px;
                    border-radius:50%; cursor:pointer; font-size:15px; display:flex; align-items:center; justify-content:center;
                }
                .hiw-arrow:hover { background:#27272F; }
                .hiw-dots { display:flex; gap:8px; }
                .hiw-dot { width:8px; height:8px; border-radius:50%; background:#27272F; cursor:pointer; transition:background 0.2s ease, width 0.2s ease; }
                .hiw-dot.active { background:#FF6A3D; width:20px; border-radius:4px; }
            </style>
            <div class="hiw-viewport">
                <div class="hiw-track" id="hiwTrack">
                    <div class="hiw-slide">
                        <div class="hiw-num">1</div>
                        <div class="hiw-title">Paste the job description</div>
                        <div class="hiw-desc">Required skills are detected automatically from the role requirements.</div>
                    </div>
                    <div class="hiw-slide">
                        <div class="hiw-num">2</div>
                        <div class="hiw-title">Add candidate answers</div>
                        <div class="hiw-desc">Type them in, upload a transcript, or record the live interview audio.</div>
                    </div>
                    <div class="hiw-slide">
                        <div class="hiw-num">3</div>
                        <div class="hiw-title">Get a ranked score</div>
                        <div class="hiw-desc">See coverage, logical strength, and completeness — then compare all candidates.</div>
                    </div>
                </div>
            </div>
            <div class="hiw-nav">
                <div class="hiw-arrow" onclick="hiwGo(-1)">&#8592;</div>
                <div class="hiw-dots">
                    <div class="hiw-dot active" onclick="hiwSet(0)"></div>
                    <div class="hiw-dot" onclick="hiwSet(1)"></div>
                    <div class="hiw-dot" onclick="hiwSet(2)"></div>
                </div>
                <div class="hiw-arrow" onclick="hiwGo(1)">&#8594;</div>
            </div>
        </div>
        <script>
            let hiwIndex = 0;
            const hiwTotal = 3;
            const hiwTrack = document.getElementById('hiwTrack');
            const hiwDots = document.querySelectorAll('.hiw-dot');
            function hiwRender() {
                hiwTrack.style.transform = 'translateX(-' + (hiwIndex * (100 / hiwTotal)) + '%)';
                hiwDots.forEach((d, i) => d.classList.toggle('active', i === hiwIndex));
            }
            function hiwGo(delta) {
                hiwIndex = (hiwIndex + delta + hiwTotal) % hiwTotal;
                hiwRender();
            }
            function hiwSet(i) {
                hiwIndex = i;
                hiwRender();
            }
            setInterval(() => hiwGo(1), 5000);
        </script>
        """
        components.html(how_it_works_html, height=280)

    st.write("")
    col1, col2, col3 = st.columns([1, 0.6, 1])
    with col2:
        if st.button(":material/arrow_forward: Let's Start", type="primary", use_container_width=True):
            st.session_state.app_page = "main"
            st.rerun()


# =============================================================================
# PAGE 3: MAIN APP
# =============================================================================
def render_main_app():
    if "jd_text" not in st.session_state:
        st.session_state.jd_text = ""
    if "qa_list" not in st.session_state:
        st.session_state.qa_list = []
    if "transcript_text" not in st.session_state:
        st.session_state.transcript_text = ""
    if "audio_transcript" not in st.session_state:
        st.session_state.audio_transcript = ""

    with st.sidebar:
        st.markdown("""
        <div class="sidebar-logo">
            <div class="mark">TL</div>
            <div class="name">TalentLens</div>
        </div>
        <div class="sidebar-tag">Candidate response analyzer</div>
        """, unsafe_allow_html=True)

        bcol1, bcol2 = st.columns([1, 1])
        with bcol1:
            if st.button(":material/arrow_back: Back", key="back_main"):
                st.session_state.app_page = "intro"
                st.session_state.intro_view = None
                st.rerun()
        with bcol2:
            if st.button(":material/home: Home", key="home_main"):
                st.session_state.app_page = "intro"
                st.session_state.intro_view = None
                st.rerun()

        st.divider()

        if st.button(":material/auto_awesome: Load sample data"):
            st.session_state.jd_text = SAMPLE_JD
            st.session_state.qa_list = SAMPLE_QA.copy()
            st.rerun()

        st.caption("Loads a sample AI Engineer Intern job description with 5 pre-filled Q&A pairs.")

        st.divider()
        candidates_count = len(load_candidates())
        st.metric(":material/group: Candidates evaluated", candidates_count)

    st.markdown(f"""
    <div class="main-header">
        <div class="mark">TL</div>
        <h1>TalentLens</h1>
    </div>
    <div class="main-subtitle">Welcome, {st.session_state.get('user_name', 'Guest')} — match candidate answers against a job description.</div>
    """, unsafe_allow_html=True)

    tab_jd, tab_eval, tab_report = st.tabs([
        ":material/description: Job description",
        ":material/person_search: Evaluate candidate",
        ":material/leaderboard: Report",
    ])

    # --- Tab 1: Job Description ---
    with tab_jd:
        with st.container(border=True):
            st.markdown('<div class="panel-title">📄 Job description</div>', unsafe_allow_html=True)
            st.markdown('<div class="panel-sub">Paste the role requirements — required skills are detected automatically.</div>', unsafe_allow_html=True)

            jd_text = st.text_area("Job description", height=180, key="jd_text", label_visibility="collapsed")

            required_skills = []
            if jd_text:
                required_skills = extract_known_skills(jd_text, KNOWN_SKILLS)
                if required_skills:
                    chips = " ".join([f"<span class='chip'>{s}</span>" for s in required_skills])
                    st.markdown("<div class='field-label'>Detected required skills</div>", unsafe_allow_html=True)
                    st.markdown(f"<div>{chips}</div>", unsafe_allow_html=True)
                else:
                    st.info("No known skills detected yet — try adding more detail to the description.")

    # --- Tab 2: Evaluate Candidate ---
    with tab_eval:
        with st.container(border=True):
            st.markdown('<div class="panel-title">🪪 Candidate details</div>', unsafe_allow_html=True)
            candidate_name = st.text_input("Candidate name", label_visibility="visible")

        with st.container(border=True):
            st.markdown('<div class="panel-title">💬 Candidate responses</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="panel-sub">Add question & answer and upload the interview transcript. Live audio is optional.</div>',
                unsafe_allow_html=True
            )

            # --- Question & Answer (mandatory) ---
            st.markdown(
                '<div class="field-label">1. Question & Answer <span style="color:#FF6A3D;">*</span></div>',
                unsafe_allow_html=True
            )

            with st.form("qa_form", clear_on_submit=True):
                question_text = st.text_input("Question")
                answer_text = st.text_area("Candidate's answer")
                submitted = st.form_submit_button(":material/add: Add question")

                if submitted:
                    if question_text.strip() and answer_text.strip():
                        st.session_state.qa_list.append({
                            "question": question_text.strip(),
                            "answer": answer_text.strip()
                        })
                    else:
                        st.warning("Please enter both the question and the candidate's answer.")

            if st.session_state.qa_list:
                st.markdown(
                    "<div class='field-label'>Questions added so far</div>",
                    unsafe_allow_html=True
                )
                for i, qa in enumerate(st.session_state.qa_list, start=1):
                    with st.expander(f"Q{i}: {qa['question']}"):
                        st.write(qa["answer"])

                if st.button(":material/delete_sweep: Clear questions"):
                    st.session_state.qa_list = []
                    st.rerun()

            # --- Transcript (mandatory) ---
            st.markdown(
                '<div class="field-label">2. Interview Transcript <span style="color:#FF6A3D;">*</span></div>',
                unsafe_allow_html=True
            )

            uploaded_transcript = st.file_uploader(
                "Upload transcript (.txt or .pdf)",
                type=["txt", "pdf"]
            )

            if uploaded_transcript is not None:
                transcript_text = read_transcript_file(uploaded_transcript)
                st.session_state.transcript_text = transcript_text or ""
                st.text_area(
                    "Extracted transcript",
                    st.session_state.transcript_text,
                    height=150
                )

            # --- Live Audio (optional) ---
            st.markdown(
                '<div class="field-label">3. Live Interview Audio <span style="color:#888;">(Optional)</span></div>',
                unsafe_allow_html=True
            )

            st.caption(
                "Record the interview conversation below (interviewer + candidate). Maximum 30 minutes."
            )

            audio_value = st.audio_input("Record interview audio")

            if audio_value is not None:
                audio_bytes = audio_value.read()
                duration = get_audio_duration_seconds(audio_bytes)

                if duration:
                    if duration > 30 * 60:
                        st.error(
                            f"Recording is {duration/60:.1f} min, which exceeds the 30-minute limit. "
                            "Please record a shorter session."
                        )
                    else:
                        est_seconds = estimate_transcription_time(duration)
                        st.info(
                            f"Recording length: ~{duration/60:.1f} min. "
                            f"Estimated transcription time: ~{est_seconds/60:.1f} min."
                        )

                        if st.button(":material/graphic_eq: Transcribe recording"):
                            with st.spinner(
                                "Transcribing audio... this may take a few minutes for long recordings."
                            ):
                                st.session_state.audio_transcript = transcribe_audio(audio_bytes)

                        if st.session_state.audio_transcript:
                            st.text_area(
                                "Transcribed conversation",
                                st.session_state.audio_transcript,
                                height=150
                            )

            # --- Input status ---
            qa_ready = len(st.session_state.qa_list) > 0
            transcript_ready = bool(st.session_state.transcript_text.strip())
            audio_ready = bool(st.session_state.audio_transcript.strip())

            st.markdown(
                "<div class='field-label'>Input status</div>",
                unsafe_allow_html=True
            )

            status_col1, status_col2, status_col3 = st.columns(3)

            with status_col1:
                if qa_ready:
                    st.success("✓ Q&A ready")
                else:
                    st.error("✗ Q&A required")

            with status_col2:
                if transcript_ready:
                    st.success("✓ Transcript ready")
                else:
                    st.error("✗ Transcript required")

            with status_col3:
                if audio_ready:
                    st.success("✓ Audio ready")
                else:
                    st.info("○ Audio optional")

        if st.button(":material/search: Evaluate candidate", type="primary"):
            qa_ready = len(st.session_state.qa_list) > 0
            transcript_ready = bool(st.session_state.transcript_text.strip())
            audio_ready = bool(st.session_state.audio_transcript.strip())

            if not jd_text:
                st.warning("Please paste a job description first (see the Job description tab).")
            elif not candidate_name:
                st.warning("Please enter candidate name.")
            elif not qa_ready:
                st.warning("Please add at least one question and answer.")
            elif not transcript_ready:
                st.warning("Please upload an interview transcript.")
            else:
                combined_qa = list(st.session_state.qa_list)

                combined_qa.append({
                    "question": "Interview Transcript",
                    "answer": st.session_state.transcript_text
                })

                if audio_ready:
                    combined_qa.append({
                        "question": "Recorded Interview Audio",
                        "answer": st.session_state.audio_transcript
                    })

                result = evaluate_qa_list(combined_qa, required_skills, jd_text)
                result["name"] = candidate_name
                save_candidate(result)

                score = result["overall_score"]
                tier_class, tier_label = score_tier(score)

                st.markdown(f"""
                <div class="scorecard">
                    <div class="left">
                        <span class="dot {tier_class}"></span>
                        <div>
                            <div class="name">{candidate_name}</div>
                            <div class="score-line">Overall score: {score}%</div>
                        </div>
                    </div>
                    <span class="tag {tier_class}">{tier_label}</span>
                </div>
                """, unsafe_allow_html=True)

                render_score_bar("Coverage", result["coverage"])
                render_score_bar("Logical strength", result["logical_strength"])
                render_score_bar("Completeness", result["completeness"])

                st.markdown('<div class="panel-title" style="margin-top:18px;">📊 Per-question breakdown</div>', unsafe_allow_html=True)
                for i, q_result in enumerate(result["per_question"], start=1):
                    with st.expander(f"Q{i}: {q_result['question']}"):
                        st.write(f"**Answer:** {q_result['answer']}")
                        render_score_bar("Coverage", q_result["coverage"])
                        render_score_bar("Logical strength", q_result["logical_strength"])
                        st.write(":material/check_circle: **Matched skills:**", ", ".join(q_result["matched_skills"]) or "None")
                        st.write(":material/cancel: **Missing skills:**", ", ".join(q_result["missing_skills"]) or "None")

                st.session_state.qa_list = []
                st.session_state.transcript_text = ""
                st.session_state.audio_transcript = ""

    # --- Tab 3: Report ---
    with tab_report:
        with st.container(border=True):
            st.markdown('<div class="panel-title">🏆 All candidates</div>', unsafe_allow_html=True)
            st.markdown('<div class="panel-sub">Ranked by overall score, highest first.</div>', unsafe_allow_html=True)

            candidates = load_candidates()
            if candidates:
                df = pd.DataFrame(candidates)
                df_sorted = df.sort_values("overall_score", ascending=False)
                st.dataframe(df_sorted[["name", "coverage", "logical_strength", "completeness", "overall_score"]], use_container_width=True)
                st.bar_chart(df_sorted.set_index("name")["overall_score"])

                if st.button(":material/delete: Clear all candidates"):
                    clear_candidates()
                    st.rerun()
            else:
                st.info("No candidates evaluated yet.")


# =============================================================================
# ROUTER
# =============================================================================
if st.session_state.app_page == "login":
    render_login_page()
elif st.session_state.app_page == "intro":
    render_intro_page()
else:
    render_main_app()