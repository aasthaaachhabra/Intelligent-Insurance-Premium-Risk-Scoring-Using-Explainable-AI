"""
P.R.I.M.A. - Premium Risk Indexing and Modeling for Agriculture
=================================================================================
Farmer-friendly, minimal multi-sheet crop insurance web application with live
UI & Text Customizer (backed by ui_config.json) and mathematical alignment:
- Social Inflation Score (SI): SI(t) = [L(t)*CPI(t-1)] / [L(t-1)*CPI(t)] - 1
- Climate Risk Score (CR): CR(t) = alpha^T z(t) = alpha_1*T_anom + alpha_2*P_var + alpha_3*E_freq
- Carbon Credit Risk (CC): CC(t) = beta^T y(t) = beta_1*Q_score + beta_2*P_vol + beta_3*D_risk
- Parametric Trigger (PT): PT(t) = phi(theta(t)) * 1_{theta(t) >= t0}
- Liquidity / Loss Ratio (LR) & Portfolio Stability (PS): LR(t) = ell(X_LR), PS(t) = s(X_PS)
- Composite Dynamic Risk Score: R(t) = rho^T C(t) = sum_{i=1}^6 rho_i * C_i(t), rho in Delta
- Multi-Objective Calibration (NSGA-II): Calibrated optimal weights rho*
- Dynamic Model Averaging (DMA): EW-MSE performance tracking and softmax ensemble weighting
"""

import copy
import html
import json
import os
import urllib.parse
import numpy as np
import pandas as pd
import streamlit as st
import joblib

# Compatibility fix for sklearn version discrepancy with ColumnTransformer
try:
    import sklearn.compose._column_transformer
    if not hasattr(sklearn.compose._column_transformer, "_RemainderColsList"):
        class _RemainderColsList(list):
            pass
        sklearn.compose._column_transformer._RemainderColsList = _RemainderColsList
except Exception:
    pass

# Optional dependency imports with graceful fallbacks
try:
    import xgboost as xgb  # noqa: F401
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import tensorflow.keras as keras
    HAS_TF = True
except ImportError:
    HAS_TF = False

from mathematical_formulation import (
    SocialInflationModel,
    ClimateRiskModel,
    CarbonCreditRiskModel,
    ParametricTriggerModel,
    LiquidityLossRatioModel,
    PortfolioStabilitySentimentModel,
    CompositeDynamicRiskScore,
    DynamicModelAveraging,
)


# --- Page Setup ---
st.set_page_config(
    page_title="P.R.I.M.A. | Crop Insurance for Farmers",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)


# <editor-fold desc="UI Config Management (ui_config.json)">
FONT_OPTIONS = [
    "Plus Jakarta Sans",
    "Inter",
    "DM Sans",
    "Poppins",
    "Roboto",
    "Lora",
    "Merriweather",
    "System Sans",
]

DEFAULT_UI_CONFIG = {
    "typography": {
        "font_family": "Plus Jakarta Sans",
        "base_font_size_px": 15,
        "heading_size_rem": 1.2,
        "brand_title_size_rem": 1.15,
        "hero_price_size_rem": 2.6,
        "metric_value_size_rem": 1.85,
    },
    "colors": {
        "bg_page": "#F6F8F6",
        "bg_card": "#FFFFFF",
        "green_deep": "#1B4332",
        "green_primary": "#2D6A4F",
        "green_soft": "#E9F3EE",
        "text_dark": "#1A2420",
        "text_muted": "#5C6B63",
    },
    "layout": {
        "max_width_px": 1180,
        "card_radius_px": 14,
        "card_padding_rem": 0.75,
        "header_alignment": "left",
        "show_region_pill": True,
        "quote_form_layout": "2 Columns (Side-by-Side)",
        "quote_summary_layout": "Hero Left / Benchmark Right",
        "show_tracker_tab": True,
        "show_math_tab": True,
    },
    "texts": {
        "brand_badge": "P.R.I.M.A.",
        "brand_title": "Orchard Crop Insurance Portal",
        "brand_subtitle": "Personalized, weather-smart protection built around your farm",
        "region_pill": "California Almond Coverage",
        "tab_quote": "1. Get a Quote",
        "tab_summary": "2. Your Quote & Savings",
        "tab_tracker": "3. Season Tracker",
        "tab_math": "4. How It's Calculated",
        "setup_title": "Tell us about your orchard",
        "setup_hint": "Fill in your farm basics below to get a personalized quote in seconds.",
        "card1_title": "1. Farm & Orchard Details",
        "card2_title": "2. Coverage & Season Weather Outlook",
        "cta_button": "Calculate My Quote",
        "hero_label": "Your Personalized P.R.I.M.A. Quote",
        "tracker_title": "Track Your Premium Through the Season",
        "tracker_hint": "As actual weather unfolds across each growth stage, adjust the sliders below to see how your premium responds.",
        "math_title": "Mathematical Formulation & AI Ensemble Transparency",
        "math_hint": "Detailed breakdown of the 6-factor risk vector, NSGA-II calibrated weights, and Dynamic Model Averaging (DMA).",
    },
}


def get_ui_config_paths() -> list:
    """Returns candidate paths for ui_config.json so root and package dir stay synced."""
    paths = []
    if os.path.exists("definitive_weights.npy") or os.path.exists("ui_config.json"):
        paths.append("ui_config.json")
    if os.path.isdir("P.R.I.M.A.-main"):
        paths.append(os.path.join("P.R.I.M.A.-main", "ui_config.json"))
    if not paths:
        paths.append("ui_config.json")
    return paths


def deep_merge_dict(base: dict, override: dict) -> dict:
    merged = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = deep_merge_dict(merged[k], v)
        else:
            merged[k] = v
    return merged


def load_ui_config() -> dict:
    for path in get_ui_config_paths():
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                return deep_merge_dict(DEFAULT_UI_CONFIG, data)
            except Exception:
                pass
    return copy.deepcopy(DEFAULT_UI_CONFIG)


def save_ui_config(cfg: dict) -> str:
    paths = get_ui_config_paths()
    for path in paths:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
    return paths[0]
# </editor-fold>


# <editor-fold desc="Minimal Farmer-Friendly Styling & Header">
def load_farmer_theme_css(ui_cfg: dict):
    typo = ui_cfg["typography"]
    colors = ui_cfg["colors"]
    layout = ui_cfg["layout"]

    font_name = typo["font_family"]
    if font_name == "System Sans":
        font_import = ""
        font_stack = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"
    else:
        encoded = urllib.parse.quote_plus(font_name)
        font_import = f"@import url('https://fonts.googleapis.com/css2?family={encoded}:wght@400;500;600;700&display=swap');"
        font_stack = f"'{font_name}', -apple-system, BlinkMacSystemFont, sans-serif"

    align = layout["header_alignment"]
    if align == "center":
        nav_justify = "center"
        nav_dir = "column"
        nav_text_align = "center"
        brand_justify = "center"
    elif align == "right":
        nav_justify = "space-between"
        nav_dir = "row-reverse"
        nav_text_align = "right"
        brand_justify = "flex-end"
    else:
        nav_justify = "space-between"
        nav_dir = "row"
        nav_text_align = "left"
        brand_justify = "flex-start"

    st.markdown(
        f"""
        <style>
        {font_import}

        :root {{
            --bg-page: {colors['bg_page']};
            --bg-card: {colors['bg_card']};
            --green-deep: {colors['green_deep']};
            --green-primary: {colors['green_primary']};
            --green-soft: {colors['green_soft']};
            --border-subtle: #E2E8E4;
            --text-dark: {colors['text_dark']};
            --text-muted: {colors['text_muted']};
            --amber-soft: #FEF6E7;
            --amber-text: #9A5B13;
        }}

        html, body, [class*="st-"], .stMarkdown, p, label, input, select, textarea {{
            font-family: {font_stack} !important;
            color: var(--text-dark);
        }}

        html {{
            font-size: {typo['base_font_size_px']}px;
        }}

        .stApp {{
            background-color: var(--bg-page);
        }}

        .main .block-container {{
            padding: 1.5rem 2.5rem 3rem 2.5rem;
            max-width: {layout['max_width_px']}px;
        }}

        /* Keep sidebar toggle clearly accessible while keeping top bar clean */
        header[data-testid="stHeader"] {{
            background: transparent !important;
        }}
        [data-testid="stSidebarCollapsedControl"]::after {{
            content: " Customize UI";
            font-size: 0.8rem;
            font-weight: 600;
            color: var(--green-deep);
            margin-left: 0.35rem;
            vertical-align: middle;
        }}
        #MainMenu, footer, .stDeployButton {{ visibility: hidden; }}

        /* Clean Navigation Header */
        .top-nav {{
            display: flex;
            flex-direction: {nav_dir};
            justify-content: {nav_justify};
            align-items: center;
            gap: 0.75rem;
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: {layout['card_radius_px']}px;
            padding: 1rem 1.5rem;
            margin-bottom: 1.25rem;
            text-align: {nav_text_align};
            box-shadow: 0 2px 8px rgba(27, 67, 50, 0.04);
        }}
        .brand-wrap {{
            display: flex;
            align-items: center;
            justify-content: {brand_justify};
            gap: 0.75rem;
        }}
        .brand-badge {{
            background: var(--green-deep);
            color: #FFFFFF;
            font-weight: 700;
            font-size: 0.95rem;
            padding: 0.4rem 0.7rem;
            border-radius: 8px;
            letter-spacing: 0.5px;
        }}
        .brand-title {{
            font-size: {typo['brand_title_size_rem']}rem;
            font-weight: 700;
            color: var(--text-dark);
            margin: 0;
        }}
        .brand-sub {{
            font-size: 0.85rem;
            color: var(--text-muted);
            margin: 0;
        }}
        .nav-pill {{
            background: var(--green-soft);
            color: var(--green-deep);
            font-size: 0.82rem;
            font-weight: 600;
            padding: 0.35rem 0.85rem;
            border-radius: 999px;
            white-space: nowrap;
        }}

        /* Multi-Sheet Tabs styled like website navigation */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 0.5rem;
            background-color: var(--bg-card);
            padding: 0.45rem;
            border-radius: {max(6, layout['card_radius_px'] - 2)}px;
            border: 1px solid var(--border-subtle);
            margin-bottom: 1.25rem;
        }}
        .stTabs [data-baseweb="tab"] {{
            height: 2.75rem;
            border-radius: 8px;
            padding: 0 1.25rem;
            font-weight: 600;
            font-size: 0.92rem;
            color: var(--text-muted);
            background-color: transparent;
            border: none;
        }}
        .stTabs [aria-selected="true"] {{
            background-color: var(--green-deep) !important;
            color: #FFFFFF !important;
        }}
        .stTabs [data-baseweb="tab-highlight"] {{
            display: none;
        }}

        /* Clean Card Containers */
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: var(--bg-card);
            border: 1px solid var(--border-subtle) !important;
            border-radius: {layout['card_radius_px']}px !important;
            padding: {layout['card_padding_rem']}rem !important;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.025);
        }}

        /* Metric Cards */
        [data-testid="stMetric"] {{
            background-color: var(--bg-page);
            border: 1px solid var(--border-subtle);
            border-radius: {max(6, layout['card_radius_px'] - 2)}px;
            padding: 1rem 1.15rem;
        }}
        [data-testid="stMetricLabel"] {{
            font-size: 0.82rem;
            font-weight: 600;
            color: var(--text-muted);
        }}
        [data-testid="stMetricValue"] {{
            font-size: {typo['metric_value_size_rem']}rem;
            font-weight: 700;
            color: var(--green-deep);
        }}

        /* Highlight Quote Card */
        .quote-hero {{
            background: linear-gradient(135deg, {colors['green_deep']} 0%, {colors['green_primary']} 100%);
            color: #FFFFFF;
            padding: 1.75rem 2rem;
            border-radius: {layout['card_radius_px']}px;
            margin-bottom: 1rem;
        }}
        .quote-hero-label {{
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            opacity: 0.88;
            margin-bottom: 0.25rem;
        }}
        .quote-hero-price {{
            font-size: {typo['hero_price_size_rem']}rem;
            font-weight: 700;
            line-height: 1.1;
            margin-bottom: 0.35rem;
        }}
        .quote-hero-sub {{
            font-size: 0.92rem;
            opacity: 0.92;
        }}

        .savings-banner {{
            background-color: var(--green-soft);
            border: 1px solid #B7DFC9;
            color: var(--green-deep);
            padding: 0.9rem 1.2rem;
            border-radius: {max(6, layout['card_radius_px'] - 4)}px;
            font-weight: 500;
            font-size: 0.95rem;
            margin: 0.75rem 0 1.25rem 0;
        }}
        .warning-banner {{
            background-color: var(--amber-soft);
            border: 1px solid #F6D89B;
            color: var(--amber-text);
            padding: 0.9rem 1.2rem;
            border-radius: {max(6, layout['card_radius_px'] - 4)}px;
            font-weight: 500;
            font-size: 0.95rem;
            margin: 0.75rem 0 1.25rem 0;
        }}

        /* Primary CTA Buttons */
        .stButton > button[kind="primary"],
        .stButton > button {{
            background-color: var(--green-primary);
            color: #FFFFFF;
            border: none;
            border-radius: {max(6, layout['card_radius_px'] - 4)}px;
            padding: 0.65rem 1.5rem;
            font-weight: 600;
            font-size: 0.95rem;
            transition: background-color 0.2s ease;
        }}
        .stButton > button:hover {{
            background-color: var(--green-deep);
            color: #FFFFFF;
        }}

        .section-title {{
            font-size: {typo['heading_size_rem']}rem;
            font-weight: 700;
            color: var(--green-deep);
            margin-bottom: 0.2rem;
            text-align: {nav_text_align};
        }}
        .section-hint {{
            font-size: 0.9rem;
            color: var(--text-muted);
            margin-bottom: 1rem;
            text-align: {nav_text_align};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def display_header(ui_cfg: dict):
    texts = ui_cfg["texts"]
    layout = ui_cfg["layout"]
    pill_html = (
        f'<div class="nav-pill">{html.escape(texts["region_pill"])}</div>'
        if layout.get("show_region_pill", True)
        else ""
    )
    st.markdown(
        f"""
        <div class="top-nav">
            <div class="brand-wrap">
                <div class="brand-badge">{html.escape(texts['brand_badge'])}</div>
                <div>
                    <p class="brand-title">{html.escape(texts['brand_title'])}</p>
                    <p class="brand-sub">{html.escape(texts['brand_subtitle'])}</p>
                </div>
            </div>
            {pill_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_ui_editor_sidebar():
    """Live UI, font, text, color, and layout customizer in the sidebar."""
    cfg = st.session_state.ui_config

    with st.sidebar:
        st.title("UI & Text Studio")
        st.caption("Adjust fonts, sizes, text, colors, and placement live. Save anytime to `ui_config.json`.")

        tab_typo, tab_layout, tab_text, tab_color = st.tabs(["Font", "Layout", "Text", "Colors"])

        with tab_typo:
            curr_font = cfg["typography"]["font_family"]
            font_idx = FONT_OPTIONS.index(curr_font) if curr_font in FONT_OPTIONS else 0
            cfg["typography"]["font_family"] = st.selectbox("Font Family", FONT_OPTIONS, index=font_idx)
            cfg["typography"]["base_font_size_px"] = st.slider(
                "Base Text Size (px)", 12, 20, int(cfg["typography"]["base_font_size_px"])
            )
            cfg["typography"]["brand_title_size_rem"] = st.slider(
                "Header Title Size (rem)", 0.9, 2.2, float(cfg["typography"]["brand_title_size_rem"]), step=0.05
            )
            cfg["typography"]["heading_size_rem"] = st.slider(
                "Section Heading Size (rem)", 0.9, 2.0, float(cfg["typography"]["heading_size_rem"]), step=0.05
            )
            cfg["typography"]["hero_price_size_rem"] = st.slider(
                "Quote Price Size (rem)", 1.6, 3.6, float(cfg["typography"]["hero_price_size_rem"]), step=0.1
            )
            cfg["typography"]["metric_value_size_rem"] = st.slider(
                "Metric Number Size (rem)", 1.2, 2.8, float(cfg["typography"]["metric_value_size_rem"]), step=0.05
            )

        with tab_layout:
            align_opts = ["left", "center", "right"]
            cfg["layout"]["header_alignment"] = st.radio(
                "Header & Title Alignment",
                align_opts,
                index=align_opts.index(cfg["layout"]["header_alignment"]),
                horizontal=True,
            )
            cfg["layout"]["show_region_pill"] = st.checkbox(
                "Show Top Region Badge", value=bool(cfg["layout"]["show_region_pill"])
            )
            form_opts = ["2 Columns (Side-by-Side)", "2 Columns (Reversed)", "1 Column (Stacked)"]
            cfg["layout"]["quote_form_layout"] = st.selectbox(
                "Quote Form Placement",
                form_opts,
                index=form_opts.index(cfg["layout"]["quote_form_layout"])
                if cfg["layout"]["quote_form_layout"] in form_opts
                else 0,
            )
            summary_opts = ["Hero Left / Benchmark Right", "Benchmark Left / Hero Right", "Hero Full-Width Top"]
            cfg["layout"]["quote_summary_layout"] = st.selectbox(
                "Quote Card Placement",
                summary_opts,
                index=summary_opts.index(cfg["layout"]["quote_summary_layout"])
                if cfg["layout"]["quote_summary_layout"] in summary_opts
                else 0,
            )
            cfg["layout"]["max_width_px"] = st.slider(
                "Page Width (px)", 860, 1440, int(cfg["layout"]["max_width_px"]), step=20
            )
            cfg["layout"]["card_radius_px"] = st.slider(
                "Card Corner Roundness (px)", 0, 24, int(cfg["layout"]["card_radius_px"])
            )
            cfg["layout"]["card_padding_rem"] = st.slider(
                "Card Inner Padding (rem)", 0.25, 1.75, float(cfg["layout"]["card_padding_rem"]), step=0.05
            )
            st.divider()
            cfg["layout"]["show_tracker_tab"] = st.checkbox(
                "Show Season Tracker Sheet", value=bool(cfg["layout"]["show_tracker_tab"])
            )
            cfg["layout"]["show_math_tab"] = st.checkbox(
                "Show Math & Model Sheet", value=bool(cfg["layout"]["show_math_tab"])
            )

        with tab_text:
            texts = cfg["texts"]
            texts["brand_badge"] = st.text_input("Logo Badge", texts["brand_badge"])
            texts["brand_title"] = st.text_input("Main Title", texts["brand_title"])
            texts["brand_subtitle"] = st.text_input("Header Subtitle", texts["brand_subtitle"])
            texts["region_pill"] = st.text_input("Top Right Pill", texts["region_pill"])
            st.divider()
            texts["tab_quote"] = st.text_input("Sheet 1 Label", texts["tab_quote"])
            texts["tab_summary"] = st.text_input("Sheet 2 Label", texts["tab_summary"])
            texts["tab_tracker"] = st.text_input("Sheet 3 Label", texts["tab_tracker"])
            texts["tab_math"] = st.text_input("Sheet 4 Label", texts["tab_math"])
            st.divider()
            texts["setup_title"] = st.text_input("Setup Heading", texts["setup_title"])
            texts["setup_hint"] = st.text_area("Setup Hint", texts["setup_hint"], height=68)
            texts["card1_title"] = st.text_input("Card 1 Title", texts["card1_title"])
            texts["card2_title"] = st.text_input("Card 2 Title", texts["card2_title"])
            texts["cta_button"] = st.text_input("Button Label", texts["cta_button"])
            texts["hero_label"] = st.text_input("Quote Card Label", texts["hero_label"])

        with tab_color:
            colors = cfg["colors"]
            colors["bg_page"] = st.color_picker("Page Background", colors["bg_page"])
            colors["bg_card"] = st.color_picker("Card Background", colors["bg_card"])
            colors["green_deep"] = st.color_picker("Primary Dark Accent", colors["green_deep"])
            colors["green_primary"] = st.color_picker("Button & Highlight Accent", colors["green_primary"])
            colors["green_soft"] = st.color_picker("Soft Highlight Fill", colors["green_soft"])
            colors["text_dark"] = st.color_picker("Main Text Color", colors["text_dark"])
            colors["text_muted"] = st.color_picker("Secondary Text Color", colors["text_muted"])

        st.divider()
        b_save, b_reset = st.columns(2)
        with b_save:
            if st.button("Save UI", type="primary", use_container_width=True):
                saved_path = save_ui_config(cfg)
                st.success(f"Saved to {saved_path}")
        with b_reset:
            if st.button("Reset UI", use_container_width=True):
                st.session_state.ui_config = copy.deepcopy(DEFAULT_UI_CONFIG)
                save_ui_config(st.session_state.ui_config)
                st.rerun()
# </editor-fold>


# <editor-fold desc="Core Backend & Mathematical Calculations">
@st.cache_resource
def load_artifacts():
    """Loads model artifacts, calibration weights, and reference datasets."""
    artifacts = {}
    base_dir = "." if os.path.exists("definitive_weights.npy") else "P.R.I.M.A.-main"

    try:
        prep_path = os.path.join(base_dir, "preprocessor.joblib")
        if os.path.exists(prep_path):
            artifacts["preprocessor"] = joblib.load(prep_path)

        cart_path = os.path.join(base_dir, "cart_model.joblib")
        if os.path.exists(cart_path):
            artifacts["cart_model"] = joblib.load(cart_path)

        ctx_path = os.path.join(base_dir, "context_data.joblib")
        if os.path.exists(ctx_path):
            artifacts["context_data"] = joblib.load(ctx_path)
        else:
            artifacts["context_data"] = {
                "valid_counties": [
                    "Fresno", "Kern", "Merced", "Stanislaus", "Madera",
                    "Colusa", "Tulare", "Glenn", "Butte", "San Joaquin", "Other",
                ],
                "valid_varieties": ["Carmel", "Nonpareil", "Monterey", "Butte", "Independence"],
                "valid_irrigation": ["Drip", "Micro-sprinkler", "Flood"],
                "base_rate": 139.05,
            }

        w_path = os.path.join(base_dir, "definitive_weights.npy")
        if os.path.exists(w_path):
            w = np.load(w_path)
            if w.shape == (6,):
                artifacts["definitive_weights"] = w
            else:
                artifacts["definitive_weights"] = np.array([0.302, 0.050, 0.112, 0.050, 0.298, 0.188])
        else:
            artifacts["definitive_weights"] = np.array([0.302, 0.050, 0.112, 0.050, 0.298, 0.188])

        train_path = os.path.join(base_dir, "training_data.csv")
        if os.path.exists(train_path):
            artifacts["training_data"] = pd.read_csv(train_path)

        if HAS_XGB:
            xgb_path = os.path.join(base_dir, "xgb_model.joblib")
            if os.path.exists(xgb_path):
                artifacts["xgb_model"] = joblib.load(xgb_path)

        if HAS_TF:
            nn_path = os.path.join(base_dir, "nn_model.keras")
            if os.path.exists(nn_path):
                artifacts["nn_model"] = keras.models.load_model(nn_path)

        artifacts["dma_tracker"] = DynamicModelAveraging(
            n_models=3,
            gamma=0.92,
            lambd=15.0,
            model_names=["CART Decision Tree", "XGBoost", "Deep Neural Net"],
            initial_mse=[0.045, 0.038, 0.041],
        )

        return artifacts

    except Exception as e:
        st.error(f"Error loading artifacts: {e}")
        return None


def calculate_mathematical_components(inputs: dict) -> dict:
    """
    Computes all 6 mathematical components strictly according to the formulations:
    1. Social Inflation (SI): SI(t) = [L(t)*CPI(t-1)] / [L(t-1)*CPI(t)] - 1
    2. Climate Risk (CR): CR(t) = alpha_1*T_anom + alpha_2*P_var + alpha_3*E_freq
    3. Carbon Credit Risk (CC): CC(t) = beta_1*Q_score + beta_2*P_vol + beta_3*D_risk
    4. Parametric Trigger (PT): PT(t) = phi(theta(t)) * 1_{theta(t) >= t0}
    5. Liquidity / Loss Ratio (LR): LR(t) = ell(X_LR)
    6. Portfolio Stability / Sentiment (PS): PS(t) = s(X_PS)
    """
    l_t = float(inputs.get("claim_severity_Lt", 15450.0))
    l_prev = float(inputs.get("claim_severity_prev", 14800.0))
    cpi_t = float(inputs.get("cpi_t", 256.2))
    cpi_prev = float(inputs.get("cpi_prev", 251.0))
    si_val = float(SocialInflationModel.calculate_si(l_t, l_prev, cpi_t, cpi_prev))

    t_anom = float(inputs.get("t_anom", 1.85))
    p_var = float(inputs.get("p_var", 1.20))
    e_freq = float(inputs.get("e_freq", 3.0))
    crm = ClimateRiskModel(alpha=np.array([0.40, 0.35, 0.25]))
    cr_val = float(crm.calculate_cr(t_anom, p_var, e_freq))

    q_score = float(inputs.get("q_score", 0.45))
    p_vol = float(inputs.get("p_vol", 0.35))
    d_risk = float(inputs.get("d_risk", 0.25))
    ccm = CarbonCreditRiskModel(beta=np.array([0.30, 0.40, 0.30]))
    cc_val = float(ccm.calculate_cc(q_score, p_vol, d_risk))

    theta = float(
        inputs.get(
            "theta_trigger",
            inputs.get("Total_Frost_Days", 5.0) + inputs.get("Total_Heat_Stress_Days", 25.0) * 0.2,
        )
    )
    t0_threshold = float(inputs.get("t0_thresh", 10.0))
    slope_a = float(inputs.get("pt_slope", 0.75))
    ptm = ParametricTriggerModel(threshold=t0_threshold, slope=slope_a, payout_mode="linear")
    pt_val = float(ptm.calculate_pt(theta))
    is_triggered = bool(theta >= t0_threshold)

    x_lr = float(inputs.get("x_lr", 0.68))
    lrm = LiquidityLossRatioModel(mode="linear", scale=1.0)
    lr_val = float(lrm.calculate_lr(x_lr))

    x_ps = float(inputs.get("x_ps", 0.72))
    psm = PortfolioStabilitySentimentModel(mode="normalized", scale=1.0)
    ps_val = float(psm.calculate_ps(x_ps))

    c_vec = np.array([si_val, cr_val, cc_val, pt_val, lr_val, ps_val])

    return {
        "SI": si_val,
        "CR": cr_val,
        "CC": cc_val,
        "PT": pt_val,
        "LR": lr_val,
        "PS": ps_val,
        "C_vec": c_vec,
        "is_triggered": is_triggered,
        "theta": theta,
        "t0": t0_threshold,
        "l_t": l_t,
        "l_prev": l_prev,
        "cpi_t": cpi_t,
        "cpi_prev": cpi_prev,
        "t_anom": t_anom,
        "p_var": p_var,
        "e_freq": e_freq,
        "q_score": q_score,
        "p_vol": p_vol,
        "d_risk": d_risk,
        "x_lr": x_lr,
        "x_ps": x_ps,
    }


def get_premium_and_scores(_artifacts, user_inputs: dict) -> dict:
    """Computes full mathematical prediction, composite dynamic risk, and DMA ensemble."""
    user_df = pd.DataFrame([user_inputs])

    df_predict = user_df.copy()
    guaranteed_yield = df_predict["APH_Yield_lbs_per_acre"].iloc[0] * df_predict["Coverage_Level_pct"].iloc[0]
    df_predict["Guaranteed_Yield_lbs_per_acre"] = guaranteed_yield
    df_predict["Dormancy_Chill"] = df_predict["Total_Chill_Day_Units"]
    df_predict["Dormancy_Frost_Risk"] = df_predict["Total_Frost_Days"] * 0.5
    df_predict["Bloom_Frost_Risk"] = df_predict["Total_Frost_Days"] * 0.5
    df_predict["Bloom_Rain_Risk"] = df_predict["Total_Precip_in"] * 0.3
    df_predict["Fruit_Growth_Heat_Risk"] = df_predict["Total_Heat_Stress_Days"] * 0.6
    df_predict["Hull_Split_Heat_Risk"] = df_predict["Total_Heat_Stress_Days"] * 0.4
    df_predict["Harvest_Rain_Risk"] = df_predict["Total_Precip_in"] * 0.2

    p_cart = 0.048
    final_input = None
    if "preprocessor" in _artifacts and "cart_model" in _artifacts:
        try:
            context = _artifacts["context_data"]
            preprocessor = _artifacts["preprocessor"]
            transformed = preprocessor.transform(df_predict)
            feat_names = preprocessor.get_feature_names_out()
            final_input = pd.DataFrame(transformed, columns=feat_names)[context["selected_features"]]
            p_cart = float(_artifacts["cart_model"].predict_proba(final_input)[:, 1][0])
        except Exception:
            p_cart = 0.048

    if "xgb_model" in _artifacts and HAS_XGB and final_input is not None:
        try:
            p_xgb = float(_artifacts["xgb_model"].predict_proba(final_input)[:, 1][0])
        except Exception:
            p_xgb = max(0.005, min(0.95, p_cart * 0.96 + 0.002))
    else:
        p_xgb = max(0.005, min(0.95, p_cart * 0.96 + 0.002))

    if "nn_model" in _artifacts and HAS_TF and final_input is not None:
        try:
            p_nn = float(_artifacts["nn_model"].predict(final_input.values, verbose=0).flatten()[0])
        except Exception:
            p_nn = max(0.005, min(0.95, p_cart * 1.04 - 0.001))
    else:
        p_nn = max(0.005, min(0.95, p_cart * 1.04 - 0.001))

    dma: DynamicModelAveraging = _artifacts["dma_tracker"]
    preds_vector = np.array([p_cart, p_xgb, p_nn])
    dma_weights = dma.compute_weights(dma.mse)
    claim_probability_dma = float(np.dot(dma_weights, preds_vector))

    math_res = calculate_mathematical_components(user_inputs)
    rho_weights = _artifacts["definitive_weights"]
    cdrs = CompositeDynamicRiskScore(rho=rho_weights)
    composite_risk_score = float(cdrs.calculate_r(math_res["C_vec"]))

    liability_per_acre = guaranteed_yield * df_predict["Price_Election_per_lb"].iloc[0]
    expected_loss = claim_probability_dma * liability_per_acre
    risk_loading_factor = 1.0 + 0.40 * (composite_risk_score / 1.5)
    dynamic_premium = expected_loss * risk_loading_factor

    county = user_df["County"].iloc[0]
    traditional_premium = 145.0
    if "training_data" in _artifacts:
        train_df = _artifacts["training_data"]
        county_rates = train_df[train_df["County"] == county]["Premium_Rate_per_acre"]
        if len(county_rates) > 0 and not pd.isna(county_rates.median()):
            traditional_premium = float(county_rates.median())
        else:
            traditional_premium = float(train_df["Premium_Rate_per_acre"].median())

    orchard_health_score = max(0.0, min(100.0, (1.0 - claim_probability_dma) * 100.0))
    model_std = float(np.std(preds_vector))
    model_confidence = max(0.0, min(1.0, 1.0 - (model_std / 0.40)))

    return {
        "dynamic_premium": dynamic_premium,
        "traditional_premium": traditional_premium,
        "claim_probability": claim_probability_dma,
        "p_cart": p_cart,
        "p_xgb": p_xgb,
        "p_nn": p_nn,
        "dma_weights": dma_weights,
        "dma_mse": dma.mse,
        "composite_risk_score": composite_risk_score,
        "rho_weights": rho_weights,
        "math_components": math_res,
        "orchard_health_score": orchard_health_score,
        "model_confidence": model_confidence,
        "liability_per_acre": liability_per_acre,
    }


def get_default_inputs(context_data: dict) -> dict:
    """Provides realistic, farmer-friendly default inputs for instant preview."""
    counties = context_data.get("valid_counties", ["Fresno", "Kern", "Merced", "Stanislaus"])
    varieties = context_data.get("valid_varieties", ["Nonpareil", "Carmel", "Monterey"])
    irrigations = context_data.get("valid_irrigation", ["Micro-sprinkler", "Drip", "Flood"])
    return {
        "County": "Fresno" if "Fresno" in counties else counties[0],
        "Almond_Variety": "Nonpareil" if "Nonpareil" in varieties else varieties[0],
        "Farmer_Experience_years": 25,
        "Tree_Age": 18,
        "Planting_Density_trees_per_acre": 120,
        "Orchard_Size_acres": 50.0,
        "Irrigation_System_Type": "Micro-sprinkler" if "Micro-sprinkler" in irrigations else irrigations[0],
        "APH_Yield_lbs_per_acre": 2800,
        "Mgmt_Practices_IPM": 1,
        "Coverage_Level_pct": 0.65,
        "Price_Election_per_lb": 2.50,
        "Total_Chill_Day_Units": 20,
        "Total_Frost_Days": 5,
        "Total_Precip_in": 15.0,
        "Total_Heat_Stress_Days": 25,
        "Avg_VPD_kPa": 0.5,
        "Pollination_Management": "Managed",
        "Policy_Unit_Structure": "Basic",
        "claim_severity_Lt": 15450.0,
        "claim_severity_prev": 14800.0,
        "cpi_t": 256.2,
        "cpi_prev": 251.0,
        "t_anom": 1.85,
        "p_var": 1.20,
        "e_freq": 3.0,
        "q_score": 0.45,
        "p_vol": 0.35,
        "d_risk": 0.25,
        "t0_thresh": 10.0,
        "theta_trigger": 10.0,
        "pt_slope": 0.75,
        "x_lr": 0.68,
        "x_ps": 0.72,
    }


def get_health_label(score: float) -> tuple:
    if score >= 85:
        return "Low Risk (Excellent)", "Well-managed orchard with favorable weather outlook."
    elif score >= 70:
        return "Moderate-Low Risk (Good)", "Solid orchard profile with manageable seasonal exposure."
    elif score >= 50:
        return "Moderate Risk (Fair)", "Some weather or market pressures are increasing your rate."
    return "High Risk (Elevated)", "Significant frost, heat, or trigger risk detected this season."
# </editor-fold>


# <editor-fold desc="Multi-Sheet UI Views">
def _render_farm_card(defaults: dict, counties: list, varieties: list, irrigations: list, title: str) -> dict:
    with st.container(border=True):
        st.markdown(f"#### {title}")
        c1, c2 = st.columns(2)
        with c1:
            county = st.selectbox(
                "County",
                counties,
                index=counties.index(defaults["County"]) if defaults["County"] in counties else 0,
            )
            almond_variety = st.selectbox(
                "Almond Variety",
                varieties,
                index=varieties.index(defaults["Almond_Variety"]) if defaults["Almond_Variety"] in varieties else 0,
            )
            orchard_size = st.number_input(
                "Orchard Size (acres)", 1.0, 5000.0, float(defaults["Orchard_Size_acres"]), step=5.0
            )
            aph_yield = st.number_input(
                "Average Yield (lbs/acre)", 500, 5000, int(defaults["APH_Yield_lbs_per_acre"]), step=100
            )
        with c2:
            irrigation = st.selectbox(
                "Irrigation Type",
                irrigations,
                index=irrigations.index(defaults["Irrigation_System_Type"])
                if defaults["Irrigation_System_Type"] in irrigations
                else 0,
            )
            tree_age = st.slider("Tree Age (years)", 4, 40, int(defaults["Tree_Age"]))
            farmer_exp = st.slider("Your Farming Experience (years)", 0, 60, int(defaults["Farmer_Experience_years"]))
            planting_density = st.slider(
                "Trees per Acre", 80, 200, int(defaults["Planting_Density_trees_per_acre"])
            )

        ipm_choice = st.radio(
            "Do you use Integrated Pest Management (IPM)?",
            ("Yes", "No"),
            index=0 if defaults["Mgmt_Practices_IPM"] == 1 else 1,
            horizontal=True,
        )
        return {
            "County": county,
            "Almond_Variety": almond_variety,
            "Orchard_Size_acres": orchard_size,
            "APH_Yield_lbs_per_acre": aph_yield,
            "Irrigation_System_Type": irrigation,
            "Tree_Age": tree_age,
            "Farmer_Experience_years": farmer_exp,
            "Planting_Density_trees_per_acre": planting_density,
            "Mgmt_Practices_IPM": 1 if ipm_choice == "Yes" else 0,
        }


def _render_weather_card(defaults: dict, title: str) -> dict:
    with st.container(border=True):
        st.markdown(f"#### {title}")
        cov1, cov2 = st.columns(2)
        with cov1:
            cov_level = (
                st.slider(
                    "Coverage Level (%)",
                    50,
                    85,
                    int(round(defaults["Coverage_Level_pct"] * 100)),
                    help="Share of your normal harvest you want protected.",
                )
                / 100.0
            )
        with cov2:
            price_election = st.slider(
                "Price Protection ($/lb)",
                1.0,
                4.0,
                float(defaults["Price_Election_per_lb"]),
                step=0.05,
                help="Guaranteed value per pound if you have a covered loss.",
            )

        st.divider()
        st.caption("Expected weather for this growing season")
        w1, w2 = st.columns(2)
        with w1:
            frost_days = st.slider("Expected Frost Days", 0, 50, int(defaults["Total_Frost_Days"]))
            heat_days = st.slider("Expected Heat Stress Days", 0, 150, int(defaults["Total_Heat_Stress_Days"]))
            chill_units = st.slider("Expected Chill Units", 0, 100, int(defaults["Total_Chill_Day_Units"]))
        with w2:
            precip = st.slider("Expected Rainfall (inches)", 0.0, 50.0, float(defaults["Total_Precip_in"]), step=0.5)
            vpd = st.slider("Air Dryness (Avg. VPD, kPa)", 0.1, 2.0, float(defaults["Avg_VPD_kPa"]), step=0.05)

        return {
            "Coverage_Level_pct": cov_level,
            "Price_Election_per_lb": price_election,
            "Total_Frost_Days": frost_days,
            "Total_Heat_Stress_Days": heat_days,
            "Total_Chill_Day_Units": chill_units,
            "Total_Precip_in": precip,
            "Avg_VPD_kPa": vpd,
        }


def render_sheet_quote_setup(artifacts: dict, ui_cfg: dict):
    """Sheet 1: Minimal, friendly farm & coverage intake form."""
    defaults = st.session_state.inputs
    ctx = artifacts["context_data"]
    texts = ui_cfg["texts"]
    form_layout = ui_cfg["layout"]["quote_form_layout"]

    counties = ctx.get("valid_counties", ["Fresno", "Kern", "Merced", "Stanislaus"])
    varieties = ctx.get("valid_varieties", ["Nonpareil", "Carmel", "Monterey"])
    irrigations = ctx.get("valid_irrigation", ["Micro-sprinkler", "Drip", "Flood"])

    st.markdown(f'<div class="section-title">{html.escape(texts["setup_title"])}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="section-hint">{html.escape(texts["setup_hint"])}</div>', unsafe_allow_html=True)

    if form_layout == "1 Column (Stacked)":
        farm_vals = _render_farm_card(defaults, counties, varieties, irrigations, texts["card1_title"])
        weather_vals = _render_weather_card(defaults, texts["card2_title"])
    elif form_layout == "2 Columns (Reversed)":
        col_left, col_right = st.columns(2, gap="large")
        with col_left:
            weather_vals = _render_weather_card(defaults, texts["card2_title"])
        with col_right:
            farm_vals = _render_farm_card(defaults, counties, varieties, irrigations, texts["card1_title"])
    else:
        col_left, col_right = st.columns(2, gap="large")
        with col_left:
            farm_vals = _render_farm_card(defaults, counties, varieties, irrigations, texts["card1_title"])
        with col_right:
            weather_vals = _render_weather_card(defaults, texts["card2_title"])

    with st.expander("Advanced Market, Climate & Parametric Settings (Optional)"):
        st.caption(
            "Pre-filled with regional benchmarks. Adjust these only if you want to customize "
            "claim inflation, carbon risk, or parametric trigger thresholds."
        )
        a1, a2, a3 = st.columns(3)
        with a1:
            claim_sev_t = st.number_input("Avg. Claim Size This Year ($)", 5000.0, 50000.0, float(defaults["claim_severity_Lt"]), step=500.0)
            claim_sev_prev = st.number_input("Avg. Claim Size Last Year ($)", 5000.0, 50000.0, float(defaults["claim_severity_prev"]), step=500.0)
            cpi_t = st.number_input("Current Price Index (CPI)", 150.0, 350.0, float(defaults["cpi_t"]), step=0.5)
            cpi_prev = st.number_input("Prior Price Index (CPI)", 150.0, 350.0, float(defaults["cpi_prev"]), step=0.5)
        with a2:
            t_anom = st.slider("Temperature Anomaly (°C)", -2.0, 5.0, float(defaults["t_anom"]), step=0.05)
            p_var = st.slider("Rainfall Variability", 0.0, 4.0, float(defaults["p_var"]), step=0.1)
            e_freq = st.slider("Extreme Weather Events", 0, 15, int(defaults["e_freq"]))
            q_score = st.slider("Carbon Quality Risk", 0.0, 1.0, float(defaults["q_score"]), step=0.05)
            p_vol = st.slider("Carbon Price Volatility", 0.0, 1.0, float(defaults["p_vol"]), step=0.05)
            d_risk = st.slider("Carbon Delivery Risk", 0.0, 1.0, float(defaults["d_risk"]), step=0.05)
        with a3:
            t0_thresh = st.slider("Parametric Trigger Threshold", 5.0, 25.0, float(defaults["t0_thresh"]), step=0.5)
            theta_trigger = st.slider("Observed Trigger Index", 0.0, 30.0, float(defaults["theta_trigger"]), step=0.5)
            pt_slope = st.slider("Trigger Payout Multiplier", 0.1, 2.0, float(defaults["pt_slope"]), step=0.05)
            x_lr = st.slider("Regional Loss Ratio", 0.1, 1.5, float(defaults["x_lr"]), step=0.02)
            x_ps = st.slider("Policy Stability Index", 0.1, 1.0, float(defaults["x_ps"]), step=0.02)

    new_inputs = {
        **farm_vals,
        **weather_vals,
        "Pollination_Management": "Managed",
        "Policy_Unit_Structure": "Basic",
        "claim_severity_Lt": claim_sev_t,
        "claim_severity_prev": claim_sev_prev,
        "cpi_t": cpi_t,
        "cpi_prev": cpi_prev,
        "t_anom": t_anom,
        "p_var": p_var,
        "e_freq": e_freq,
        "q_score": q_score,
        "p_vol": p_vol,
        "d_risk": d_risk,
        "t0_thresh": t0_thresh,
        "theta_trigger": theta_trigger,
        "pt_slope": pt_slope,
        "x_lr": x_lr,
        "x_ps": x_ps,
    }

    st.write("")
    btn_col, preview_col = st.columns([1, 2])
    with btn_col:
        update_clicked = st.button(texts["cta_button"], type="primary", use_container_width=True)

    if update_clicked:
        st.session_state.inputs = new_inputs
        st.session_state.results = get_premium_and_scores(artifacts, new_inputs)

    res = st.session_state.results
    acres = st.session_state.inputs["Orchard_Size_acres"]
    with preview_col:
        st.markdown(
            f'<div class="savings-banner" style="margin:0;">'
            f'Estimated Rate: <strong>${res["dynamic_premium"]:.2f}/acre</strong> '
            f'(${res["dynamic_premium"] * acres:,.0f} total for {acres:.0f} acres) &bull; '
            f'Open <strong>{html.escape(texts["tab_summary"])}</strong> above to view full details.'
            f"</div>",
            unsafe_allow_html=True,
        )


def _render_hero_quote_card(res: dict, inp: dict, acres: float, hero_label: str):
    dyn_per_acre = res["dynamic_premium"]
    st.markdown(
        f"""
        <div class="quote-hero">
            <div class="quote-hero-label">{html.escape(hero_label)}</div>
            <div class="quote-hero-price">${dyn_per_acre:.2f} <span style="font-size:1.1rem;font-weight:500;">/ acre</span></div>
            <div class="quote-hero-sub">
                Total Season Premium for {acres:.0f} acres: <strong>${dyn_per_acre * acres:,.2f}</strong> &bull;
                {html.escape(str(inp['County']))} County ({html.escape(str(inp['Almond_Variety']))})
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_benchmark_card(res: dict, acres: float):
    dyn_per_acre = res["dynamic_premium"]
    trad_per_acre = res["traditional_premium"]
    diff_per_acre = trad_per_acre - dyn_per_acre
    pct_saved = (diff_per_acre / trad_per_acre * 100.0) if trad_per_acre > 0 else 0.0
    with st.container(border=True):
        st.markdown("#### Compared to County Flat Rate")
        b1, b2 = st.columns(2)
        b1.metric("County Standard Rate", f"${trad_per_acre:.2f}/ac")
        b2.metric(
            "Your Savings" if diff_per_acre >= 0 else "Rate Difference",
            f"${abs(diff_per_acre):.2f}/ac",
            f"{pct_saved:+.1f}% vs. county" if diff_per_acre >= 0 else f"{-pct_saved:+.1f}% higher",
        )
        st.caption(f"Traditional flat rate total for {acres:.0f} acres: ${trad_per_acre * acres:,.2f}")


def render_sheet_quote_summary(ui_cfg: dict):
    """Sheet 2: Minimal, clear quote overview for the farmer."""
    res = st.session_state.results
    inp = st.session_state.inputs
    texts = ui_cfg["texts"]
    summary_layout = ui_cfg["layout"]["quote_summary_layout"]
    acres = float(inp["Orchard_Size_acres"])

    dyn_per_acre = res["dynamic_premium"]
    trad_per_acre = res["traditional_premium"]
    diff_per_acre = trad_per_acre - dyn_per_acre
    pct_saved = (diff_per_acre / trad_per_acre * 100.0) if trad_per_acre > 0 else 0.0

    if summary_layout == "Hero Full-Width Top":
        _render_hero_quote_card(res, inp, acres, texts["hero_label"])
        _render_benchmark_card(res, acres)
    elif summary_layout == "Benchmark Left / Hero Right":
        bench_col, hero_col = st.columns([1, 1.3], gap="large")
        with bench_col:
            _render_benchmark_card(res, acres)
        with hero_col:
            _render_hero_quote_card(res, inp, acres, texts["hero_label"])
    else:
        hero_col, bench_col = st.columns([1.3, 1], gap="large")
        with hero_col:
            _render_hero_quote_card(res, inp, acres, texts["hero_label"])
        with bench_col:
            _render_benchmark_card(res, acres)

    if diff_per_acre > 0.05:
        st.markdown(
            f'<div class="savings-banner">'
            f'Good news — your orchard practices and weather outlook qualify you for '
            f'<strong>${diff_per_acre * acres:,.2f} in savings</strong> ({pct_saved:.1f}% lower) '
            f'compared to the standard {html.escape(str(inp["County"]))} County rate.'
            f"</div>",
            unsafe_allow_html=True,
        )
    elif diff_per_acre < -0.05:
        st.markdown(
            f'<div class="warning-banner">'
            f'Your quote is <strong>${-diff_per_acre:.2f}/acre above</strong> the county flat rate '
            f'due to elevated weather or trigger risk in your current forecast.'
            f"</div>",
            unsafe_allow_html=True,
        )

    c_cov, c_health = st.columns(2, gap="large")
    with c_cov:
        with st.container(border=True):
            st.markdown("#### Your Protection Summary")
            liability_ac = res["liability_per_acre"]
            total_liability = liability_ac * acres
            breakeven_lbs = dyn_per_acre / inp["Price_Election_per_lb"] if inp["Price_Election_per_lb"] > 0 else 0.0
            roi = liability_ac / dyn_per_acre if dyn_per_acre > 0 else 0.0

            m1, m2 = st.columns(2)
            m1.metric("Total Farm Coverage", f"${total_liability:,.0f}", f"${liability_ac:,.0f} / acre")
            m2.metric("Policy Value Ratio", f"${roi:.1f}x", "Coverage per $1 spent")
            st.caption(
                f"Your policy begins paying back its own cost if yield drops by more than "
                f"**{breakeven_lbs:.1f} lbs/acre** (out of your {inp['APH_Yield_lbs_per_acre']:,} lbs/acre average)."
            )

    with c_health:
        with st.container(border=True):
            st.markdown("#### Orchard Health & Claim Outlook")
            health_score = res["orchard_health_score"]
            health_title, health_desc = get_health_label(health_score)
            h1, h2 = st.columns(2)
            h1.metric("Orchard Health Score", f"{health_score:.0f} / 100")
            h2.metric("Estimated Claim Chance", f"{res['claim_probability']:.1%}")
            st.progress(min(100, max(0, int(round(health_score)))))
            st.caption(f"**{health_title}:** {health_desc}")

    with st.container(border=True):
        st.markdown("#### What Shaped Your Rate?")
        mc = res["math_components"]
        f1, f2, f3 = st.columns(3)
        with f1:
            st.markdown("**Orchard Management**")
            st.write(
                f"• {inp['Farmer_Experience_years']} yrs experience, {inp['Tree_Age']}-yr trees\n\n"
                f"• {inp['Irrigation_System_Type']} irrigation & "
                f"{'IPM active' if inp['Mgmt_Practices_IPM'] else 'No IPM'}"
            )
        with f2:
            st.markdown("**Weather & Trigger Risk**")
            trigger_status = "Triggered" if mc["is_triggered"] else "Within safe range"
            st.write(
                f"• {inp['Total_Frost_Days']} frost days, {inp['Total_Heat_Stress_Days']} heat days\n\n"
                f"• Parametric trigger: **{trigger_status}**"
            )
        with f3:
            st.markdown("**Market & Claims Trends**")
            si_pct = mc["SI"] * 100
            st.write(
                f"• Claims inflation vs CPI: **{si_pct:+.1f}%**\n\n"
                f"• Regional loss ratio: **{mc['LR']:.2f}**"
            )


def render_sheet_season_tracker(artifacts: dict, ui_cfg: dict):
    """Sheet 3: Interactive intra-seasonal weather & premium check-in."""
    res = st.session_state.results
    inp = st.session_state.inputs
    texts = ui_cfg["texts"]

    st.markdown(f'<div class="section-title">{html.escape(texts["tracker_title"])}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="section-hint">{html.escape(texts["tracker_hint"])}</div>', unsafe_allow_html=True)

    stages = [
        ("1. Dormancy", "Jan – Feb", "Actual Chill Units", 0, 100, int(inp["Total_Chill_Day_Units"])),
        ("2. Bloom", "Mid-March", "Frost Days So Far", 0, 50, int(inp["Total_Frost_Days"])),
        ("3. Hull Split", "Summer", "Heat Stress Days", 0, 150, int(inp["Total_Heat_Stress_Days"])),
        ("4. Harvest", "October", "Total Rain (inches)", 0.0, 50.0, float(inp["Total_Precip_in"])),
    ]

    adj_inputs = inp.copy()
    prev_premium = res["dynamic_premium"]
    cols = st.columns(4, gap="medium")

    for idx, (title, months, label, min_v, max_v, val) in enumerate(stages):
        with cols[idx]:
            with st.container(border=True):
                st.markdown(f"**{title}**")
                st.caption(months)
                if isinstance(val, float):
                    new_val = st.slider(label, float(min_v), float(max_v), val, step=0.5, key=f"season_s_{idx}")
                else:
                    new_val = st.slider(label, int(min_v), int(max_v), val, key=f"season_s_{idx}")

                if idx == 0:
                    adj_inputs["Total_Chill_Day_Units"] = new_val
                elif idx == 1:
                    adj_inputs["Total_Frost_Days"] = new_val
                    adj_inputs["theta_trigger"] = new_val + adj_inputs["Total_Heat_Stress_Days"] * 0.2
                elif idx == 2:
                    adj_inputs["Total_Heat_Stress_Days"] = new_val
                    adj_inputs["theta_trigger"] = adj_inputs["Total_Frost_Days"] + new_val * 0.2
                elif idx == 3:
                    adj_inputs["Total_Precip_in"] = new_val

                stage_res = get_premium_and_scores(artifacts, adj_inputs)
                stage_p = stage_res["dynamic_premium"]
                delta = stage_p - prev_premium
                st.metric("Updated Rate", f"${stage_p:.2f}/ac", f"{delta:+.2f}", delta_color="inverse")
                prev_premium = stage_p

    final_p = prev_premium
    initial_p = res["dynamic_premium"]
    total_change = final_p - initial_p
    acres = float(inp["Orchard_Size_acres"])

    with st.container(border=True):
        s1, s2, s3 = st.columns(3)
        s1.metric("Initial Forecast Quote", f"${initial_p:.2f}/ac", f"${initial_p * acres:,.0f} total")
        s2.metric("Season-Adjusted Quote", f"${final_p:.2f}/ac", f"${final_p * acres:,.0f} total")
        s3.metric(
            "Net Season Change",
            f"${total_change:+.2f}/ac",
            f"${total_change * acres:+,.0f} total farm",
            delta_color="inverse",
        )

        if abs(total_change) < 0.05:
            st.info("Weather matches your initial forecast — your seasonal premium remains steady.")
        elif total_change < 0:
            st.success(f"Milder-than-expected weather lowered your premium by ${-total_change:.2f}/acre (${-total_change * acres:,.2f} saved).")
        else:
            st.warning(f"Harsher weather conditions increased your adjusted premium by ${total_change:.2f}/acre to cover added risk.")


def render_sheet_math_transparency(ui_cfg: dict):
    """Sheet 4: Transparent actuarial & mathematical formulation details."""
    res = st.session_state.results
    mc = res["math_components"]
    rho = res["rho_weights"]
    texts = ui_cfg["texts"]

    st.markdown(f'<div class="section-title">{html.escape(texts["math_title"])}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="section-hint">{html.escape(texts["math_hint"])}</div>', unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("#### 1. 6-Factor Risk Vector $C(t)$ & Composite Score $R(t) = \\rho^T C(t)$")
        st.metric("Composite Dynamic Risk Score R(t)", f"{res['composite_risk_score']:.4f}")

        comp_df = pd.DataFrame(
            {
                "Component": [
                    "SI(t) — Social Inflation",
                    "CR(t) — Climate Risk",
                    "CC(t) — Carbon Credit Risk",
                    "PT(t) — Parametric Trigger",
                    "LR(t) — Liquidity / Loss Ratio",
                    "PS(t) — Portfolio Stability",
                ],
                "Formula": [
                    "[L(t)·CPI(t-1)] / [L(t-1)·CPI(t)] - 1",
                    "α₁·T_anom + α₂·P_var + α₃·E_freq",
                    "β₁·Q_score + β₂·P_vol + β₃·D_risk",
                    "φ(θ(t)) · 1_{θ(t) ≥ t₀}",
                    "ℓ(X_LR(t))",
                    "s(X_PS(t))",
                ],
                "Value C_i(t)": [
                    round(mc["SI"], 4),
                    round(mc["CR"], 4),
                    round(mc["CC"], 4),
                    round(mc["PT"], 4),
                    round(mc["LR"], 4),
                    round(mc["PS"], 4),
                ],
                "NSGA-II Weight ρ_i": [round(float(w), 4) for w in rho],
                "Weighted Contribution": [round(float(w * v), 4) for w, v in zip(rho, mc["C_vec"])],
            }
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

    with st.container(border=True):
        st.markdown("#### 2. Dynamic Model Averaging (DMA) Ensemble")
        st.caption(
            "Models are weighted via inverse-error softmax over exponentially-weighted MSE: "
            "w_m(t) ∝ exp(-λ · (MSE_m(t) - min_j MSE_j(t)))."
        )
        dma_df = pd.DataFrame(
            {
                "Predictive Model": ["CART Decision Tree", "XGBoost", "Neural Network"],
                "Predicted Claim Prob. p^(m)(t)": [
                    f"{res['p_cart']:.2%}",
                    f"{res['p_xgb']:.2%}",
                    f"{res['p_nn']:.2%}",
                ],
                "EW-MSE": [round(float(m), 4) for m in res["dma_mse"]],
                "DMA Weight w_m(t)": [f"{w:.2%}" for w in res["dma_weights"]],
            }
        )
        st.dataframe(dma_df, use_container_width=True, hide_index=True)
        st.markdown(f"**Final DMA Ensemble Claim Probability $\\hat{{p}}(t)$:** `{res['claim_probability']:.2%}`")
# </editor-fold>


# --- Main Application ---
def main():
    if "ui_config" not in st.session_state:
        st.session_state.ui_config = load_ui_config()

    render_ui_editor_sidebar()
    ui_cfg = st.session_state.ui_config

    load_farmer_theme_css(ui_cfg)
    display_header(ui_cfg)

    artifacts = load_artifacts()
    if artifacts is None:
        st.stop()

    if "inputs" not in st.session_state:
        st.session_state.inputs = get_default_inputs(artifacts["context_data"])
    if "results" not in st.session_state:
        st.session_state.results = get_premium_and_scores(artifacts, st.session_state.inputs)

    texts = ui_cfg["texts"]
    layout = ui_cfg["layout"]

    tab_defs = [
        ("quote", texts["tab_quote"]),
        ("summary", texts["tab_summary"]),
    ]
    if layout.get("show_tracker_tab", True):
        tab_defs.append(("tracker", texts["tab_tracker"]))
    if layout.get("show_math_tab", True):
        tab_defs.append(("math", texts["tab_math"]))

    tabs = st.tabs([label for _, label in tab_defs])
    for (key, _), tab_obj in zip(tab_defs, tabs):
        with tab_obj:
            if key == "quote":
                render_sheet_quote_setup(artifacts, ui_cfg)
            elif key == "summary":
                render_sheet_quote_summary(ui_cfg)
            elif key == "tracker":
                render_sheet_season_tracker(artifacts, ui_cfg)
            elif key == "math":
                render_sheet_math_transparency(ui_cfg)


if __name__ == "__main__":
    main()
