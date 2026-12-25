"""Centralized FinTech SaaS design system for Finance Impact Analyzer (Phase 6.2).

Fixes every Streamlit 1.69 + BaseWeb opposite-theme bleed case:
- Selectbox & Multiselect closed control, inner containers, arrow SVG, tags,
  and open dropdown popover menu explicitly match the active Light or Dark theme.
- Alerts (st.info / st.warning / st.error / st.success), empty-state cards,
  expanders (header + body), tooltips, chat input, file uploader, metrics,
  buttons (primary, secondary, download, disabled), and sidebar elements are
  all explicitly themed with WCAG-conscious contrast.

Contains ZERO business logic, model inference, or external dependencies.
"""

from __future__ import annotations

import html
from typing import Any

# ---------------------------------------------------------------------------
# DESIGN TOKENS
# ---------------------------------------------------------------------------

DARK_TOKENS: dict[str, str] = {
    "bg": "#080E1B",
    "sidebar_bg": "#0C1527",
    "surface": "#101B30",
    "surface_alt": "#15233D",
    "surface_hover": "#1B2D4E",
    "input_bg": "#0B1528",
    "input_border": "#2E4366",
    "input_focus": "#3B82F6",
    "input_focus_ring": "rgba(59, 130, 246, 0.28)",
    "placeholder": "#8FA3BF",
    "border": "#1F314F",
    "border_strong": "#334A70",
    "text": "#F1F5F9",
    "text_secondary": "#CBD5E1",
    "text_muted": "#94A3B8",
    "accent": "#2563EB",
    "accent_bright": "#60A5FA",
    "accent_hover": "#1D4ED8",
    "accent_soft": "rgba(59, 130, 246, 0.18)",
    "accent_border": "rgba(96, 165, 250, 0.45)",
    "emerald": "#10B981",
    "pos": "#10B981",
    "pos_text": "#34D399",
    "pos_soft": "rgba(16, 185, 129, 0.16)",
    "pos_border": "rgba(52, 211, 153, 0.42)",
    "neg": "#EF4444",
    "neg_text": "#FCA5A5",
    "neg_soft": "rgba(239, 68, 68, 0.16)",
    "neg_border": "rgba(248, 113, 113, 0.42)",
    "warn": "#F59E0B",
    "warn_text": "#FCD34D",
    "warn_soft": "rgba(245, 158, 11, 0.16)",
    "warn_border": "rgba(251, 191, 36, 0.42)",
    "info": "#38BDF8",
    "info_text": "#7DD3FC",
    "info_soft": "rgba(56, 189, 248, 0.15)",
    "info_border": "rgba(125, 211, 252, 0.42)",
    "med": "#8B5CF6",
    "med_text": "#DDD6FE",
    "med_soft": "rgba(139, 92, 246, 0.18)",
    "med_border": "rgba(196, 181, 253, 0.42)",
    "alert_info_bg": "#11223D",
    "alert_info_border": "#2B4C7E",
    "alert_info_text": "#E2E8F0",
    "alert_info_icon": "#60A5FA",
    "empty_bg": "#12203A",
    "empty_border": "#263B5E",
    "empty_text": "#CBD5E1",
    "tooltip_bg": "#182844",
    "tooltip_text": "#F1F5F9",
    "disabled_bg": "#0F1A2E",
    "disabled_text": "#64748B",
    "track": "#1E2F4B",
    "code_bg": "#162440",
    "code_text": "#93C5FD",
    "shadow": "0 8px 24px rgba(0, 0, 0, 0.40)",
    "shadow_sm": "0 2px 6px rgba(0, 0, 0, 0.25)",
    "grid": "#1B2C48",
    "plotly_template": "plotly_dark",
    "paper_bg": "#101B30",
    "plot_bg": "#0B1528",
    "user_msg_bg": "#162848",
    "ai_msg_bg": "#0E182B",
    "link": "#60A5FA",
    "color_scheme": "dark",
}

LIGHT_TOKENS: dict[str, str] = {
    "bg": "#F4F6FA",
    "sidebar_bg": "#FFFFFF",
    "surface": "#FFFFFF",
    "surface_alt": "#F8FAFC",
    "surface_hover": "#EEF2F7",
    "input_bg": "#FFFFFF",
    "input_border": "#B8C4D4",
    "input_focus": "#1D4ED8",
    "input_focus_ring": "rgba(29, 78, 216, 0.16)",
    "placeholder": "#5A6B82",
    "border": "#D8E0EB",
    "border_strong": "#BCC7D8",
    "text": "#0F172A",
    "text_secondary": "#334155",
    "text_muted": "#475569",
    "accent": "#1D4ED8",
    "accent_bright": "#1D4ED8",
    "accent_hover": "#1E40AF",
    "accent_soft": "#EFF6FF",
    "accent_border": "#93C5FD",
    "emerald": "#059669",
    "pos": "#059669",
    "pos_text": "#065F46",
    "pos_soft": "#ECFDF5",
    "pos_border": "#6EE7B7",
    "neg": "#DC2626",
    "neg_text": "#991B1B",
    "neg_soft": "#FEF2F2",
    "neg_border": "#FCA5A5",
    "warn": "#D97706",
    "warn_text": "#92400E",
    "warn_soft": "#FFFBEB",
    "warn_border": "#FCD34D",
    "info": "#0284C7",
    "info_text": "#075985",
    "info_soft": "#F0F9FF",
    "info_border": "#7DD3FC",
    "med": "#7C3AED",
    "med_text": "#5B21B6",
    "med_soft": "#F5F3FF",
    "med_border": "#C4B5FD",
    "alert_info_bg": "#F0F6FF",
    "alert_info_border": "#BFDBFE",
    "alert_info_text": "#1E293B",
    "alert_info_icon": "#1D4ED8",
    "empty_bg": "#F8FAFC",
    "empty_border": "#D0DAE7",
    "empty_text": "#334155",
    "tooltip_bg": "#0F172A",
    "tooltip_text": "#F8FAFC",
    "disabled_bg": "#F1F5F9",
    "disabled_text": "#64748B",
    "track": "#E2E8F0",
    "code_bg": "#EFF3F8",
    "code_text": "#1E3A8A",
    "shadow": "0 8px 24px rgba(15, 23, 42, 0.08)",
    "shadow_sm": "0 1px 3px rgba(15, 23, 42, 0.05)",
    "grid": "#E2E8F0",
    "plotly_template": "plotly_white",
    "paper_bg": "#FFFFFF",
    "plot_bg": "#FAFCFF",
    "user_msg_bg": "#EFF6FF",
    "ai_msg_bg": "#FFFFFF",
    "link": "#1D4ED8",
    "color_scheme": "light",
}


def get_tokens(theme: str) -> dict[str, str]:
    """Return active theme design tokens."""
    return DARK_TOKENS if theme == "dark" else LIGHT_TOKENS


def build_theme_css(theme: str) -> str:
    """Generate strict, high-contrast FinTech SaaS CSS with zero opposite-theme bleed."""
    t = get_tokens(theme)
    return f"""
    <style>
        /* ---- Global Theme & Typography ---- */
        :root {{
            color-scheme: {t['color_scheme']};
        }}
        html, body, .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"],
        section.main {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background-color: {t['bg']} !important;
            color: {t['text']} !important;
            overflow-x: hidden;
        }}
        [data-testid="stHeader"],
        [data-testid="stToolbar"] {{
            background-color: {t['bg']} !important;
        }}
        [data-testid="stHeader"] button,
        [data-testid="stHeader"] svg {{
            color: {t['text_secondary']} !important;
            fill: {t['text_secondary']} !important;
        }}
        .block-container {{
            padding-top: 1.35rem;
            padding-bottom: 2.5rem;
            max-width: 1360px;
        }}
        .stApp p,
        .stApp li,
        .stApp label,
        .stApp h1,
        .stApp h2,
        .stApp h3,
        .stApp h4,
        .stApp h5,
        .stApp strong,
        .stApp em {{
            color: {t['text']};
        }}
        .stApp [data-testid="stCaptionContainer"],
        .stApp [data-testid="stCaptionContainer"] p,
        .stApp [data-testid="stCaptionContainer"] span,
        .stApp small {{
            color: {t['text_muted']} !important;
            font-size: 0.81rem !important;
            line-height: 1.45;
        }}
        .stApp code {{
            background: {t['code_bg']} !important;
            color: {t['code_text']} !important;
            padding: 0.12rem 0.38rem;
            border-radius: 5px;
            font-size: 0.84em;
        }}
        hr {{
            border: none !important;
            border-top: 1px solid {t['border']} !important;
            margin: 1rem 0 !important;
        }}

        /* ---- Sidebar (Crisp Contrast & Spacing) ---- */
        [data-testid="stSidebar"],
        [data-testid="stSidebar"] > div:first-child,
        [data-testid="stSidebarContent"] {{
            background-color: {t['sidebar_bg']} !important;
            color: {t['text']} !important;
        }}
        [data-testid="stSidebar"] {{
            border-right: 1px solid {t['border']} !important;
        }}
        [data-testid="stSidebarContent"] {{
            padding-top: 1.25rem !important;
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }}
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] li,
        [data-testid="stSidebar"] strong,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] summary,
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] h4 {{
            color: {t['text']} !important;
        }}
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{
            color: {t['text_muted']} !important;
        }}
        [data-testid="stSidebar"] svg {{
            color: {t['text_secondary']} !important;
            fill: {t['text_secondary']} !important;
        }}
        [data-testid="stSidebar"] [data-testid="stTooltipIcon"] svg,
        [data-testid="stSidebar"] .stTooltipHoverTarget svg.icon {{
            fill: none !important;
            stroke: {t['text_muted']} !important;
        }}
        [data-testid="stSidebar"] [data-testid="stExpander"],
        [data-testid="stSidebar"] [data-testid="stExpander"] details,
        [data-testid="stSidebar"] [data-testid="stExpander"] summary,
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] {{
            background-color: {t['surface_alt']} !important;
            border-color: {t['border']} !important;
            color: {t['text']} !important;
        }}
        [data-testid="stSidebar"] [data-testid="stExpander"] summary:hover {{
            background-color: {t['surface_hover']} !important;
        }}
        [data-testid="stSidebar"] [data-testid="stExpander"] {{
            border: 1px solid {t['border']} !important;
            border-radius: 10px !important;
            overflow: hidden !important;
        }}
        [data-testid="stSidebar"] .fia-history-card {{
            background-color: {t['surface']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 10px !important;
            padding: 0.72rem 0.82rem !important;
            margin-bottom: 0.52rem !important;
            box-shadow: {t['shadow_sm']};
        }}
        [data-testid="stSidebar"] .fia-history-card.is-pos {{
            border-left: 3px solid {t['pos']} !important;
        }}
        [data-testid="stSidebar"] .fia-history-card.is-neg {{
            border-left: 3px solid {t['neg']} !important;
        }}
        [data-testid="stSidebar"] .fia-history-card.is-neu {{
            border-left: 3px solid {t['warn']} !important;
        }}
        [data-testid="stSidebar"] .fia-history-head {{
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            gap: 0.4rem;
            margin-bottom: 0.16rem;
        }}
        [data-testid="stSidebar"] .fia-history-company {{
            font-size: 0.88rem;
            font-weight: 700;
            color: {t['text']} !important;
            line-height: 1.25;
        }}
        [data-testid="stSidebar"] .fia-history-ticker {{
            font-size: 0.73rem;
            font-weight: 700;
            color: {t['accent_bright']} !important;
            background: {t['accent_soft']};
            border: 1px solid {t['accent_border']};
            padding: 0.06rem 0.4rem;
            border-radius: 5px;
            white-space: nowrap;
        }}
        [data-testid="stSidebar"] .fia-history-time {{
            font-size: 0.72rem;
            color: {t['text_muted']} !important;
            font-variant-numeric: tabular-nums;
            margin-bottom: 0.42rem;
        }}
        [data-testid="stSidebar"] .fia-history-badges {{
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.3rem;
            margin-bottom: 0.38rem;
        }}
        [data-testid="stSidebar"] .sent-badge {{
            margin-right: 0 !important;
            margin-bottom: 0 !important;
            padding: 0.14rem 0.5rem !important;
            font-size: 0.7rem !important;
        }}
        [data-testid="stSidebar"] .sent-pos {{
            background: {t['pos_soft']} !important;
            color: {t['pos_text']} !important;
            border: 1px solid {t['pos_border']} !important;
        }}
        [data-testid="stSidebar"] .sent-neu {{
            background: {t['warn_soft']} !important;
            color: {t['warn_text']} !important;
            border: 1px solid {t['warn_border']} !important;
        }}
        [data-testid="stSidebar"] .sent-neg {{
            background: {t['neg_soft']} !important;
            color: {t['neg_text']} !important;
            border: 1px solid {t['neg_border']} !important;
        }}
        [data-testid="stSidebar"] .sent-na {{
            background: {t['surface_alt']} !important;
            color: {t['text_secondary']} !important;
            border: 1px solid {t['border']} !important;
        }}
        [data-testid="stSidebar"] .fia-history-chip {{
            display: inline-block;
            padding: 0.12rem 0.45rem;
            border-radius: 5px;
            font-size: 0.71rem;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
            background: {t['surface_alt']} !important;
            color: {t['text_secondary']} !important;
            border: 1px solid {t['border']} !important;
        }}
        [data-testid="stSidebar"] .fia-history-headline {{
            font-size: 0.78rem;
            line-height: 1.38;
            color: {t['text_secondary']} !important;
        }}
        [data-testid="stSidebar"] hr {{
            margin: 0.9rem 0 !important;
        }}

        /* ---- Bespoke Empty-State Card (Always Theme-Matched!) ---- */
        .fia-empty-state {{
            background-color: {t['empty_bg']};
            border: 1px dashed {t['empty_border']};
            border-radius: 10px;
            padding: 0.9rem 1rem;
            color: {t['empty_text']};
            font-size: 0.85rem;
            line-height: 1.48;
            margin: 0.35rem 0 0.5rem 0;
        }}
        .fia-empty-state strong {{
            display: block;
            color: {t['text']};
            font-size: 0.86rem;
            margin-bottom: 0.2rem;
        }}

        /* ---- Alerts (st.info / st.warning / st.error / st.success) ---- */
        /* Explicit Light/Dark colors using Streamlit 1.69 stAlertContent* testids */
        [data-testid="stAlert"],
        [data-testid="stAlertContainer"],
        [data-testid="stNotification"],
        [data-baseweb="notification"] {{
            background-color: {t['alert_info_bg']} !important;
            border: 1px solid {t['alert_info_border']} !important;
            border-radius: 10px !important;
            color: {t['alert_info_text']} !important;
        }}
        [data-testid="stAlert"] > div:not([data-testid="stAlertContainer"]),
        [data-testid="stAlertContainer"] > div,
        [data-testid="stAlertContent"],
        [data-testid="stAlertTitle"] {{
            background-color: transparent !important;
            border: none !important;
            color: inherit !important;
        }}
        [data-testid="stAlert"] p,
        [data-testid="stAlert"] span,
        [data-testid="stAlert"] strong,
        [data-testid="stAlertContainer"] p,
        [data-testid="stAlertContainer"] span,
        [data-testid="stAlertContainer"] strong,
        [data-baseweb="notification"] p {{
            color: {t['alert_info_text']} !important;
            background-color: transparent !important;
        }}
        [data-testid="stAlert"] svg,
        [data-testid="stAlertDynamicIcon"] svg,
        [data-baseweb="notification"] svg {{
            color: {t['alert_info_icon']} !important;
            fill: {t['alert_info_icon']} !important;
        }}
        /* Semantic alert kinds (Streamlit 1.69 + legacy BaseWeb) */
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]),
        [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) [data-testid="stAlertContainer"],
        div.stSuccess > div {{
            background-color: {t['pos_soft']} !important;
            border-color: {t['pos_border']} !important;
            color: {t['pos_text']} !important;
        }}
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) svg {{
            color: {t['pos']} !important;
            fill: {t['pos']} !important;
        }}
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]),
        [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) [data-testid="stAlertContainer"],
        div.stWarning > div {{
            background-color: {t['warn_soft']} !important;
            border-color: {t['warn_border']} !important;
            color: {t['warn_text']} !important;
        }}
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) svg {{
            color: {t['warn']} !important;
            fill: {t['warn']} !important;
        }}
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]),
        [data-testid="stAlert"]:has([data-testid="stAlertContentError"]) [data-testid="stAlertContainer"],
        div.stError > div {{
            background-color: {t['neg_soft']} !important;
            border-color: {t['neg_border']} !important;
            color: {t['neg_text']} !important;
        }}
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) svg {{
            color: {t['neg']} !important;
            fill: {t['neg']} !important;
        }}
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]),
        [data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) [data-testid="stAlertContainer"],
        div.stInfo > div {{
            background-color: {t['alert_info_bg']} !important;
            border-color: {t['alert_info_border']} !important;
            color: {t['alert_info_text']} !important;
        }}
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) p,
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) span,
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) strong {{
            color: {t['pos_text']} !important;
        }}
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) p,
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) span,
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) strong {{
            color: {t['warn_text']} !important;
        }}
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) p,
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) span,
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) strong {{
            color: {t['neg_text']} !important;
        }}
        /* Clear outer stAlert wrapper background when stAlertContainer handles it */
        [data-testid="stAlert"]:has([data-testid="stAlertContainer"]) {{
            background-color: transparent !important;
            border: none !important;
            padding: 0 !important;
        }}

        /* ---- Brand Header ---- */
        .fia-brand-bar {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.9rem;
            padding: 1rem 1.3rem;
            margin-bottom: 0.75rem;
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-top: 3px solid {t['accent']};
            border-radius: 12px;
            box-shadow: {t['shadow_sm']};
        }}
        .fia-brand-left {{
            display: flex;
            align-items: center;
            gap: 0.9rem;
            min-width: 0;
        }}
        .fia-logo {{
            width: 44px;
            height: 44px;
            border-radius: 11px;
            background: #0F2342;
            border: 1px solid rgba(16, 185, 129, 0.55);
            color: #FFFFFF;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 800;
            font-size: 1rem;
            letter-spacing: -0.5px;
            flex-shrink: 0;
            box-shadow: 0 3px 10px rgba(15, 35, 66, 0.25);
        }}
        .fia-logo-accent {{ color: #10B981; }}
        .fia-title {{
            font-size: 1.42rem !important;
            font-weight: 800 !important;
            color: {t['text']} !important;
            letter-spacing: -0.4px;
            line-height: 1.2;
            margin: 0 !important;
        }}
        .fia-subtitle {{
            font-size: 0.85rem !important;
            color: {t['text_secondary']} !important;
            margin: 0.16rem 0 0 0 !important;
            line-height: 1.35;
            font-weight: 500;
        }}
        .fia-status-group {{
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.45rem;
        }}
        .fia-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.38rem;
            padding: 0.3rem 0.72rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            background: {t['surface_alt']};
            color: {t['text_secondary']} !important;
            border: 1px solid {t['border']};
            white-space: nowrap;
        }}
        .fia-pill-dot {{
            width: 7px;
            height: 7px;
            border-radius: 999px;
            background: {t['emerald']};
            display: inline-block;
        }}
        .fia-pill-ws {{
            background: {t['accent_soft']};
            color: {t['accent_bright']} !important;
            border-color: {t['accent_border']};
        }}

        /* ---- Workspace Navigation Pill Rail ---- */
        [data-testid="stSegmentedControl"],
        [data-testid="stButtonGroup"] {{
            background: {t['surface']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 12px !important;
            padding: 0.32rem !important;
            box-shadow: {t['shadow_sm']};
            width: 100%;
        }}
        [data-testid="stSegmentedControl"] > div,
        [data-testid="stButtonGroup"] > div {{
            gap: 0.35rem !important;
            flex-wrap: wrap !important;
            background: transparent !important;
            border: none !important;
        }}
        [data-testid="stSegmentedControl"] button,
        [data-testid="stButtonGroup"] button {{
            background: transparent !important;
            color: {t['text_secondary']} !important;
            border: 1px solid transparent !important;
            border-radius: 9px !important;
            font-weight: 600 !important;
            font-size: 0.87rem !important;
            padding: 0.5rem 1rem !important;
            min-height: 40px !important;
            transition: background 150ms ease, color 150ms ease, border-color 150ms ease !important;
            box-shadow: none !important;
        }}
        [data-testid="stSegmentedControl"] button p,
        [data-testid="stButtonGroup"] button p,
        [data-testid="stSegmentedControl"] button span,
        [data-testid="stButtonGroup"] button span {{
            color: inherit !important;
        }}
        [data-testid="stSegmentedControl"] button:hover,
        [data-testid="stButtonGroup"] button:hover {{
            background: {t['surface_hover']} !important;
            color: {t['text']} !important;
            border-color: {t['border']} !important;
        }}
        [data-testid="stSegmentedControl"] button[aria-checked="true"],
        [data-testid="stSegmentedControl"] button[aria-pressed="true"],
        [data-testid="stButtonGroup"] button[aria-checked="true"],
        [data-testid="stButtonGroup"] button[aria-pressed="true"],
        [data-testid="stButtonGroup"] button[data-selected="true"],
        [data-testid="stSegmentedControl"] button[kind="segmented_controlActive"],
        [data-testid="stButtonGroup"] button[kind="pillsActive"] {{
            background: {t['accent']} !important;
            color: #FFFFFF !important;
            border-color: {t['accent']} !important;
            box-shadow: 0 2px 8px rgba(29, 78, 216, 0.28) !important;
        }}
        [data-testid="stSegmentedControl"] button[aria-checked="true"] *,
        [data-testid="stSegmentedControl"] button[aria-pressed="true"] *,
        [data-testid="stButtonGroup"] button[aria-checked="true"] *,
        [data-testid="stButtonGroup"] button[aria-pressed="true"] *,
        [data-testid="stButtonGroup"] button[data-selected="true"] * {{
            color: #FFFFFF !important;
            fill: #FFFFFF !important;
        }}

        /* ---- Bordered Financial Research Panel ---- */
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: {t['surface']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 12px !important;
            box-shadow: {t['shadow_sm']};
        }}
        .fia-panel-head {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.45rem;
            padding-bottom: 0.6rem;
            margin-bottom: 0.8rem;
            border-bottom: 1px solid {t['border']};
        }}
        .fia-panel-title {{
            font-size: 1.03rem;
            font-weight: 700;
            color: {t['text']} !important;
            letter-spacing: -0.15px;
            margin: 0;
        }}
        .fia-panel-hint {{
            font-size: 0.78rem;
            color: {t['text_muted']} !important;
            font-weight: 500;
        }}
        .section-header {{
            font-size: 1.04rem !important;
            font-weight: 700 !important;
            color: {t['text']} !important;
            letter-spacing: -0.15px;
            margin: 1rem 0 0.55rem 0;
            padding-bottom: 0.38rem;
            border-bottom: 1px solid {t['border']};
        }}

        /* ---- Labels & Help Tooltip Icons ---- */
        [data-testid="stWidgetLabel"],
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] label,
        [data-testid="stWidgetLabel"] span {{
            color: {t['text_secondary']} !important;
            font-size: 0.82rem !important;
            font-weight: 600 !important;
            letter-spacing: 0.1px;
        }}
        /* ---- Help Tooltip Icons (Subtle Outline Icon — Never Solid Dark Circle!) ---- */
        [data-testid="stTooltipIcon"],
        [data-testid="stTooltipHoverTarget"] {{
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
            padding: 0 !important;
            margin: 0 !important;
            min-height: 0 !important;
            width: auto !important;
            height: auto !important;
        }}
        [data-testid="stTooltipIcon"] button,
        [data-testid="stTooltipHoverTarget"] button {{
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            width: 17px !important;
            height: 17px !important;
            min-width: 17px !important;
            min-height: 17px !important;
            padding: 0 !important;
            margin: 0 !important;
            background: transparent !important;
            border: none !important;
            border-radius: 999px !important;
            box-shadow: none !important;
            color: {t['text_muted']} !important;
            cursor: help !important;
            transition: background 140ms ease, color 140ms ease !important;
        }}
        [data-testid="stTooltipIcon"] svg,
        [data-testid="stTooltipIcon"] svg.icon,
        [data-testid="stTooltipHoverTarget"] svg.icon {{
            width: 14px !important;
            height: 14px !important;
            fill: none !important;
            stroke: {t['text_muted']} !important;
            stroke-width: 1.85 !important;
            color: {t['text_muted']} !important;
            display: block !important;
        }}
        [data-testid="stTooltipIcon"] svg *,
        [data-testid="stTooltipHoverTarget"] svg.icon * {{
            fill: none !important;
            stroke: inherit !important;
        }}
        [data-testid="stTooltipIcon"] button:hover,
        [data-testid="stTooltipHoverTarget"]:hover button {{
            background: {t['accent_soft']} !important;
        }}
        [data-testid="stTooltipIcon"]:hover svg,
        [data-testid="stTooltipIcon"]:hover svg.icon,
        [data-testid="stTooltipHoverTarget"]:hover svg.icon {{
            fill: none !important;
            stroke: {t['accent_bright']} !important;
            color: {t['accent_bright']} !important;
        }}
        [data-testid="stTooltipContent"],
        [data-baseweb="tooltip"] > div {{
            background-color: {t['tooltip_bg']} !important;
            color: {t['tooltip_text']} !important;
            border: 1px solid {t['border_strong']} !important;
            border-radius: 8px !important;
            font-size: 0.8rem !important;
            line-height: 1.45 !important;
            box-shadow: {t['shadow']} !important;
        }}

        /* ---- Text Inputs & Textareas (Streamlit 1.69 + BaseWeb fallback) ---- */
        [data-testid="stTextInputRootElement"],
        [data-testid="stTextAreaRootElement"],
        [data-baseweb="input"],
        [data-baseweb="base-input"],
        [data-baseweb="textarea"] {{
            background-color: {t['input_bg']} !important;
            border-color: {t['input_border']} !important;
            border-radius: 9px !important;
            color: {t['text']} !important;
            transition: border-color 150ms ease, box-shadow 150ms ease !important;
        }}
        [data-testid="stTextInputRootElement"],
        [data-baseweb="input"] {{
            border: 1px solid {t['input_border']} !important;
            min-height: 44px !important;
        }}
        [data-testid="stTextAreaRootElement"],
        [data-baseweb="textarea"] {{
            border: 1px solid {t['input_border']} !important;
        }}
        [data-testid="stTextInputRootElement"]:focus-within,
        [data-testid="stTextAreaRootElement"]:focus-within,
        [data-baseweb="input"]:focus-within,
        [data-baseweb="textarea"]:focus-within {{
            border-color: {t['input_focus']} !important;
            box-shadow: 0 0 0 3px {t['input_focus_ring']} !important;
        }}
        [data-testid="stTextInputField"],
        [data-testid="stTextInputRootElement"] input,
        [data-testid="stTextAreaRootElement"] textarea,
        [data-baseweb="input"] input,
        [data-baseweb="base-input"] input,
        [data-baseweb="textarea"] textarea,
        .stTextInput input,
        .stTextArea textarea {{
            background-color: {t['input_bg']} !important;
            color: {t['text']} !important;
            -webkit-text-fill-color: {t['text']} !important;
            caret-color: {t['accent_bright']} !important;
            font-size: 0.92rem !important;
            font-weight: 500 !important;
        }}
        [data-testid="stTextInputClearButton"],
        [data-testid="stTextInputClearButton"] svg,
        [data-testid="stTextInputIcon"],
        [data-testid="stTextInputIcon"] svg {{
            color: {t['text_muted']} !important;
            fill: {t['text_muted']} !important;
            background: transparent !important;
        }}
        .stTextArea textarea {{
            line-height: 1.5 !important;
            padding: 0.7rem 0.85rem !important;
        }}
        input::placeholder,
        textarea::placeholder,
        [data-testid="stTextInputField"]::placeholder,
        [data-testid="stChatInputTextArea"]::placeholder,
        [data-baseweb="input"] input::placeholder,
        [data-baseweb="textarea"] textarea::placeholder,
        [data-testid="stChatInput"] textarea::placeholder {{
            color: {t['placeholder']} !important;
            -webkit-text-fill-color: {t['placeholder']} !important;
            opacity: 1 !important;
            font-weight: 400 !important;
        }}
        input:disabled,
        textarea:disabled,
        [data-testid="stTextInputRootElement"]:has(input:disabled),
        [data-testid="stTextAreaRootElement"]:has(textarea:disabled),
        [data-baseweb="input"]:has(input:disabled),
        [data-baseweb="textarea"]:has(textarea:disabled) {{
            background-color: {t['disabled_bg']} !important;
            color: {t['disabled_text']} !important;
            -webkit-text-fill-color: {t['disabled_text']} !important;
            border-color: {t['border']} !important;
            opacity: 1 !important;
        }}

        /* ---- SELECTBOX & MULTISELECT (Streamlit 1.69 React Aria + BaseWeb fallback!) ---- */
        /* Closed control container: React Aria Group wrapping input + Open button */
        [data-testid="stSelectbox"] div:has(> input[role="combobox"]),
        [data-testid="stSelectbox"] div:has(> button[aria-label="Open"]),
        [data-testid="stMultiSelect"] div:has(> [data-testid="stMultiSelectTagsContainer"]),
        [data-testid="stMultiSelect"] div:has(> button[aria-label="Open"]),
        [data-testid="stSelectbox"] [data-baseweb="select"] > div,
        [data-testid="stMultiSelect"] [data-baseweb="select"] > div,
        [data-baseweb="select"] > div {{
            background-color: {t['input_bg']} !important;
            border: 1px solid {t['input_border']} !important;
            border-radius: 9px !important;
            min-height: 44px !important;
            color: {t['text']} !important;
            box-shadow: none !important;
            transition: border-color 150ms ease, box-shadow 150ms ease !important;
        }}
        [data-testid="stSelectbox"] div:has(> button[aria-label="Open"]):hover,
        [data-testid="stMultiSelect"] div:has(> [data-testid="stMultiSelectTagsContainer"]):hover,
        [data-testid="stMultiSelect"] div:has(> button[aria-label="Open"]):hover,
        [data-baseweb="select"] > div:hover {{
            border-color: {t['border_strong']} !important;
        }}
        [data-testid="stSelectbox"] div:has(> input[role="combobox"]):focus-within,
        [data-testid="stSelectbox"] div:has(> button[aria-label="Open"]):focus-within,
        [data-testid="stMultiSelect"] div:has(> [data-testid="stMultiSelectTagsContainer"]):focus-within,
        [data-testid="stMultiSelect"] div:has(> button[aria-label="Open"]):focus-within,
        [data-baseweb="select"] > div:focus-within {{
            border-color: {t['input_focus']} !important;
            box-shadow: 0 0 0 3px {t['input_focus_ring']} !important;
        }}
        /* Inner input, tags container & selected text inside Selectbox / Multiselect */
        [data-testid="stMultiSelectTagsContainer"],
        [data-testid="stMultiSelect"] div[aria-label="Selected values"] {{
            background-color: transparent !important;
            border: none !important;
        }}
        [data-testid="stSelectbox"] input,
        [data-testid="stSelectbox"] [role="combobox"],
        [data-testid="stMultiSelect"] input,
        [data-testid="stMultiSelect"] [role="combobox"],
        [data-testid="stSelectbox"] [data-baseweb="select"] > div > div,
        [data-testid="stMultiSelect"] [data-baseweb="select"] > div > div,
        [data-baseweb="select"] > div > div,
        [data-baseweb="select"] [role="combobox"],
        [data-baseweb="select"] input {{
            background-color: transparent !important;
            color: {t['text']} !important;
            -webkit-text-fill-color: {t['text']} !important;
            font-size: 0.92rem !important;
            font-weight: 500 !important;
        }}
        [data-testid="stSelectbox"] [data-baseweb="select"],
        [data-testid="stMultiSelect"] [data-baseweb="select"],
        [data-baseweb="select"] {{
            background-color: transparent !important;
            color: {t['text']} !important;
        }}
        [data-testid="stSelectbox"] button[aria-label="Open"],
        [data-testid="stSelectbox"] button[aria-label="Clear value"],
        [data-testid="stMultiSelect"] button[aria-label="Open"],
        [data-testid="stMultiSelect"] button[aria-label="Clear value"] {{
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
            color: {t['text_secondary']} !important;
        }}
        [data-testid="stSelectbox"] button[aria-label="Open"]:hover,
        [data-testid="stSelectbox"] button[aria-label="Clear value"]:hover,
        [data-testid="stMultiSelect"] button[aria-label="Open"]:hover {{
            background: {t['surface_hover']} !important;
        }}
        [data-testid="stSelectbox"] span,
        [data-testid="stMultiSelect"] span,
        [data-baseweb="select"] span,
        [data-baseweb="select"] div {{
            color: {t['text']} !important;
        }}
        [data-testid="stSelectbox"] svg,
        [data-testid="stMultiSelect"] svg,
        [data-testid="stSelectboxIcon"] svg,
        [data-baseweb="select"] svg {{
            color: {t['text_secondary']} !important;
            fill: {t['text_secondary']} !important;
        }}
        /* Disabled selectbox / multiselect */
        [data-testid="stSelectbox"] [data-disabled="true"],
        [data-testid="stMultiSelect"] [data-disabled="true"],
        [data-testid="stSelectbox"] input:disabled,
        [data-testid="stMultiSelect"] input:disabled {{
            background-color: {t['disabled_bg']} !important;
            color: {t['disabled_text']} !important;
            -webkit-text-fill-color: {t['disabled_text']} !important;
            border-color: {t['border']} !important;
            opacity: 1 !important;
        }}
        /* Multiselect selected value tags (Streamlit 1.69 React Aria + BaseWeb) */
        [data-testid="stMultiSelect"] [data-tag],
        [data-baseweb="tag"] {{
            background-color: {t['accent_soft']} !important;
            border: 1px solid {t['accent_border']} !important;
            color: {t['accent_bright']} !important;
            border-radius: 6px !important;
        }}
        [data-testid="stMultiSelect"] [data-tag] span,
        [data-testid="stMultiSelect"] [data-tag] svg,
        [data-baseweb="tag"] span,
        [data-baseweb="tag"] svg {{
            color: {t['accent_bright']} !important;
            fill: {t['accent_bright']} !important;
        }}
        /* OPEN dropdown popover & virtual listbox (Streamlit 1.69 React Aria portal + BaseWeb) */
        [data-testid="stSelectboxVirtualDropdown"],
        [data-testid="stSelectboxVirtualDropdown"] > div,
        [data-testid="stSelectboxVirtualDropdown"] ul,
        [data-testid="stSelectboxVirtualDropdown"] [role="listbox"],
        [data-testid="stMultiSelectDropdown"],
        [data-testid="stMultiSelectDropdown"] > div,
        [data-testid="stMultiSelectDropdown"] ul,
        [data-testid="stMultiSelectDropdown"] [role="listbox"],
        div[data-baseweb="popover"],
        div[data-baseweb="popover"] > div,
        div[data-baseweb="popover"] ul,
        div[data-baseweb="menu"],
        ul[role="listbox"] {{
            background-color: {t['surface']} !important;
            color: {t['text']} !important;
            border-color: {t['border_strong']} !important;
        }}
        [data-testid="stSelectboxVirtualDropdown"],
        [data-testid="stMultiSelectDropdown"],
        div[data-baseweb="popover"] {{
            border: 1px solid {t['border_strong']} !important;
            border-radius: 10px !important;
            box-shadow: {t['shadow']} !important;
            overflow: hidden !important;
        }}
        [data-testid="stSelectboxVirtualDropdown"] [role="option"],
        [data-testid="stSelectboxVirtualDropdown"] li,
        [data-testid="stMultiSelectDropdown"] [role="option"],
        [data-testid="stMultiSelectDropdown"] li,
        ul[role="listbox"] li,
        [role="option"] {{
            background-color: {t['surface']} !important;
            color: {t['text']} !important;
            font-size: 0.91rem !important;
            font-weight: 500 !important;
        }}
        [data-testid="stSelectboxVirtualDropdown"] [role="option"] *,
        [data-testid="stMultiSelectDropdown"] [role="option"] *,
        ul[role="listbox"] li *,
        [role="option"] * {{
            color: {t['text']} !important;
        }}
        [data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover,
        [data-testid="stSelectboxVirtualDropdown"] [role="option"][data-hovered="true"],
        [data-testid="stSelectboxVirtualDropdown"] [role="option"][data-focused="true"],
        [data-testid="stSelectboxVirtualDropdown"] [role="option"][data-item-hl="true"],
        [data-testid="stMultiSelectDropdown"] [role="option"]:hover,
        [data-testid="stMultiSelectDropdown"] [role="option"][data-hovered="true"],
        [data-testid="stMultiSelectDropdown"] [role="option"][data-focused="true"],
        [data-testid="stMultiSelectDropdown"] [role="option"][data-item-hl="true"],
        ul[role="listbox"] li:hover,
        [role="option"]:hover {{
            background-color: {t['surface_hover']} !important;
            color: {t['text']} !important;
        }}
        [data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"],
        [data-testid="stSelectboxVirtualDropdown"] [role="option"][data-selected="true"],
        [data-testid="stMultiSelectDropdown"] [role="option"][aria-selected="true"],
        [data-testid="stMultiSelectDropdown"] [role="option"][data-selected="true"],
        ul[role="listbox"] li[aria-selected="true"],
        [role="option"][aria-selected="true"] {{
            background-color: {t['accent_soft']} !important;
            color: {t['accent_bright']} !important;
            font-weight: 700 !important;
        }}
        [role="option"][aria-selected="true"] *,
        [role="option"][data-selected="true"] * {{
            color: {t['accent_bright']} !important;
        }}

        /* ---- Chat Input ---- */
        [data-testid="stChatInput"],
        [data-testid="stChatInput"] > div,
        [data-testid="stBottom"],
        [data-testid="stBottom"] > div {{
            background-color: {t['bg']} !important;
        }}
        [data-testid="stChatInput"] > div {{
            background-color: {t['input_bg']} !important;
            border: 1px solid {t['input_border']} !important;
            border-radius: 12px !important;
        }}
        [data-testid="stChatInput"] textarea,
        [data-testid="stChatInputTextArea"] {{
            background-color: {t['input_bg']} !important;
            color: {t['text']} !important;
            -webkit-text-fill-color: {t['text']} !important;
            caret-color: {t['accent_bright']} !important;
        }}
        [data-testid="stChatInput"] button,
        [data-testid="stChatInputSubmitButton"] {{
            background-color: {t['accent']} !important;
            color: #FFFFFF !important;
            border-radius: 8px !important;
        }}
        [data-testid="stChatInput"] button svg {{
            fill: #FFFFFF !important;
            color: #FFFFFF !important;
        }}

        /* ---- File Uploader ---- */
        [data-testid="stFileUploaderDropzone"] {{
            background-color: {t['input_bg']} !important;
            border: 1px dashed {t['input_border']} !important;
            border-radius: 10px !important;
            color: {t['text']} !important;
        }}
        [data-testid="stFileUploaderDropzone"] span,
        [data-testid="stFileUploaderDropzone"] small,
        [data-testid="stFileUploaderDropzone"] div,
        [data-testid="stFileUploaderFileName"] {{
            color: {t['text_secondary']} !important;
        }}
        [data-testid="stFileUploaderDropzone"] button {{
            background-color: {t['surface']} !important;
            color: {t['text']} !important;
            border: 1px solid {t['border_strong']} !important;
        }}

        /* ---- Toggle Switch Labels ---- */
        [data-testid="stToggle"] p,
        [data-testid="stToggle"] span {{
            color: {t['text']} !important;
            font-weight: 500 !important;
        }}

        /* ---- Buttons (Primary, Secondary, Download, Disabled) ---- */
        .stButton > button,
        .stDownloadButton > button {{
            border-radius: 9px !important;
            font-weight: 600 !important;
            font-size: 0.86rem !important;
            min-height: 42px !important;
            border: 1px solid {t['border_strong']} !important;
            background-color: {t['surface']} !important;
            color: {t['text']} !important;
            transition: background 150ms ease, border-color 150ms ease, box-shadow 150ms ease !important;
            box-shadow: {t['shadow_sm']} !important;
        }}
        .stButton > button p,
        .stDownloadButton > button p,
        .stButton > button span,
        .stDownloadButton > button span {{
            color: {t['text']} !important;
        }}
        .stButton > button svg,
        .stDownloadButton > button svg {{
            color: {t['text_secondary']} !important;
            fill: {t['text_secondary']} !important;
        }}
        .stButton > button:hover,
        .stDownloadButton > button:hover {{
            background-color: {t['surface_hover']} !important;
            border-color: {t['accent']} !important;
        }}
        .stButton > button:disabled,
        .stDownloadButton > button:disabled {{
            background-color: {t['disabled_bg']} !important;
            color: {t['disabled_text']} !important;
            border-color: {t['border']} !important;
            box-shadow: none !important;
            opacity: 0.85 !important;
        }}
        .stButton > button:disabled p,
        .stButton > button:disabled span {{
            color: {t['disabled_text']} !important;
        }}
        .stButton > button[kind="primary"] {{
            background: linear-gradient(135deg, {t['accent']} 0%, {t['accent_hover']} 100%) !important;
            color: #FFFFFF !important;
            border: 1px solid {t['accent']} !important;
            box-shadow: 0 3px 10px rgba(29, 78, 216, 0.25) !important;
        }}
        .stButton > button[kind="primary"] p,
        .stButton > button[kind="primary"] span,
        .stButton > button[kind="primary"] svg {{
            color: #FFFFFF !important;
            fill: #FFFFFF !important;
        }}
        .stButton > button[kind="primary"]:hover {{
            background: linear-gradient(135deg, {t['accent_bright']} 0%, {t['accent']} 100%) !important;
            box-shadow: 0 5px 14px rgba(29, 78, 216, 0.34) !important;
        }}

        /* ---- Inner Analysis Tabs (Streamlit 1.69 React Aria + BaseWeb fallback) ---- */
        [data-testid="stTabs"] [role="tablist"],
        .stTabs [data-baseweb="tab-list"] {{
            display: flex !important;
            gap: 0.35rem !important;
            background: {t['surface']} !important;
            border: 1px solid {t['border']} !important;
            padding: 0.34rem !important;
            border-radius: 11px !important;
            box-shadow: {t['shadow_sm']};
            flex-wrap: wrap !important;
        }}
        [data-testid="stTabs"] [role="tablist"]::after {{
            display: none !important;
        }}
        [data-testid="stTabs"] [role="tab"],
        .stTabs [data-baseweb="tab"] {{
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            background: transparent !important;
            border: 1px solid transparent !important;
            border-radius: 8px !important;
            padding: 0.48rem 0.95rem !important;
            height: 38px !important;
            min-height: 38px !important;
            color: {t['text_secondary']} !important;
            font-weight: 600 !important;
            font-size: 0.86rem !important;
            cursor: pointer !important;
            transition: background 150ms ease, color 150ms ease, border-color 150ms ease, box-shadow 150ms ease !important;
        }}
        [data-testid="stTabs"] [role="tab"] p,
        [data-testid="stTabs"] [role="tab"] span,
        .stTabs [data-baseweb="tab"] p,
        .stTabs [data-baseweb="tab"] span {{
            color: inherit !important;
            font-weight: inherit !important;
            margin: 0 !important;
        }}
        [data-testid="stTabs"] [role="tab"] .react-aria-SelectionIndicator {{
            display: none !important;
        }}
        [data-testid="stTabs"] [role="tab"]:hover,
        [data-testid="stTabs"] [role="tab"][data-hovered],
        .stTabs [data-baseweb="tab"]:hover {{
            background: {t['surface_hover']} !important;
            color: {t['text']} !important;
            border-color: {t['border']} !important;
        }}
        [data-testid="stTabs"] [role="tab"][aria-selected="true"],
        [data-testid="stTabs"] [role="tab"][data-selected],
        .stTabs [aria-selected="true"] {{
            background: {t['accent']} !important;
            color: #FFFFFF !important;
            border-color: {t['accent']} !important;
            font-weight: 700 !important;
            box-shadow: inset 0 -2px 0 {t['emerald']}, 0 2px 8px rgba(29, 78, 216, 0.24) !important;
        }}
        [data-testid="stTabs"] [role="tab"][aria-selected="true"] p,
        [data-testid="stTabs"] [role="tab"][aria-selected="true"] span,
        [data-testid="stTabs"] [role="tab"][data-selected] p,
        [data-testid="stTabs"] [role="tab"][data-selected] span,
        .stTabs [aria-selected="true"] p,
        .stTabs [aria-selected="true"] span {{
            color: #FFFFFF !important;
        }}
        [data-testid="stTabs"] [role="tab"][data-focus-visible] {{
            box-shadow: 0 0 0 3px {t['input_focus_ring']} !important;
            outline: none !important;
        }}

        /* ---- KPI Metric Cards ---- */
        [data-testid="stMetric"] {{
            background: {t['surface']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 11px !important;
            padding: 0.88rem 1rem !important;
            box-shadow: {t['shadow_sm']};
            min-height: 94px;
            transition: border-color 150ms ease, box-shadow 150ms ease;
        }}
        [data-testid="stMetric"]:hover {{
            border-color: {t['accent_border']} !important;
        }}
        [data-testid="stMetricLabel"],
        [data-testid="stMetricLabel"] p {{
            font-size: 0.75rem !important;
            font-weight: 700 !important;
            text-transform: uppercase;
            letter-spacing: 0.48px;
            color: {t['text_muted']} !important;
        }}
        [data-testid="stMetricValue"],
        [data-testid="stMetricValue"] div {{
            font-size: 1.48rem !important;
            font-weight: 800 !important;
            color: {t['text']} !important;
            font-variant-numeric: tabular-nums;
            line-height: 1.25;
        }}
        [data-testid="stMetricDelta"] {{
            font-size: 0.8rem !important;
            font-weight: 600 !important;
            font-variant-numeric: tabular-nums;
        }}

        /* ---- Expanders (Header Summary + Expanded Body — No Dark Strip Bleed!) ---- */
        [data-testid="stExpander"],
        [data-testid="stExpander"] details,
        [data-testid="stExpanderDetails"] {{
            background-color: {t['surface']} !important;
            border-color: {t['border']} !important;
            color: {t['text']} !important;
        }}
        [data-testid="stExpander"] {{
            border: 1px solid {t['border']} !important;
            border-radius: 10px !important;
            margin-bottom: 0.5rem;
            overflow: hidden !important;
            box-shadow: {t['shadow_sm']};
        }}
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] > details > summary {{
            background-color: {t['surface_alt']} !important;
            color: {t['text']} !important;
            padding: 0.65rem 0.9rem !important;
            border: none !important;
            transition: background 140ms ease !important;
        }}
        [data-testid="stExpander"] summary:hover,
        [data-testid="stExpander"] > details > summary:hover {{
            background-color: {t['surface_hover']} !important;
        }}
        [data-testid="stExpander"] summary p,
        [data-testid="stExpander"] summary span,
        [data-testid="stExpander"] summary div {{
            font-weight: 600 !important;
            font-size: 0.87rem !important;
            color: {t['text']} !important;
            background: transparent !important;
        }}
        [data-testid="stExpander"] summary svg {{
            color: {t['text_secondary']} !important;
            fill: {t['text_secondary']} !important;
        }}
        [data-testid="stExpanderDetails"] {{
            border-top: 1px solid {t['border']} !important;
            padding: 0.8rem 0.95rem !important;
        }}

        /* ---- Domain Cards ---- */
        .analysis-box {{
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 11px;
            padding: 1rem 1.2rem;
            margin: 0.5rem 0 0.85rem 0;
            color: {t['text']};
            box-shadow: {t['shadow_sm']};
        }}
        .analysis-box-header {{
            font-size: 0.72rem;
            font-weight: 700;
            color: {t['text_muted']};
            text-transform: uppercase;
            letter-spacing: 0.65px;
            margin-bottom: 0.45rem;
        }}
        .analysis-box-content {{
            font-size: 0.93rem;
            line-height: 1.55;
            color: {t['text']};
        }}
        .relevance-alert {{
            background: {t['warn_soft']};
            border: 1px solid {t['warn_border']};
            border-left: 4px solid {t['warn']};
            border-radius: 9px;
            padding: 0.85rem 1rem;
            margin: 0.75rem 0;
            color: {t['warn_text']};
            font-size: 0.88rem;
        }}
        .relevance-alert-header {{
            font-weight: 700;
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.55px;
            margin-bottom: 0.25rem;
        }}

        /* ---- Sentiment Text & Bars ---- */
        .strong-positive-impact {{ color: {t['pos_text']}; font-weight: 800; }}
        .positive-impact {{ color: {t['pos']}; font-weight: 700; }}
        .neutral-impact {{ color: {t['warn_text']}; font-weight: 700; }}
        .negative-impact {{ color: {t['neg']}; font-weight: 700; }}
        .strong-negative-impact {{ color: {t['neg_text']}; font-weight: 800; }}

        .prob-row {{ margin: 0.42rem 0; }}
        .prob-label {{
            display: flex;
            justify-content: space-between;
            font-size: 0.81rem;
            color: {t['text_secondary']};
            font-variant-numeric: tabular-nums;
            margin-bottom: 0.2rem;
        }}
        .prob-label strong {{ color: {t['text']}; }}
        .prob-track {{
            width: 100%;
            height: 7px;
            background: {t['track']};
            border-radius: 999px;
            overflow: hidden;
        }}
        .prob-fill-pos {{ height: 100%; background: {t['pos']}; border-radius: 999px; transition: width 200ms ease; }}
        .prob-fill-neu {{ height: 100%; background: {t['warn']}; border-radius: 999px; transition: width 200ms ease; }}
        .prob-fill-neg {{ height: 100%; background: {t['neg']}; border-radius: 999px; transition: width 200ms ease; }}
        .rel-fill-high {{ height: 100%; background: {t['info']}; border-radius: 999px; transition: width 200ms ease; }}
        .rel-fill-med  {{ height: 100%; background: {t['med']}; border-radius: 999px; transition: width 200ms ease; }}
        .rel-fill-inc  {{ height: 100%; background: {t['warn']}; border-radius: 999px; transition: width 200ms ease; }}
        .rel-fill-low  {{ height: 100%; background: {t['text_muted']}; border-radius: 999px; transition: width 200ms ease; }}

        /* ---- Signal, Factor, News & Badge Components ---- */
        .signal-badge {{
            text-align: center;
            padding: 1.2rem 0.9rem;
            border-radius: 11px;
            background: {t['surface']};
            border: 1px solid {t['border']};
            box-shadow: {t['shadow_sm']};
        }}
        .signal-pill {{
            display: inline-block;
            padding: 0.22rem 0.7rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
            margin-top: 0.35rem;
            background: {t['surface_alt']};
            color: {t['text_secondary']};
            border: 1px solid {t['border']};
        }}
        .factor-row {{
            padding: 0.6rem 0.85rem;
            margin-bottom: 0.42rem;
            border-radius: 8px;
            background: {t['surface_alt']};
            border: 1px solid {t['border']};
            font-size: 0.86rem;
            line-height: 1.48;
            color: {t['text']};
        }}
        .news-card {{
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 12px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 0.85rem;
            box-shadow: {t['shadow_sm']};
            transition: border-color 150ms ease, box-shadow 150ms ease;
        }}
        .news-card:hover {{
            border-color: {t['border_strong']};
            box-shadow: {t['shadow']};
        }}
        .news-card-title {{
            font-size: 1rem;
            font-weight: 700;
            color: {t['text']};
            line-height: 1.42;
            margin-bottom: 0.4rem;
        }}
        .news-card-meta {{
            font-size: 0.8rem;
            color: {t['text_secondary']};
            margin-bottom: 0.55rem;
        }}
        .news-reason {{
            font-size: 0.81rem;
            color: {t['text_secondary']};
            margin: 0.34rem 0 0.52rem 0;
            line-height: 1.42;
        }}
        .news-card-link {{
            color: {t['link']} !important;
            text-decoration: none;
            font-weight: 600;
            font-size: 0.84rem;
        }}
        .news-card-link:hover {{ text-decoration: underline; }}

        .sent-badge, .rel-badge {{
            display: inline-block;
            padding: 0.22rem 0.64rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.2px;
            margin-right: 0.4rem;
            margin-bottom: 0.2rem;
        }}
        .sent-pos {{ background: {t['pos_soft']}; color: {t['pos_text']}; border: 1px solid {t['pos_border']}; }}
        .sent-neu {{ background: {t['warn_soft']}; color: {t['warn_text']}; border: 1px solid {t['warn_border']}; }}
        .sent-neg {{ background: {t['neg_soft']}; color: {t['neg_text']}; border: 1px solid {t['neg_border']}; }}
        .sent-na  {{ background: {t['surface_alt']}; color: {t['text_secondary']}; border: 1px solid {t['border']}; }}
        .rel-high {{ background: {t['info_soft']}; color: {t['info_text']}; border: 1px solid {t['info_border']}; }}
        .rel-med  {{ background: {t['med_soft']}; color: {t['med_text']}; border: 1px solid {t['med_border']}; }}
        .rel-inc  {{ background: {t['warn_soft']}; color: {t['warn_text']}; border: 1px solid {t['warn_border']}; }}
        .rel-low  {{ background: {t['surface_alt']}; color: {t['text_secondary']}; border: 1px solid {t['border']}; }}
        .source-pill {{
            display: inline-block;
            padding: 0.14rem 0.52rem;
            border-radius: 6px;
            font-size: 0.72rem;
            font-weight: 600;
            background: {t['surface_alt']};
            color: {t['text_secondary']};
            border: 1px solid {t['border']};
            margin-left: 0.35rem;
        }}
        .history-meta {{
            font-size: 0.79rem;
            color: {t['text_muted']};
            font-variant-numeric: tabular-nums;
            margin-bottom: 0.3rem;
        }}

        /* ---- AI Research Copilot Chat Messages ---- */
        [data-testid="stChatMessage"] {{
            background: {t['ai_msg_bg']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 12px !important;
            padding: 0.9rem 1.05rem !important;
            margin-bottom: 0.65rem;
            box-shadow: {t['shadow_sm']};
        }}
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {{
            background: {t['user_msg_bg']} !important;
            border-color: {t['accent_border']} !important;
        }}

        /* ---- Footer ---- */
        .fia-footer {{
            font-size: 0.77rem;
            color: {t['text_muted']};
            padding-top: 0.2rem;
        }}

        /* ---- Responsive Breakpoints ---- */
        @media (max-width: 1024px) {{
            .block-container {{
                padding-left: 1.15rem;
                padding-right: 1.15rem;
            }}
            [data-testid="stMetricValue"],
            [data-testid="stMetricValue"] div {{
                font-size: 1.28rem !important;
            }}
        }}
        @media (max-width: 768px) {{
            .block-container {{
                padding-top: 0.85rem;
                padding-left: 0.75rem;
                padding-right: 0.75rem;
            }}
            .fia-brand-bar {{
                padding: 0.8rem 0.95rem;
            }}
            .fia-title {{ font-size: 1.16rem !important; }}
            .fia-subtitle {{ font-size: 0.78rem !important; }}
            [data-testid="stSegmentedControl"] button,
            [data-testid="stButtonGroup"] button {{
                padding: 0.42rem 0.65rem !important;
                font-size: 0.8rem !important;
                min-height: 36px !important;
            }}
            [data-testid="stMetric"] {{
                padding: 0.68rem 0.8rem !important;
                min-height: 76px;
            }}
            [data-testid="stMetricValue"],
            [data-testid="stMetricValue"] div {{
                font-size: 1.15rem !important;
            }}
            .stTabs [data-baseweb="tab"] {{
                padding: 0.4rem 0.62rem !important;
                font-size: 0.78rem !important;
            }}
            .news-card {{ padding: 0.9rem 0.95rem; }}
            .analysis-box {{ padding: 0.85rem 0.95rem; }}
        }}
    </style>
    """


def get_plotly_theme(theme: str) -> dict[str, Any]:
    """Return consistent institutional Plotly theme parameters."""
    t = get_tokens(theme)
    return {
        "template": t["plotly_template"],
        "paper_bgcolor": t["paper_bg"],
        "plot_bgcolor": t["plot_bg"],
        "font_color": t["text"],
        "grid_color": t["grid"],
        "accent": t["accent_bright"],
        "positive": t["pos"],
        "negative": t["neg"],
        "warning": t["warn"],
        "muted": t["text_muted"],
    }


def render_brand_header(active_workspace: str, theme: str, llm_label: str) -> str:
    """Return crisp fintech SaaS header HTML with emerald-accented FI mark."""
    mode_label = "Dark" if theme == "dark" else "Light"
    return (
        '<div class="fia-brand-bar">'
        '  <div class="fia-brand-left">'
        '    <div class="fia-logo">F<span class="fia-logo-accent">I</span></div>'
        '    <div>'
        '      <h1 class="fia-title">Finance Impact Analyzer</h1>'
        '      <p class="fia-subtitle">'
        '        AI-Powered Financial Intelligence &amp; Market Impact Analytics'
        '      </p>'
        '    </div>'
        '  </div>'
        '  <div class="fia-status-group">'
        '    <span class="fia-pill"><span class="fia-pill-dot"></span>ProsusAI/FinBERT</span>'
        f'    <span class="fia-pill">{html.escape(llm_label)}</span>'
        f'    <span class="fia-pill">{html.escape(mode_label)} Mode</span>'
        f'    <span class="fia-pill fia-pill-ws">{html.escape(active_workspace)}</span>'
        '  </div>'
        '</div>'
    )


def render_empty_state(title: str, description: str) -> str:
    """Return theme-aware empty-state card HTML with guaranteed contrast."""
    return (
        '<div class="fia-empty-state">'
        f"<strong>{html.escape(title)}</strong>"
        f"{html.escape(description)}"
        "</div>"
    )


def render_history_card(
    company_name: str,
    ticker: str,
    sentiment_label: str,
    sentiment_raw: str,
    score: float,
    signal: str,
    timestamp: str,
    headline_preview: str,
) -> str:
    """Return theme-aware Recent Analyses sidebar card HTML (no dark expander strip)."""
    raw_up = sentiment_raw.upper()
    if "POSITIVE" in raw_up:
        card_cls, badge_cls = "is-pos", "sent-pos"
    elif "NEGATIVE" in raw_up:
        card_cls, badge_cls = "is-neg", "sent-neg"
    else:
        card_cls, badge_cls = "is-neu", "sent-neu"

    safe_company = html.escape(company_name)
    safe_ticker = html.escape(ticker)
    safe_sent = html.escape(sentiment_label)
    safe_signal = html.escape(signal)
    safe_time = html.escape(timestamp)
    safe_preview = html.escape(headline_preview)

    return (
        f'<div class="fia-history-card {card_cls}">'
        '  <div class="fia-history-head">'
        f'    <span class="fia-history-company">{safe_company}</span>'
        f'    <span class="fia-history-ticker">{safe_ticker}</span>'
        '  </div>'
        f'  <div class="fia-history-time">{safe_time}</div>'
        '  <div class="fia-history-badges">'
        f'    <span class="sent-badge {badge_cls}">{safe_sent}</span>'
        f'    <span class="fia-history-chip">{score:+.2f}</span>'
        f'    <span class="fia-history-chip">{safe_signal}</span>'
        '  </div>'
        f'  <div class="fia-history-headline">{safe_preview}</div>'
        '</div>'
    )
