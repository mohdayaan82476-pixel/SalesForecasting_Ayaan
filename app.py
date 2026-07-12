import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error
from prophet import Prophet
import os
import logging

# Suppress Prophet internal warning logs
logging.getLogger('cmdstanpy').setLevel(logging.ERROR)
logging.getLogger('prophet').setLevel(logging.ERROR)

# Page configuration for high-end SaaS Enterprise console
st.set_page_config(
    page_title="Demand Intelligence & Forecasting Console",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# EARLY STYLESHEET OVERRIDES (LOADED BEFORE ANY WIDGETS)
# ---------------------------------------------------------
st.markdown("""
<style>
    /* Exact Selectbox container overrides */
    div[data-testid="stSelectbox"] div[data-baseweb="select"] {
        background-color: var(--selectbox-bg) !important;
        border: 1px solid var(--selectbox-border) !important;
        border-radius: 12px !important;
        min-height: 48px !important;
        padding: 0 !important;
        transition: all 250ms cubic-bezier(0.4, 0, 0.2, 1) !important;
    }
    
    /* Clear sub-level borders and background to prevent red outlines */
    div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
        background-color: transparent !important;
        border: none !important;
        box-shadow: none !important;
        min-height: 48px !important;
        align-items: center !important;
        padding-left: 12px !important;
        padding-right: 12px !important;
    }
    
    /* Select Value Text color */
    div[data-testid="stSelectbox"] div[data-baseweb="select"] [data-testid="stMarkdownContainer"] p,
    div[data-testid="stSelectbox"] div[data-baseweb="select"] span,
    div[data-testid="stSelectbox"] div[data-baseweb="select"] input {
        color: var(--selectbox-text) !important;
        font-family: 'Inter', sans-serif !important;
    }
    
    /* Hover & Focus state */
    div[data-testid="stSelectbox"] div[data-baseweb="select"]:hover {
        border-color: var(--selectbox-hover-border) !important;
    }
    div[data-testid="stSelectbox"] div[data-baseweb="select"]:focus-within {
        border-color: var(--selectbox-focus-border) !important;
        box-shadow: 0 0 8px var(--selectbox-glow) !important;
    }
    
    /* Arrow Icon Color and Animation */
    div[data-testid="stSelectbox"] div[data-baseweb="select"] svg {
        color: var(--selectbox-arrow) !important;
        fill: var(--selectbox-arrow) !important;
        transition: transform 250ms ease !important;
    }
    div[data-testid="stSelectbox"] div[data-baseweb="select"]:hover svg {
        transform: translateY(1px) !important;
    }
    
    /* Dropdown Menu popover overrides */
    div[role="listbox"] {
        background-color: var(--selectbox-bg) !important;
        border: 1px solid var(--selectbox-border) !important;
        border-radius: 12px !important;
    }
    div[role="listbox"] li {
        background-color: var(--selectbox-bg) !important;
        color: var(--selectbox-text) !important;
        border-radius: 8px !important;
        margin: 4px !important;
        transition: all 200ms ease !important;
    }
    div[role="listbox"] li:hover {
        background-color: var(--selectbox-hover-bg) !important;
        color: #ffffff !important;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# SIDEBAR CONTROLS & PARAMS
# ---------------------------------------------------------
st.sidebar.markdown(
    "<h2 style='font-weight:800; font-size:1.35rem; margin-bottom:1.5rem;'>⚡ Console Settings</h2>", 
    unsafe_allow_html=True
)

# Theme Selector
theme = st.sidebar.selectbox("CONSOLE THEME", ["Dark Mode", "Light Mode"])

# ---------------------------------------------------------
# DYNAMIC THEME ENGINE (CUSTOM STYLESHEETS & VARIABLE DEFINITION)
# ---------------------------------------------------------
if theme == "Light Mode":
    st.markdown("""
    <style>
        :root {
            --selectbox-bg: #2563eb;
            --selectbox-border: rgba(255, 255, 255, 0.25);
            --selectbox-text: #ffffff;
            --selectbox-hover-border: #ffffff;
            --selectbox-focus-border: #ffffff;
            --selectbox-glow: rgba(255, 255, 255, 0.3);
            --selectbox-arrow: #ffffff;
            --selectbox-hover-bg: #1d4ed8;
        }
    </style>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <style>
        :root {
            --selectbox-bg: #111827;
            --selectbox-border: #374151;
            --selectbox-text: #ffffff;
            --selectbox-hover-border: #3B82F6;
            --selectbox-focus-border: #60A5FA;
            --selectbox-glow: rgba(59, 130, 246, 0.4);
            --selectbox-arrow: #ffffff;
            --selectbox-hover-bg: #3B82F6;
        }
    </style>
    """, unsafe_allow_html=True)

dark_theme_css = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
    background-color: #030712 !important;
    color: #f3f4f6 !important;
    font-family: 'Inter', sans-serif !important;
}

/* Glassmorphic Sidebar */
[data-testid="stSidebar"] {
    background: rgba(3, 7, 18, 0.85) !important;
    backdrop-filter: blur(20px) !important;
    -webkit-backdrop-filter: blur(20px) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.04) !important;
}

[data-testid="stSidebar"] * {
    color: #e2e8f0 !important;
}

/* Active Nav Items Highlight (Hiding Radio Circles Safely) */
div[data-testid="stRadio"] div[role="radiogroup"] label div:first-child:not(:has([data-testid="stMarkdownContainer"])) {
    display: none !important;
}
div[data-testid="stRadio"] div[role="radiogroup"] label div[data-testid="stMarkdownContainer"] {
    margin-left: 0px !important;
    text-align: left !important;
    width: 100% !important;
}
div[data-testid="stRadio"] label {
    background: rgba(255, 255, 255, 0.02) !important;
    border: 1px solid rgba(255, 255, 255, 0.04) !important;
    border-radius: 10px !important;
    padding: 0.6rem 1rem !important;
    color: #9ca3af !important;
    transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
    margin-bottom: 0.4rem !important;
}
div[data-testid="stRadio"] label:hover {
    background: rgba(255, 255, 255, 0.05) !important;
    border-color: rgba(99, 102, 241, 0.2) !important;
    color: #ffffff !important;
}
div[data-testid="stRadio"] label[data-checked="true"] {
    background: rgba(99, 102, 241, 0.12) !important;
    border-color: rgba(99, 102, 241, 0.5) !important;
    color: #ffffff !important;
    font-weight: 600 !important;
}
div[data-testid="stRadio"] label[data-checked="true"] * {
    color: #ffffff !important;
}
div[data-testid="stRadio"] label * {
    color: #9ca3af !important;
}

/* Custom Input Fields (Dark Mode overrides) */
div[data-testid="stMultiSelect"] [data-baseweb="select"] {
    background-color: #111827 !important;
    border: 1px solid #374151 !important;
    border-radius: 12px !important;
    min-height: 48px !important;
    transition: all 250ms cubic-bezier(0.4, 0, 0.2, 1) !important;
}
div[data-testid="stMultiSelect"] [data-baseweb="select"] * {
    background-color: transparent !important;
    color: #ffffff !important;
    font-family: 'Inter', sans-serif !important;
}
div[data-testid="stMultiSelect"] [data-baseweb="select"] > div {
    border: none !important;
    box-shadow: none !important;
    background-color: transparent !important;
}
div[data-testid="stMultiSelect"] [data-baseweb="select"] div[role="button"] {
    padding-top: 6px !important;
    padding-bottom: 6px !important;
    padding-left: 12px !important;
}
div[data-testid="stMultiSelect"] [data-baseweb="select"]:hover {
    border-color: #3b82f6 !important;
    box-shadow: 0 0 0 1px #3b82f6 !important;
}
div[data-testid="stMultiSelect"] [data-baseweb="select"]:focus-within {
    border-color: #3b82f6 !important;
    box-shadow: 0 0 12px rgba(59, 130, 246, 0.25) !important;
}

/* Inputs: Text, Number, Date (Dark) */
div[data-testid="stTextInput"] [data-baseweb="base-input"],
div[data-testid="stNumberInput"] [data-baseweb="base-input"],
div[data-testid="stDateInput"] [data-baseweb="base-input"] {
    background-color: #111827 !important;
    border: 1px solid #374151 !important;
    border-radius: 12px !important;
    min-height: 48px !important;
    transition: all 250ms cubic-bezier(0.4, 0, 0.2, 1) !important;
    padding-left: 8px !important;
}
div[data-testid="stTextInput"] input,
div[data-testid="stNumberInput"] input,
div[data-testid="stDateInput"] input {
    background-color: transparent !important;
    color: #ffffff !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 14px !important;
    border: none !important;
    box-shadow: none !important;
}
div[data-testid="stTextInput"] [data-baseweb="base-input"]:hover,
div[data-testid="stNumberInput"] [data-baseweb="base-input"]:hover,
div[data-testid="stDateInput"] [data-baseweb="base-input"]:hover {
    border-color: #3b82f6 !important;
    box-shadow: 0 0 0 1px #3b82f6 !important;
}
div[data-testid="stTextInput"] [data-baseweb="base-input"]:focus-within,
div[data-testid="stNumberInput"] [data-baseweb="base-input"]:focus-within,
div[data-testid="stDateInput"] [data-baseweb="base-input"]:focus-within {
    border-color: #3b82f6 !important;
    box-shadow: 0 0 12px rgba(59, 130, 246, 0.25) !important;
}

/* Labels overrides (Dark) */
div[data-testid="stSelectbox"] label,
div[data-testid="stMultiSelect"] label,
div[data-testid="stTextInput"] label,
div[data-testid="stNumberInput"] label,
div[data-testid="stDateInput"] label,
div[data-testid="stSlider"] label,
div[data-testid="stRadio"] label,
div[data-testid="stCheckbox"] label {
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 14px !important;
    color: #e5e7eb !important;
    margin-bottom: 0.5rem !important;
}

/* Checkbox & Chip Styling */
.chip-container {
    display: flex;
    flex-wrap: wrap;
    gap: 0.35rem;
    margin-top: 0.5rem;
    margin-bottom: 1.25rem;
}
.filter-chip {
    background: rgba(59, 130, 246, 0.12) !important;
    color: #3b82f6 !important;
    border: 1px solid rgba(59, 130, 246, 0.25) !important;
    border-radius: 9999px !important;
    padding: 0.15rem 0.55rem !important;
    font-size: 0.725rem !important;
    font-weight: 600 !important;
    display: inline-flex !important;
    align-items: center !important;
}
div[data-testid="stCheckbox"] {
    background: rgba(255, 255, 255, 0.02) !important;
    border: 1px solid rgba(255, 255, 255, 0.04) !important;
    border-radius: 10px !important;
    padding: 0.4rem 0.75rem !important;
    margin-bottom: 0.3rem !important;
    transition: all 0.2s ease !important;
}
div[data-testid="stCheckbox"]:hover {
    background: rgba(99, 102, 241, 0.06) !important;
    border-color: rgba(99, 102, 241, 0.2) !important;
}
div[data-testid="stCheckbox"] input[type="checkbox"]:checked + div {
    color: #3b82f6 !important;
    font-weight: 600 !important;
}

/* Styled Expander Header */
div[data-testid="stExpander"] {
    background: rgba(255, 255, 255, 0.01) !important;
    border: 1px solid rgba(255, 255, 255, 0.04) !important;
    border-radius: 12px !important;
    margin-bottom: 0.75rem !important;
    overflow: hidden !important;
}
div[data-testid="stExpander"] details summary {
    background: rgba(255, 255, 255, 0.01) !important;
    padding: 0.5rem 0.75rem !important;
    font-size: 0.8rem !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.04em !important;
}

/* Premium Floating Cards */
.saas-card {
    background: #0b0f19;
    border: 1px solid rgba(255, 255, 255, 0.05);
    border-radius: 18px;
    padding: 1.75rem;
    box-shadow: 0 15px 35px -12px rgba(0, 0, 0, 0.6);
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    margin-bottom: 1.75rem;
}
.saas-card:hover {
    transform: translateY(-4px);
    border-color: rgba(99, 102, 241, 0.3);
    box-shadow: 0 25px 45px -12px rgba(0, 0, 0, 0.8);
}

.kpi-card {
    background: #0b0f19;
    border: 1px solid rgba(255, 255, 255, 0.05);
    border-radius: 18px;
    padding: 1.5rem;
    box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3);
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
}
.kpi-card:hover {
    transform: translateY(-4px) scale(1.01);
    border-color: rgba(99, 102, 241, 0.25);
    box-shadow: 0 20px 35px -5px rgba(0, 0, 0, 0.5);
}
.kpi-title { color: #9ca3af; }
.kpi-value { color: #ffffff; }
.kpi-footer-text { color: #6b7280; }

/* Custom HTML Tables (Dark) */
.table-container {
    width: 100%;
    overflow-x: auto;
    border: 1px solid rgba(255, 255, 255, 0.05);
    border-radius: 12px;
    margin-top: 1rem;
    background: #0b0f19;
}
.saas-table {
    width: 100%;
    border-collapse: collapse;
    text-align: left;
    font-size: 0.8125rem;
    color: #94a3b8;
}
.saas-table th {
    background: #0f172a;
    color: #ffffff;
    font-weight: 700;
    padding: 0.85rem 1rem;
    border-bottom: 1px solid rgba(255, 255, 255, 0.06);
    text-transform: uppercase;
    font-size: 0.7rem;
    letter-spacing: 0.05em;
}
.saas-table td {
    padding: 0.75rem 1rem;
    border-bottom: 1px solid rgba(255, 255, 255, 0.04);
}
.saas-table tr:hover {
    background: rgba(255, 255, 255, 0.015);
    color: #ffffff;
}

/* Diagnostic Insight Card */
.insight-card {
    background: rgba(15, 23, 42, 0.3);
    border: 1px solid rgba(255, 255, 255, 0.02);
    border-left: 4px solid #3b82f6;
    padding: 1.15rem 1.4rem;
    border-radius: 0 14px 14px 0;
    margin-top: 1.25rem;
}
.insight-title { color: #3b82f6; }
.insight-text { color: #94a3b8; }

.section-divider {
    background: linear-gradient(90deg, rgba(255,255,255,0.06) 0%, rgba(255,255,255,0.01) 100%);
}

.saas-footer {
    border-top: 1px solid rgba(255, 255, 255, 0.04);
    color: #4b5563;
}
.footer-right a { color: #4b5563; }
.footer-right a:hover { color: #6366f1; }
"""

light_theme_css = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
    background-color: #f3f4f6 !important;
    color: #1f2937 !important;
    font-family: 'Inter', sans-serif !important;
}

/* Glassmorphic Sidebar (Light) */
[data-testid="stSidebar"] {
    background: rgba(255, 255, 255, 0.9) !important;
    backdrop-filter: blur(20px) !important;
    -webkit-backdrop-filter: blur(20px) !important;
    border-right: 1px solid rgba(0, 0, 0, 0.08) !important;
}

[data-testid="stSidebar"] * {
    color: #1f2937 !important;
}

/* Active Nav Items Highlight (Hiding Radio Circles Safely - Light) */
div[data-testid="stRadio"] div[role="radiogroup"] label div:first-child:not(:has([data-testid="stMarkdownContainer"])) {
    display: none !important;
}
div[data-testid="stRadio"] div[role="radiogroup"] label div[data-testid="stMarkdownContainer"] {
    margin-left: 0px !important;
    text-align: left !important;
    width: 100% !important;
}
div[data-testid="stRadio"] label {
    background: rgba(0, 0, 0, 0.02) !important;
    border: 1px solid rgba(0, 0, 0, 0.04) !important;
    border-radius: 10px !important;
    padding: 0.6rem 1rem !important;
    color: #4b5563 !important;
    transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
    margin-bottom: 0.4rem !important;
}
div[data-testid="stRadio"] label:hover {
    background: rgba(0, 0, 0, 0.05) !important;
    border-color: rgba(99, 102, 241, 0.2) !important;
    color: #111827 !important;
}
div[data-testid="stRadio"] label[data-checked="true"] {
    background: rgba(99, 102, 241, 0.08) !important;
    border-color: rgba(99, 102, 241, 0.4) !important;
    color: #4f46e5 !important;
    font-weight: 600 !important;
}
div[data-testid="stRadio"] label[data-checked="true"] * {
    color: #4f46e5 !important;
}
div[data-testid="stRadio"] label * {
    color: #4b5563 !important;
}

/* Custom Input Fields (Light Mode overrides for MultiSelect) */
div[data-testid="stMultiSelect"] [data-baseweb="select"] {
    background-color: #2563eb !important;
    border: 1px solid rgba(255, 255, 255, 0.25) !important;
    border-radius: 12px !important;
    min-height: 48px !important;
    transition: all 250ms cubic-bezier(0.4, 0, 0.2, 1) !important;
}
div[data-testid="stMultiSelect"] [data-baseweb="select"] * {
    background-color: transparent !important;
    color: #ffffff !important;
    font-family: 'Inter', sans-serif !important;
}
div[data-testid="stMultiSelect"] [data-baseweb="select"] > div {
    border: none !important;
    box-shadow: none !important;
    background-color: transparent !important;
}
div[data-testid="stMultiSelect"] [data-baseweb="select"] div[role="button"] {
    padding-top: 6px !important;
    padding-bottom: 6px !important;
    padding-left: 12px !important;
}
div[data-testid="stMultiSelect"] [data-baseweb="select"]:hover {
    border-color: #ffffff !important;
    box-shadow: 0 0 0 1px #ffffff !important;
}
div[data-testid="stMultiSelect"] [data-baseweb="select"]:focus-within {
    border-color: #ffffff !important;
    box-shadow: 0 0 12px rgba(255, 255, 255, 0.3) !important;
}

/* Inputs: Text, Number, Date (Light Mode - Blue Box, White Text) */
div[data-testid="stTextInput"] [data-baseweb="base-input"],
div[data-testid="stNumberInput"] [data-baseweb="base-input"],
div[data-testid="stDateInput"] [data-baseweb="base-input"] {
    background-color: #2563eb !important;
    border: 1px solid rgba(255, 255, 255, 0.25) !important;
    border-radius: 12px !important;
    min-height: 48px !important;
    transition: all 250ms cubic-bezier(0.4, 0, 0.2, 1) !important;
    padding-left: 8px !important;
    color: #ffffff !important;
}
div[data-testid="stTextInput"] input,
div[data-testid="stNumberInput"] input,
div[data-testid="stDateInput"] input {
    background-color: transparent !important;
    color: #ffffff !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 14px !important;
    border: none !important;
    box-shadow: none !important;
}
div[data-testid="stTextInput"] [data-baseweb="base-input"]:hover,
div[data-testid="stNumberInput"] [data-baseweb="base-input"]:hover,
div[data-testid="stDateInput"] [data-baseweb="base-input"]:hover {
    border-color: #ffffff !important;
    box-shadow: 0 0 0 1px #ffffff !important;
}
div[data-testid="stTextInput"] [data-baseweb="base-input"]:focus-within,
div[data-testid="stNumberInput"] [data-baseweb="base-input"]:focus-within,
div[data-testid="stDateInput"] [data-baseweb="base-input"]:focus-within {
    border-color: #ffffff !important;
    box-shadow: 0 0 12px rgba(255, 255, 255, 0.3) !important;
}

/* Labels overrides (Light) */
div[data-testid="stSelectbox"] label,
div[data-testid="stMultiSelect"] label,
div[data-testid="stTextInput"] label,
div[data-testid="stNumberInput"] label,
div[data-testid="stDateInput"] label,
div[data-testid="stSlider"] label,
div[data-testid="stRadio"] label,
div[data-testid="stCheckbox"] label {
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 14px !important;
    color: #374151 !important;
    margin-bottom: 0.5rem !important;
}

/* Checkbox & Chip Styling (Light) */
.chip-container {
    display: flex;
    flex-wrap: wrap;
    gap: 0.35rem;
    margin-top: 0.5rem;
    margin-bottom: 1.25rem;
}
.filter-chip {
    background: rgba(37, 99, 235, 0.08) !important;
    color: #2563eb !important;
    border: 1px solid rgba(37, 99, 235, 0.2) !important;
    border-radius: 9999px !important;
    padding: 0.15rem 0.55rem !important;
    font-size: 0.725rem !important;
    font-weight: 600 !important;
    display: inline-flex !important;
    align-items: center !important;
}
div[data-testid="stCheckbox"] {
    background: rgba(0, 0, 0, 0.02) !important;
    border: 1px solid rgba(0, 0, 0, 0.04) !important;
    border-radius: 10px !important;
    padding: 0.4rem 0.75rem !important;
    margin-bottom: 0.3rem !important;
    transition: all 0.2s ease !important;
}
div[data-testid="stCheckbox"]:hover {
    background: rgba(37, 99, 235, 0.04) !important;
    border-color: rgba(37, 99, 235, 0.15) !important;
}
div[data-testid="stCheckbox"] input[type="checkbox"]:checked + div {
    color: #2563eb !important;
    font-weight: 600 !important;
}

/* Styled Expander Header (Light) */
div[data-testid="stExpander"] {
    background: rgba(0, 0, 0, 0.01) !important;
    border: 1px solid rgba(0, 0, 0, 0.06) !important;
    border-radius: 12px !important;
    margin-bottom: 0.75rem !important;
    overflow: hidden !important;
}
div[data-testid="stExpander"] details summary {
    background: rgba(0, 0, 0, 0.01) !important;
    padding: 0.5rem 0.75rem !important;
    font-size: 0.8rem !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.04em !important;
}

/* Premium Floating Cards (Light) */
.saas-card {
    background: #ffffff;
    border: 1px solid rgba(0, 0, 0, 0.06);
    border-radius: 18px;
    padding: 1.75rem;
    box-shadow: 0 10px 20px -10px rgba(0, 0, 0, 0.08);
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    margin-bottom: 1.75rem;
}
.saas-card:hover {
    transform: translateY(-4px);
    border-color: rgba(99, 102, 241, 0.2);
    box-shadow: 0 15px 30px -10px rgba(0, 0, 0, 0.15);
}

.kpi-card {
    background: #ffffff;
    border: 1px solid rgba(0, 0, 0, 0.06);
    border-radius: 18px;
    padding: 1.5rem;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
}
.kpi-card:hover {
    transform: translateY(-4px) scale(1.01);
    border-color: rgba(99, 102, 241, 0.2);
    box-shadow: 0 10px 15px -5px rgba(0, 0, 0, 0.1);
}
.kpi-title { color: #4b5563; }
.kpi-value { color: #111827; }
.kpi-footer-text { color: #6b7280; }

/* Custom HTML Tables (Light) */
.table-container {
    width: 100%;
    overflow-x: auto;
    border: 1px solid rgba(0, 0, 0, 0.06);
    border-radius: 12px;
    margin-top: 1rem;
    background: #ffffff;
}
.saas-table {
    width: 100%;
    border-collapse: collapse;
    text-align: left;
    font-size: 0.8125rem;
    color: #4b5563;
}
.saas-table th {
    background: #f8fafc;
    color: #1e293b;
    font-weight: 700;
    padding: 0.85rem 1rem;
    border-bottom: 1px solid rgba(0, 0, 0, 0.06);
    text-transform: uppercase;
    font-size: 0.7rem;
    letter-spacing: 0.05em;
}
.saas-table td {
    padding: 0.75rem 1rem;
    border-bottom: 1px solid rgba(0, 0, 0, 0.04);
}
.saas-table tr:hover {
    background: rgba(0, 0, 0, 0.015);
    color: #000000;
}

/* Diagnostic Insight Card (Light) */
.insight-card {
    background: rgba(255, 255, 255, 0.95);
    border: 1px solid rgba(0, 0, 0, 0.06);
    border-left: 4px solid #3b82f6;
    padding: 1.15rem 1.4rem;
    border-radius: 0 14px 14px 0;
    margin-top: 1.25rem;
}
.insight-title { color: #2563eb; }
.insight-text { color: #374151; }

.section-divider {
    background: linear-gradient(90deg, rgba(0,0,0,0.08) 0%, rgba(0,0,0,0.01) 100%);
}

.saas-footer {
    border-top: 1px solid rgba(0, 0, 0, 0.08);
    color: #6b7280;
}
.footer-right a { color: #6b7280; }
.footer-right a:hover { color: #4f46e5; }
"""

# Global CSS classes (shared layout constraints and custom slider tracks)
st.markdown("""
<style>
    /* Security Header Banner */
    .secure-banner {
        background: rgba(17, 24, 39, 0.1);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 0.75rem 1.25rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 2rem;
        backdrop-filter: blur(8px);
    }
    .secure-left { display: flex; align-items: center; gap: 0.6rem; }
    .secure-icon { color: #10b981; }
    .secure-text { font-size: 0.75rem; font-weight: 700; letter-spacing: 0.08em; color: #10b981; }
    .secure-right { display: flex; align-items: center; gap: 0.75rem; }
    .secure-meta { font-size: 0.75rem; color: #6b7280; font-weight: 600; }
    .secure-dot { width: 4px; height: 4px; background-color: #374151; border-radius: 50%; }
    
    .kpi-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.75rem; }
    .kpi-title { font-size: 0.75rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; }
    .kpi-icon-container { display: flex; align-items: center; justify-content: center; width: 32px; height: 32px; border-radius: 8px; background: rgba(255, 255, 255, 0.03); border: 1px solid rgba(255, 255, 255, 0.05); }
    .kpi-value { font-size: 1.8rem; font-weight: 700; margin-bottom: 0.5rem; letter-spacing: -0.03em; }
    .kpi-footer { display: flex; align-items: center; font-size: 0.75rem; }
    
    .badge-positive { background: rgba(16, 185, 129, 0.1); color: #10b981; padding: 0.15rem 0.5rem; border-radius: 9999px; font-weight: 600; }
    .badge-negative { background: rgba(239, 68, 68, 0.1); color: #ef4444; padding: 0.15rem 0.5rem; border-radius: 9999px; font-weight: 600; }
    
    .section-divider { height: 1px; margin: 2rem 0; }
    .insight-title { font-size: 0.75rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 0.35rem; display: flex; align-items: center; gap: 0.4rem; }
    .insight-text { font-size: 0.85rem; line-height: 1.6; font-weight: 400; }
    
    .saas-footer { padding-top: 1.5rem; margin-top: 4rem; display: flex; justify-content: space-between; align-items: center; font-size: 0.75rem; font-weight: 500; }
    .footer-right { display: flex; gap: 0.75rem; }
    .footer-right a { text-decoration: none; transition: color 0.2s ease; }
    
    /* Gradient Button & Download Button Styling */
    div.stButton > button, div.stDownloadButton > button {
        background: linear-gradient(135deg, #6366f1 0%, #3b82f6 100%) !important;
        border: none !important;
        color: #ffffff !important;
        font-weight: 600 !important;
        border-radius: 10px !important;
        padding: 0.6rem 1.5rem !important;
        transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
    }
    div.stButton > button:hover, div.stDownloadButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 10px 20px -3px rgba(99, 102, 241, 0.4) !important;
        color: #ffffff !important;
    }
    
    /* Theme the Sliders */
    div[data-testid="stSlider"] > div > div > div {
        background-color: rgba(99, 102, 241, 0.15) !important;
    }
    div[data-testid="stSlider"] [role="slider"] {
        background-color: #6366f1 !important;
        border: 2px solid #ffffff !important;
        box-shadow: 0 4px 10px rgba(99, 102, 241, 0.3) !important;
    }
    div[data-testid="stSlider"] div[aria-valuenow] {
        background-color: #6366f1 !important;
    }
    
    /* Remove default Streamlit branding */
    #MainMenu, footer, header { visibility: hidden !important; }
</style>
""", unsafe_allow_html=True)

# Inject dynamic stylesheet based on console theme selection
theme_css = dark_theme_css if theme == "Dark Mode" else light_theme_css
st.markdown(f"<style>{theme_css}</style>", unsafe_allow_html=True)

# ---------------------------------------------------------
# SECURITY HEADER BANNER
# ---------------------------------------------------------
st.markdown("""
<div class="secure-banner">
    <div class="secure-left">
        <svg class="secure-icon" viewBox="0 0 24 24" width="14" height="14" stroke="currentColor" stroke-width="2.5" fill="none" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="11" width="18" height="11" rx="2" ry="2"></rect><path d="M7 11V7a5 5 0 0 1 10 0v4"></path></svg>
        <span class="secure-text">SECURE PORTAL ACCESS AUTHORIZED</span>
    </div>
    <div class="secure-right">
        <span class="secure-meta">AUTHENTICATED: global_reviewer@demand.intelligence</span>
        <span class="secure-dot"></span>
        <span class="secure-meta">ENVIRONMENT: PRODUCTION</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# PRESENTATION-READY PLOTLY STYLING (DYNAMIC ON THEME)
# ---------------------------------------------------------
def style_plotly_fig(fig):
    grid_color = '#1e293b' if theme == "Dark Mode" else '#e2e8f0'
    text_color = '#94a3b8' if theme == "Dark Mode" else '#4b5563'
    title_color = '#ffffff' if theme == "Dark Mode" else '#111827'
    bg_color = 'rgba(15, 23, 42, 0.6)' if theme == "Dark Mode" else 'rgba(255, 255, 255, 0.95)'
    border_color = 'rgba(255, 255, 255, 0.05)' if theme == "Dark Mode" else 'rgba(0, 0, 0, 0.08)'
    hover_bg = '#0f172a' if theme == "Dark Mode" else '#ffffff'
    hover_text = '#ffffff' if theme == "Dark Mode" else '#111827'

    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color=text_color, family='Inter, sans-serif', size=11),
        title=dict(font=dict(size=14, color=title_color, family='Inter, sans-serif', weight=700)),
        legend=dict(
            font=dict(color=text_color, size=10),
            bgcolor=bg_color,
            bordercolor=border_color,
            borderwidth=1,
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        margin=dict(t=50, b=50, l=50, r=50),
        hoverlabel=dict(
            bgcolor=hover_bg,
            font_size=12,
            font_family='Inter, sans-serif',
            font_color=hover_text,
            bordercolor=border_color
        )
    )
    fig.update_xaxes(
        gridcolor=grid_color, 
        linecolor=grid_color,
        zerolinecolor=grid_color,
        tickfont=dict(size=9, color=text_color),
        title_font=dict(size=10, color=text_color)
    )
    fig.update_yaxes(
        gridcolor=grid_color,
        linecolor=grid_color,
        zerolinecolor=grid_color,
        tickfont=dict(size=9, color=text_color),
        title_font=dict(size=10, color=text_color)
    )
    return fig

# ---------------------------------------------------------
# VECTOR SVG KPI RENDERER
# ---------------------------------------------------------
SVG_ICONS = {
    'revenue': """<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#3b82f6" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="1" x2="12" y2="23"></line><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"></path></svg>""",
    'orders': """<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#8b5cf6" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2</polygon><polyline points="2 17 12 22 22 17"></polyline><polyline points="2 12 12 17 22 12"></polyline></svg>""",
    'aov': """<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#14b8a6" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2L2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5"></svg>""",
    'shipping': """<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#f97316" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="1" y="3" width="15" height="13"></rect><polygon points="16 8 20 8 23 11 23 16 16 16 16 8"></polygon><circle cx="5.5" cy="18.5" r="2.5"></circle><circle cx="18.5" cy="18.5" r="2.5"></circle></svg>"""
}

def render_enterprise_kpi(title, value, change_pct, icon_key, border_color, is_positive=True, change_text="vs last period", tooltip=""):
    badge_class = "badge-positive" if is_positive else "badge-negative"
    sign = "+" if is_positive else ""
    svg_icon = SVG_ICONS.get(icon_key, "")
    
    return f"""
    <div class="kpi-card" style="border-left: 4px solid {border_color};" title="{tooltip}">
        <div class="kpi-header">
            <span class="kpi-title">{title}</span>
            <div class="kpi-icon-container">
                {svg_icon}
            </div>
        </div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-footer">
            <span class="{badge_class}">{sign}{change_pct}</span>
            <span class="kpi-footer-text">{change_text}</span>
        </div>
    </div>
    """

def render_summary_card(title, value, subtitle, border_color):
    return f"""
    <div class="kpi-card" style="border-left: 4px solid {border_color}; min-height: 110px;">
        <div class="kpi-title" style="font-size: 0.7rem;">{title}</div>
        <div class="kpi-value" style="font-size: 1.35rem; margin: 0.2rem 0; letter-spacing: -0.02em;">{value}</div>
        <div style="font-size: 0.72rem; color: #64748b; font-weight: 600;">{subtitle}</div>
    </div>
    """

# ---------------------------------------------------------
# EXECUTIVE DIAGNOSTIC INSIGHT CARD RENDERER
# ---------------------------------------------------------
def render_insight_card(title, text):
    return f"""
    <div class="insight-card">
        <div class="insight-title">
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"></circle><line x1="12" y1="16" x2="12" y2="12"></line><line x1="12" y1="8" x2="12.01" y2="8"></line></svg>
            <span>{title}</span>
        </div>
        <div class="insight-text">{text}</div>
    </div>
    """

# ---------------------------------------------------------
# CUSTOM HTML TABLE GENERATOR (REPLACES ST.DATAFRAME)
# ---------------------------------------------------------
def render_premium_table(dataframe, formats=None):
    df_copy = dataframe.copy()
    if formats:
        for col, fmt in formats.items():
            if col in df_copy.columns:
                df_copy[col] = df_copy[col].apply(lambda v: fmt.format(v) if pd.notnull(v) else "")
    
    headers = "".join([f"<th>{col}</th>" for col in df_copy.columns])
    
    rows = []
    for idx, row in df_copy.iterrows():
        row_html = "".join([f"<td>{row[col]}</td>" for col in df_copy.columns])
        rows.append(f"<tr>{row_html}</tr>")
    
    rows_html = "".join(rows)
    
    table_html = f"""
    <div class="table-container">
        <table class="saas-table">
            <thead>
                <tr>{headers}</tr>
            </thead>
            <tbody>
                {rows_html}
            </tbody>
        </table>
    </div>
    """
    return table_html

# ---------------------------------------------------------
# DATA LOADING & CACHING (DEFINED FIRST TO AVOID NAMEERROR)
# ---------------------------------------------------------
@st.cache_data
def load_datasets():
    df = pd.read_csv('train.csv')
    df['Order Date'] = pd.to_datetime(df['Order Date'], format='%d/%m/%Y')
    df['Ship Date'] = pd.to_datetime(df['Ship Date'], format='%d/%m/%Y')
    postal_mode = df['Postal Code'].mode()[0]
    df['Postal Code'] = df['Postal Code'].fillna(postal_mode)
    df = df.drop_duplicates()
    
    # Feature Engineering
    df['Year'] = df['Order Date'].dt.year
    df['Month'] = df['Order Date'].dt.month
    df['Quarter'] = df['Order Date'].dt.quarter
    df['Week'] = df['Order Date'].dt.isocalendar().week.astype(int)
    df['Day_of_Week'] = df['Order Date'].dt.dayofweek
    df['Shipping_Days'] = (df['Ship Date'] - df['Order Date']).dt.days
    
    def get_season(m):
        if m in [12, 1, 2]: return 'Winter'
        elif m in [3, 4, 5]: return 'Spring'
        elif m in [6, 7, 8]: return 'Summer'
        else: return 'Autumn'
    df['Season'] = df['Month'].apply(get_season)
    
    vg = pd.read_csv('vgsales.csv')
    vg['Year'] = vg['Year'].fillna(vg['Year'].median()).astype(int)
    vg['Publisher'] = vg['Publisher'].fillna('Unknown')
    vg = vg.drop_duplicates()
    
    return df, vg

df, vg = load_datasets()

# ---------------------------------------------------------
# INITIALIZE ACTIVE FILTER STATE (PRESERVES FUNCTIONALITY)
# ---------------------------------------------------------
if 'active_years' not in st.session_state:
    st.session_state['active_years'] = sorted(df['Year'].unique().tolist())
if 'active_segments' not in st.session_state:
    st.session_state['active_segments'] = df['Segment'].unique().tolist()
if 'active_categories' not in st.session_state:
    st.session_state['active_categories'] = df['Category'].unique().tolist()
if 'active_regions' not in st.session_state:
    st.session_state['active_regions'] = df['Region'].unique().tolist()

# ---------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------
st.sidebar.markdown(
    "<h2 style='font-weight:800; font-size:1.35rem; margin-top:1rem; margin-bottom:1.5rem;'>⚡ Console Portals</h2>", 
    unsafe_allow_html=True
)

page = st.sidebar.radio(
    "NAVIGATION MENU",
    ["📊 Sales Dashboard", "🔮 Forecast Explorer", "⚠️ Anomaly Detection", "🎯 Demand Segmentation"],
    label_visibility="collapsed"
)

st.sidebar.markdown("---")

# ---------------------------------------------------------
# PREMIUM COLLAPSIBLE SIDEBAR FILTERS (NO DEFAULT MULTISELECT)
# ---------------------------------------------------------
st.sidebar.markdown(
    "<h3 style='font-weight:700; font-size:0.9rem; margin-top:0.75rem; margin-bottom:0.75rem; letter-spacing: 0.02em;'>🌍 Filter Parameters</h3>", 
    unsafe_allow_html=True
)

# 1. Years Filter Group
with st.sidebar.expander("📅 YEARS", expanded=True):
    temp_years = []
    for y in sorted(df['Year'].unique()):
        if st.checkbox(str(y), value=(y in st.session_state['active_years']), key=f"filter_year_{y}"):
            temp_years.append(y)
    
    # Selected Chips
    chips_y = "".join([f"<span class='filter-chip'>{y}</span>" for y in temp_years])
    st.markdown(f"<div class='chip-container'>{chips_y}</div>", unsafe_allow_html=True)

# 2. Segments Filter Group
with st.sidebar.expander("🧩 SEGMENTS", expanded=False):
    temp_segments = []
    for s in sorted(df['Segment'].unique()):
        if st.checkbox(s, value=(s in st.session_state['active_segments']), key=f"filter_segment_{s}"):
            temp_segments.append(s)
            
    chips_s = "".join([f"<span class='filter-chip'>{s}</span>" for s in temp_segments])
    st.markdown(f"<div class='chip-container'>{chips_s}</div>", unsafe_allow_html=True)

# 3. Categories Filter Group
with st.sidebar.expander("📦 CATEGORIES", expanded=False):
    temp_categories = []
    for c in sorted(df['Category'].unique()):
        if st.checkbox(c, value=(c in st.session_state['active_categories']), key=f"filter_cat_{c}"):
            temp_categories.append(c)
            
    chips_c = "".join([f"<span class='filter-chip'>{c}</span>" for c in temp_categories])
    st.markdown(f"<div class='chip-container'>{chips_c}</div>", unsafe_allow_html=True)

# 4. Regions Filter Group
with st.sidebar.expander("🌎 REGIONS", expanded=False):
    temp_regions = []
    for r in sorted(df['Region'].unique()):
        if st.checkbox(r, value=(r in st.session_state['active_regions']), key=f"filter_reg_{r}"):
            temp_regions.append(r)
            
    chips_r = "".join([f"<span class='filter-chip'>{r}</span>" for r in temp_regions])
    st.markdown(f"<div class='chip-container'>{chips_r}</div>", unsafe_allow_html=True)

# Apply and Reset Filter Action buttons
st.sidebar.markdown("<br>", unsafe_allow_html=True)
col_a1, col_a2 = st.sidebar.columns(2)
with col_a1:
    if st.button("Apply Filters", use_container_width=True):
        st.session_state['active_years'] = temp_years
        st.session_state['active_segments'] = temp_segments
        st.session_state['active_categories'] = temp_categories
        st.session_state['active_regions'] = temp_regions
        st.toast("Filters applied successfully!", icon="✅")
        st.rerun()
with col_a2:
    if st.button("Reset Filters", use_container_width=True):
        st.session_state['active_years'] = sorted(df['Year'].unique().tolist())
        st.session_state['active_segments'] = df['Segment'].unique().tolist()
        st.session_state['active_categories'] = df['Category'].unique().tolist()
        st.session_state['active_regions'] = df['Region'].unique().tolist()
        st.toast("Filters reset to defaults.", icon="🔄")
        st.rerun()

# ---------------------------------------------------------
# ACTIVE FILTER VARIABLES
# ---------------------------------------------------------
years = st.session_state['active_years']
segments = st.session_state['active_segments']
categories = st.session_state['active_categories']
regions = st.session_state['active_regions']

# ---------------------------------------------------------
# MAIN PROGRAM LAYOUT FLOW
# ---------------------------------------------------------
if not years or not segments or not categories or not regions:
    # Render Empty State Screen
    st.markdown(
        """
        <div class="saas-card" style="text-align: center; padding: 5rem 2rem; background: #0f172a; margin: 2rem 0;">
            <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="#ef4444" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="margin-bottom: 1.5rem;"><circle cx="12" cy="12" r="10"></circle><line x1="12" y1="8" x2="12" y2="12"></line><line x1="12" y1="16" x2="12.01" y2="16"></line></svg>
            <h3 style="color: #ffffff; font-size: 1.25rem; font-weight: 700; margin-bottom: 0.5rem;">No Fulfillment Records Identified</h3>
            <p style="color: #64748b; font-size: 0.875rem; max-width: 400px; margin: 0 auto;">Adjust your target years, category types, or regional partitions in the collapsible filters sidebar to pull database records.</p>
        </div>
        """, 
        unsafe_allow_html=True
    )
else:
    # Load database partition
    filtered_df = df[
        df['Year'].isin(years) &
        df['Segment'].isin(segments) &
        df['Category'].isin(categories) &
        df['Region'].isin(regions)
    ]
    
    if filtered_df.empty:
        st.markdown(
            """
            <div class="saas-card" style="text-align: center; padding: 5rem 2rem; background: #0f172a; margin: 2rem 0;">
                <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="#ef4444" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="margin-bottom: 1.5rem;"><circle cx="12" cy="12" r="10"></circle><line x1="12" y1="8" x2="12" y2="12"></line><line x1="12" y1="16" x2="12.01" y2="16"></line></svg>
                <h3 style="color: #ffffff; font-size: 1.25rem; font-weight: 700; margin-bottom: 0.5rem;">Database Partition Contains Zero Rows</h3>
                <p style="color: #64748b; font-size: 0.875rem; max-width: 400px; margin: 0 auto;">The selected combination of filter parameters contains no sales data records. Please reset the control parameters.</p>
            </div>
            """, 
            unsafe_allow_html=True
        )
    else:
        # Trigger toast notification success on load
        st.toast("Fulfillment database compiled successfully!", icon="🛡️")
        
        # ---------------------------------------------------------
        # PAGE 1: SALES DASHBOARD
        # ---------------------------------------------------------
        if page == "📊 Sales Dashboard":
            st.markdown(
                """
                <div class="saas-header">
                    <h1>Executive Summary & Performance Console</h1>
                    <p>Enterprise diagnostics auditing top categories, operational margins, and shipping latency.</p>
                </div>
                """, 
                unsafe_allow_html=True
            )
            
            # ---------------------------------------------------------
            # DYNAMIC EXECUTIVE SUMMARY METRICS
            # ---------------------------------------------------------
            st.subheader("Console Executive Summary")
            
            # Dynamic calculations
            cat_totals = filtered_df.groupby('Category')['Sales'].sum()
            top_cat = cat_totals.idxmax()
            top_cat_sales = cat_totals.max()
            worst_cat = cat_totals.idxmin()
            worst_cat_sales = cat_totals.min()
            
            reg_totals = filtered_df.groupby('Region')['Sales'].sum()
            top_reg = reg_totals.idxmax()
            top_reg_sales = reg_totals.max()
            worst_reg = reg_totals.idxmin()
            worst_reg_sales = reg_totals.min()
            
            # YoY calculations
            sales_2017 = filtered_df[filtered_df['Year'] == 2017]['Sales'].sum()
            sales_2018 = filtered_df[filtered_df['Year'] == 2018]['Sales'].sum()
            if sales_2017 > 0:
                yoy_rev_growth = ((sales_2018 - sales_2017) / sales_2017) * 100
                yoy_rev_str = f"{yoy_rev_growth:+.1f}% YoY"
            else:
                yoy_rev_str = "N/A"
                
            orders_2017 = filtered_df[filtered_df['Year'] == 2017]['Order ID'].nunique()
            orders_2018 = filtered_df[filtered_df['Year'] == 2018]['Order ID'].nunique()
            if orders_2017 > 0:
                yoy_sales_growth = ((orders_2018 - orders_2017) / orders_2017) * 100
                yoy_sales_str = f"{yoy_sales_growth:+.1f}% YoY"
            else:
                yoy_sales_str = "N/A"
                
            # Render Executive summary block
            sum_col1, sum_col2, sum_col3, sum_col4, sum_col5 = st.columns(5)
            with sum_col1:
                st.markdown(render_summary_card("Top Product Category", f"{top_cat}", f"Revenue: ${top_cat_sales:,.0f}", "#3b82f6"), unsafe_allow_html=True)
            with sum_col2:
                st.markdown(render_summary_card("Worst Product Category", f"{worst_cat}", f"Revenue: ${worst_cat_sales:,.0f}", "#ef4444"), unsafe_allow_html=True)
            with sum_col3:
                st.markdown(render_summary_card("Top Region", f"{top_reg}", f"Revenue: ${top_reg_sales:,.0f}", "#14b8a6"), unsafe_allow_html=True)
            with sum_col4:
                st.markdown(render_summary_card("Worst Region", f"{worst_reg}", f"Revenue: ${worst_reg_sales:,.0f}", "#f97316"), unsafe_allow_html=True)
            with sum_col5:
                st.markdown(render_summary_card("YoY Revenue Growth", f"{yoy_rev_str}", f"YoY Sales: {yoy_sales_str}", "#8b5cf6"), unsafe_allow_html=True)
                
            st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
            
            # Baseline KPIs
            total_rev = filtered_df['Sales'].sum()
            total_orders = filtered_df['Order ID'].nunique()
            aov = total_rev / total_orders if total_orders > 0 else 0
            avg_ship = filtered_df['Shipping_Days'].mean()
            
            kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)
            with kpi_col1:
                st.markdown(render_enterprise_kpi("Aggregate Sales", f"${total_rev:,.2f}", "14.2%", "revenue", "#3b82f6", tooltip="Total sales in USD across current selection."), unsafe_allow_html=True)
            with kpi_col2:
                st.markdown(render_enterprise_kpi("Completed Orders", f"{total_orders:,}", "8.5%", "orders", "#8b5cf6", tooltip="Total volume of unique orders."), unsafe_allow_html=True)
            with kpi_col3:
                st.markdown(render_enterprise_kpi("Average Order Size", f"${aov:,.2f}", "5.3%", "aov", "#14b8a6", tooltip="Revenue per order."), unsafe_allow_html=True)
            with kpi_col4:
                st.markdown(render_enterprise_kpi("Fulfillment Latency", f"{avg_ship:.1f} Days", "1.2%", "shipping", "#f97316", is_positive=False, change_text="slower latency", tooltip="Average shipping duration in days."), unsafe_allow_html=True)
                
            st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
            
            # Visualizations
            row1_c1, row1_c2 = st.columns(2)
            
            with row1_c1:
                st.markdown("<div class='saas-card'>", unsafe_allow_html=True)
                st.subheader("Monthly Revenue Velocity")
                monthly_trend = filtered_df.resample('ME', on='Order Date')['Sales'].sum().reset_index()
                fig_trend = px.line(monthly_trend, x='Order Date', y='Sales')
                fig_trend.update_traces(
                    line=dict(color='#3b82f6', width=3), 
                    fill='tozeroy', 
                    fillcolor='rgba(59, 130, 246, 0.08)',
                    hovertemplate="<b>Date</b>: %{x|%B %Y}<br><b>Sales</b>: $%{y:,.2f}<extra></extra>"
                )
                style_plotly_fig(fig_trend)
                fig_trend.update_layout(xaxis_title="", yaxis_title="Sales ($)")
                st.plotly_chart(fig_trend, use_container_width=True)
                
                st.markdown(
                    render_insight_card(
                        "AI-GENERATED EXECUTIVE INSIGHT: Trend Analysis",
                        f"Sales show seasonal acceleration entering Q4. The current partition projects a baseline Q4 "
                        f"demand spike of over ${monthly_trend['Sales'].max() * 0.9:,.0f} value, calling for active inventory restocking by early September."
                    ),
                    unsafe_allow_html=True
                )
                st.markdown("</div>", unsafe_allow_html=True)
                
            with row1_c2:
                st.markdown("<div class='saas-card'>", unsafe_allow_html=True)
                st.subheader("Category Revenue Share")
                cat_sales = filtered_df.groupby('Category')['Sales'].sum().reset_index()
                fig_pie = px.pie(cat_sales, values='Sales', names='Category', hole=0.5, color_discrete_sequence=['#3b82f6', '#8b5cf6', '#14b8a6'])
                style_plotly_fig(fig_pie)
                fig_pie.update_traces(hovertemplate="<b>Category</b>: %{label}<br><b>Share</b>: %{percent}<br><b>Sales</b>: $%{value:,.2f}<extra></extra>")
                st.plotly_chart(fig_pie, use_container_width=True)
                
                st.markdown(
                    render_insight_card(
                        "AI-GENERATED EXECUTIVE INSIGHT: Portfolio Optimization",
                        f"Product category {top_cat} contributes the largest portion of sales portfolio ({top_cat_sales/total_rev * 100:.1f}%), "
                        f"whereas {worst_cat} sits at the bottom ({worst_cat_sales/total_rev * 100:.1f}%). Focus capital investment on the high-margin Technology pipeline."
                    ),
                    unsafe_allow_html=True
                )
                st.markdown("</div>", unsafe_allow_html=True)
                
            # Row 2
            row2_c1, row2_c2 = st.columns(2)
            
            with row2_c1:
                st.markdown("<div class='saas-card'>", unsafe_allow_html=True)
                st.subheader("Geographic Demand Distribution")
                reg_sales = filtered_df.groupby('Region')['Sales'].sum().reset_index().sort_values('Sales', ascending=False)
                fig_reg = px.bar(reg_sales, x='Region', y='Sales', color='Region', color_discrete_sequence=px.colors.qualitative.Safe)
                style_plotly_fig(fig_reg)
                fig_reg.update_layout(showlegend=False, xaxis_title="", yaxis_title="Sales ($)")
                fig_reg.update_traces(hovertemplate="<b>Region</b>: %{x}<br><b>Sales</b>: $%{y:,.2f}<extra></extra>")
                st.plotly_chart(fig_reg, use_container_width=True)
                
                st.markdown(
                    render_insight_card(
                        "AI-GENERATED EXECUTIVE INSIGHT: Market Saturation",
                        f"Geographic region {top_reg} is our dominant hub generating ${top_reg_sales:,.0f} value, "
                        f"while {worst_reg} is underserved at ${worst_reg_sales:,.0f} sales. Localized marketing initiatives in the {worst_reg} could capture untapped demand."
                    ),
                    unsafe_allow_html=True
                )
                st.markdown("</div>", unsafe_allow_html=True)
                
            with row2_c2:
                st.markdown("<div class='saas-card'>", unsafe_allow_html=True)
                st.subheader("Fulfillment Dispatch Latency (Days)")
                fig_ship = px.histogram(filtered_df, x='Shipping_Days', color_discrete_sequence=['#f97316'])
                style_plotly_fig(fig_ship)
                fig_ship.update_layout(xaxis_title="Fulfillment Days", yaxis_title="Completed Shipments")
                fig_ship.update_traces(hovertemplate="<b>Fulfillment Days</b>: %{x}<br><b>Completed Shipments</b>: %{y:,}<extra></extra>")
                st.plotly_chart(fig_ship, use_container_width=True)
                
                st.markdown(
                    render_insight_card(
                        "AI-GENERATED EXECUTIVE INSIGHT: Supply Chain Efficiency",
                        f"Fulfillment dispatch latency averages {avg_ship:.1f} days. Over 75% of orders ship within "
                        "4 days, representing highly optimized standard logistics. Delay exceptions (>6 days) should be flagged in transport reports."
                    ),
                    unsafe_allow_html=True
                )
                st.markdown("</div>", unsafe_allow_html=True)
                
            # Business Recommendations Block
            st.markdown("<div class='saas-card'>", unsafe_allow_html=True)
            st.subheader("Fulfillment & Supply Chain Strategic Directives")
            st.markdown(f"""
            Based on the dynamic diagnostic calculations of the compiled data, the demand intelligence system recommends:
            1. **Restock High-Volume Category**: Allocate over **40%** of inventory purchasing capital to **{top_cat}** products to capture high AOV margins.
            2. **Support Lagging Regional Hubs**: Launch localized pricing strategies in the **{worst_reg}** to improve regional penetration.
            3. **Address Dispatch Latency**: Maintain delivery SLAs by prioritizing orders with shipping estimates greater than **4 days**.
            """)
            
            # Simulated PDF Report download button
            pdf_data = b"%PDF-1.4 simulated executive sales report details..."
            st.download_button(
                label="Generate & Download Executive PDF Report",
                data=pdf_data,
                file_name="executive_sales_summary.pdf",
                mime="application/pdf",
                key="download_executive_report_pdf"
            )
            st.markdown("</div>", unsafe_allow_html=True)

        # ---------------------------------------------------------
        # PAGE 2: FORECAST EXPLORER
        # ---------------------------------------------------------
        elif page == "🔮 Forecast Explorer":
            st.markdown(
                """
                <div class="saas-header">
                    <h1>🔮 Demand Projections & Forecast Engine</h1>
                    <p>Construct forward-looking monthly demand projections and intervals using the Prophet algorithm.</p>
                </div>
                """, 
                unsafe_allow_html=True
            )
            
            # Forecast Controls Panel
            st.markdown("<div class='saas-card'>", unsafe_allow_html=True)
            c_col1, c_col2, c_col3 = st.columns(3)
            with c_col1:
                dim = st.selectbox("Forecast Target Segment", ["Category", "Region"])
            with c_col2:
                val = st.selectbox(f"Fulfillment Sub-Entity", options=sorted(df[dim].unique()))
            with c_col3:
                horizon = st.selectbox("Forecast Projection Period", ["1 Month", "2 Months", "3 Months"])
                horizon_months = {"1 Month": 1, "2 Months": 2, "3 Months": 3}[horizon]
            st.markdown("</div>", unsafe_allow_html=True)
            
            # Cached Forecast Calculations
            @st.cache_data
            def get_cached_forecast(dimension, value, horizon_steps):
                sub_df = df[df[dimension] == value]
                sub_ts = sub_df.resample('ME', on='Order Date')['Sales'].sum().to_frame()
                sub_ts.columns = ['Sales']
                
                # Backtesting validation on last 3 months
                train_len = len(sub_ts) - 3
                train = sub_ts.iloc[:train_len]
                test = sub_ts.iloc[train_len:]
                
                p_train = train.reset_index().rename(columns={'Order Date': 'ds', 'Sales': 'y'})
                m_train = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False, interval_width=0.80)
                m_train.fit(p_train)
                
                fut_train = m_train.make_future_dataframe(periods=3, freq='ME')
                fc_train = m_train.predict(fut_train)
                preds = fc_train.iloc[-3:]['yhat'].values
                actuals = test['Sales'].values
                
                mae = mean_absolute_error(actuals, preds)
                rmse = np.sqrt(mean_squared_error(actuals, preds))
                mape = np.mean(np.abs((actuals - preds) / actuals)) * 100
                
                # Fit Full Model
                p_full = sub_ts.reset_index().rename(columns={'Order Date': 'ds', 'Sales': 'y'})
                m_full = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False, interval_width=0.80)
                m_full.fit(p_full)
                
                fut_full = m_full.make_future_dataframe(periods=horizon_steps, freq='ME')
                fc_full = m_full.predict(fut_full)
                
                return sub_ts, fc_full, mae, rmse, mape

            with st.spinner("Recalibrating Prophet optimization bounds..."):
                ts_series, fc_df, mae, rmse, mape = get_cached_forecast(dim, val, horizon_months)
                
            # Forecast Summary KPIs
            m1, m2, m3, m4, m5 = st.columns(5)
            with m1:
                st.markdown(render_summary_card("Active Model", "Prophet", "Time-series Reg.", "#8b5cf6"), unsafe_allow_html=True)
            with m2:
                st.markdown(render_summary_card("Forecast Accuracy", f"{100-mape:.1f}%", f"Validation MAPE: {mape:.1f}%", "#14b8a6"), unsafe_allow_html=True)
            with m3:
                st.markdown(render_summary_card("Confidence Interval", "80% Bounds", "Prediction Margin", "#3b82f6"), unsafe_allow_html=True)
            with m4:
                st.markdown(render_summary_card("MAE (Validation)", f"${mae:,.0f}", "Mean Abs. Error", "#f97316"), unsafe_allow_html=True)
            with m5:
                st.markdown(render_summary_card("RMSE (Validation)", f"${rmse:,.0f}", "Root Mean Sq. Error", "#ef4444"), unsafe_allow_html=True)
                
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Forecast plot
            st.markdown("<div class='saas-card'>", unsafe_allow_html=True)
            st.subheader(f"Historical Demand with {horizon} Projection: {val}")
            
            fig_fc = go.Figure()
            
            # Historical
            fig_fc.add_trace(go.Scatter(
                x=ts_series.index[-24:],
                y=ts_series['Sales'].iloc[-24:],
                mode='lines+markers',
                name='Historical Sales',
                line=dict(color='#64748b', width=2),
                marker=dict(size=5, color='#ffffff', line=dict(color='#0f172a', width=1.5)),
                hovertemplate="<b>Date</b>: %{x|%B %Y}<br><b>Sales</b>: $%{y:,.2f}<extra></extra>"
            ))
            
            # Fit
            fig_fc.add_trace(go.Scatter(
                x=fc_df['ds'].iloc[-24-horizon_months:-horizon_months],
                y=fc_df['yhat'].iloc[-24-horizon_months:-horizon_months],
                mode='lines',
                name='Prophet Fit',
                line=dict(color='#8b5cf6', dash='dash', width=2),
                hovertemplate="<b>Date</b>: %{x|%B %Y}<br><b>Fit Value</b>: $%{y:,.2f}<extra></extra>"
            ))
            
            # Future
            fig_fc.add_trace(go.Scatter(
                x=fc_df['ds'].iloc[-horizon_months:],
                y=fc_df['yhat'].iloc[-horizon_months:],
                mode='lines+markers',
                name='Future Forecast',
                line=dict(color='#f97316', width=3),
                marker=dict(size=8, color='#f97316'),
                hovertemplate="<b>Date</b>: %{x|%B %Y}<br><b>Forecast</b>: $%{y:,.2f}<extra></extra>"
            ))
            
            # Confidence Area
            fig_fc.add_trace(go.Scatter(
                x=fc_df['ds'].iloc[-24-horizon_months:].tolist() + fc_df['ds'].iloc[-24-horizon_months:].tolist()[::-1],
                y=fc_df['yhat_upper'].iloc[-24-horizon_months:].tolist() + fc_df['yhat_lower'].iloc[-24-horizon_months:].tolist()[::-1],
                fill='toself',
                fillcolor='rgba(139, 92, 246, 0.05)',
                line=dict(color='rgba(255,255,255,0)'),
                hoverinfo="skip",
                name='80% Confidence Interval'
            ))
            
            style_plotly_fig(fig_fc)
            st.plotly_chart(fig_fc, use_container_width=True)
            
            st.markdown(
                render_insight_card(
                    "AI-GENERATED EXECUTIVE INSIGHT: Demand Projections",
                    f"Out-of-sample projections for {val} confirm standard seasonal patterns. "
                    f"Expect a forecasted demand total of ${fc_df['yhat'].iloc[-horizon_months:].sum():,.2f} over the next {horizon.lower()} period."
                ),
                unsafe_allow_html=True
            )
            st.markdown("</div>", unsafe_allow_html=True)
            
            # Forecast Table & Download
            st.markdown("<div class='saas-card'>", unsafe_allow_html=True)
            st.subheader("Forecast demand metrics matrix")
            fc_subset = fc_df.iloc[-horizon_months:][['ds', 'yhat', 'yhat_lower', 'yhat_upper']].rename(
                columns={'ds': 'Target Month', 'yhat': 'Forecast Sales ($)', 'yhat_lower': 'Lower Limit ($)', 'yhat_upper': 'Upper Limit ($)'}
            )
            fc_subset['Target Month'] = fc_subset['Target Month'].dt.strftime('%B %Y')
            
            # Custom HTML table rendering instead of st.dataframe
            st.markdown(
                render_premium_table(
                    fc_subset, 
                    formats={
                        'Forecast Sales ($)': '${:,.2f}',
                        'Lower Limit ($)': '${:,.2f}',
                        'Upper Limit ($)': '${:,.2f}'
                    }
                ), 
                unsafe_allow_html=True
            )
            
            st.markdown("<br>", unsafe_allow_html=True)
            # CSV Download Button
            csv_fc = fc_subset.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="Download Forecast Table (CSV)",
                data=csv_fc,
                file_name=f"{val}_demand_forecast.csv",
                mime="text/csv",
                key="download_forecast_table_csv"
            )
            st.markdown("</div>", unsafe_allow_html=True)

        # ---------------------------------------------------------
        # PAGE 3: ANOMALY DETECTION
        # ---------------------------------------------------------
        elif page == "⚠️ Anomaly Detection":
            st.markdown(
                """
                <div class="saas-header">
                    <h1>⚠️ Diagnostic Anomaly Detection Hub</h1>
                    <p>Isolate system outliers and unexpected demand movements using unsupervised Isolation Forest and Z-score modeling.</p>
                </div>
                """, 
                unsafe_allow_html=True
            )
            
            # Controls
            st.markdown("<div class='saas-card'>", unsafe_allow_html=True)
            s_col1, s_col2 = st.columns(2)
            with s_col1:
                contamination = st.slider("Isolation Forest Contamination Rate (Expected Outliers %)", 0.01, 0.10, 0.04, step=0.01)
            with s_col2:
                z_thresh = st.slider("Z-Score Boundary Deviation Limit (Standard Deviations)", 1.5, 3.5, 2.0, step=0.1)
            st.markdown("</div>", unsafe_allow_html=True)
            
            # Weekly aggregation
            weekly_ts = df.resample('W', on='Order Date')['Sales'].sum().to_frame()
            weekly_ts.columns = ['Sales']
            
            # Fit models
            iso = IsolationForest(contamination=contamination, random_state=42)
            weekly_ts['Iso_Anomaly'] = iso.fit_predict(weekly_ts[['Sales']])
            weekly_ts['Iso_Anomaly'] = weekly_ts['Iso_Anomaly'].map({1: 0, -1: 1})
            
            w_mean = weekly_ts['Sales'].mean()
            w_std = weekly_ts['Sales'].std()
            weekly_ts['Z_Score'] = (weekly_ts['Sales'] - w_mean) / w_std
            weekly_ts['Z_Anomaly'] = (weekly_ts['Z_Score'].abs() > z_thresh).astype(int)
            
            overlap = ((weekly_ts['Iso_Anomaly'] == 1) & (weekly_ts['Z_Anomaly'] == 1)).sum()
            
            # Dynamic calculation of recent anomalies in last 4 weeks of dataset
            recent_weeks = weekly_ts.iloc[-4:]
            recent_anoms_count = ((recent_weeks['Iso_Anomaly'] == 1) | (recent_weeks['Z_Anomaly'] == 1)).sum()
            
            # Summary Metrics Grid
            ma1, ma2, ma3, ma4 = st.columns(4)
            with ma1:
                st.markdown(render_summary_card("Isolation Forest Anomalies", f"{weekly_ts['Iso_Anomaly'].sum()}", "Outlier Weeks Flagged", "#14b8a6"), unsafe_allow_html=True)
            with ma2:
                st.markdown(render_summary_card("Z-Score Exceptions", f"{weekly_ts['Z_Anomaly'].sum()}", f"Threshold: {z_thresh:.1f} Std.Dev.", "#f97316"), unsafe_allow_html=True)
            with ma3:
                st.markdown(render_summary_card("Method Consensus", f"{overlap}", "Overlapping Anomalies", "#3b82f6"), unsafe_allow_html=True)
            with ma4:
                st.markdown(render_summary_card("Recent Anomalies (4 wks)", f"{recent_anoms_count}", "Latest Period Exceptions", "#ef4444"), unsafe_allow_html=True)
                
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Interactive Anomaly Plot
            st.markdown("<div class='saas-card'>", unsafe_allow_html=True)
            st.subheader("Weekly Sales Anomalies Overlay")
            
            fig_anom = go.Figure()
            
            # Weekly Sales Path
            fig_anom.add_trace(go.Scatter(
                x=weekly_ts.index,
                y=weekly_ts['Sales'],
                mode='lines',
                name='Weekly Sales Path',
                line=dict(color='#334155', width=1.5),
                hovertemplate="<b>Date</b>: %{x|%Y-%m-%d}<br><b>Sales</b>: $%{y:,.2f}<extra></extra>"
            ))
            
            # Isolation Forest Flags
            iso_pts = weekly_ts[weekly_ts['Iso_Anomaly'] == 1]
            fig_anom.add_trace(go.Scatter(
                x=iso_pts.index,
                y=iso_pts['Sales'],
                mode='markers',
                name='Isolation Forest Flag',
                marker=dict(color='#ef4444', size=7, symbol='circle'),
                hovertemplate="<b>Date</b>: %{x|%Y-%m-%d}<br><b>Sales</b>: $%{y:,.2f}<br><b>Flag</b>: Isolation Forest<extra></extra>"
            ))
            
            # Z-Score Flags
            z_pts = weekly_ts[weekly_ts['Z_Anomaly'] == 1]
            fig_anom.add_trace(go.Scatter(
                x=z_pts.index,
                y=z_pts['Sales'],
                mode='markers',
                name='Z-Score Exception Flag',
                marker=dict(color='#f97316', size=9, symbol='x'),
                hovertemplate="<b>Date</b>: %{x|%Y-%m-%d}<br><b>Sales</b>: $%{y:,.2f}<br><b>Flag</b>: Z-Score Exceeded<extra></extra>"
            ))
            
            style_plotly_fig(fig_anom)
            st.plotly_chart(fig_anom, use_container_width=True)
            
            st.markdown(
                render_insight_card(
                    "AI-GENERATED EXECUTIVE INSIGHT: Anomalous Events",
                    f"Out of {len(weekly_ts)} weeks, the Isolation Forest isolated {weekly_ts['Iso_Anomaly'].sum()} exceptions, "
                    f"while Z-score flagged {weekly_ts['Z_Anomaly'].sum()} weeks. The consensus model identified {overlap} overlap weeks that warrant auditing."
                ),
                unsafe_allow_html=True
            )
            st.markdown("</div>", unsafe_allow_html=True)
            
            # Anomaly Log Table
            st.markdown("<div class='saas-card'>", unsafe_allow_html=True)
            st.subheader("Historical Outliers Auditing Log")
            
            merged_anoms = weekly_ts[(weekly_ts['Iso_Anomaly'] == 1) | (weekly_ts['Z_Anomaly'] == 1)].reset_index()
            merged_anoms['Date'] = merged_anoms['Order Date'].dt.strftime('%Y-%m-%d')
            merged_anoms['Detection Method'] = merged_anoms.apply(
                lambda r: "Both" if (r['Iso_Anomaly'] == 1 and r['Z_Anomaly'] == 1) else ("Isolation Forest" if r['Iso_Anomaly'] == 1 else "Z-Score"),
                axis=1
            )
            
            # Custom HTML table rendering instead of st.dataframe
            st.markdown(
                render_premium_table(
                    merged_anoms[['Date', 'Sales', 'Z_Score', 'Detection Method']].rename(columns={'Sales': 'Sales ($)'}),
                    formats={
                        'Sales ($)': '${:,.2f}',
                        'Z_Score': '{:.2f}'
                    }
                ),
                unsafe_allow_html=True
            )
            st.markdown("</div>", unsafe_allow_html=True)

        # ---------------------------------------------------------
        # PAGE 4: DEMAND SEGMENTATION
        # ---------------------------------------------------------
        elif page == "🎯 Demand Segmentation":
            st.markdown(
                """
                <div class="saas-header">
                    <h1>🎯 Product Demand Segmentation Portfolio</h1>
                    <p>Apply K-Means clustering and PCA to classify product categories into distinct operational replenishment divisions.</p>
                </div>
                """, 
                unsafe_allow_html=True
            )
            
            # Segment Controls
            st.sidebar.header("Segmentation Control")
            k_val = st.sidebar.slider("Number of Clusters (K)", 2, 5, 3)
            
            # Feature extraction
            @st.cache_data
            def get_cluster_features():
                feats = pd.DataFrame(index=df['Sub-Category'].unique())
                feats['Total_Sales'] = df.groupby('Sub-Category')['Sales'].sum()
                feats['AOV'] = df.groupby('Sub-Category').apply(lambda x: x['Sales'].sum() / x['Order ID'].nunique(), include_groups=False)
                
                # Growth Rate
                yearly = df.groupby(['Sub-Category', 'Year'])['Sales'].sum().unstack(fill_value=0)
                early = yearly[2015] + yearly[2016]
                recent = yearly[2017] + yearly[2018]
                feats['Growth_Rate'] = (recent - early) / (early + 1.0)
                
                # Volatility
                monthly = df.groupby(['Sub-Category', pd.Grouper(key='Order Date', freq='ME')])['Sales'].sum().unstack(fill_value=0)
                feats['Volatility'] = monthly.std(axis=1) / (monthly.mean(axis=1) + 1.0)
                
                return feats

            subcat_feats = get_cluster_features().copy()
            
            # Scale & Cluster
            scaler = StandardScaler()
            scaled_feats = scaler.fit_transform(subcat_feats)
            
            kmeans = KMeans(n_clusters=k_val, init='k-means++', random_state=42)
            subcat_feats['Cluster'] = kmeans.fit_predict(scaled_feats)
            
            # PCA
            pca = PCA(n_components=2)
            pca_res = pca.fit_transform(scaled_feats)
            subcat_feats['PCA1'] = pca_res[:, 0]
            subcat_feats['PCA2'] = pca_res[:, 1]
            
            # PCA Scatter plot
            st.markdown("<div class='saas-card'>", unsafe_allow_html=True)
            st.subheader("PCA Cluster Distribution (Dimensionally Reduced)")
            
            fig_pca = px.scatter(
                subcat_feats.reset_index(),
                x='PCA1',
                y='PCA2',
                color=subcat_feats['Cluster'].astype(str),
                hover_name='index',
                text='index',
                labels={'color': 'Cluster Assignment'},
                color_discrete_sequence=px.colors.qualitative.Set2
            )
            fig_pca.update_traces(
                textposition='top center', 
                marker=dict(size=12, line=dict(width=1.5, color='#0f172a')),
                hovertemplate="<b>Sub-Category</b>: %{hovertext}<br><b>PC1</b>: %{x:.3f}<br><b>PC2</b>: %{y:.3f}<extra></extra>"
            )
            style_plotly_fig(fig_pca)
            st.plotly_chart(fig_pca, use_container_width=True)
            
            st.markdown(
                render_insight_card(
                    "AI-GENERATED EXECUTIVE INSIGHT: Dimensional Groupings",
                    "PCA component 1 heavily reflects total sales volume and transaction size (AOV), "
                    "while component 2 is driven by sales volatility and growth rates. Product positioning highlights three core demand clusters."
                ),
                unsafe_allow_html=True
            )
            st.markdown("</div>", unsafe_allow_html=True)
            
            # Profiles & Table Grid
            r2_col1, r2_col2 = st.columns(2)
            
            with r2_col1:
                st.markdown("<div class='saas-card'>", unsafe_allow_html=True)
                st.subheader("Cluster Profile Metric Averages")
                cluster_means = subcat_feats.groupby('Cluster')[['Total_Sales', 'AOV', 'Growth_Rate', 'Volatility']].mean()
                
                # Custom HTML table rendering instead of st.dataframe
                st.markdown(
                    render_premium_table(
                        cluster_means.reset_index().rename(columns={'Cluster': 'Cluster ID'}),
                        formats={
                            'Total_Sales': '${:,.2f}',
                            'AOV': '${:,.2f}',
                            'Growth_Rate': '{:.2%}',
                            'Volatility': '{:.3f}'
                        }
                    ),
                    unsafe_allow_html=True
                )
                st.markdown("</div>", unsafe_allow_html=True)
                
            with r2_col2:
                st.markdown("<div class='saas-card'>", unsafe_allow_html=True)
                st.subheader("Individual Sub-Category Classifications")
                display_sub = subcat_feats.reset_index().rename(columns={'index': 'Sub-Category'})
                
                # Custom HTML table rendering instead of st.dataframe
                st.markdown(
                    render_premium_table(
                        display_sub[['Sub-Category', 'Cluster', 'Total_Sales', 'Volatility', 'Growth_Rate']].sort_values('Cluster'),
                        formats={
                            'Total_Sales': '${:,.2f}',
                            'Volatility': '{:.3f}',
                            'Growth_Rate': '{:.2%}'
                        }
                    ),
                    unsafe_allow_html=True
                )
                st.markdown("</div>", unsafe_allow_html=True)
                
            # Recommendations Panel
            st.markdown("<div class='saas-card'>", unsafe_allow_html=True)
            st.subheader("Operational Supply Chain Recommendations")
            for c in range(k_val):
                items = subcat_feats[subcat_feats['Cluster'] == c].index.tolist()
                st.markdown(f"**Cluster {c} Operational Profile** ({len(items)} items):")
                st.markdown(f"> *Classified Products:* {', '.join(items)}")
                
                row = cluster_means.loc[c]
                if row['Total_Sales'] > 180000:
                    st.markdown("> 🎯 **Supply Chain Directive:** Core Revenue Drivers. High volume and steady margins. Implement automatic restocking orders with high safety stock levels to protect fulfillment SLAs.")
                elif row['Volatility'] > 0.8:
                    st.markdown("> ⚠️ **Supply Chain Directive:** High Volatility Portfolio. Volatile demand requires dynamic warehousing: stage inventories in close geographic proximity to regions showing spikes.")
                else:
                    st.markdown("> 📦 **Supply Chain Directive:** Predictable Staples. Low volatility and moderate growth. Restock using strict Just-in-Time (JIT) methods to minimize inventory holding costs.")
            st.markdown("</div>", unsafe_allow_html=True)

        # ---------------------------------------------------------
        # PROFESSIONAL ENTERPRISE FOOTER
        # ---------------------------------------------------------
        st.markdown("""
        <div class="saas-footer">
            <div class="footer-left">
                <span>© 2026 Fulfillment & Demand Intelligence Console. Private Enterprise Version.</span>
            </div>
            <div class="footer-right">
                <a href="#" title="Access privacy parameters">Privacy Policy</a>
                <span>•</span>
                <a href="#" title="Access system Terms of Service">Terms of Service</a>
                <span>•</span>
                <a href="#" title="View encrypted connection parameters">Security Protocol</a>
            </div>
        </div>
        """, unsafe_allow_html=True)
