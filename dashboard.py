"""
Apex AI Solutions — Operations Control Center
Warm Cream + Orange SaaS Admin Dashboard (Strict Read-Only Mode)
"""

import html
import json
import os
import secrets
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from app.analytics import (
    check_db_connected,
    get_active_bookings_per_day,
    get_blocked_attacks_count,
    get_bookings_per_day,
    get_channel_breakdown,
    get_escalation_count,
    get_filtered_appointments,
    get_kpis,
    get_recent_call_logs,
    get_recent_security_events,
    get_total_appointments,
)

# Load environment configuration
load_dotenv()

# Insecure placeholder passwords that must be rejected
DISALLOWED_ADMIN_PASSWORDS = {
    "",
    "admin_secure_password_change_me",
    "changeme",
    "admin",
    "password",
    "123456",
}

# ─── Design tokens (mirrored from CSS custom properties) ──────────────────────
_ORANGE = "#F97316"
_ORANGE_DARK = "#C2410C"
_PEACH = "#FFEDD5"
_BORDER = "#F3E4D4"
_CARD = "#FFFFFF"
_BG = "#FFFDF9"
_BG_SOFT = "#FDF6EE"
_TEXT = "#1E293B"
_MUTED = "#64748B"
_SUCCESS = "#16A34A"
_DANGER = "#DC2626"
_BLUE = "#2563EB"

# Navigation options preserved for state & test compatibility
NAV_OPTIONS = [
    "Overview",
    "Appointments",
    "Conversations",
    "Security & Activity Logs",
    "Settings",
]

# Inline SVG data URIs for CSS masks (zero external URLs, zero emojis)
_ICON_OVERVIEW = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' "
    "fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E"
    "%3Crect x='3' y='3' width='7' height='7' rx='1'/%3E"
    "%3Crect x='14' y='3' width='7' height='7' rx='1'/%3E"
    "%3Crect x='14' y='14' width='7' height='7' rx='1'/%3E"
    "%3Crect x='3' y='14' width='7' height='7' rx='1'/%3E%3C/svg%3E"
)
_ICON_APPOINTMENTS = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' "
    "fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E"
    "%3Crect x='3' y='4' width='18' height='18' rx='2'/%3E"
    "%3Cline x1='16' y1='2' x2='16' y2='6'/%3E"
    "%3Cline x1='8' y1='2' x2='8' y2='6'/%3E"
    "%3Cline x1='3' y1='10' x2='21' y2='10'/%3E%3C/svg%3E"
)
_ICON_CONVERSATIONS = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' "
    "fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E"
    "%3Cpath d='M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z'/%3E%3C/svg%3E"
)
_ICON_SECURITY = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' "
    "fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E"
    "%3Cpath d='M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z'/%3E%3C/svg%3E"
)
_ICON_SETTINGS = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' "
    "fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E"
    "%3Ccircle cx='12' cy='12' r='3'/%3E"
    "%3Cpath d='M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06"
    "a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09"
    "a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83"
    "l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09"
    "a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83"
    "l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09"
    "a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83"
    "l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09"
    "a1.65 1.65 0 0 0-1.51 1z'/%3E%3C/svg%3E"
)
_KPI_WAVE_SVG = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 240 48' preserveAspectRatio='none'%3E"
    "%3Cpath d='M0 32 C60 10, 120 46, 180 22 C210 12, 228 18, 240 24 L240 48 L0 48 Z' "
    "fill='%23FFEDD5' fill-opacity='0.55'/%3E"
    "%3Cpath d='M0 38 C70 20, 140 48, 240 28 L240 48 L0 48 Z' "
    "fill='%23F97316' fill-opacity='0.08'/%3E%3C/svg%3E"
)
_KPI_BADGE_CAL = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' "
    "fill='none' stroke='%23C2410C' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E"
    "%3Crect x='3' y='4' width='18' height='18' rx='2'/%3E"
    "%3Cline x1='16' y1='2' x2='16' y2='6'/%3E"
    "%3Cline x1='8' y1='2' x2='8' y2='6'/%3E"
    "%3Cline x1='3' y1='10' x2='21' y2='10'/%3E%3C/svg%3E"
)


def apply_theme_css() -> None:
    """Inject warm cream + orange SaaS styling via safe CSS only."""
    st.markdown(
        f"""
        <style>
        /* ── Base & Typography ────────────────────────────────── */
        html, body, [class*="css"] {{
            font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI",
                         Roboto, sans-serif;
            color: {_TEXT};
        }}

        [data-testid="stAppViewContainer"] {{
            background-color: {_BG};
        }}

        /* ── Sidebar Surface & Bottom Wave Gradient ───────────── */
        section[data-testid="stSidebar"] {{
            border-right: 1px solid {_BORDER} !important;
            background: linear-gradient(
                180deg,
                {_BG_SOFT} 0%,
                {_BG_SOFT} 80%,
                {_PEACH} 93%,
                rgba(249, 115, 22, 0.22) 100%
            ) !important;
        }}

        /* ── Sidebar Radio Pill Navigation ────────────────────── */
        [data-testid="stSidebar"] [role="radiogroup"] {{
            gap: 0;
            width: 100%;
        }}

        [data-testid="stSidebar"] [role="radiogroup"] label {{
            position: relative;
            display: flex;
            align-items: center;
            width: 100%;
            border-radius: 12px;
            padding: 10px 14px;
            margin-bottom: 6px;
            font-weight: 500;
            color: {_TEXT};
            background: transparent;
            border: 1px solid transparent;
            cursor: pointer;
            transition: background-color 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease;
        }}

        [data-testid="stSidebar"] [role="radiogroup"] label:hover {{
            background: rgba(255, 237, 213, 0.65);
            border-color: {_BORDER};
        }}

        /* Visually hide native radio input & circle without display:none for keyboard focus */
        [data-testid="stSidebar"] [role="radiogroup"] input[type="radio"] {{
            position: absolute;
            opacity: 0;
            width: 1px;
            height: 1px;
            pointer-events: none;
        }}

        [data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {{
            position: absolute;
            opacity: 0;
            width: 1px;
            height: 1px;
            overflow: hidden;
            pointer-events: none;
        }}

        /* Focus-visible ring on pill */
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:focus-visible),
        [data-testid="stSidebar"] [role="radiogroup"] label:focus-within {{
            outline: 2px solid {_ORANGE_DARK};
            outline-offset: 2px;
        }}

        /* Active pill: #F97316 background + dark #1E293B text */
        [data-testid="stSidebar"] [role="radiogroup"] label[aria-checked="true"],
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
            background: {_ORANGE} !important;
            color: {_TEXT} !important;
            font-weight: 600 !important;
            border: 1px solid #EA580C !important;
            box-shadow: 0 3px 10px rgba(249, 115, 22, 0.24) !important;
        }}

        [data-testid="stSidebar"] [role="radiogroup"] label[aria-checked="true"] p,
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {{
            color: {_TEXT} !important;
            font-weight: 600 !important;
        }}

        /* Crisp inline SVG icons for each navigation pill */
        [data-testid="stSidebar"] [role="radiogroup"] label::before {{
            content: "";
            display: inline-block;
            width: 18px;
            height: 18px;
            margin-right: 10px;
            flex-shrink: 0;
            background-color: {_MUTED};
            -webkit-mask-size: contain;
            mask-size: contain;
            -webkit-mask-repeat: no-repeat;
            mask-repeat: no-repeat;
            -webkit-mask-position: center;
            mask-position: center;
        }}

        [data-testid="stSidebar"] [role="radiogroup"] label[aria-checked="true"]::before,
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked)::before {{
            background-color: {_TEXT};
        }}

        [data-testid="stSidebar"] [role="radiogroup"] label:nth-of-type(1)::before {{
            -webkit-mask-image: url("{_ICON_OVERVIEW}");
            mask-image: url("{_ICON_OVERVIEW}");
        }}
        [data-testid="stSidebar"] [role="radiogroup"] label:nth-of-type(2)::before {{
            -webkit-mask-image: url("{_ICON_APPOINTMENTS}");
            mask-image: url("{_ICON_APPOINTMENTS}");
        }}
        [data-testid="stSidebar"] [role="radiogroup"] label:nth-of-type(3)::before {{
            -webkit-mask-image: url("{_ICON_CONVERSATIONS}");
            mask-image: url("{_ICON_CONVERSATIONS}");
        }}
        [data-testid="stSidebar"] [role="radiogroup"] label:nth-of-type(4)::before {{
            -webkit-mask-image: url("{_ICON_SECURITY}");
            mask-image: url("{_ICON_SECURITY}");
        }}
        [data-testid="stSidebar"] [role="radiogroup"] label:nth-of-type(5)::before {{
            -webkit-mask-image: url("{_ICON_SETTINGS}");
            mask-image: url("{_ICON_SETTINGS}");
        }}

        /* ── Sidebar Admin Card & Logout ──────────────────────── */
        .apex-admin-card {{
            background: {_CARD};
            border: 1px solid {_BORDER};
            border-radius: 14px;
            padding: 10px 12px;
            margin: 12px 0 10px;
            display: flex;
            align-items: center;
            gap: 10px;
            box-shadow: 0 2px 6px rgba(249, 115, 22, 0.05);
        }}

        .apex-admin-avatar {{
            width: 34px;
            height: 34px;
            border-radius: 10px;
            background: {_PEACH};
            color: {_ORANGE_DARK};
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }}

        /* ── Top Strip & Greeting Banner ──────────────────────── */
        .apex-top-strip {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 12px;
            padding: 6px 0 14px;
            border-bottom: 1px solid {_BORDER};
            margin-bottom: 16px;
        }}

        .apex-breadcrumb {{
            font-size: 0.84rem;
            color: {_MUTED};
            font-weight: 500;
        }}

        .apex-breadcrumb strong {{
            color: {_TEXT};
            font-weight: 600;
        }}

        .apex-pill-row {{
            display: flex;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
        }}

        .status-pill-online {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background: rgba(22, 163, 74, 0.09);
            border: 1px solid rgba(22, 163, 74, 0.28);
            color: {_SUCCESS};
            border-radius: 20px;
            padding: 4px 12px;
            font-size: 0.8rem;
            font-weight: 600;
        }}

        .status-pill-danger {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background: rgba(220, 38, 38, 0.09);
            border: 1px solid rgba(220, 38, 38, 0.28);
            color: {_DANGER};
            border-radius: 20px;
            padding: 4px 12px;
            font-size: 0.8rem;
            font-weight: 600;
        }}

        .status-dot {{
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: currentColor;
            display: inline-block;
        }}

        .apex-greeting-row {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 14px;
            margin-bottom: 14px;
        }}

        .apex-greeting-title {{
            font-size: 1.45rem;
            font-weight: 700;
            color: {_TEXT};
            line-height: 1.25;
        }}

        .apex-greeting-sub {{
            font-size: 0.9rem;
            color: {_MUTED};
            margin-top: 2px;
        }}

        .apex-date-card {{
            background: {_CARD};
            border: 1px solid {_BORDER};
            border-radius: 14px;
            padding: 10px 14px;
            display: inline-flex;
            align-items: center;
            gap: 10px;
            box-shadow: 0 2px 8px rgba(249, 115, 22, 0.06);
        }}

        /* ── KPI Metric Cards ─────────────────────────────────── */
        div[data-testid="metric-container"],
        div[data-testid="stMetric"] {{
            position: relative;
            overflow: hidden;
            background: {_CARD};
            border: 1px solid {_BORDER};
            border-radius: 16px;
            padding: 1.15rem 1.2rem 1.35rem;
            box-shadow: 0 2px 10px rgba(249, 115, 22, 0.06);
        }}

        div[data-testid="metric-container"]::before,
        div[data-testid="stMetric"]::before {{
            content: "";
            position: absolute;
            top: 14px;
            right: 14px;
            width: 32px;
            height: 32px;
            border-radius: 10px;
            background-color: {_PEACH};
            background-image: url("{_KPI_BADGE_CAL}");
            background-repeat: no-repeat;
            background-position: center;
            background-size: 17px 17px;
        }}

        div[data-testid="metric-container"]::after,
        div[data-testid="stMetric"]::after {{
            content: "";
            position: absolute;
            left: 0;
            right: 0;
            bottom: 0;
            height: 22px;
            background-image: url("{_KPI_WAVE_SVG}");
            background-repeat: no-repeat;
            background-size: 100% 100%;
            pointer-events: none;
        }}

        div[data-testid="metric-container"] label,
        div[data-testid="stMetric"] label {{
            color: {_MUTED} !important;
            font-size: 0.78rem !important;
            font-weight: 600 !important;
            text-transform: uppercase;
            letter-spacing: 0.4px;
            padding-right: 36px;
        }}

        div[data-testid="metric-container"] div[data-testid="stMetricValue"],
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {{
            color: {_TEXT} !important;
            font-size: 1.75rem !important;
            font-weight: 700 !important;
        }}

        div[data-testid="stMetricDelta"] svg {{
            display: none !important;
        }}

        /* ── Bordered Chart Containers & White Cards ──────────── */
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background: {_CARD} !important;
            border: 1px solid {_BORDER} !important;
            border-radius: 16px !important;
            padding: 1rem 1.15rem !important;
            box-shadow: 0 2px 10px rgba(249, 115, 22, 0.05) !important;
        }}

        .apex-card {{
            background: {_CARD};
            border: 1px solid {_BORDER};
            border-radius: 16px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 1rem;
            box-shadow: 0 2px 10px rgba(249, 115, 22, 0.05);
        }}

        .apex-card-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.85rem;
            padding-bottom: 0.6rem;
            border-bottom: 1px solid {_BORDER};
        }}

        .apex-card-heading {{
            font-size: 1rem;
            font-weight: 700;
            color: {_TEXT};
        }}

        .apex-card-sub {{
            font-size: 0.78rem;
            color: {_MUTED};
        }}

        .apex-list-row {{
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 10px;
            padding: 10px 0;
            border-bottom: 1px solid {_BG_SOFT};
        }}

        .apex-list-row:last-child {{
            border-bottom: none;
            padding-bottom: 2px;
        }}

        .apex-badge {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            white-space: nowrap;
        }}

        .apex-badge-booked {{
            background: rgba(22, 163, 74, 0.12);
            color: {_SUCCESS};
        }}

        .apex-badge-moved {{
            background: rgba(37, 99, 235, 0.12);
            color: {_BLUE};
        }}

        .apex-badge-canceled {{
            background: rgba(220, 38, 38, 0.12);
            color: {_DANGER};
        }}

        .apex-activity-dot {{
            width: 9px;
            height: 9px;
            border-radius: 50%;
            margin-top: 6px;
            flex-shrink: 0;
        }}

        /* ── Form elements ────────────────────────────────────── */
        .stTextInput input {{
            border-radius: 10px !important;
            border: 1px solid {_BORDER} !important;
            background: {_BG_SOFT} !important;
        }}

        .stTextInput input:focus {{
            border-color: {_ORANGE} !important;
            box-shadow: 0 0 0 3px rgba(249, 115, 22, 0.15) !important;
        }}

        button[kind="primary"], .stButton button {{
            border-radius: 10px !important;
            font-weight: 600 !important;
        }}

        button[data-baseweb="tab"] {{
            border-radius: 8px 8px 0 0 !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _pkt_greeting_and_date() -> tuple[str, str, str]:
    """Return (greeting, weekday_date_str, time_str) in Asia/Karachi."""
    pkt = datetime.now(ZoneInfo("Asia/Karachi"))
    hour = pkt.hour
    if hour < 12:
        greeting = "Good Morning, Admin"
    elif hour < 17:
        greeting = "Good Afternoon, Admin"
    else:
        greeting = "Good Evening, Admin"
    return greeting, pkt.strftime("%A, %d %b %Y"), pkt.strftime("%I:%M %p PKT")


# =============================================================================
# Auth Gate
# =============================================================================
def render_login_gate(configured_admin_pw: str) -> None:
    """Authentication Gate with Brute-Force Rate Limiting."""
    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False
    if "failed_login_attempts" not in st.session_state:
        st.session_state["failed_login_attempts"] = 0
    if "lockout_until" not in st.session_state:
        st.session_state["lockout_until"] = 0.0

    if st.session_state["authenticated"]:
        return

    _, col_center, _ = st.columns([1, 2, 1])
    with col_center:
        st.markdown("<br><br>", unsafe_allow_html=True)

        st.markdown(
            f"""
            <div style="text-align:center; margin-bottom:1.5rem;">
              <div style="display:inline-flex; align-items:center; justify-content:center;
                          width:52px; height:52px; border-radius:14px;
                          background:{_ORANGE}; margin-bottom:0.75rem;">
                <svg width="26" height="26" viewBox="0 0 24 24" fill="none"
                     stroke="white" stroke-width="2.5"
                     stroke-linecap="round" stroke-linejoin="round">
                  <path d="M12 4L4 20h16L12 4z"/>
                  <line x1="7" y1="14" x2="17" y2="14"/>
                </svg>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Title — kept identical to what tests assert
        st.title("Ops Authentication")

        st.markdown(
            "Please authenticate with the administrator password to access "
            "live telemetry and appointment operations."
        )

        # Brute-force lockout check
        now = time.time()
        lockout_expiry = float(st.session_state.get("lockout_until", 0.0))
        if now < lockout_expiry:
            remaining_sec = int(lockout_expiry - now)
            st.error(
                f"**Access Locked:** Too many failed login attempts in this session. "
                f"Please wait {remaining_sec} seconds before trying again."
            )
            st.stop()

        with st.form("login_form"):
            entered_pw = st.text_input(
                "Admin Password",
                type="password",
                placeholder="Enter admin password...",
            )
            submitted = st.form_submit_button("Sign In", use_container_width=True)

            if submitted:
                if entered_pw and secrets.compare_digest(entered_pw.strip(), configured_admin_pw):
                    st.session_state["authenticated"] = True
                    st.session_state["failed_login_attempts"] = 0
                    st.session_state["lockout_until"] = 0.0
                    st.rerun()
                else:
                    time.sleep(0.5)
                    attempts = int(st.session_state.get("failed_login_attempts", 0)) + 1
                    st.session_state["failed_login_attempts"] = attempts

                    if attempts >= 5:
                        st.session_state["lockout_until"] = time.time() + 60.0
                        st.session_state["failed_login_attempts"] = 0
                        st.error("Too many failed attempts. Login form is locked for 60 seconds.")
                    else:
                        remaining_attempts = 5 - attempts
                        st.error(
                            f"Invalid administrator password. ({remaining_attempts} attempt(s) remaining)"
                        )
    st.stop()


# =============================================================================
# Chrome: Sidebar & Top Header
# =============================================================================
def _render_sidebar(db_path: str) -> str:
    """Render centered Apex brand, pill navigation radio, admin card, and logout."""
    st.sidebar.markdown(
        f"""
        <div style="text-align:center; padding:8px 0 16px;">
          <div style="display:inline-flex; align-items:center; justify-content:center;
                      width:44px; height:44px; border-radius:12px; background:{_ORANGE};
                      margin-bottom:8px; box-shadow:0 4px 12px rgba(249,115,22,0.25);">
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="white"
                 stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
              <path d="M12 4L4 20h16L12 4z"/>
              <line x1="7" y1="14" x2="17" y2="14"/>
            </svg>
          </div>
          <div style="font-weight:700; font-size:1rem; color:{_TEXT};">Apex AI Solutions</div>
          <div style="font-size:0.76rem; color:{_MUTED};">Operations Control Center</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.sidebar.radio(
        "Navigation",
        options=NAV_OPTIONS,
        index=0,
        label_visibility="collapsed",
    )

    db_name_escaped = html.escape(Path(db_path).name)
    st.sidebar.markdown(
        f"""
        <div class="apex-admin-card">
          <div class="apex-admin-avatar">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor"
                 stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/>
              <circle cx="12" cy="7" r="4"/>
            </svg>
          </div>
          <div style="min-width:0;">
            <div style="font-weight:600; font-size:0.86rem; color:{_TEXT};">Admin</div>
            <div style="font-size:0.74rem; color:{_MUTED};">Administrator &middot; {db_name_escaped}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.sidebar.button("Logout", use_container_width=True):
        st.session_state.clear()
        st.rerun()

    return str(page)


def _render_top_header(db_path: str, page: str) -> None:
    """Render top breadcrumb/status strip, PKT greeting row, and section title."""
    db_ok = check_db_connected(db_path)
    db_cls = "status-pill-online" if db_ok else "status-pill-danger"
    db_label = "Database Connected" if db_ok else "Database Unavailable"

    greeting, pkt_date_str, pkt_time_str = _pkt_greeting_and_date()
    safe_page = html.escape(page)

    st.markdown(
        f"""
        <div class="apex-top-strip">
          <div class="apex-breadcrumb">Apex AI Solutions &nbsp;/&nbsp; <strong>{safe_page}</strong></div>
          <div class="apex-pill-row">
            <span class="status-pill-online"><span class="status-dot"></span>System Online</span>
            <span class="{db_cls}"><span class="status-dot"></span>{db_label}</span>
          </div>
        </div>
        <div class="apex-greeting-row">
          <div>
            <div class="apex-greeting-title">{html.escape(greeting)}</div>
            <div class="apex-greeting-sub">Here&#39;s what&#39;s happening with your business today.</div>
          </div>
          <div class="apex-date-card">
            <div style="width:32px; height:32px; border-radius:9px; background:{_PEACH};
                        display:flex; align-items:center; justify-content:center; flex-shrink:0;">
              <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="{_ORANGE_DARK}"
                   stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <rect x="3" y="4" width="18" height="18" rx="2"/>
                <line x1="16" y1="2" x2="16" y2="6"/>
                <line x1="8" y1="2" x2="8" y2="6"/>
                <line x1="3" y1="10" x2="21" y2="10"/>
              </svg>
            </div>
            <div>
              <div style="font-size:0.84rem; font-weight:600; color:{_TEXT};">{html.escape(pkt_date_str)}</div>
              <div style="font-size:0.74rem; color:{_MUTED};">{html.escape(pkt_time_str)}</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.title(page)


# =============================================================================
# Main Entry Point
# =============================================================================
def main() -> None:
    st.set_page_config(
        page_title="Apex AI Solutions — Operations Control Center",
        page_icon=None,
        layout="wide",
        initial_sidebar_state="expanded",
    )

    apply_theme_css()

    # 1. Security & Configuration Check
    configured_admin_pw = os.getenv("ADMIN_PASSWORD", "").strip()
    if not configured_admin_pw or configured_admin_pw in DISALLOWED_ADMIN_PASSWORDS:
        st.title("Apex AI Solutions — Operations Control Center")
        st.error(
            "**Configuration Warning:** `ADMIN_PASSWORD` is unset, empty, or configured to an "
            "insecure default placeholder.\n\n"
            "To enable the Ops Dashboard, please update your `.env` file with a strong, custom "
            "`ADMIN_PASSWORD` and reload the application."
        )
        st.stop()

    # 2. Authenticate before showing any page content
    render_login_gate(configured_admin_pw)

    # 3. Database path, sidebar, and header
    db_path = os.getenv("DB_PATH", "appointments.db")
    page = _render_sidebar(db_path)
    _render_top_header(db_path, page)

    # 4. Page dispatcher
    if page == "Overview":
        render_page_overview(db_path)
    elif page == "Appointments":
        render_page_appointments(db_path)
    elif page == "Conversations":
        render_page_conversations(db_path)
    elif page == "Security & Activity Logs":
        render_page_security_logs(db_path)
    elif page == "Settings":
        render_page_settings(db_path)


# =============================================================================
# Chart & Card Helpers (Overview)
# =============================================================================
def _render_appointments_chart(db_path: str) -> None:
    """Render Appointments Analytics Altair chart inside a rounded white card."""
    with st.container(border=True):
        st.markdown(
            f"<div style='font-weight:700; font-size:1rem; color:{_TEXT};'>Appointments Analytics</div>"
            f"<div style='font-size:0.78rem; color:{_MUTED}; margin-bottom:0.5rem;'>"
            f"Daily appointments created vs. active (booked)</div>",
            unsafe_allow_html=True,
        )

        created_map = get_bookings_per_day(db_path)
        active_map = get_active_bookings_per_day(db_path)
        all_dates = sorted(set(created_map.keys()) | set(active_map.keys()))

        if not all_dates:
            st.info("No appointment booking trend data recorded yet.")
            return

        rows: List[Dict[str, Any]] = []
        for d in all_dates:
            rows.append({"Date": d, "Series": "Created", "Count": created_map.get(d, 0)})
            rows.append({"Date": d, "Series": "Active (Booked)", "Count": active_map.get(d, 0)})
        df = pd.DataFrame(rows)

        color_scale = alt.Scale(
            domain=["Created", "Active (Booked)"],
            range=[_ORANGE, _SUCCESS],
        )

        if len(all_dates) < 3:
            chart = (
                alt.Chart(df)
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=24)
                .encode(
                    x=alt.X("Date:N", title="Date"),
                    xOffset="Series:N",
                    y=alt.Y("Count:Q", title="Appointments", axis=alt.Axis(tickMinStep=1)),
                    color=alt.Color("Series:N", scale=color_scale, legend=alt.Legend(orient="bottom")),
                    tooltip=["Date:N", "Series:N", "Count:Q"],
                )
                .properties(height=250)
            )
        else:
            base = alt.Chart(df).encode(
                x=alt.X("Date:N", title="Date"),
                y=alt.Y("Count:Q", title="Appointments", axis=alt.Axis(tickMinStep=1)),
                color=alt.Color("Series:N", scale=color_scale, legend=alt.Legend(orient="bottom")),
                tooltip=["Date:N", "Series:N", "Count:Q"],
            )
            chart = (
                base.mark_area(opacity=0.16, interpolate="monotone")
                + base.mark_line(interpolate="monotone", strokeWidth=2.5)
                + base.mark_point(filled=True, size=55)
            ).properties(height=250)

        st.altair_chart(chart, use_container_width=True)


def _render_channel_donut(db_path: str) -> None:
    """Render Channel Analytics Altair donut chart inside a rounded white card."""
    with st.container(border=True):
        st.markdown(
            f"<div style='font-weight:700; font-size:1rem; color:{_TEXT};'>Channel Analytics</div>"
            f"<div style='font-size:0.78rem; color:{_MUTED}; margin-bottom:0.5rem;'>"
            f"Voice vs. text interaction distribution</div>",
            unsafe_allow_html=True,
        )

        chn_data = get_channel_breakdown(db_path)
        items = [
            {"Channel": k.capitalize(), "Interactions": int(v)}
            for k, v in chn_data.items()
            if int(v) > 0
        ]
        if not items:
            st.info("No interaction channels recorded yet.")
            return

        df_chn = pd.DataFrame(items)
        chart = (
            alt.Chart(df_chn)
            .mark_arc(innerRadius=54, outerRadius=88, padAngle=0.03)
            .encode(
                theta=alt.Theta("Interactions:Q"),
                color=alt.Color(
                    "Channel:N",
                    scale=alt.Scale(domain=["Voice", "Text"], range=[_ORANGE, "#FDBA74"]),
                    legend=alt.Legend(orient="bottom"),
                ),
                tooltip=["Channel:N", "Interactions:Q"],
            )
            .properties(height=250)
        )
        st.altair_chart(chart, use_container_width=True)


def _appointment_status_badge(status: str, rescheduled_from: str) -> tuple[str, str]:
    """Map DB appointment status to display label and CSS badge class."""
    norm = (status or "").strip().lower()
    if norm == "canceled":
        return "Canceled", "apex-badge-canceled"
    if norm == "moved" or bool((rescheduled_from or "").strip()):
        return "Moved", "apex-badge-moved"
    return "Booked", "apex-badge-booked"


def _render_recent_appointments_card(recent_apts: List[Dict[str, Any]]) -> None:
    """Render Recent Appointments HTML card with masked PII and XSS escaping."""
    rows_html = ""
    for apt in recent_apts:
        name = html.escape(str(apt.get("customer_name") or "Unknown"))
        service = html.escape(str(apt.get("service_type") or ""))
        date_str = html.escape(str(apt.get("date") or ""))
        time_str = html.escape(str(apt.get("time_slot") or ""))
        phone = html.escape(str(apt.get("customer_phone") or ""))
        email = html.escape(str(apt.get("customer_email") or ""))
        label, badge_cls = _appointment_status_badge(
            str(apt.get("status") or ""), str(apt.get("rescheduled_from") or "")
        )
        rows_html += (
            f"<div class='apex-list-row'>"
            f"  <div>"
            f"    <div style='font-weight:600; font-size:0.88rem; color:{_TEXT};'>{name}</div>"
            f"    <div style='font-size:0.78rem; color:{_MUTED};'>{service} &middot; {date_str} {time_str}</div>"
            f"    <div style='font-size:0.74rem; color:{_MUTED};'>{phone} &middot; {email}</div>"
            f"  </div>"
            f"  <span class='apex-badge {badge_cls}'>{label}</span>"
            f"</div>"
        )

    if not rows_html:
        rows_html = f"<div style='font-size:0.85rem; color:{_MUTED};'>No appointment bookings recorded yet.</div>"

    st.markdown(
        f"""
        <div class="apex-card">
          <div class="apex-card-header">
            <div class="apex-card-heading">Recent Appointments</div>
            <div class="apex-card-sub">Masked PII &middot; PKT</div>
          </div>
          {rows_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_ai_activity_card(
    recent_calls: List[Dict[str, Any]], recent_sec: List[Dict[str, Any]]
) -> None:
    """Render AI Agent Activity HTML card from real call_logs and security_events."""
    entries: List[Dict[str, str]] = []

    for call in recent_calls[:5]:
        summary_raw = str(call.get("summary") or "").strip()
        channel = str(call.get("interaction_type") or "text").lower()
        escalated = int(call.get("escalated") or 0)
        ts = str(call.get("created_at_pkt") or call.get("created_at") or "")

        if escalated == 1:
            dot_color = _ORANGE
            title = f"Escalated {channel.capitalize()} Session"
        elif any(kw in summary_raw.lower() for kw in ("book", "reschedul", "appointment", "confirm")):
            dot_color = _SUCCESS
            title = f"{channel.capitalize()} Booking Activity"
        else:
            dot_color = _BLUE
            title = f"{channel.capitalize()} Session"

        desc = summary_raw or str(call.get("escalation_reason") or "Interaction logged")
        entries.append({"title": title, "desc": desc, "ts": ts, "dot": dot_color})

    for ev in recent_sec[:5]:
        ev_type = str(ev.get("event_type") or "security_event")
        detail = str(ev.get("detail") or "Security event recorded")
        ts = str(ev.get("created_at_pkt") or ev.get("created_at") or "")
        entries.append(
            {"title": f"Security: {ev_type}", "desc": detail, "ts": ts, "dot": _ORANGE}
        )

    entries.sort(key=lambda x: x["ts"], reverse=True)
    entries = entries[:6]

    rows_html = ""
    for item in entries:
        rows_html += (
            f"<div class='apex-list-row' style='justify-content:flex-start;'>"
            f"  <span class='apex-activity-dot' style='background:{item['dot']};'></span>"
            f"  <div style='min-width:0; flex:1;'>"
            f"    <div style='font-weight:600; font-size:0.86rem; color:{_TEXT};'>{html.escape(item['title'])}</div>"
            f"    <div style='font-size:0.78rem; color:{_MUTED}; overflow-wrap:anywhere;'>{html.escape(item['desc'])}</div>"
            f"    <div style='font-size:0.72rem; color:{_MUTED}; margin-top:2px;'>{html.escape(item['ts'])}</div>"
            f"  </div>"
            f"</div>"
        )

    if not rows_html:
        rows_html = f"<div style='font-size:0.85rem; color:{_MUTED};'>No AI agent activity recorded yet.</div>"

    st.markdown(
        f"""
        <div class="apex-card">
          <div class="apex-card-header">
            <div class="apex-card-heading">AI Agent Activity</div>
            <div class="apex-card-sub">Live Call &amp; Security Feed</div>
          </div>
          {rows_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# Page 1 — Overview
# =============================================================================
def render_page_overview(db_path: str) -> None:
    # 5 KPI cards (real DB queries only)
    total_apts = get_total_appointments(db_path)
    kpis = get_kpis(db_path)
    active_bookings = kpis["active_bookings"]
    total_convs = kpis["total_interactions"]
    escalations = get_escalation_count(db_path)
    blocked_attacks = get_blocked_attacks_count(db_path)

    active_pct = round((active_bookings / total_apts) * 100.0, 1) if total_apts > 0 else 0.0

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Appointments", f"{total_apts:,}", delta=f"{active_bookings:,} booked", delta_color="off")
    c2.metric("Active Bookings", f"{active_bookings:,}", delta=f"{active_pct}% of total", delta_color="off")
    c3.metric(
        "Total Conversations",
        f"{total_convs:,}",
        delta=f"{kpis['voice_share_pct']}% voice / {kpis['text_share_pct']}% text",
        delta_color="off",
    )
    c4.metric("Escalations", f"{escalations:,}", delta=f"{kpis['escalation_rate_pct']}% rate", delta_color="off")
    c5.metric(
        "Blocked Attacks",
        f"{blocked_attacks:,}",
        delta=f"{kpis['blocked_security_events']:,} total events",
        delta_color="off",
    )

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    # Charts row (Altair inside white rounded cards)
    col_left, col_right = st.columns([3, 2])
    with col_left:
        _render_appointments_chart(db_path)
    with col_right:
        _render_channel_donut(db_path)

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    # Bottom Two-Column Cards: Recent Appointments & AI Agent Activity
    recent_apts = get_filtered_appointments(db_path, status="all", limit=5)
    recent_calls = get_recent_call_logs(db_path, limit=5)
    recent_sec = get_recent_security_events(db_path, limit=5)

    card_left, card_right = st.columns(2)
    with card_left:
        _render_recent_appointments_card(recent_apts)
    with card_right:
        _render_ai_activity_card(recent_calls, recent_sec)

    # Detailed masked telemetry tables (preserved for audit & test compatibility)
    st.subheader("Recent Appointments Table")
    if recent_apts:
        df_apts = pd.DataFrame(recent_apts)
        display_cols = [
            "reference_code", "customer_name", "service_type",
            "date", "time_slot", "status", "rescheduled_from",
            "customer_phone", "customer_email", "created_at",
        ]
        avail = [c for c in display_cols if c in df_apts.columns]
        st.dataframe(
            df_apts[avail].rename(columns={
                "reference_code": "Reference",
                "customer_name": "Customer",
                "service_type": "Service",
                "date": "Date",
                "time_slot": "Time (12h)",
                "status": "Status",
                "rescheduled_from": "Rescheduled From",
                "customer_phone": "Phone (Masked)",
                "customer_email": "Email (Masked)",
                "created_at": "Booked At (PKT)",
            }),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No appointment bookings recorded yet.")

    st.subheader("Recent Conversations Table")
    if recent_calls:
        df_calls = pd.DataFrame(recent_calls)
        cols = ["id", "session_id", "interaction_type", "transcript", "escalated", "latency_ms", "created_at"]
        avail = [c for c in cols if c in df_calls.columns]
        st.dataframe(
            df_calls[avail].rename(columns={
                "id": "ID",
                "session_id": "Session",
                "interaction_type": "Channel",
                "transcript": "Transcript (PII Masked)",
                "escalated": "Escalated",
                "latency_ms": "Latency (ms)",
                "created_at": "Timestamp (PKT)",
            }),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No conversation interactions recorded yet.")


# =============================================================================
# Page 2 — Appointments
# =============================================================================
def render_page_appointments(db_path: str) -> None:
    st.caption("Filter, inspect, and track client appointments with automatic PII masking.")

    col_filter_status, col_filter_date = st.columns([1, 2])

    with col_filter_status:
        status_filter = st.selectbox(
            "Status Filter",
            options=["all", "booked", "canceled", "moved"],
            index=0,
            help="Select 'moved' to inspect rescheduled appointments.",
        )

    with col_filter_date:
        date_range = st.date_input(
            "Date Range Filter",
            value=[],
            help="Filter by appointment date range.",
        )

    start_date_str: Optional[str] = None
    end_date_str: Optional[str] = None
    if isinstance(date_range, (list, tuple)):
        if len(date_range) == 2:
            start_date_str = str(date_range[0])
            end_date_str = str(date_range[1])
        elif len(date_range) == 1:
            start_date_str = str(date_range[0])
            end_date_str = str(date_range[0])

    appointments = get_filtered_appointments(
        db_path=db_path,
        status=status_filter,
        start_date=start_date_str,
        end_date=end_date_str,
        limit=200,
    )

    if appointments:
        df_apts = pd.DataFrame(appointments)
        display_cols = [
            "reference_code", "customer_name", "service_type",
            "date", "time_slot", "status", "rescheduled_from",
            "customer_phone", "customer_email", "created_at",
        ]
        avail = [c for c in display_cols if c in df_apts.columns]
        st.dataframe(
            df_apts[avail].rename(columns={
                "reference_code": "Reference",
                "customer_name": "Customer",
                "service_type": "Service",
                "date": "Date",
                "time_slot": "Time (12h)",
                "status": "Status",
                "rescheduled_from": "Rescheduled From",
                "customer_phone": "Phone (Masked)",
                "customer_email": "Email (Masked)",
                "created_at": "Booked At (PKT)",
            }),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(f"Showing up to {len(appointments)} appointment records (latest 200).")
    else:
        st.info("No appointments found matching the selected filter criteria.")


# =============================================================================
# Page 3 — Conversations
# =============================================================================
def render_page_conversations(db_path: str) -> None:
    st.caption("Inspect masked interaction transcripts, latency metrics, and human escalations.")

    call_logs = get_recent_call_logs(db_path, limit=200)

    if call_logs:
        df_calls = pd.DataFrame(call_logs)
        cols = [
            "id", "session_id", "interaction_type", "transcript",
            "summary", "escalated", "escalation_reason", "latency_ms", "created_at",
        ]
        avail = [c for c in cols if c in df_calls.columns]
        st.dataframe(
            df_calls[avail].rename(columns={
                "id": "ID",
                "session_id": "Session",
                "interaction_type": "Channel",
                "transcript": "Transcript (PII Masked)",
                "summary": "Summary",
                "escalated": "Escalated",
                "escalation_reason": "Escalation Reason",
                "latency_ms": "Latency (ms)",
                "created_at": "Timestamp (PKT)",
            }),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(f"Showing {len(call_logs)} recent conversation logs (latest 200).")
    else:
        st.info("No conversation interactions recorded yet.")


# =============================================================================
# Page 4 — Security & Activity Logs
# =============================================================================
def render_page_security_logs(db_path: str) -> None:
    st.caption("Inspect masked security audit events and conversation activity traces.")

    tab_sec, tab_calls = st.tabs(["Security Events", "Interaction Activity Logs"])

    with tab_sec:
        sec_events = get_recent_security_events(db_path, limit=200)
        if sec_events:
            df_sec = pd.DataFrame(sec_events)
            cols = ["id", "session_id", "ip", "event_type", "detail", "created_at"]
            avail = [c for c in cols if c in df_sec.columns]
            st.dataframe(
                df_sec[avail].rename(columns={
                    "id": "ID",
                    "session_id": "Session",
                    "ip": "IP Address",
                    "event_type": "Event Type",
                    "detail": "Detail (PII Masked)",
                    "created_at": "Timestamp (PKT)",
                }),
                use_container_width=True,
                hide_index=True,
            )
            st.caption(f"Showing {len(sec_events)} security audit events (latest 200).")
        else:
            st.info("No security events recorded yet.")

    with tab_calls:
        call_logs = get_recent_call_logs(db_path, limit=200)
        if call_logs:
            df_calls = pd.DataFrame(call_logs)
            cols = ["id", "session_id", "interaction_type", "transcript", "escalated", "latency_ms", "created_at"]
            avail = [c for c in cols if c in df_calls.columns]
            st.dataframe(
                df_calls[avail].rename(columns={
                    "id": "ID",
                    "session_id": "Session",
                    "interaction_type": "Channel",
                    "transcript": "Transcript (PII Masked)",
                    "escalated": "Escalated",
                    "latency_ms": "Latency (ms)",
                    "created_at": "Timestamp (PKT)",
                }),
                use_container_width=True,
                hide_index=True,
            )
            st.caption(f"Showing {len(call_logs)} conversation interaction logs (latest 200).")
        else:
            st.info("No conversation interactions recorded yet.")


# =============================================================================
# Page 5 — Settings
# =============================================================================
def render_page_settings(db_path: str) -> None:
    st.caption("Read-only operational status, database integrity, and telemetry metadata.")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Security Configuration")
        admin_configured = bool(os.getenv("ADMIN_PASSWORD", "").strip())
        st.write(f"**Admin Password Configured:** {'Yes (Active)' if admin_configured else 'No (Unset)'}")

        groq_configured = bool(os.getenv("GROQ_API_KEY", "").strip())
        st.write(f"**Groq API Key Configured:** {'Yes (Configured)' if groq_configured else 'No (Unset)'}")

        st.subheader("Database Connectivity")
        path_obj = Path(db_path).resolve()
        db_ok = check_db_connected(db_path)
        st.write(f"**Database Readable (RO):** {'Yes' if db_ok else 'No'}")
        st.write(f"**Access Mode:** `file:{path_obj.name}?mode=ro` (Strict Read-Only)")

    with col2:
        st.subheader("Evaluation Benchmark")
        eval_report_file = Path("evaluation/eval_report.json")
        if eval_report_file.is_file():
            try:
                with open(eval_report_file, "r", encoding="utf-8") as f:
                    eval_data = json.load(f)
                mode_str = str(eval_data.get("mode", "offline")).upper()
                date_str = str(eval_data.get("date", "Unknown"))[:19]
                st.write(f"**Report Status:** Available (Mode: `{mode_str}`)")
                st.write(f"**Report Timestamp:** `{date_str} UTC`")
                st.write(f"**Benchmark Pass Rate:** `{eval_data.get('pass_rate', 0.0)}%`")
            except Exception:
                st.write("**Report Status:** File error")
        else:
            st.write("**Report Status:** Not generated yet")

        st.subheader("Telemetry Diagnostics")
        _, pkt_date, pkt_time = _pkt_greeting_and_date()
        st.write(f"**Dashboard Refreshed:** `{pkt_date} {pkt_time}`")

        if st.button("Refresh Telemetry", use_container_width=True):
            st.rerun()


if __name__ == "__main__":
    main()
