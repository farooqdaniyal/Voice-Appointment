"""
Apex AI Solutions — Operations Control Center
Warm Cream + Orange SaaS Admin Dashboard (Strict Read-Only Mode)
"""

import base64
from functools import lru_cache
import html
import json
import os
import secrets
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from app.agent import SESSION_IDLE_TTL_SECONDS, SESSION_MAX_MESSAGES
from app.analytics import (
    appointments_to_masked_csv,
    check_db_connected,
    get_active_bookings_per_day,
    get_blocked_attacks_count,
    get_bookings_per_day,
    get_channel_breakdown,
    get_escalation_count,
    get_filtered_appointments,
    get_filtered_call_logs,
    get_filtered_security_events,
    get_kpis,
    get_recent_call_logs,
    get_recent_security_events,
    get_security_summary_counts,
    get_total_appointments,
)
from app.security import (
    ADMIN_LOGIN_LOCKOUT_SECONDS as LOGIN_LOCKOUT_SECONDS,
    ADMIN_LOGIN_MAX_ATTEMPTS as LOGIN_MAX_ATTEMPTS,
    get_admin_login_lockout_remaining as _get_login_lockout_remaining,
    rate_limiter,
    record_admin_login_failure as _record_login_failure,
    reset_admin_login_lockout as _reset_login_lockout,
    verification_lockout,
)
from app.tools import (
    BUSINESS_END,
    BUSINESS_START,
    SLOT_MINUTES,
    VALID_SERVICES,
    format_time_12h,
)
from app.voice import MAX_AUDIO_BYTES

# Load environment configuration
load_dotenv()

# Login brute-force policy constants imported from app.security (shared across F5 reloads)

# Insecure placeholder passwords and emails that must be rejected
DISALLOWED_ADMIN_PASSWORDS = {
    "",
    "admin_secure_password_change_me",
    "changeme",
    "admin",
    "password",
    "123456",
}

DISALLOWED_ADMIN_EMAILS = {
    "",
    "admin@example.com",
    "changeme",
    "admin@admin.com",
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
            gap: 10px;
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

        /* Visually hide native radio input & circle/dot ONLY (never stMarkdownContainer / <p>) */
        [data-testid="stSidebar"] [role="radiogroup"] input[type="radio"] {{
            position: absolute !important;
            opacity: 0 !important;
            width: 0 !important;
            min-width: 0 !important;
            max-width: 0 !important;
            height: 0 !important;
            min-height: 0 !important;
            max-height: 0 !important;
            overflow: hidden !important;
            margin: 0 !important;
            padding: 0 !important;
            border: 0 !important;
            flex: 0 0 0 !important;
            appearance: none !important;
            -webkit-appearance: none !important;
            pointer-events: none !important;
        }}

        [data-testid="stSidebar"] [role="radiogroup"] label div:not([data-testid="stMarkdownContainer"]):not(:has([data-testid="stMarkdownContainer"])):not([data-testid="stMarkdownContainer"] *),
        [data-testid="stSidebar"] [role="radiogroup"] label span:not([data-testid="stMarkdownContainer"]):not(:has([data-testid="stMarkdownContainer"])):not([data-testid="stMarkdownContainer"] *) {{
            position: absolute !important;
            opacity: 0 !important;
            width: 0 !important;
            min-width: 0 !important;
            max-width: 0 !important;
            height: 0 !important;
            min-height: 0 !important;
            max-height: 0 !important;
            overflow: hidden !important;
            margin: 0 !important;
            padding: 0 !important;
            border: 0 !important;
            flex: 0 0 0 !important;
            pointer-events: none !important;
        }}

        [data-testid="stSidebar"] [role="radiogroup"] label div:not([data-testid="stMarkdownContainer"]):not(:has([data-testid="stMarkdownContainer"])):not([data-testid="stMarkdownContainer"] *)::before,
        [data-testid="stSidebar"] [role="radiogroup"] label div:not([data-testid="stMarkdownContainer"]):not(:has([data-testid="stMarkdownContainer"])):not([data-testid="stMarkdownContainer"] *)::after,
        [data-testid="stSidebar"] [role="radiogroup"] label span:not([data-testid="stMarkdownContainer"]):not(:has([data-testid="stMarkdownContainer"])):not([data-testid="stMarkdownContainer"] *)::before,
        [data-testid="stSidebar"] [role="radiogroup"] label span:not([data-testid="stMarkdownContainer"]):not(:has([data-testid="stMarkdownContainer"])):not([data-testid="stMarkdownContainer"] *)::after {{
            content: none !important;
            display: none !important;
        }}

        /* Ensure label text container is always visible beside the icon */
        [data-testid="stSidebar"] [role="radiogroup"] label [data-testid="stMarkdownContainer"],
        [data-testid="stSidebar"] [role="radiogroup"] label p {{
            display: block !important;
            opacity: 1 !important;
            visibility: visible !important;
            position: static !important;
            width: auto !important;
            height: auto !important;
            overflow: visible !important;
            flex: 1 1 auto !important;
            margin: 0 !important;
            font-size: 0.9rem !important;
            line-height: 1.35 !important;
            color: inherit !important;
            white-space: normal !important;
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

        /* Crisp inline SVG icons for each navigation pill (supports direct labels or wrapped labels) */
        [data-testid="stSidebar"] [role="radiogroup"] label::before {{
            content: "";
            display: inline-block;
            width: 18px;
            height: 18px;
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

        [data-testid="stSidebar"] [role="radiogroup"] > label:nth-child(1)::before,
        [data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(1) label::before {{
            -webkit-mask-image: url("{_ICON_OVERVIEW}");
            mask-image: url("{_ICON_OVERVIEW}");
        }}
        [data-testid="stSidebar"] [role="radiogroup"] > label:nth-child(2)::before,
        [data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(2) label::before {{
            -webkit-mask-image: url("{_ICON_APPOINTMENTS}");
            mask-image: url("{_ICON_APPOINTMENTS}");
        }}
        [data-testid="stSidebar"] [role="radiogroup"] > label:nth-child(3)::before,
        [data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(3) label::before {{
            -webkit-mask-image: url("{_ICON_CONVERSATIONS}");
            mask-image: url("{_ICON_CONVERSATIONS}");
        }}
        [data-testid="stSidebar"] [role="radiogroup"] > label:nth-child(4)::before,
        [data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(4) label::before {{
            -webkit-mask-image: url("{_ICON_SECURITY}");
            mask-image: url("{_ICON_SECURITY}");
        }}
        [data-testid="stSidebar"] [role="radiogroup"] > label:nth-child(5)::before,
        [data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(5) label::before {{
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

        .apex-badge-booked,
        .apex-pill-booked {{
            background: #DCFCE7;
            color: #166534;
        }}

        .apex-badge-moved,
        .apex-pill-moved {{
            background: #DBEAFE;
            color: #1D4ED8;
        }}

        .apex-badge-canceled,
        .apex-pill-canceled {{
            background: #FEE2E2;
            color: #B91C1C;
        }}

        /* ── Shared SaaS Table Card ───────────────────────────── */
        .apex-table-card {{
            background: {_CARD};
            border: 1px solid {_BORDER};
            border-radius: 16px;
            box-shadow: 0 4px 16px rgba(249, 115, 22, 0.05);
            overflow-x: auto;
            margin-bottom: 1rem;
        }}

        .apex-table-card-head {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 14px 18px;
            border-bottom: 1px solid {_BORDER};
        }}

        .apex-table-card-title {{
            font-size: 1rem;
            font-weight: 700;
            color: {_TEXT};
        }}

        .apex-table-card-sub {{
            font-size: 0.78rem;
            color: {_MUTED};
        }}

        table.apex-table {{
            width: 100%;
            border-collapse: collapse;
            text-align: left;
            font-size: 0.86rem;
        }}

        table.apex-table thead tr {{
            background: {_BG_SOFT};
            border-bottom: 1px solid {_BORDER};
        }}

        table.apex-table th {{
            padding: 12px 14px;
            color: #475569;
            font-weight: 600;
            font-size: 13px;
            white-space: nowrap;
        }}

        table.apex-table tbody tr {{
            border-bottom: 1px solid #F8EDE2;
            transition: background-color 0.12s ease;
        }}

        table.apex-table tbody tr:last-child {{
            border-bottom: none;
        }}

        table.apex-table tbody tr:hover {{
            background: #FFFBF5;
        }}

        table.apex-table td {{
            padding: 12px 14px;
            color: {_TEXT};
            vertical-align: middle;
        }}

        table.apex-table td.apex-td-bold {{
            color: #0F172A;
            font-weight: 700;
            white-space: nowrap;
        }}

        table.apex-table td.apex-td-trunc {{
            max-width: 240px;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}

        table.apex-table td.apex-td-empty {{
            text-align: center;
            padding: 28px 14px;
            color: {_MUTED};
            font-size: 0.9rem;
        }}

        .apex-pill {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            white-space: nowrap;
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
# Auth Gate (Warm Cream / Peach + Orange Split-Screen)
# =============================================================================
_ICON_MAIL = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' "
    "fill='none' stroke='%23C2410C' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E"
    "%3Crect x='2' y='4' width='20' height='16' rx='2'/%3E"
    "%3Cpath d='m22 7-8.97 5.7a1.94 1.94 0 0 1-2.06 0L2 7'/%3E%3C/svg%3E"
)
_ICON_LOCK = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' "
    "fill='none' stroke='%23C2410C' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E"
    "%3Crect x='3' y='11' width='18' height='11' rx='2'/%3E"
    "%3Cpath d='M7 11V7a5 5 0 0 1 10 0v4'/%3E%3C/svg%3E"
)


@lru_cache(maxsize=1)
def _get_login_bg_data_uri() -> Optional[str]:
    """Read and base64-encode assets/login-bg.jpg once if it exists and is <= 700 KB."""
    bg_file = Path(__file__).parent / "assets" / "login-bg.jpg"
    try:
        if bg_file.is_file() and bg_file.stat().st_size <= 700 * 1024:
            encoded = base64.b64encode(bg_file.read_bytes()).decode("ascii")
            return f"data:image/jpeg;base64,{encoded}"
    except Exception:
        return None
    return None


def _login_background_css() -> str:
    """Return full-page warm cream/peach background CSS, optionally with cached assets/login-bg.jpg."""
    data_uri = _get_login_bg_data_uri()
    if data_uri:
        return (
            "background-image: linear-gradient(120deg, rgba(255,253,249,0.72) 0%, "
            "rgba(253,246,238,0.62) 55%, rgba(253,226,196,0.68) 100%), "
            f"url('{data_uri}'); "
            "background-size: cover; background-position: center; background-repeat: no-repeat;"
        )
    base_grad = (
        f"radial-gradient(circle at 12% 18%, rgba(249, 115, 22, 0.14), transparent 42%), "
        f"radial-gradient(circle at 88% 82%, rgba(255, 237, 213, 0.9), transparent 48%), "
        f"linear-gradient(135deg, {_BG} 0%, {_BG_SOFT} 55%, {_PEACH} 100%)"
    )
    return f"background: {base_grad};"


def _apply_login_css() -> None:
    """Inject logged-out split-screen CSS without leaking into authenticated views."""
    bg_rule = _login_background_css()
    st.markdown(
        f"""
        <style>
        /* Hide Streamlit chrome only while logged out */
        section[data-testid="stSidebar"],
        header[data-testid="stHeader"],
        [data-testid="stToolbar"],
        #MainMenu,
        footer {{
            display: none !important;
        }}

        [data-testid="stAppViewContainer"] {{
            {bg_rule}
            min-height: 100vh;
        }}

        [data-testid="stMainBlockContainer"] {{
            max-width: 1120px !important;
            padding-top: 1.5rem !important;
            padding-bottom: 2rem !important;
        }}

        /* Visually keep st.title("Ops Authentication") accessible to screen readers & AppTest */
        div[data-testid="stHeading"]:has(#ops-authentication),
        div[data-testid="stHeadingWithActionElements"]:has(#ops-authentication) {{
            position: absolute !important;
            width: 1px !important;
            height: 1px !important;
            padding: 0 !important;
            margin: -1px !important;
            overflow: hidden !important;
            clip: rect(0, 0, 0, 0) !important;
            white-space: nowrap !important;
            border: 0 !important;
        }}

        .apex-login-topbar {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 12px;
            margin-bottom: 2rem;
            padding-bottom: 1rem;
            border-bottom: 1px solid {_BORDER};
        }}

        .apex-login-brand {{
            display: flex;
            align-items: center;
            gap: 12px;
        }}

        .apex-login-badge {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
            background: {_CARD};
            border: 1px solid {_BORDER};
            color: {_TEXT};
            border-radius: 999px;
            padding: 6px 14px;
            font-size: 0.82rem;
            font-weight: 600;
            box-shadow: 0 2px 8px rgba(249, 115, 22, 0.06);
        }}

        .apex-login-left {{
            padding: 1rem 1rem 1rem 0;
        }}

        .apex-login-heading {{
            font-size: 2.35rem;
            font-weight: 800;
            line-height: 1.15;
            color: {_TEXT};
            margin-bottom: 0.75rem;
            letter-spacing: -0.02em;
        }}

        .apex-login-heading span {{
            color: {_ORANGE_DARK};
        }}

        .apex-login-sub {{
            font-size: 1.02rem;
            color: {_MUTED};
            margin-bottom: 1.25rem;
        }}

        .apex-login-divider {{
            width: 64px;
            height: 4px;
            border-radius: 999px;
            background: linear-gradient(90deg, {_ORANGE}, {_PEACH});
            margin-bottom: 1.5rem;
        }}

        .apex-login-feature {{
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 10px 14px;
            margin-bottom: 10px;
            background: rgba(255, 255, 255, 0.75);
            border: 1px solid {_BORDER};
            border-radius: 14px;
            color: {_TEXT};
            font-size: 0.94rem;
            font-weight: 500;
        }}

        .apex-login-feature-icon {{
            width: 34px;
            height: 34px;
            border-radius: 10px;
            background: {_PEACH};
            color: {_ORANGE_DARK};
            display: inline-flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }}

        /* Right panel white rounded card */
        div[data-testid="stForm"] {{
            background: {_CARD} !important;
            border: 1px solid {_BORDER} !important;
            border-radius: 18px !important;
            padding: 1.75rem 1.75rem 1.5rem !important;
            box-shadow: 0 12px 32px rgba(249, 115, 22, 0.10) !important;
        }}

        /* Real <label> icons for Email & Password */
        [data-testid="stForm"] [data-testid="stTextInput"]:has(input[aria-label="Email"]) label p::before,
        [data-testid="stForm"] [data-testid="stTextInput"]:has(input[aria-label="Password"]) label p::before {{
            content: "";
            display: inline-block;
            width: 14px;
            height: 14px;
            margin-right: 7px;
            vertical-align: -2px;
            background-size: contain;
            background-repeat: no-repeat;
        }}

        [data-testid="stForm"] [data-testid="stTextInput"]:has(input[aria-label="Email"]) label p::before {{
            background-image: url("{_ICON_MAIL}");
        }}

        [data-testid="stForm"] [data-testid="stTextInput"]:has(input[aria-label="Password"]) label p::before {{
            background-image: url("{_ICON_LOCK}");
        }}

        /* Input container styling */
        [data-testid="stTextInput"] [data-baseweb="input"] {{
            background: {_CARD} !important;
            border: 1px solid #E5D5C3 !important;
            border-radius: 10px !important;
            box-shadow: none !important;
            transition: border-color 0.15s ease, box-shadow 0.15s ease !important;
        }}

        [data-testid="stTextInput"] [data-baseweb="input"]:focus-within {{
            border-color: {_ORANGE} !important;
            box-shadow: 0 0 0 3px rgba(249, 115, 22, 0.18) !important;
        }}

        [data-testid="stTextInput"] input {{
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
        }}

        /* Password eye toggle button */
        [data-testid="stTextInput"] button {{
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
            color: #64748B !important;
            padding: 0 10px !important;
            min-height: auto !important;
        }}

        [data-testid="stTextInput"] button:hover {{
            color: #C2410C !important;
            background: rgba(249, 115, 22, 0.08) !important;
            border-radius: 6px !important;
        }}

        [data-testid="stTextInput"] button:focus-visible {{
            outline: 2px solid {_ORANGE} !important;
            outline-offset: 2px !important;
            border-radius: 6px !important;
        }}

        [data-testid="stTextInput"] button svg {{
            width: 18px !important;
            height: 18px !important;
        }}

        /* Full-width #F97316 Sign In submit button ONLY (with dark #1E293B text) */
        [data-testid="stFormSubmitButton"] button {{
            background-color: {_ORANGE} !important;
            color: {_TEXT} !important;
            border: 1px solid #EA580C !important;
            border-radius: 12px !important;
            font-weight: 700 !important;
            padding: 0.65rem 1rem !important;
            width: 100% !important;
            transition: background-color 0.15s ease, box-shadow 0.15s ease !important;
        }}

        [data-testid="stFormSubmitButton"] button:hover {{
            background-color: #EA580C !important;
            color: {_TEXT} !important;
        }}

        [data-testid="stFormSubmitButton"] button:focus-visible {{
            outline: 3px solid {_ORANGE_DARK} !important;
            outline-offset: 2px !important;
        }}

        .apex-login-footer {{
            margin-top: 2.25rem;
            padding-top: 1rem;
            border-top: 1px solid {_BORDER};
            text-align: center;
            color: {_MUTED};
            font-size: 0.82rem;
        }}

        @media (max-width: 768px) {{
            .apex-login-heading {{
                font-size: 1.85rem;
            }}
            .apex-login-left {{
                padding: 0 0 1rem 0;
            }}
            div[data-testid="stForm"] {{
                padding: 1.25rem !important;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_login_gate(configured_admin_email: str, configured_admin_pw: str) -> None:
    """
    Authentication Gate with Email + Password and Brute-Force Rate Limiting.
    Note: A normal browser reload (F5) starts a new Streamlit session; login state
    is intentionally kept in st.session_state and not persisted across reloads,
    while failed-attempt lockout is enforced at module scope so reloads cannot bypass it.
    """
    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False

    if st.session_state["authenticated"]:
        return

    _apply_login_css()

    # Accessible st.title preserved for tests (visually hidden via sr-only CSS)
    st.title("Ops Authentication")

    # Top bar
    st.markdown(
        f"""
        <div class="apex-login-topbar">
          <div class="apex-login-brand">
            <div style="width:40px; height:40px; border-radius:11px; background:{_ORANGE};
                        display:flex; align-items:center; justify-content:center; flex-shrink:0;
                        box-shadow:0 4px 12px rgba(249,115,22,0.22);">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="white"
                   stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                <path d="M12 4L4 20h16L12 4z"/>
                <line x1="7" y1="14" x2="17" y2="14"/>
              </svg>
            </div>
            <div>
              <div style="font-weight:700; font-size:1rem; color:{_TEXT};">Apex AI Solutions</div>
              <div style="font-size:0.78rem; color:{_MUTED};">Operations Control Center</div>
            </div>
          </div>
          <div class="apex-login-badge">
            <span style="width:8px; height:8px; border-radius:50%; background:{_SUCCESS}; display:inline-block;"></span>
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="{_ORANGE_DARK}"
                 stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
              <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
            </svg>
            <span>Secure Access</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.15, 1], gap="large")

    with col_left:
        st.markdown(
            f"""
            <div class="apex-login-left">
              <div class="apex-login-heading">Ops <span>Authentication</span></div>
              <div class="apex-login-sub">Secure access for authorized personnel</div>
              <div class="apex-login-divider"></div>
              <div class="apex-login-feature">
                <span class="apex-login-feature-icon">
                  <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor"
                       stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-3 3"/>
                  </svg>
                </span>
                <span>Read-only telemetry</span>
              </div>
              <div class="apex-login-feature">
                <span class="apex-login-feature-icon">
                  <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor"
                       stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7Z"/>
                    <circle cx="12" cy="12" r="3"/>
                  </svg>
                </span>
                <span>Masked customer data</span>
              </div>
              <div class="apex-login-feature">
                <span class="apex-login-feature-icon">
                  <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor"
                       stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <rect x="3" y="11" width="18" height="11" rx="2"/>
                    <path d="M7 11V7a5 5 0 0 1 10 0v4"/>
                  </svg>
                </span>
                <span>Login lockout protection</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_right:
        # Brute-force lockout check (module-level, survives session reloads)
        remaining_sec = _get_login_lockout_remaining()
        if remaining_sec > 0:
            st.error(
                f"**Access Locked:** Too many failed login attempts in this session. "
                f"Please wait {remaining_sec} seconds before trying again."
            )
            st.stop()

        with st.form("login_form"):
            st.markdown(
                f"""
                <div style="text-align:center; margin-bottom:1rem;">
                  <div style="display:inline-flex; align-items:center; justify-content:center;
                              width:48px; height:48px; border-radius:14px; background:{_ORANGE};
                              margin-bottom:0.65rem; box-shadow:0 4px 12px rgba(249,115,22,0.22);">
                    <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="white"
                         stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                      <path d="M12 4L4 20h16L12 4z"/>
                      <line x1="7" y1="14" x2="17" y2="14"/>
                    </svg>
                  </div>
                  <div style="font-size:1.3rem; font-weight:700; color:{_TEXT};">Ops Authentication</div>
                  <div style="font-size:0.84rem; color:{_MUTED}; margin-top:2px;">
                    Sign in with your administrator email and password
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            entered_email = st.text_input(
                "Email",
                placeholder="Enter admin email...",
            )
            entered_pw = st.text_input(
                "Password",
                type="password",
                placeholder="Enter admin password...",
            )
            submitted = st.form_submit_button("Sign In", use_container_width=True)

            st.markdown(
                f"""
                <div style="display:flex; align-items:center; justify-content:center; gap:6px;
                            margin-top:0.75rem; font-size:0.78rem; color:{_MUTED};">
                  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor"
                       stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <rect x="3" y="11" width="18" height="11" rx="2"/>
                    <path d="M7 11V7a5 5 0 0 1 10 0v4"/>
                  </svg>
                  <span>Authorized personnel only</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if submitted:
                norm_email = (entered_email or "").strip().lower()
                norm_pw = (entered_pw or "").strip()
                # Evaluate both comparisons unconditionally to prevent timing leaks
                email_ok = secrets.compare_digest(norm_email, configured_admin_email)
                pw_ok = secrets.compare_digest(norm_pw, configured_admin_pw)

                if norm_email and norm_pw and email_ok and pw_ok:
                    st.session_state["authenticated"] = True
                    _reset_login_lockout()
                    st.rerun()
                else:
                    time.sleep(0.5)
                    newly_locked = _record_login_failure()
                    if newly_locked:
                        st.error(
                            f"Too many failed attempts. Login form is locked for {int(LOGIN_LOCKOUT_SECONDS)} seconds."
                        )
                    else:
                        st.error("Invalid email or password.")

    current_year = html.escape(str(datetime.now().year))
    st.markdown(
        f"""
        <div class="apex-login-footer">
          © {current_year} Apex AI Solutions
        </div>
        """,
        unsafe_allow_html=True,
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
        key="nav_page",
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
            <div style="font-size:0.74rem; color:{_MUTED};">Administrator · {db_name_escaped}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.sidebar.button("Refresh Data", key="refresh_data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    if st.sidebar.button("Logout", key="logout_btn", use_container_width=True):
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
          <div class="apex-breadcrumb">Apex AI Solutions \u00a0/\u00a0 <strong>{safe_page}</strong></div>
          <div class="apex-pill-row">
            <span class="status-pill-online"><span class="status-dot"></span>System Online</span>
            <span class="{db_cls}"><span class="status-dot"></span>{db_label}</span>
          </div>
        </div>
        <div class="apex-greeting-row">
          <div>
            <div class="apex-greeting-title">{html.escape(greeting)}</div>
            <div class="apex-greeting-sub">Here's what's happening with your business today.</div>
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

    h_title_col, h_refresh_col = st.columns([6, 1])
    with h_title_col:
        st.title(page)
    with h_refresh_col:
        if st.button("Refresh", key="refresh_header", use_container_width=True):
            st.cache_data.clear()
            st.rerun()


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
    configured_admin_email = os.getenv("ADMIN_EMAIL", "").strip().lower()
    if (
        not configured_admin_pw
        or configured_admin_pw in DISALLOWED_ADMIN_PASSWORDS
        or not configured_admin_email
        or configured_admin_email in DISALLOWED_ADMIN_EMAILS
    ):
        st.title("Apex AI Solutions — Operations Control Center")
        st.error(
            "**Configuration Warning:** `ADMIN_EMAIL` or `ADMIN_PASSWORD` is unset, empty, or configured to an "
            "insecure default placeholder.\n\n"
            "To enable the Ops Dashboard, please update your `.env` file with a strong, custom "
            "`ADMIN_EMAIL` and `ADMIN_PASSWORD` and reload the application."
        )
        st.stop()

    # 2. Authenticate before showing any page content
    render_login_gate(configured_admin_email, configured_admin_pw)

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


_STATUS_BADGE_MAP: Dict[str, tuple[str, str]] = {
    "booked": ("Booked", "apex-pill-booked"),
    "moved": ("Moved", "apex-pill-moved"),
    "canceled": ("Canceled", "apex-pill-canceled"),
}

_ESCALATED_BADGE_MAP: Dict[str, tuple[str, str]] = {
    "1": ("Escalated", "apex-pill-canceled"),
    "true": ("Escalated", "apex-pill-canceled"),
    "yes": ("Escalated", "apex-pill-canceled"),
    "0": ("Resolved", "apex-pill-booked"),
    "false": ("Resolved", "apex-pill-booked"),
    "no": ("Resolved", "apex-pill-booked"),
}


def _normalize_appointment_row(apt: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy of an appointment row with normalized display status ('booked'/'moved'/'canceled')."""
    row = dict(apt)
    raw_status = str(row.get("status") or "").strip().lower()
    resched = str(row.get("rescheduled_from") or "").strip()
    if raw_status == "canceled":
        row["status_display"] = "canceled"
    elif raw_status == "moved" or resched:
        row["status_display"] = "moved"
    else:
        row["status_display"] = "booked"
    return row


def render_saas_table(
    columns: List[tuple[str, str]],
    rows: List[Dict[str, Any]],
    empty_message: str = "No records yet.",
    bold_keys: Optional[set[str]] = None,
    truncate_keys: Optional[set[str]] = None,
    badge_key: Optional[str] = None,
    badge_map: Optional[Dict[str, tuple[str, str]]] = None,
    title: Optional[str] = None,
    subtitle: Optional[str] = None,
) -> None:
    """Render a warm-cream & orange SaaS table inside a rounded white card with full XSS escaping."""
    bold_set = bold_keys or set()
    trunc_set = truncate_keys or set()
    bmap = badge_map or {}

    header_html = ""
    if title:
        sub_html = f"<div class='apex-table-card-sub'>{html.escape(subtitle or '')}</div>" if subtitle else ""
        header_html = (
            f"<div class='apex-table-card-head'>"
            f"  <div class='apex-table-card-title'>{html.escape(title)}</div>"
            f"  {sub_html}"
            f"</div>"
        )

    ths = "".join(f"<th>{html.escape(label)}</th>" for _, label in columns)

    if not rows:
        body_html = f"<tr><td colspan='{len(columns)}' class='apex-td-empty'>{html.escape(empty_message)}</td></tr>"
    else:
        row_chunks: List[str] = []
        for row in rows:
            tds: List[str] = []
            for key, _ in columns:
                raw_val = row.get(key, "")
                raw_str = "" if raw_val is None else str(raw_val)
                escaped_val = html.escape(raw_str)

                if badge_key and key == badge_key and bmap:
                    norm = raw_str.strip().lower()
                    badge_label, badge_cls = bmap.get(norm, (raw_str.capitalize() or "Unknown", "apex-pill-moved"))
                    tds.append(f"<td><span class='apex-pill {badge_cls}'>{html.escape(badge_label)}</span></td>")
                elif key in trunc_set:
                    tds.append(f"<td class='apex-td-trunc' title='{escaped_val}'>{escaped_val}</td>")
                elif key in bold_set:
                    tds.append(f"<td class='apex-td-bold'>{escaped_val}</td>")
                else:
                    tds.append(f"<td>{escaped_val}</td>")
            row_chunks.append(f"<tr>{''.join(tds)}</tr>")
        body_html = "".join(row_chunks)

    st.markdown(
        f"""
        <div class="apex-table-card">
          {header_html}
          <table class="apex-table">
            <thead><tr>{ths}</tr></thead>
            <tbody>{body_html}</tbody>
          </table>
        </div>
        """,
        unsafe_allow_html=True,
    )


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
            f"    <div style='font-size:0.78rem; color:{_MUTED};'>{service} · {date_str} {time_str}</div>"
            f"    <div style='font-size:0.74rem; color:{_MUTED};'>{phone} · {email}</div>"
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
            <div class="apex-card-sub">Masked PII · PKT</div>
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
            <div class="apex-card-sub">Live Call & Security Feed</div>
          </div>
          {rows_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


_APPOINTMENT_TABLE_COLS: List[tuple[str, str]] = [
    ("reference_code", "Reference"),
    ("customer_name", "Customer"),
    ("service_type", "Service"),
    ("date", "Date"),
    ("time_slot", "Time (12h)"),
    ("status_display", "Status"),
    ("customer_phone", "Phone (Masked)"),
    ("customer_email", "Email (Masked)"),
    ("created_at", "Booked At (PKT)"),
]


def _render_appointments_saas_table(
    appointments: List[Dict[str, Any]],
    title: str,
    subtitle: str,
    empty_message: str = "No appointments yet.",
) -> None:
    """Render appointments using the shared SaaS table card."""
    norm_rows = [_normalize_appointment_row(a) for a in appointments]
    render_saas_table(
        columns=_APPOINTMENT_TABLE_COLS,
        rows=norm_rows,
        empty_message=empty_message,
        bold_keys={"reference_code"},
        truncate_keys={"service_type", "customer_email"},
        badge_key="status_display",
        badge_map=_STATUS_BADGE_MAP,
        title=title,
        subtitle=subtitle,
    )


def _render_appointments_dataframe(appointments: List[Dict[str, Any]]) -> None:
    """Render masked appointments dataframe inside a collapsed audit expander."""
    if not appointments:
        st.info("No appointment bookings recorded yet.")
        return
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


def _render_calls_dataframe(call_logs: List[Dict[str, Any]], include_summary: bool = False) -> None:
    """Render masked call logs dataframe inside a collapsed audit expander."""
    if not call_logs:
        st.info("No conversation interactions recorded yet.")
        return
    df_calls = pd.DataFrame(call_logs)
    cols = (
        ["id", "session_id", "interaction_type", "transcript", "summary", "escalated", "escalation_reason", "latency_ms", "created_at"]
        if include_summary
        else ["id", "session_id", "interaction_type", "transcript", "escalated", "latency_ms", "created_at"]
    )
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

    # Overview-only Audit Data View (SaaS HTML tables + collapsed st.dataframe for test/export compatibility)
    with st.expander("Audit Data View (Masked Telemetry)", expanded=False):
        _render_appointments_saas_table(
            recent_apts,
            title="Recent Appointments (Audit)",
            subtitle="Masked PII · PKT",
            empty_message="No appointments yet.",
        )
        render_saas_table(
            columns=[
                ("id", "ID"),
                ("session_id", "Session"),
                ("interaction_type", "Channel"),
                ("transcript", "Transcript (PII Masked)"),
                ("escalated", "Status"),
                ("latency_ms", "Latency (ms)"),
                ("created_at", "Timestamp (PKT)"),
            ],
            rows=recent_calls,
            empty_message="No conversation interactions yet.",
            bold_keys={"id", "session_id"},
            truncate_keys={"transcript"},
            badge_key="escalated",
            badge_map=_ESCALATED_BADGE_MAP,
            title="Recent Conversations (Audit)",
            subtitle="Masked PII · PKT",
        )
        _render_appointments_dataframe(recent_apts)
        _render_calls_dataframe(recent_calls, include_summary=False)


# =============================================================================
# Page 2 — Appointments
# =============================================================================
def render_page_appointments(db_path: str) -> None:
    st.caption("Filter, inspect, and export client appointments with strictly masked PII.")

    with st.container(border=True):
        col_search, col_status, col_svc, col_date, col_sort = st.columns([1.4, 1, 1.2, 1.4, 1.2])

        with col_search:
            search_query = st.text_input(
                "Search",
                placeholder="Reference or customer...",
                key="apt_search",
            )

        with col_status:
            status_label = st.selectbox(
                "Status",
                options=["All", "Booked", "Canceled"],
                index=0,
                key="apt_status",
            )

        with col_svc:
            service_filter = st.selectbox(
                "Service",
                options=["All"] + list(VALID_SERVICES),
                index=0,
                key="apt_service",
            )

        with col_date:
            date_range = st.date_input(
                "Date Range",
                value=[],
                help="Filter by appointment date range.",
                key="apt_dates",
            )

        with col_sort:
            sort_label = st.selectbox(
                "Sort By",
                options=["Newest Booked First", "Appointment Date"],
                index=0,
                key="apt_sort",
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

    sort_by = "booked_at_desc" if sort_label == "Newest Booked First" else "appointment_date_desc"

    appointments = get_filtered_appointments(
        db_path=db_path,
        status=status_label.lower(),
        start_date=start_date_str,
        end_date=end_date_str,
        search=search_query,
        service=service_filter,
        sort_by=sort_by,
        limit=200,
    )

    booked_cnt = sum(1 for a in appointments if a.get("status") == "booked")
    canceled_cnt = sum(1 for a in appointments if a.get("status") == "canceled")
    k1, k2, k3, k4 = st.columns([1, 1, 1, 1.2])
    k1.metric("Filtered Total", f"{len(appointments):,}")
    k2.metric("Booked", f"{booked_cnt:,}")
    k3.metric("Canceled", f"{canceled_cnt:,}")
    with k4:
        st.download_button(
            label="Download Masked CSV",
            data=appointments_to_masked_csv(appointments),
            file_name="appointments_masked.csv",
            mime="text/csv",
            use_container_width=True,
        )

    _render_appointments_saas_table(
        appointments,
        title="Appointments Table",
        subtitle=f"Showing {len(appointments)} record(s) (latest 200)",
        empty_message="No appointments found matching the selected filter criteria.",
    )

    with st.expander("Masked DataFrame Export", expanded=False):
        _render_appointments_dataframe(appointments)


# =============================================================================
# Page 3 — Conversations
# =============================================================================
def render_page_conversations(db_path: str) -> None:
    st.caption("Inspect masked interaction transcripts, latency metrics, and human escalations.")

    with st.container(border=True):
        c_sess, c_chan, c_stat = st.columns([1.6, 1, 1])
        with c_sess:
            sess_search = st.text_input(
                "Session ID",
                placeholder="Filter by partial session ID...",
                key="conv_session_search",
            )
        with c_chan:
            channel_filter = st.selectbox(
                "Channel",
                options=["All", "Text", "Voice"],
                index=0,
                key="conv_channel",
            )
        with c_stat:
            conv_status = st.selectbox(
                "Status",
                options=["All", "Resolved", "Escalated"],
                index=0,
                key="conv_status",
            )

    call_logs = get_filtered_call_logs(
        db_path,
        session_search=sess_search,
        channel=channel_filter.lower(),
        status=conv_status.lower(),
        limit=200,
    )

    conv_cols: List[tuple[str, str]] = [
        ("id", "ID"),
        ("session_id_short", "Session"),
        ("interaction_type", "Channel"),
        ("transcript", "Transcript (PII Masked)"),
        ("escalated", "Status"),
        ("latency_ms", "Latency (ms)"),
        ("created_at", "Timestamp (PKT)"),
    ]
    render_saas_table(
        columns=conv_cols,
        rows=call_logs,
        empty_message="No conversation interactions recorded matching these filters.",
        bold_keys={"id", "session_id_short"},
        truncate_keys={"transcript"},
        badge_key="escalated",
        badge_map=_ESCALATED_BADGE_MAP,
        title="Conversations & Call Logs",
        subtitle=f"Showing {len(call_logs)} interaction(s) (latest 200)",
    )

    with st.expander("Masked DataFrame Export", expanded=False):
        _render_calls_dataframe(call_logs, include_summary=True)


# =============================================================================
# Page 4 — Security & Activity Logs
# =============================================================================
def render_page_security_logs(db_path: str) -> None:
    st.caption("Inspect masked security audit events and conversation activity traces.")

    counts = get_security_summary_counts(db_path)
    b1, b2, b3, b4, b5 = st.columns(5)
    b1.metric("Security Events", f"{counts['total_events']:,}")
    b2.metric("Prompt Injections", f"{counts['prompt_injection']:,}")
    b3.metric("Rate Limited", f"{counts['rate_limited']:,}")
    b4.metric("Auth & Lockouts", f"{counts['auth_failure'] + counts['verification_lockout']:,}")
    b5.metric("Escalated Calls", f"{counts['escalated_calls']:,}")

    tab_sec, tab_calls = st.tabs(["Security Events", "Interaction Activity Logs"])

    with tab_sec:
        ev_filter = st.selectbox(
            "Event Type Filter",
            options=[
                "All",
                "prompt_injection",
                "rate_limited",
                "verification_lockout",
                "auth_failure",
                "invalid_input",
            ],
            index=0,
            key="sec_event_filter",
        )
        sec_events = get_filtered_security_events(db_path, event_type=ev_filter.lower(), limit=200)
        sec_cols: List[tuple[str, str]] = [
            ("id", "ID"),
            ("session_id", "Session"),
            ("ip", "IP Address"),
            ("event_type", "Event Type"),
            ("detail", "Detail (PII Masked)"),
            ("created_at", "Timestamp (PKT)"),
        ]
        render_saas_table(
            columns=sec_cols,
            rows=sec_events,
            empty_message="No security events recorded yet.",
            bold_keys={"id", "event_type"},
            truncate_keys={"detail"},
            title="Security Events & Audit Log",
            subtitle=f"Showing {len(sec_events)} event(s) (latest 200)",
        )

        with st.expander("Masked DataFrame Export", expanded=False):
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
            else:
                st.info("No security events recorded yet.")

    with tab_calls:
        call_logs = get_filtered_call_logs(db_path, limit=200)
        act_cols: List[tuple[str, str]] = [
            ("id", "ID"),
            ("session_id_short", "Session"),
            ("interaction_type", "Channel"),
            ("transcript", "Transcript (PII Masked)"),
            ("escalated", "Status"),
            ("latency_ms", "Latency (ms)"),
            ("created_at", "Timestamp (PKT)"),
        ]
        render_saas_table(
            columns=act_cols,
            rows=call_logs,
            empty_message="No conversation interactions recorded yet.",
            bold_keys={"id", "session_id_short"},
            truncate_keys={"transcript"},
            badge_key="escalated",
            badge_map=_ESCALATED_BADGE_MAP,
            title="Interaction Activity Logs",
            subtitle=f"Showing {len(call_logs)} interaction(s) (latest 200)",
        )

        with st.expander("Masked DataFrame Export", expanded=False):
            _render_calls_dataframe(call_logs, include_summary=False)


# =============================================================================
# Page 5 — Settings
# =============================================================================
def _render_settings_card(title: str, subtitle: str, rows: List[tuple[str, str]]) -> None:
    """Render a structured SaaS settings card with full HTML escaping."""
    rows_html = "".join(
        f"<div class='apex-list-row'>"
        f"  <span style='font-size:0.86rem; color:{_MUTED}; font-weight:500;'>{html.escape(k)}</span>"
        f"  <span style='font-size:0.86rem; color:{_TEXT}; font-weight:600; text-align:right;'>{html.escape(v)}</span>"
        f"</div>"
        for k, v in rows
    )
    st.markdown(
        f"""
        <div class="apex-card">
          <div class="apex-card-header">
            <div class="apex-card-heading">{html.escape(title)}</div>
            <div class="apex-card-sub">{html.escape(subtitle)}</div>
          </div>
          {rows_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_settings(db_path: str) -> None:
    st.caption("Read-only operational configuration, policy limits, timezone settings, and evaluation status.")

    db_name = Path(db_path).name
    db_ok = check_db_connected(db_path)

    ttl_minutes = SESSION_IDLE_TTL_SECONDS // 60
    max_audio_mb = MAX_AUDIO_BYTES // (1024 * 1024)
    rate_window_s = int(rate_limiter.window_seconds)
    verif_window_min = int(verification_lockout.window_seconds // 60)

    eval_report_file = Path("evaluation/eval_report.json")
    if eval_report_file.is_file():
        try:
            with open(eval_report_file, "r", encoding="utf-8") as f:
                eval_data = json.load(f)
            eval_rows = [
                ("Report Status", "Available"),
                ("Evaluation Mode", str(eval_data.get("mode", "offline")).upper()),
                ("Benchmark Pass Rate", f"{eval_data.get('pass_rate', 0.0)}%"),
                ("Recorded Timestamp", f"{str(eval_data.get('date', 'Unknown'))[:19]} UTC"),
            ]
        except Exception:
            eval_rows = [("Report Status", "File error")]
    else:
        eval_rows = [("Report Status", "No evaluation report yet")]

    _, pkt_date, pkt_time = _pkt_greeting_and_date()

    col1, col2 = st.columns(2)
    with col1:
        _render_settings_card(
            "System & Database",
            "Read-Only SQLite",
            [
                ("Database File", db_name),
                ("Access Mode", "Strict Read-Only (?mode=ro)"),
                ("Connection Check", "Connected" if db_ok else "Unavailable"),
            ],
        )
        _render_settings_card(
            "Display, Hours & Privacy",
            "Booking & Formatting Constants",
            [
                ("Display Timezone", "Asia/Karachi (PKT, UTC+5)"),
                ("Business Hours", f"{format_time_12h(BUSINESS_START)} to {format_time_12h(BUSINESS_END)} PKT"),
                ("Slot Length", f"{SLOT_MINUTES} minutes"),
                ("PII Masking", "Enabled"),
                ("Dashboard Refreshed", f"{pkt_date} {pkt_time}"),
            ],
        )

    with col2:
        _render_settings_card(
            "Session & Security Policy",
            "Active Runtime Constants",
            [
                ("Admin Login Lockout", f"{LOGIN_MAX_ATTEMPTS} failed attempts / {int(LOGIN_LOCKOUT_SECONDS)}s"),
                ("Verification Lockout", f"{verification_lockout.max_failures} failures / {verif_window_min} min"),
                ("Rate Limit (IP / Session)", f"{rate_limiter.ip_limit} / {rate_limiter.session_limit} req per {rate_window_s}s"),
                ("Session Idle Expiry", f"{ttl_minutes} min ({SESSION_MAX_MESSAGES} msg window)"),
                ("Max Audio Upload Size", f"{max_audio_mb} MB"),
            ],
        )
        _render_settings_card(
            "Evaluation",
            "Benchmark Suite",
            eval_rows,
        )

    if st.button("Refresh Telemetry", key="refresh_telemetry", use_container_width=True):
        st.cache_data.clear()
        st.rerun()


if __name__ == "__main__":
    main()
