"""
Ops & Analytics Dashboard (UI Only)
Enterprise Voice & Text-Controlled AI Appointment & Support Agent

Features:
- Pure black high-contrast minimalist dark theme.
- Authentication gate against ADMIN_PASSWORD using secrets.compare_digest.
- Sidebar controls: Refresh Data, Status & Date range filters, Benchmark evaluation card.
- Native Streamlit KPI metrics, bar charts, filtered appointment table, and masked logs tabs.
- ZERO raw SQL queries: all data queried through app.analytics functions.
"""

import json
import os
import secrets
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from app.analytics import (
    get_bookings_by_service,
    get_channel_breakdown,
    get_filtered_appointments,
    get_kpis,
    get_recent_call_logs,
    get_recent_security_events,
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

# -----------------------------------------------------------------------------
# Page Configuration & Dark Minimalist Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Apex AI Solutions — Ops & Analytics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom High-Contrast Pure Black Theme CSS
st.markdown(
    """
    <style>
    /* Pure Black Background & Crisp Typography */
    .stApp {
        background-color: #000000;
        color: #FFFFFF;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #0A0D14;
        border-right: 1px solid #1F2937;
    }
    
    /* Top Header & Metric Cards */
    div[data-testid="metric-container"] {
        background-color: #0D1117;
        border: 1px solid #1F2937;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
    }
    
    div[data-testid="metric-container"] label {
        color: #9CA3AF !important;
        font-size: 0.85rem !important;
        font-weight: 500 !important;
    }
    
    div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
        color: #FFFFFF !important;
        font-size: 1.8rem !important;
        font-weight: 700 !important;
    }
    
    /* Benchmark Card */
    .benchmark-card {
        background-color: #0D1117;
        border: 1px solid #1F2937;
        border-radius: 8px;
        padding: 0.85rem;
        margin-top: 1rem;
        font-size: 0.85rem;
    }
    .benchmark-title {
        color: #38BDF8;
        font-weight: 600;
        margin-bottom: 0.5rem;
        text-transform: uppercase;
        font-size: 0.75rem;
        letter-spacing: 0.5px;
    }
    
    /* Form inputs and buttons */
    .stTextInput input {
        background-color: #111827;
        color: #FFFFFF;
        border: 1px solid #1F2937;
    }
    
    button[kind="primary"], .stButton button {
        background-color: #1D4ED8;
        color: #FFFFFF;
        border: 1px solid #2563EB;
        border-radius: 6px;
    }
    
    button[kind="primary"]:hover, .stButton button:hover {
        background-color: #2563EB;
        border-color: #3B82F6;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Authentication Gate
# -----------------------------------------------------------------------------
configured_admin_pw = os.getenv("ADMIN_PASSWORD", "").strip()

if not configured_admin_pw or configured_admin_pw in DISALLOWED_ADMIN_PASSWORDS:
    st.title("🛡️ Apex AI Solutions — Ops & Analytics")
    st.error(
        "⚠️ **Configuration Warning:** `ADMIN_PASSWORD` is unset, empty, or configured to an insecure default placeholder.\n\n"
        "To enable the Ops Dashboard, please update your `.env` file with a strong, custom `ADMIN_PASSWORD` and reload the application."
    )
    st.stop()

if "authenticated" not in st.session_state:
    st.session_state["authenticated"] = False

if not st.session_state["authenticated"]:
    col_l, col_center, col_r = st.columns([1, 2, 1])
    with col_center:
        st.markdown("<br><br>", unsafe_allow_html=True)
        st.title("🔐 Ops Authentication")
        st.markdown("Please authenticate with the Ops administrator password to access live telemetry and appointment records.")
        
        with st.form("login_form"):
            entered_pw = st.text_input("Admin Password", type="password", placeholder="Enter password...")
            submitted = st.form_submit_button("Sign In")
            if submitted:
                if entered_pw and secrets.compare_digest(entered_pw.strip(), configured_admin_pw):
                    st.session_state["authenticated"] = True
                    st.rerun()
                else:
                    st.error("Invalid administrator password.")
    st.stop()

# -----------------------------------------------------------------------------
# Database Path & Global Sidebar
# -----------------------------------------------------------------------------
db_path = os.getenv("DB_PATH", "appointments.db")

st.sidebar.title("⚡ Ops Controls")
st.sidebar.markdown(f"**Database:** `{Path(db_path).name}`")

if st.sidebar.button("🔄 Refresh Data", use_container_width=True):
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.subheader("Filter Appointments")

status_filter = st.sidebar.selectbox(
    "Status Filter",
    options=["all", "booked", "canceled", "moved"],
    index=0,
    help="Select 'moved' to see rescheduled appointments.",
)

date_range = st.sidebar.date_input(
    "Date Range",
    value=[],
    help="Filter appointments by appointment date.",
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

# -----------------------------------------------------------------------------
# Evaluation Benchmark Card (Sidebar)
# -----------------------------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.subheader("Benchmark Telemetry")

eval_report_file = Path("evaluation/eval_report.json")
if eval_report_file.is_file():
    try:
        with open(eval_report_file, "r", encoding="utf-8") as f:
            eval_data = json.load(f)
        
        mode_badge = eval_data.get("mode", "offline").upper()
        pass_rate = eval_data.get("pass_rate", 0.0)
        avg_lat = eval_data.get("avg_latency_ms", 0.0)
        p95_lat = eval_data.get("p95_latency_ms", 0.0)
        sec_block = eval_data.get("security_block_rate", 100.0)
        sec_fp = eval_data.get("security_false_positive_rate", 0.0)
        eval_date = eval_data.get("date", "")[:10]

        st.sidebar.markdown(
            f"""
            <div class="benchmark-card">
                <div class="benchmark-title">Latest Suite Run [{mode_badge}]</div>
                <div><b>Pass Rate:</b> {pass_rate}%</div>
                <div><b>Security Block:</b> {sec_block}%</div>
                <div><b>False Positive:</b> {sec_fp}%</div>
                <div><b>Latency:</b> {avg_lat} ms (avg) / {p95_lat} ms (p95)</div>
                <div style="color: #6B7280; margin-top: 4px; font-size: 0.75rem;">Recorded: {eval_date}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    except Exception:
        st.sidebar.info("Could not parse evaluation report.")
else:
    st.sidebar.info("No evaluation report yet")

st.sidebar.markdown("---")
if st.sidebar.button("🚪 Sign Out", use_container_width=True):
    st.session_state["authenticated"] = False
    st.rerun()

# -----------------------------------------------------------------------------
# Main View: Header & KPI Row
# -----------------------------------------------------------------------------
st.title("🛡️ Apex AI Solutions — Operations & Telemetry")
st.markdown("Real-time telemetry, appointment bookings, and PII-shielded conversation logs.")

kpis = get_kpis(db_path)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Active Bookings", f"{kpis['active_bookings']:,}")
c2.metric("Total Interactions", f"{kpis['total_interactions']:,}")
c3.metric("Voice Share", f"{kpis['voice_share_pct']}%")
c4.metric("Escalation Rate", f"{kpis['escalation_rate_pct']}%")
c5.metric("Blocked Injections", f"{kpis['blocked_security_events']:,}")

st.markdown("<br>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Charts Row: Native Streamlit Bar Charts
# -----------------------------------------------------------------------------
col_chart_left, col_chart_right = st.columns(2)

with col_chart_left:
    st.subheader("📊 Bookings by Service")
    svc_data = get_bookings_by_service(db_path)
    if svc_data and any(v > 0 for v in svc_data.values()):
        df_svc = pd.DataFrame(
            list(svc_data.items()), columns=["Service", "Bookings"]
        ).set_index("Service")
        st.bar_chart(df_svc, color="#38BDF8")
    else:
        st.info("No appointment bookings recorded yet.")

with col_chart_right:
    st.subheader("🎙️ Interactions by Channel")
    chn_data = get_channel_breakdown(db_path)
    if chn_data and any(v > 0 for v in chn_data.values()):
        df_chn = pd.DataFrame(
            [{"Channel": k.capitalize(), "Interactions": v} for k, v in chn_data.items()]
        ).set_index("Channel")
        st.bar_chart(df_chn, color="#818CF8")
    else:
        st.info("No interaction logs recorded yet.")

st.markdown("<br>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Filtered Appointments Table
# -----------------------------------------------------------------------------
st.subheader(f"📅 Appointments ({status_filter.capitalize()})")

appointments = get_filtered_appointments(
    db_path=db_path,
    status=status_filter,
    start_date=start_date_str,
    end_date=end_date_str,
)

if appointments:
    df_apts = pd.DataFrame(appointments)
    
    # Select and order user-facing display columns
    display_cols = [
        "reference_code",
        "customer_name",
        "service_type",
        "date",
        "time_slot",
        "status",
        "rescheduled_from",
        "customer_phone",
        "customer_email",
    ]
    available_cols = [c for c in display_cols if c in df_apts.columns]
    df_display = df_apts[available_cols].rename(
        columns={
            "reference_code": "Reference",
            "customer_name": "Customer",
            "service_type": "Service",
            "date": "Date",
            "time_slot": "Time (12h)",
            "status": "Status",
            "rescheduled_from": "Rescheduled From",
            "customer_phone": "Phone (Masked)",
            "customer_email": "Email (Masked)",
        }
    )
    st.dataframe(df_display, use_container_width=True, hide_index=True)
else:
    st.info("No appointments found matching the selected filter criteria.")

st.markdown("<br>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Interaction Logs & Security Audit Tabs
# -----------------------------------------------------------------------------
tab_calls, tab_sec = st.tabs(["📞 Masked Interaction Logs", "🛡️ Masked Security Events"])

with tab_calls:
    call_logs = get_recent_call_logs(db_path, limit=50)
    if call_logs:
        df_calls = pd.DataFrame(call_logs)[
            ["id", "session_id", "interaction_type", "transcript", "escalated", "latency_ms", "created_at"]
        ].rename(
            columns={
                "id": "ID",
                "session_id": "Session",
                "interaction_type": "Channel",
                "transcript": "Transcript (PII Masked)",
                "escalated": "Escalated",
                "latency_ms": "Latency (ms)",
                "created_at": "Timestamp",
            }
        )
        st.dataframe(df_calls, use_container_width=True, hide_index=True)
    else:
        st.info("No conversation interactions recorded yet.")

with tab_sec:
    sec_events = get_recent_security_events(db_path, limit=50)
    if sec_events:
        df_sec = pd.DataFrame(sec_events)[
            ["id", "session_id", "ip", "event_type", "detail", "created_at"]
        ].rename(
            columns={
                "id": "ID",
                "session_id": "Session",
                "ip": "IP Address",
                "event_type": "Event Type",
                "detail": "Detail (PII Masked)",
                "created_at": "Timestamp",
            }
        )
        st.dataframe(df_sec, use_container_width=True, hide_index=True)
    else:
        st.info("No security events recorded yet.")
