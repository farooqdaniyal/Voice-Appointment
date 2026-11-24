"""
Apex AI Solutions — Operations Control Center
Enterprise Voice & Text-Controlled AI Appointment & Support Agent
Ops & Analytics Dashboard (Strict Read-Only Mode)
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

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from app.analytics import (
    format_time_12h,
    format_timestamp_pkt,
    get_blocked_attacks_count,
    get_bookings_by_service,
    get_bookings_per_day,
    get_channel_breakdown,
    get_escalation_count,
    get_filtered_appointments,
    get_kpis,
    get_recent_call_logs,
    get_recent_security_events,
    get_security_event_breakdown,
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


def apply_theme_css():
    """Inject safe CSS for dark-navy SaaS operations styling."""
    st.markdown(
        """
        <style>
        /* Base typography & dark-navy styling */
        html, body, [class*="css"] {
            font-family: Inter, system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif;
        }

        /* Sidebar borders */
        section[data-testid="stSidebar"] {
            border-right: 1px solid #1E2D4A !important;
        }

        /* Metric card styling */
        div[data-testid="metric-container"] {
            background-color: #111C33;
            border: 1px solid #1E2D4A;
            border-radius: 8px;
            padding: 1rem;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
        }

        div[data-testid="metric-container"] label {
            color: #94A3B8 !important;
            font-size: 0.85rem !important;
            font-weight: 500 !important;
        }

        div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
            color: #F8FAFC !important;
            font-size: 1.8rem !important;
            font-weight: 700 !important;
        }

        /* Benchmark & status card styling */
        .telemetry-card {
            background-color: #111C33;
            border: 1px solid #1E2D4A;
            border-radius: 8px;
            padding: 1rem;
            margin-bottom: 1rem;
        }

        .telemetry-title {
            color: #3B82F6;
            font-weight: 600;
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 0.5rem;
        }

        /* Form input elements */
        .stTextInput input {
            border-radius: 6px;
            border: 1px solid #1E2D4A;
        }

        button[kind="primary"], .stButton button {
            border-radius: 6px;
            border: 1px solid #1E2D4A;
            font-weight: 500;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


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

    col_l, col_center, col_r = st.columns([1, 2, 1])
    with col_center:
        st.markdown("<br><br>", unsafe_allow_html=True)
        st.title("🔐 Ops Authentication")
        st.markdown(
            "Please authenticate with the administrator password to access live telemetry and appointment operations."
        )

        # Check brute-force lockout status
        now = time.time()
        lockout_expiry = float(st.session_state.get("lockout_until", 0.0))
        if now < lockout_expiry:
            remaining_sec = int(lockout_expiry - now)
            st.error(
                f"🔒 **Access Locked:** Too many failed login attempts in this session. "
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
                        st.error("🔒 Too many failed attempts. Login form is locked for 60 seconds.")
                    else:
                        remaining_attempts = 5 - attempts
                        st.error(f"Invalid administrator password. ({remaining_attempts} attempt(s) remaining)")
    st.stop()


def main():
    st.set_page_config(
        page_title="Apex AI Solutions — Operations Control Center",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    apply_theme_css()

    # -------------------------------------------------------------------------
    # 1. Top-Level Security & Configuration Verification
    # -------------------------------------------------------------------------
    configured_admin_pw = os.getenv("ADMIN_PASSWORD", "").strip()

    if not configured_admin_pw or configured_admin_pw in DISALLOWED_ADMIN_PASSWORDS:
        st.title("🛡️ Apex AI Solutions — Operations Control Center")
        st.error(
            "⚠️ **Configuration Warning:** `ADMIN_PASSWORD` is unset, empty, or configured to an insecure default placeholder.\n\n"
            "To enable the Ops Dashboard, please update your `.env` file with a strong, custom `ADMIN_PASSWORD` and reload the application."
        )
        st.stop()

    # Authenticate before rendering any page or sidebar content
    render_login_gate(configured_admin_pw)

    # -------------------------------------------------------------------------
    # 2. Database Connection Context & Global Sidebar Navigation
    # -------------------------------------------------------------------------
    db_path = os.getenv("DB_PATH", "appointments.db")

    st.sidebar.title("🛡️ Apex AI Solutions")
    st.sidebar.caption("Operations Control Center")
    st.sidebar.markdown(f"**Database:** `{Path(db_path).name}` (read-only)")

    page = st.sidebar.radio(
        "Navigation",
        options=[
            "Overview",
            "Appointments",
            "Conversations",
            "Voice & Chat Analytics",
            "Security & Activity Logs",
            "Settings",
        ],
        index=0,
    )

    st.sidebar.markdown("---")
    if st.sidebar.button("🚪 Logout", use_container_width=True):
        st.session_state.clear()
        st.rerun()

    # -------------------------------------------------------------------------
    # 3. Page Dispatcher
    # -------------------------------------------------------------------------
    if page == "Overview":
        render_page_overview(db_path)
    elif page == "Appointments":
        render_page_appointments(db_path)
    elif page == "Conversations":
        render_page_conversations(db_path)
    elif page == "Voice & Chat Analytics":
        render_page_analytics(db_path)
    elif page == "Security & Activity Logs":
        render_page_security_logs(db_path)
    elif page == "Settings":
        render_page_settings(db_path)


# =============================================================================
# Page 1: Overview
# =============================================================================
def render_page_overview(db_path: str):
    st.title("📊 Operations Overview")
    st.caption("Real-time telemetry, appointments, and conversational operations.")

    # Top Row: 5 KPI Cards
    total_apts = get_total_appointments(db_path)
    kpis = get_kpis(db_path)
    active_bookings = kpis["active_bookings"]
    total_convs = kpis["total_interactions"]
    escalations = get_escalation_count(db_path)
    blocked_attacks = get_blocked_attacks_count(db_path)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Appointments", f"{total_apts:,}")
    c2.metric("Active Bookings", f"{active_bookings:,}")
    c3.metric("Total Conversations", f"{total_convs:,}")
    c4.metric("Escalations", f"{escalations:,}")
    c5.metric("Blocked Attacks", f"{blocked_attacks:,}")

    st.markdown("<br>", unsafe_allow_html=True)

    # Charts Row: Appointments Trend & Channel Breakdown
    col_chart_left, col_chart_right = st.columns(2)

    with col_chart_left:
        st.subheader("📈 Appointments Overview")
        daily_bookings = get_bookings_per_day(db_path)
        if daily_bookings:
            df_daily = pd.DataFrame(
                list(daily_bookings.items()), columns=["Date", "Bookings"]
            ).set_index("Date")
            st.area_chart(df_daily, color="#3B82F6")
        else:
            st.info("No appointment booking trend data recorded yet.")

    with col_chart_right:
        st.subheader("🎙️ Channel Analytics")
        chn_data = get_channel_breakdown(db_path)
        if chn_data and any(v > 0 for v in chn_data.values()):
            df_chn = pd.DataFrame(
                [{"Channel": k.capitalize(), "Interactions": v} for k, v in chn_data.items()]
            ).set_index("Channel")
            st.bar_chart(df_chn, color="#818CF8")
        else:
            st.info("No interaction channels recorded yet.")

    st.markdown("<br>", unsafe_allow_html=True)

    # Recent Appointments Section
    st.subheader("📅 Recent Appointments")
    recent_apts = get_filtered_appointments(db_path, status="all", limit=5)
    if recent_apts:
        df_apts = pd.DataFrame(recent_apts)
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
            "created_at",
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
                "created_at": "Booked At (PKT)",
            }
        )
        st.dataframe(df_display, use_container_width=True, hide_index=True)
    else:
        st.info("No appointment bookings recorded yet.")

    # Recent Conversations Section
    st.subheader("💬 Recent Conversations")
    recent_calls = get_recent_call_logs(db_path, limit=5)
    if recent_calls:
        df_calls = pd.DataFrame(recent_calls)
        cols = ["id", "session_id", "interaction_type", "transcript", "escalated", "latency_ms", "created_at"]
        avail = [c for c in cols if c in df_calls.columns]
        df_display_calls = df_calls[avail].rename(
            columns={
                "id": "ID",
                "session_id": "Session",
                "interaction_type": "Channel",
                "transcript": "Transcript (PII Masked)",
                "escalated": "Escalated",
                "latency_ms": "Latency (ms)",
                "created_at": "Timestamp (PKT)",
            }
        )
        st.dataframe(df_display_calls, use_container_width=True, hide_index=True)
    else:
        st.info("No conversation interactions recorded yet.")

    # Security Events Section
    st.subheader("🛡️ Recent Security Events")
    recent_sec = get_recent_security_events(db_path, limit=5)
    if recent_sec:
        df_sec = pd.DataFrame(recent_sec)
        cols = ["id", "session_id", "ip", "event_type", "detail", "created_at"]
        avail = [c for c in cols if c in df_sec.columns]
        df_display_sec = df_sec[avail].rename(
            columns={
                "id": "ID",
                "session_id": "Session",
                "ip": "IP Address",
                "event_type": "Event Type",
                "detail": "Detail (PII Masked)",
                "created_at": "Timestamp (PKT)",
            }
        )
        st.dataframe(df_display_sec, use_container_width=True, hide_index=True)
    else:
        st.info("No security events recorded yet.")


# =============================================================================
# Page 2: Appointments
# =============================================================================
def render_page_appointments(db_path: str):
    st.title("📅 Appointments Management")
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
            "reference_code",
            "customer_name",
            "service_type",
            "date",
            "time_slot",
            "status",
            "rescheduled_from",
            "customer_phone",
            "customer_email",
            "created_at",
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
                "created_at": "Booked At (PKT)",
            }
        )
        st.dataframe(df_display, use_container_width=True, hide_index=True)
        st.caption(f"Showing up to {len(appointments)} appointment records (latest 200).")
    else:
        st.info("No appointments found matching the selected filter criteria.")


# =============================================================================
# Page 3: Conversations
# =============================================================================
def render_page_conversations(db_path: str):
    st.title("💬 Customer Conversations & Call Traces")
    st.caption("Inspect masked interaction transcripts, latency metrics, and human escalations.")

    call_logs = get_recent_call_logs(db_path, limit=200)

    if call_logs:
        df_calls = pd.DataFrame(call_logs)
        cols = [
            "id",
            "session_id",
            "interaction_type",
            "transcript",
            "summary",
            "escalated",
            "escalation_reason",
            "latency_ms",
            "created_at",
        ]
        avail = [c for c in cols if c in df_calls.columns]
        df_display = df_calls[avail].rename(
            columns={
                "id": "ID",
                "session_id": "Session",
                "interaction_type": "Channel",
                "transcript": "Transcript (PII Masked)",
                "summary": "Summary",
                "escalated": "Escalated",
                "escalation_reason": "Escalation Reason",
                "latency_ms": "Latency (ms)",
                "created_at": "Timestamp (PKT)",
            }
        )
        st.dataframe(df_display, use_container_width=True, hide_index=True)
        st.caption(f"Showing {len(call_logs)} recent conversation logs (latest 200).")
    else:
        st.info("No conversation interactions recorded yet.")


# =============================================================================
# Page 4: Voice & Chat Analytics
# =============================================================================
def render_page_analytics(db_path: str):
    st.title("🎙️ Voice & Chat Operational Analytics")
    st.caption("Channel distribution, escalation telemetry, security breakdown, and benchmark evaluation metrics.")

    kpis = get_kpis(db_path)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Voice Share", f"{kpis['voice_share_pct']}%")
    c2.metric("Text Share", f"{kpis['text_share_pct']}%")
    c3.metric("Escalation Rate", f"{kpis['escalation_rate_pct']}%")
    c4.metric("Total Interactions", f"{kpis['total_interactions']:,}")

    st.markdown("<br>", unsafe_allow_html=True)

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("🎙️ Interactions by Channel")
        chn_data = get_channel_breakdown(db_path)
        if chn_data and any(v > 0 for v in chn_data.values()):
            df_chn = pd.DataFrame(
                [{"Channel": k.capitalize(), "Interactions": v} for k, v in chn_data.items()]
            ).set_index("Channel")
            st.bar_chart(df_chn, color="#3B82F6")
        else:
            st.info("No interaction logs recorded yet.")

        st.subheader("🛡️ Security Event Breakdown")
        sec_breakdown = get_security_event_breakdown(db_path)
        if sec_breakdown:
            df_sec_b = pd.DataFrame(
                list(sec_breakdown.items()), columns=["Event Type", "Count"]
            ).set_index("Event Type")
            st.bar_chart(df_sec_b, color="#EF4444")
        else:
            st.info("No security events recorded yet.")

    with col_right:
        st.subheader("📊 Bookings by Service")
        svc_data = get_bookings_by_service(db_path)
        if svc_data and any(v > 0 for v in svc_data.values()):
            df_svc = pd.DataFrame(
                list(svc_data.items()), columns=["Service", "Bookings"]
            ).set_index("Service")
            st.bar_chart(df_svc, color="#10B981")
        else:
            st.info("No appointment bookings recorded yet.")

        st.subheader("🧪 Evaluation Benchmark Telemetry")
        eval_report_file = Path("evaluation/eval_report.json")
        if eval_report_file.is_file():
            try:
                with open(eval_report_file, "r", encoding="utf-8") as f:
                    eval_data = json.load(f)

                mode_badge = html.escape(str(eval_data.get("mode", "offline")).upper())
                pass_rate = html.escape(str(eval_data.get("pass_rate", 0.0)))
                avg_lat = html.escape(str(eval_data.get("avg_latency_ms", 0.0)))
                p95_lat = html.escape(str(eval_data.get("p95_latency_ms", 0.0)))
                sec_block = html.escape(str(eval_data.get("security_block_rate", 100.0)))
                sec_fp = html.escape(str(eval_data.get("security_false_positive_rate", 0.0)))
                eval_date = html.escape(str(eval_data.get("date", ""))[:10])

                st.markdown(
                    f"""
                    <div class="telemetry-card">
                        <div class="telemetry-title">Latest Benchmark Suite [{mode_badge}]</div>
                        <div><b>Suite Pass Rate:</b> {pass_rate}%</div>
                        <div><b>Security Injection Block:</b> {sec_block}%</div>
                        <div><b>False Positive Rate:</b> {sec_fp}%</div>
                        <div><b>Execution Latency:</b> {avg_lat} ms (avg) / {p95_lat} ms (p95)</div>
                        <div style="color: #94A3B8; margin-top: 6px; font-size: 0.75rem;">Recorded Date: {eval_date}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            except Exception:
                st.info("Could not parse evaluation benchmark report.")
        else:
            st.info("No evaluation report yet")


# =============================================================================
# Page 5: Security & Activity Logs
# =============================================================================
def render_page_security_logs(db_path: str):
    st.title("🛡️ Security & Activity Audit")
    st.caption("Inspect masked security audit events and conversation activity traces.")

    tab_sec, tab_calls = st.tabs(["🛡️ Security Events", "📞 Interaction Activity Logs"])

    with tab_sec:
        sec_events = get_recent_security_events(db_path, limit=200)
        if sec_events:
            df_sec = pd.DataFrame(sec_events)
            cols = ["id", "session_id", "ip", "event_type", "detail", "created_at"]
            avail = [c for c in cols if c in df_sec.columns]
            df_display = df_sec[avail].rename(
                columns={
                    "id": "ID",
                    "session_id": "Session",
                    "ip": "IP Address",
                    "event_type": "Event Type",
                    "detail": "Detail (PII Masked)",
                    "created_at": "Timestamp (PKT)",
                }
            )
            st.dataframe(df_display, use_container_width=True, hide_index=True)
            st.caption(f"Showing {len(sec_events)} security audit events (latest 200).")
        else:
            st.info("No security events recorded yet.")

    with tab_calls:
        call_logs = get_recent_call_logs(db_path, limit=200)
        if call_logs:
            df_calls = pd.DataFrame(call_logs)
            cols = ["id", "session_id", "interaction_type", "transcript", "escalated", "latency_ms", "created_at"]
            avail = [c for c in cols if c in df_calls.columns]
            df_display = df_calls[avail].rename(
                columns={
                    "id": "ID",
                    "session_id": "Session",
                    "interaction_type": "Channel",
                    "transcript": "Transcript (PII Masked)",
                    "escalated": "Escalated",
                    "latency_ms": "Latency (ms)",
                    "created_at": "Timestamp (PKT)",
                }
            )
            st.dataframe(df_display, use_container_width=True, hide_index=True)
            st.caption(f"Showing {len(call_logs)} conversation interaction logs (latest 200).")
        else:
            st.info("No conversation interactions recorded yet.")


# =============================================================================
# Page 6: Settings
# =============================================================================
def render_page_settings(db_path: str):
    st.title("⚙️ Operational Settings & System Status")
    st.caption("Read-only operational status, database integrity, and telemetry metadata.")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🔐 Security Configuration")
        admin_configured = bool(os.getenv("ADMIN_PASSWORD", "").strip())
        status_admin = "Yes (Active)" if admin_configured else "No (Unset)"
        st.write(f"**Admin Password Configured:** {status_admin}")

        groq_configured = bool(os.getenv("GROQ_API_KEY", "").strip())
        status_groq = "Yes (Configured)" if groq_configured else "No (Unset)"
        st.write(f"**Groq API Key Configured:** {status_groq}")

        st.subheader("💾 Database Connectivity")
        path_obj = Path(db_path).resolve()
        db_exists = path_obj.is_file()
        st.write(f"**Database File Exists:** {'Yes' if db_exists else 'No'}")
        st.write(f"**Access Mode:** `file:{path_obj.name}?mode=ro` (Strict Read-Only)")

    with col2:
        st.subheader("🧪 Evaluation Benchmark")
        eval_report_file = Path("evaluation/eval_report.json")
        if eval_report_file.is_file():
            try:
                with open(eval_report_file, "r", encoding="utf-8") as f:
                    eval_data = json.load(f)
                mode_str = eval_data.get("mode", "offline").upper()
                date_str = eval_data.get("date", "Unknown")[:19]
                st.write(f"**Report Status:** Available (Mode: `{mode_str}`)")
                st.write(f"**Report Timestamp:** `{date_str} UTC`")
                st.write(f"**Benchmark Pass Rate:** `{eval_data.get('pass_rate', 0.0)}%`")
            except Exception:
                st.write("**Report Status:** File error")
        else:
            st.write("**Report Status:** Not generated yet")

        st.subheader("🔄 Telemetry Diagnostics")
        now_pkt = format_timestamp_pkt(datetime.now(timezone.utc).isoformat())
        st.write(f"**Dashboard Refreshed:** `{now_pkt}`")

        if st.button("🔄 Refresh Telemetry", use_container_width=True):
            st.rerun()


if __name__ == "__main__":
    main()
