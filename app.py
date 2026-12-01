"""
Hugging Face Spaces Entrypoint (Gradio Free Tier)
Starts:
  1. FastAPI backend (app.main:app) on port 8000
  2. Streamlit Ops Dashboard (dashboard.py) on port 8501
  3. Gradio UI (port 7860) with Appointment Chat/Voice + Admin Dashboard Preview
All sharing the same local SQLite database (appointments.db).
"""

import atexit
import base64
import os
import secrets
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import httpx
import pandas as pd

from app.analytics import (
    check_db_connected,
    get_blocked_attacks_count,
    get_escalation_count,
    get_filtered_appointments,
    get_kpis,
    get_recent_call_logs,
    get_recent_security_events,
    get_total_appointments,
)
from app.database import init_db

try:
    from app.database import DB_PATH as _DEFAULT_DB_PATH
except ImportError:
    _DEFAULT_DB_PATH = Path(os.getenv("DB_PATH", "appointments.db"))

DB_PATH = Path(os.getenv("DB_PATH", str(_DEFAULT_DB_PATH)))

FASTAPI_URL = "http://127.0.0.1:8000"
DISALLOWED_ADMIN_PASSWORDS = {
    "",
    "admin_secure_password_change_me",
    "changeme",
    "admin",
    "password",
    "123456",
}

_PROCS: List[subprocess.Popen] = []


def _cleanup_subprocesses() -> None:
    """Terminate background FastAPI and Streamlit processes on exit."""
    for proc in _PROCS:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def _wait_for_fastapi(timeout_seconds: float = 30.0) -> None:
    """Poll FastAPI /health until port 8000 responds 200 OK or timeout expires."""
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        try:
            resp = httpx.get(f"{FASTAPI_URL}/health", timeout=2.0)
            if resp.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("FastAPI backend on port 8000 did not become healthy in time.")


def start_backend_services() -> None:
    """Initialize SQLite DB and launch Uvicorn (8000) and Streamlit (8501) subprocesses."""
    db_path = os.getenv("DB_PATH", str(DB_PATH))
    init_db(db_path)

    uvicorn_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
        ]
    )
    _PROCS.append(uvicorn_proc)

    streamlit_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "dashboard.py",
            "--server.port",
            "8501",
            "--server.address",
            "0.0.0.0",
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ]
    )
    _PROCS.append(streamlit_proc)

    atexit.register(_cleanup_subprocesses)
    _wait_for_fastapi()


# ==============================================================================
# Tab 1: Customer Chat & Voice Handlers (via FastAPI)
# ==============================================================================
def handle_text_chat(
    message: str,
    history: Optional[List[Dict[str, str]]],
    session_id: str,
) -> Tuple[str, List[Dict[str, str]], str]:
    """Send text message to FastAPI /chat and update Gradio Chatbot."""
    history = list(history or [])
    text = (message or "").strip()
    if not text:
        return "", history, session_id

    sid = session_id or str(uuid.uuid4())
    try:
        resp = httpx.post(
            f"{FASTAPI_URL}/chat",
            json={"message": text, "session_id": sid},
            timeout=60.0,
        )
        if resp.status_code == 200:
            data = resp.json()
            sid = data.get("session_id", sid)
            reply = data.get("reply", "")
        else:
            detail = resp.json().get("detail", resp.text) if resp.content else f"HTTP {resp.status_code}"
            reply = f"Request error: {detail}"
    except Exception as exc:
        reply = f"Could not reach appointment service: {exc}"

    history.append({"role": "user", "content": text})
    history.append({"role": "assistant", "content": reply})
    return "", history, sid


def handle_voice_chat(
    audio_path: Optional[str],
    history: Optional[List[Dict[str, str]]],
    session_id: str,
) -> Tuple[Optional[str], List[Dict[str, str]], str, Optional[str]]:
    """Send recorded/uploaded audio to FastAPI /voice-chat and return TTS reply audio."""
    history = list(history or [])
    if not audio_path:
        return None, history, session_id, None

    sid = session_id or str(uuid.uuid4())
    path_obj = Path(audio_path)
    reply_audio_path: Optional[str] = None

    try:
        with open(path_obj, "rb") as f:
            files = {"audio": (path_obj.name, f, "application/octet-stream")}
            data = {"session_id": sid}
            resp = httpx.post(
                f"{FASTAPI_URL}/voice-chat",
                files=files,
                data=data,
                timeout=90.0,
            )

        if resp.status_code == 200:
            payload = resp.json()
            sid = payload.get("session_id", sid)
            transcript = payload.get("transcript", "[Voice message]")
            reply = payload.get("reply", "")
            audio_b64 = payload.get("audio_base64")
            if audio_b64:
                tmp_mp3 = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
                tmp_mp3.write(base64.b64decode(audio_b64))
                tmp_mp3.close()
                reply_audio_path = tmp_mp3.name
        else:
            detail = resp.json().get("detail", resp.text) if resp.content else f"HTTP {resp.status_code}"
            transcript = "[Voice message]"
            reply = f"Voice request error: {detail}"
    except Exception as exc:
        transcript = "[Voice message]"
        reply = f"Could not process voice request: {exc}"

    history.append({"role": "user", "content": transcript})
    history.append({"role": "assistant", "content": reply})
    return None, history, sid, reply_audio_path


def reset_chat_session() -> Tuple[List[Dict[str, str]], str, Optional[str]]:
    """Reset the Gradio chat thread and generate a fresh session ID."""
    return [], str(uuid.uuid4()), None


# ==============================================================================
# Tab 2: Admin Controls & Dashboard Preview (Direct Read-Only SQLite)
# ==============================================================================
def load_admin_preview(
    password: str,
) -> Tuple[str, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Authenticate admin password and load masked operational telemetry from appointments.db."""
    configured_pw = os.getenv("ADMIN_PASSWORD", "").strip()
    empty_df = pd.DataFrame()

    if not configured_pw or configured_pw in DISALLOWED_ADMIN_PASSWORDS:
        return (
            "**Configuration Warning:** `ADMIN_PASSWORD` is unset or set to an insecure placeholder.",
            empty_df,
            empty_df,
            empty_df,
        )

    if not password or not secrets.compare_digest(password.strip(), configured_pw):
        return ("**Access Denied:** Invalid administrator password.", empty_df, empty_df, empty_df)

    db_path = os.getenv("DB_PATH", str(DB_PATH))
    db_ok = check_db_connected(db_path)
    kpis = get_kpis(db_path)
    total_apts = get_total_appointments(db_path)
    escalations = get_escalation_count(db_path)
    blocked = get_blocked_attacks_count(db_path)

    summary_md = (
        f"### Live Operations Telemetry (`{Path(db_path).name}` — "
        f"{'Connected (Read-Only)' if db_ok else 'Unavailable'})\n\n"
        f"- **Total Appointments:** {total_apts:,}\n"
        f"- **Active Bookings:** {kpis['active_bookings']:,}\n"
        f"- **Total Conversations:** {kpis['total_interactions']:,} "
        f"({kpis['voice_share_pct']}% voice / {kpis['text_share_pct']}% text)\n"
        f"- **Escalations:** {escalations:,} ({kpis['escalation_rate_pct']}%)\n"
        f"- **Blocked Injection Attempts:** {blocked:,}\n"
        f"- **Full Streamlit Dashboard:** running on internal port `8501`"
    )

    apts = get_filtered_appointments(db_path, status="all", limit=25)
    df_apts = pd.DataFrame(apts)[
        [
            c
            for c in [
                "reference_code",
                "customer_name",
                "service_type",
                "date",
                "time_slot",
                "status",
                "customer_phone",
                "customer_email",
                "created_at",
            ]
            if apts and c in apts[0]
        ]
    ] if apts else pd.DataFrame(columns=["Status"])

    calls = get_recent_call_logs(db_path, limit=25)
    df_calls = pd.DataFrame(calls)[
        [
            c
            for c in ["id", "session_id", "interaction_type", "transcript", "escalated", "latency_ms", "created_at"]
            if calls and c in calls[0]
        ]
    ] if calls else pd.DataFrame(columns=["Status"])

    sec = get_recent_security_events(db_path, limit=25)
    df_sec = pd.DataFrame(sec)[
        [
            c
            for c in ["id", "session_id", "ip", "event_type", "detail", "created_at"]
            if sec and c in sec[0]
        ]
    ] if sec else pd.DataFrame(columns=["Status"])

    return summary_md, df_apts, df_calls, df_sec


def build_gradio_app() -> gr.Blocks:
    """Build the Gradio Blocks UI for Hugging Face Spaces."""
    with gr.Blocks(title="Apex AI Solutions — Appointment & Voice Agent") as demo:
        gr.Markdown(
            "# Apex AI Solutions — Appointment & Support Agent\n"
            "Book, check slots, reschedule, or cancel appointments via text or voice (PKT / Asia/Karachi)."
        )

        session_state = gr.State(lambda: str(uuid.uuid4()))

        with gr.Tabs():
            with gr.Tab("Appointment Assistant"):
                chatbot = gr.Chatbot(label="Conversation", height=420)
                with gr.Row():
                    msg_box = gr.Textbox(
                        label="Message",
                        placeholder="Ask about available slots, or say 'Book Custom AI Solutions'...",
                        scale=4,
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=1)
                    clear_btn = gr.Button("New Session", scale=1)

                with gr.Row():
                    voice_in = gr.Audio(
                        sources=["microphone", "upload"],
                        type="filepath",
                        label="Voice Input",
                    )
                    voice_btn = gr.Button("Send Voice", variant="secondary")
                    voice_out = gr.Audio(label="Assistant Voice Reply", autoplay=True)

                send_btn.click(
                    fn=handle_text_chat,
                    inputs=[msg_box, chatbot, session_state],
                    outputs=[msg_box, chatbot, session_state],
                )
                msg_box.submit(
                    fn=handle_text_chat,
                    inputs=[msg_box, chatbot, session_state],
                    outputs=[msg_box, chatbot, session_state],
                )
                voice_btn.click(
                    fn=handle_voice_chat,
                    inputs=[voice_in, chatbot, session_state],
                    outputs=[voice_in, chatbot, session_state, voice_out],
                )
                clear_btn.click(
                    fn=reset_chat_session,
                    inputs=[],
                    outputs=[chatbot, session_state, voice_out],
                )

            with gr.Tab("Admin Controls & Dashboard Preview"):
                gr.Markdown(
                    "Authenticate with `ADMIN_PASSWORD` to inspect masked appointments, "
                    "conversations, and security audit logs from `appointments.db`."
                )
                with gr.Row():
                    admin_pw = gr.Textbox(
                        label="Admin Password",
                        type="password",
                        placeholder="Enter ADMIN_PASSWORD...",
                        scale=3,
                    )
                    refresh_btn = gr.Button("Unlock / Refresh Telemetry", variant="primary", scale=1)

                admin_summary = gr.Markdown("Enter admin password to load telemetry.")
                apts_table = gr.Dataframe(label="Recent Appointments (PII Masked)")
                calls_table = gr.Dataframe(label="Recent Conversations (PII Masked)")
                sec_table = gr.Dataframe(label="Security Events (PII Masked)")

                refresh_btn.click(
                    fn=load_admin_preview,
                    inputs=[admin_pw],
                    outputs=[admin_summary, apts_table, calls_table, sec_table],
                )

    return demo


if __name__ == "__main__":
    start_backend_services()
    gradio_app = build_gradio_app()
    gradio_app.launch(server_name="0.0.0.0", server_port=7860)
