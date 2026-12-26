"""
UI Tests for Admin Dashboard (dashboard.py)
Uses streamlit.testing.v1.AppTest to simulate user interactions without a real browser.

Tests:
1. Unauthenticated initial load renders Email + Password login form only (no metrics, no data tables).
2. Wrong email, wrong password, or both wrong display identical generic error and never echo credentials.
3. 5 consecutive failed attempts trigger the 60-second lockout.
4. Empty or placeholder ADMIN_EMAIL / ADMIN_PASSWORD displays configuration warning and halts.
5. Correct credentials (including mixed-case email) unlock sidebar navigation, render data views, and mask PII.
6. XSS payloads in call_log summaries are HTML-escaped.
"""

from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

from app.database import (
    create_appointment,
    create_call_log,
    create_security_event,
    get_db,
    init_db,
)

DASHBOARD_PATH = str(Path(__file__).resolve().parent.parent / "dashboard.py")


def _all_rendered_text(at: AppTest) -> str:
    return " ".join(
        [m.value for m in at.markdown]
        + [s.value for s in at.subheader]
        + [t.value for t in at.title]
        + [e.value for e in at.error]
    )


@pytest.fixture
def dashboard_db(tmp_path: Path, monkeypatch):
    """Isolated temporary SQLite database populated with appointments, call logs, and security events."""
    db_file = tmp_path / "dashboard_test.db"
    init_db(db_file)
    db_path = str(db_file)

    # 1. Appointments with raw contact details
    create_appointment(
        customer_name="Alice Smith",
        customer_phone="03001234567",
        customer_email="alice@example.com",
        service_type="Custom AI Solutions",
        date="2026-12-10",
        time_slot="10:00",
        db_path=db_path,
    )
    create_appointment(
        customer_name="Bob Jones",
        customer_phone="+923217654321",
        customer_email="bob.jones@corporate.com",
        service_type="RAG Systems",
        date="2026-12-11",
        time_slot="14:30",
        db_path=db_path,
    )

    # 2. Call logs containing contact details in transcript
    create_call_log(
        session_id="dash-call-1",
        interaction_type="voice",
        transcript="User: My phone is 03001234567 and email is alice@example.com\nAssistant: Recorded.",
        summary="Voice booking inquiry",
        escalated=1,
        db_path=db_path,
    )

    # 3. Security events containing attacker contact info
    create_security_event(
        event_type="prompt_injection",
        session_id="dash-sec-1",
        ip="127.0.0.1",
        detail="Blocked injection from attacker@evil.com with phone 03009998888",
        db_path=db_path,
    )

    monkeypatch.setenv("DB_PATH", db_path)
    monkeypatch.setenv("ADMIN_EMAIL", "ops.admin@apexai.io")
    monkeypatch.setenv("ADMIN_PASSWORD", "SuperSecureAdminPass99!")
    from app.security import reset_admin_login_lockout
    reset_admin_login_lockout()
    return db_path


def test_unauthenticated_initial_load(dashboard_db: str):
    """Unauthenticated initial load renders Email + Password form only; no KPI metrics or tables."""
    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=15)
    at.run()

    # Login form must present both Email and Password inputs
    assert len(at.text_input) == 2
    assert "Ops Authentication" in at.title[0].value

    # Telemetry and data tables must NOT be rendered
    assert len(at.metric) == 0
    assert len(at.dataframe) == 0
    assert not at.sidebar.radio


@pytest.mark.parametrize(
    "email_input,pw_input",
    [
        ("wrong.user@apexai.io", "SuperSecureAdminPass99!"),
        ("ops.admin@apexai.io", "WrongPassword123!"),
        ("wrong.user@apexai.io", "WrongPassword123!"),
    ],
)
def test_invalid_credentials_show_identical_generic_error(
    dashboard_db: str, email_input: str, pw_input: str
):
    """Wrong email, wrong password, or both wrong display the exact same generic error and never echo input."""
    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=15)
    at.run()

    at.text_input[0].input(email_input)
    at.text_input[1].input(pw_input)
    at.button[0].click().run()

    assert len(at.error) > 0
    assert at.error[0].value == "Invalid email or password."

    # Entered credentials must never be echoed in rendered output
    rendered = _all_rendered_text(at)
    assert email_input not in rendered
    assert pw_input not in rendered

    # Dashboard data must remain locked
    assert len(at.metric) == 0
    assert len(at.dataframe) == 0


def test_five_failed_attempts_trigger_60s_lockout(dashboard_db: str):
    """5 consecutive failed login attempts trigger the 60-second lockout."""
    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=15)
    at.run()

    for attempt in range(5):
        at.text_input[0].input("wrong@apexai.io")
        at.text_input[1].input(f"bad-pass-{attempt}")
        at.button[0].click().run()

    assert len(at.error) > 0
    assert "locked for 60 seconds" in at.error[0].value
    assert len(at.metric) == 0

    # Subsequent rerun remains locked
    at.run()
    assert "Access Locked" in at.error[0].value
    assert len(at.text_input) == 0


@pytest.mark.parametrize(
    "env_var,bad_value",
    [
        ("ADMIN_PASSWORD", "admin_secure_password_change_me"),
        ("ADMIN_PASSWORD", ""),
        ("ADMIN_EMAIL", "admin@example.com"),
        ("ADMIN_EMAIL", ""),
    ],
)
def test_empty_or_placeholder_admin_credentials_refuse_login(
    dashboard_db: str, monkeypatch, env_var: str, bad_value: str
):
    """Placeholder or empty ADMIN_EMAIL or ADMIN_PASSWORD renders configuration warning and halts."""
    monkeypatch.setenv(env_var, bad_value)
    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=15)
    at.run()

    assert len(at.error) > 0
    assert "Configuration Warning" in at.error[0].value
    assert len(at.text_input) == 0


def test_correct_password_renders_navigation_and_masks_pii(dashboard_db: str):
    """Valid email (case-insensitive) + password unlocks sidebar navigation, KPIs, and masks all PII."""
    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=15)
    at.run()

    # Enter valid mixed-case email and valid password
    at.text_input[0].input("  OPS.ADMIN@APEXAI.IO  ")
    at.text_input[1].input("SuperSecureAdminPass99!")
    at.button[0].click().run()

    # Overview page: 5 KPI metric cards
    assert len(at.metric) == 5
    assert at.sidebar.radio[0].value == "Overview"
    assert len(at.dataframe) >= 2

    # Check Overview dataframes for strict PII masking
    for df_element in at.dataframe:
        df_str = df_element.value.to_string()
        assert "03001234567" not in df_str
        assert "alice@example.com" not in df_str
        assert "+923217654321" not in df_str
        assert "bob.jones@corporate.com" not in df_str
        assert "attacker@evil.com" not in df_str
        assert "03009998888" not in df_str

    # Navigate to Appointments page
    at.sidebar.radio[0].set_value("Appointments").run()
    assert at.sidebar.radio[0].value == "Appointments"
    assert len(at.dataframe) == 1
    df_apts = at.dataframe[0].value.to_string()
    assert "03001234567" not in df_apts
    assert "alice@example.com" not in df_apts
    assert "+923217654321" not in df_apts
    assert "bob.jones@corporate.com" not in df_apts

    # Navigate to Conversations page
    at.sidebar.radio[0].set_value("Conversations").run()
    assert at.sidebar.radio[0].value == "Conversations"
    assert len(at.dataframe) == 1
    df_calls = at.dataframe[0].value.to_string()
    assert "03001234567" not in df_calls
    assert "alice@example.com" not in df_calls

    # Navigate to Security & Activity Logs page
    at.sidebar.radio[0].set_value("Security & Activity Logs").run()
    assert at.sidebar.radio[0].value == "Security & Activity Logs"
    for df_element in at.dataframe:
        df_str = df_element.value.to_string()
        assert "attacker@evil.com" not in df_str
        assert "03009998888" not in df_str

    # Navigate to Settings page
    at.sidebar.radio[0].set_value("Settings").run()
    assert at.sidebar.radio[0].value == "Settings"
    all_rendered_text = _all_rendered_text(at)
    # Credentials must NEVER be exposed
    assert "SuperSecureAdminPass99!" not in all_rendered_text
    assert "ops.admin@apexai.io" not in all_rendered_text
    assert "OPS.ADMIN@APEXAI.IO" not in all_rendered_text


def test_xss_escaped_in_call_log_summary(dashboard_db: str):
    """call_log summary containing <script>alert(1)</script> is HTML-escaped in rendered output."""
    create_call_log(
        session_id="dash-xss-1",
        interaction_type="text",
        transcript="User: Hello",
        summary="<script>alert(1)</script>",
        escalated=0,
        db_path=dashboard_db,
    )

    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=15)
    at.run()

    at.text_input[0].input("ops.admin@apexai.io")
    at.text_input[1].input("SuperSecureAdminPass99!")
    at.button[0].click().run()

    rendered_markdown = "\n".join(m.value for m in at.markdown)
    assert "<script>alert(1)</script>" not in rendered_markdown
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered_markdown


def test_authenticated_view_has_no_login_css_or_jpeg_data_uri(dashboard_db: str):
    """Authenticated dashboard render must not contain login-page CSS or data:image/jpeg."""
    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=15)
    at.run()

    at.text_input[0].input("ops.admin@apexai.io")
    at.text_input[1].input("SuperSecureAdminPass99!")
    at.button[0].click().run()

    rendered_markdown = "\n".join(m.value for m in at.markdown)
    assert "data:image/jpeg" not in rendered_markdown
    assert "apex-login-topbar" not in rendered_markdown
    assert "stFormSubmitButton" not in rendered_markdown


def test_overview_charts_and_audit_view_scoped_to_overview_only(dashboard_db: str):
    """Overview charts and Audit Data View appear only on Overview, never on other pages, with no raw HTML entities."""
    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=15)
    at.run()

    at.text_input[0].input("ops.admin@apexai.io")
    at.text_input[1].input("SuperSecureAdminPass99!")
    at.button[0].click().run()

    # Overview must render the Altair charts and the Audit Data View expander, with no literal &middot;
    assert at.sidebar.radio[0].value == "Overview"
    assert len(at.get("vega_lite_chart")) == 2
    overview_expanders = [e.label for e in at.expander]
    assert any("Audit Data View" in lbl for lbl in overview_expanders)
    overview_md = "\n".join(m.value for m in at.markdown)
    assert "Appointments Analytics" in overview_md
    assert "Channel Analytics" in overview_md
    assert "&middot;" not in overview_md
    assert "&amp;" not in overview_md

    # Non-Overview pages must NOT render Overview charts or Audit Data View
    for page_name in ("Appointments", "Conversations", "Security & Activity Logs", "Settings"):
        at.sidebar.radio[0].set_value(page_name).run()
        assert len(at.get("vega_lite_chart")) == 0
        page_expanders = [e.label for e in at.expander]
        assert not any("Audit Data View" in lbl for lbl in page_expanders)
        page_md = "\n".join(m.value for m in at.markdown)
        assert "Appointments Analytics" not in page_md
        assert "Channel Analytics" not in page_md


def test_appointments_filtering_sorting_and_masked_csv_export(dashboard_db: str):
    """Appointments page filters, sorts (Newest Booked First vs Appointment Date), and exports strictly masked CSV."""
    from app.analytics import appointments_to_masked_csv, get_filtered_appointments

    rows_booked = get_filtered_appointments(dashboard_db, status="booked", sort_by="booked_at_desc")
    assert len(rows_booked) == 2
    assert rows_booked[0]["customer_name"] == "Bob Jones"

    rows_search = get_filtered_appointments(dashboard_db, search="Alice", service="Custom AI Solutions")
    assert len(rows_search) == 1
    assert rows_search[0]["customer_name"] == "Alice Smith"

    csv_text = appointments_to_masked_csv(rows_booked)
    assert "03001234567" not in csv_text
    assert "alice@example.com" not in csv_text
    assert "+923217654321" not in csv_text
    assert "bob.jones@corporate.com" not in csv_text
    assert "0300-XXXXXXX" in csv_text
    assert "a***@example.com" in csv_text

    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=15)
    at.run()
    at.text_input[0].input("ops.admin@apexai.io")
    at.text_input[1].input("SuperSecureAdminPass99!")
    at.button[0].click().run()
    at.sidebar.radio[0].set_value("Appointments").run()
    assert any("Download Masked CSV" in b.label for b in at.get("download_button"))


def test_conversations_filters_literal_wildcards_and_no_raw_pii(dashboard_db: str):
    """Conversations filters escape literal %/_ wildcards and mask all PII in transcripts."""
    from app.analytics import get_filtered_call_logs

    with get_db(db_path=dashboard_db, write=True) as conn:
        conn.execute(
            """
            INSERT INTO call_logs (session_id, interaction_type, transcript, summary, escalated, latency_ms, created_at)
            VALUES (?, 'voice', ?, 'Voice check', 0, 120, '2026-11-22T10:00:00Z')
            """,
            ("sess_literal%pct", "User: My number is 03001234567 and email is jane@example.com"),
        )

    # Literal '%' must match only 'sess_literal%pct', NOT all rows
    matched = get_filtered_call_logs(dashboard_db, session_search="%pct")
    assert len(matched) == 1
    assert matched[0]["session_id"] == "sess_literal%pct"
    assert "03001234567" not in matched[0]["transcript"]
    assert "jane@example.com" not in matched[0]["transcript"]

    voice_only = get_filtered_call_logs(dashboard_db, channel="voice", status="resolved")
    assert len(voice_only) == 1
    assert voice_only[0]["interaction_type"] == "voice"


def test_phone_validation_messages_use_non_digit_placeholders():
    """Phone validation prompts use 03XXXXXXXXX / +923XXXXXXXXX placeholders so maskers never double-mask examples."""
    from app.booking_flow import INVALID_PHONE_MSG
    from app.tools import book_appointment, get_now_pkt

    assert "03XXXXXXXXX" in INVALID_PHONE_MSG
    assert "+923XXXXXXXXX" in INVALID_PHONE_MSG
    assert "03001234567" not in INVALID_PHONE_MSG

    future_d = (get_now_pkt() + __import__("datetime").timedelta(days=3)).strftime("%Y-%m-%d")
    res = book_appointment("Test", "0313344858", "test@example.com", "RAG Systems", future_d, "11:00")
    assert res["success"] is False
    assert "03XXXXXXXXX" in res["message"]
    assert "03001234567" not in res["message"]


def test_security_logs_badges_empty_state_and_settings_no_secrets_or_full_path(dashboard_db: str):
    """Security Logs renders real counts & empty state when cleared; Settings hides secrets and full DB path."""
    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=15)
    at.run()
    at.text_input[0].input("ops.admin@apexai.io")
    at.text_input[1].input("SuperSecureAdminPass99!")
    at.button[0].click().run()

    # Security & Activity Logs with real data
    at.sidebar.radio[0].set_value("Security & Activity Logs").run()
    metrics = [m.label for m in at.metric]
    assert "Security Events" in metrics
    assert "Prompt Injections" in metrics
    assert "Escalated Calls" in metrics

    # Settings: DB filename only, constants shown, zero secrets, zero delete buttons
    at.sidebar.radio[0].set_value("Settings").run()
    settings_md = "\n".join(m.value for m in at.markdown)
    assert Path(dashboard_db).name in settings_md
    assert str(Path(dashboard_db).resolve()) not in settings_md
    assert "SuperSecureAdminPass99!" not in settings_md
    assert "ops.admin@apexai.io" not in settings_md
    assert "11:00 AM to 9:00 PM PKT" in settings_md
    assert "60 minutes" in settings_md
    assert "Enabled" in settings_md
    assert not any("delete" in (b.label or "").lower() or "purge" in (b.label or "").lower() for b in at.button)

    # Empty state when security_events is empty
    with get_db(db_path=dashboard_db, write=True) as conn:
        conn.execute("DELETE FROM security_events")
    at.sidebar.radio[0].set_value("Security & Activity Logs").run()
    sec_md = "\n".join(m.value for m in at.markdown)
    assert "No security events recorded yet." in sec_md


def test_purge_logs_cli_dry_run_vs_apply_and_backup(dashboard_db: str, tmp_path: Path):
    """scripts/purge_logs.py defaults to dry-run, backs up DB on --apply, purges old logs, and preserves appointments."""
    from scripts.purge_logs import purge_old_logs

    with get_db(db_path=dashboard_db, write=True) as conn:
        conn.execute(
            """
            INSERT INTO call_logs (session_id, interaction_type, transcript, summary, escalated, latency_ms, created_at)
            VALUES ('old-resolved', 'text', 'User: hi', 'ok', 0, 50, '2020-01-01T00:00:00Z')
            """
        )
        conn.execute(
            """
            INSERT INTO security_events (session_id, ip, event_type, detail, created_at)
            VALUES ('old-sec', '127.0.0.1', 'rate_limited', 'old event', '2020-01-01T00:00:00Z')
            """
        )

    dry = purge_old_logs(dashboard_db, older_than_days=30, apply=False)
    assert dry["mode"] == "dry-run"
    assert dry["eligible_call_logs"] >= 1
    assert dry["eligible_security_events"] >= 1
    assert dry["backup_file"] is None

    applied = purge_old_logs(dashboard_db, older_than_days=30, apply=True)
    assert applied["mode"] == "apply"
    assert applied["backup_file"] is not None
    backup_path = Path(dashboard_db).with_name(str(applied["backup_file"]))
    assert backup_path.is_file()

    with get_db(db_path=dashboard_db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM call_logs WHERE session_id='old-resolved'").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM security_events WHERE session_id='old-sec'").fetchone()[0] == 0
        # Appointments must NEVER be deleted
        assert conn.execute("SELECT COUNT(*) FROM appointments").fetchone()[0] == 2


def test_refresh_preserves_auth_and_fetches_live_db_changes_across_pages(dashboard_db: str):
    """Refresh Data & header Refresh keep auth intact, preserve active page, and reflect live DB inserts/updates."""
    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=15)
    at.run()
    at.text_input[0].input("ops.admin@apexai.io")
    at.text_input[1].input("SuperSecureAdminPass99!")
    at.button[0].click().run()

    assert at.session_state["authenticated"] is True
    assert at.sidebar.radio[0].value == "Overview"
    auth_before = at.session_state["authenticated"]

    # Initial Overview KPI: 2 total appointments, 2 active booked
    assert at.metric[0].value == "2"

    # Insert a new appointment + call_log after login, then click sidebar Refresh Data
    create_appointment(
        customer_name="Zainab Refresh",
        customer_phone="03005556677",
        customer_email="zainab.refresh@example.com",
        service_type="Agentic Workflows",
        date="2026-12-28",
        time_slot="15:00",
        db_path=dashboard_db,
    )
    create_call_log(
        session_id="sess-live-refresh",
        interaction_type="text",
        transcript="User: Hi, my phone is 03005556677",
        summary="Live refresh check",
        escalated=0,
        db_path=dashboard_db,
    )

    at.sidebar.button(key="refresh_data").click().run()
    assert at.session_state["authenticated"] == auth_before
    assert at.sidebar.radio[0].value == "Overview"
    assert len(at.title) > 0 and at.title[0].value == "Overview"
    assert at.metric[0].value == "3"

    # Switch to Appointments -> shows new masked appointment; cancel one in DB and click header Refresh
    at.sidebar.radio[0].set_value("Appointments").run()
    assert at.session_state["authenticated"] is True
    apt_md = "\n".join(m.value for m in at.markdown)
    assert "Zainab Refresh" in apt_md
    assert "03005556677" not in apt_md
    assert "zainab.refresh@example.com" not in apt_md

    with get_db(db_path=dashboard_db, write=True) as conn:
        conn.execute("UPDATE appointments SET status='canceled' WHERE customer_name='Alice Smith'")

    at.button(key="refresh_header").click().run()
    assert at.session_state["authenticated"] is True
    assert at.sidebar.radio[0].value == "Appointments"
    # Filtered KPI strip reflects 2 booked / 1 canceled
    assert at.metric[1].value == "2"
    assert at.metric[2].value == "1"

    # Switch across remaining pages -> stays logged in and shows fresh call_log
    at.sidebar.radio[0].set_value("Conversations").run()
    assert at.session_state["authenticated"] is True
    conv_md = "\n".join(m.value for m in at.markdown)
    assert "sess-live-re" in conv_md
    assert "03005556677" not in conv_md

    for p in ("Security & Activity Logs", "Settings", "Overview"):
        at.sidebar.radio[0].set_value(p).run()
        assert at.session_state["authenticated"] is True


def test_module_lockout_survives_fresh_session_reload_and_resets_on_login(dashboard_db: str, monkeypatch):
    """5 failed attempts lock across a fresh AppTest session (simulated F5 reload), and valid login resets counter."""
    now_box = [20000.0]
    monkeypatch.setattr("app.security.time.time", lambda: now_box[0])
    monkeypatch.setattr("dashboard.time.sleep", lambda *_: None)

    at1 = AppTest.from_file(DASHBOARD_PATH, default_timeout=15)
    at1.run()
    for i in range(5):
        at1.text_input[0].input("wrong@apexai.io")
        at1.text_input[1].input(f"wrong-{i}")
        at1.button[0].click().run()

    assert "locked for 60 seconds" in at1.error[0].value

    # Simulated F5 reload: brand-new AppTest session must STILL be locked
    at2 = AppTest.from_file(DASHBOARD_PATH, default_timeout=15)
    at2.run()
    assert len(at2.error) > 0
    assert "Access Locked" in at2.error[0].value
    assert len(at2.text_input) == 0

    # Advance clock past 60s lockout, log in with valid credentials -> counter resets
    now_box[0] += 65.0
    at3 = AppTest.from_file(DASHBOARD_PATH, default_timeout=15)
    at3.run()
    at3.text_input[0].input("ops.admin@apexai.io")
    at3.text_input[1].input("SuperSecureAdminPass99!")
    at3.button[0].click().run()
    assert at3.session_state["authenticated"] is True

    from app.security import _ADMIN_LOGIN_STATE
    assert _ADMIN_LOGIN_STATE["attempts"] == 0
    assert _ADMIN_LOGIN_STATE["lockout_until"] == 0.0
