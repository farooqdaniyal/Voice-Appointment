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
