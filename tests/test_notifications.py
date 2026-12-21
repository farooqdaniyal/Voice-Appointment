"""
Unit & Integration Tests for Optional Notification Service (app/notifications.py)
Uses fake data only (03001234567, customer@example.com).
"""

from datetime import datetime, timedelta
import logging
from pathlib import Path
import time
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pytest

from app.database import get_db, get_security_events, init_db
from app.notifications import normalize_whatsapp_phone, send_booking_notifications
from app.tools import book_appointment, cancel_appointment, reschedule_appointment


def _future_date_str(days_ahead: int = 7) -> str:
    return (datetime.now(ZoneInfo("Asia/Karachi")).date() + timedelta(days=days_ahead)).isoformat()


def _sample_appointment(event_type: str = "booked") -> dict:
    apt = {
        "reference_code": "APT-BOOK01",
        "customer_name": "Test Customer",
        "customer_phone": "03001234567",
        "customer_email": "customer@example.com",
        "service_type": "Custom AI Solutions",
        "date": _future_date_str(7),
        "time_slot": "14:30",
    }
    if event_type == "rescheduled":
        apt["previous_reference_code"] = "APT-BOOK01"
        apt["rescheduled_from"] = "APT-BOOK01"
        apt["reference_code"] = "APT-RESCH2"
        apt["time_slot"] = "15:30"
    return apt


@pytest.fixture
def notif_db(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "notif_test.db"
    init_db(db_file)
    monkeypatch.setenv("DB_PATH", str(db_file))
    return str(db_file)


def test_disabled_by_default_skips_all_channels():
    """With default env flags, both channels return skipped_disabled without network calls."""
    with patch("app.notifications.smtplib.SMTP") as mock_smtp, patch(
        "app.notifications.smtplib.SMTP_SSL"
    ) as mock_ssl, patch("app.notifications.httpx.post") as mock_post:
        res = send_booking_notifications(_sample_appointment(), event_type="booked")

    assert res == {"email": "skipped_disabled", "whatsapp": "skipped_disabled"}
    mock_smtp.assert_not_called()
    mock_ssl.assert_not_called()
    mock_post.assert_not_called()


def test_mocked_smtp_headers_ics_and_reschedule_uid_sequence(monkeypatch):
    """SMTP sends proper headers, 12h PKT time, CRLF .ics with stable UID and incremented SEQUENCE."""
    monkeypatch.setenv("ENABLE_EMAIL_NOTIFICATIONS", "true")
    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USER", "noreply@example.com")
    monkeypatch.setenv("SMTP_PASSWORD", "app-secret-pass")
    monkeypatch.setenv("SMTP_FROM", "noreply@example.com")

    sent_messages = []
    mock_server = MagicMock()
    mock_server.__enter__.return_value = mock_server
    mock_server.send_message.side_effect = lambda m: sent_messages.append(m)

    with patch("app.notifications.smtplib.SMTP", return_value=mock_server) as mock_smtp:
        res_booked = send_booking_notifications(_sample_appointment("booked"), event_type="booked")
        res_resched = send_booking_notifications(_sample_appointment("rescheduled"), event_type="rescheduled")

    assert res_booked["email"] == "sent"
    assert res_resched["email"] == "sent"
    assert mock_smtp.call_count == 2
    mock_server.starttls.assert_called()

    msg1, msg2 = sent_messages
    assert msg1["To"] == "customer@example.com"
    assert msg1["From"] == "noreply@example.com"
    assert "APT-BOOK01" in msg1["Subject"]
    body1 = msg1.get_body(preferencelist=("plain",)).get_content()
    assert "APT-BOOK01" in body1
    assert "2:30 PM PKT" in body1

    ics1 = next(msg1.iter_attachments()).get_content()
    ics2 = next(msg2.iter_attachments()).get_content()
    if isinstance(ics1, bytes):
        ics1 = ics1.decode("utf-8")
    if isinstance(ics2, bytes):
        ics2 = ics2.decode("utf-8")

    assert "\r\n" in ics1
    assert "UID:APT-BOOK01@apexaisolutions\r\n" in ics1
    assert "UID:APT-BOOK01@apexaisolutions\r\n" in ics2
    assert "SEQUENCE:0\r\n" in ics1
    assert "SEQUENCE:1\r\n" in ics2
    assert "DTSTART:" in ics1 and "Z\r\n" in ics1


def test_email_header_injection_and_validation(monkeypatch):
    """Control chars/newlines in name do not inject headers; typo/malformed emails return invalid_recipient."""
    monkeypatch.setenv("ENABLE_EMAIL_NOTIFICATIONS", "true")
    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USER", "noreply@example.com")
    monkeypatch.setenv("SMTP_PASSWORD", "app-secret-pass")

    sent_messages = []
    mock_server = MagicMock()
    mock_server.__enter__.return_value = mock_server
    mock_server.send_message.side_effect = lambda m: sent_messages.append(m)

    apt = _sample_appointment()
    apt["customer_name"] = "Alice\nBcc: evil@example.com"

    with patch("app.notifications.smtplib.SMTP", return_value=mock_server):
        res = send_booking_notifications(apt, event_type="booked")

    assert res["email"] == "sent"
    assert len(sent_messages) == 1
    assert sent_messages[0]["Bcc"] is None
    assert sent_messages[0].get_all("To") == ["customer@example.com"]

    # Typo domain & malformed email must not invoke SMTP
    with patch("app.notifications.smtplib.SMTP") as mock_smtp_never:
        apt_typo = _sample_appointment()
        apt_typo["customer_email"] = "customer@gmial.com"
        assert send_booking_notifications(apt_typo)["email"] == "invalid_recipient"

        apt_bad = _sample_appointment()
        apt_bad["customer_email"] = "not-an-email"
        assert send_booking_notifications(apt_bad)["email"] == "invalid_recipient"
        mock_smtp_never.assert_not_called()


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("03001234567", "+923001234567"),
        ("3001234567", "+923001234567"),
        ("923001234567", "+923001234567"),
        ("00923001234567", "+923001234567"),
        ("+923001234567", "+923001234567"),
        ("0300-1234567", "+923001234567"),
        ("+14155552671", "+14155552671"),
        ("garbage", None),
        ("12345", None),
        ("", None),
    ],
)
def test_whatsapp_phone_normalization(raw, expected):
    assert normalize_whatsapp_phone(raw) == expected


def test_mocked_whatsapp_webhook_payload_secret_and_security(monkeypatch):
    """Webhook sends exact JSON keys, optional X-Webhook-Secret, rejects non-local http://, no redirects."""
    monkeypatch.setenv("ENABLE_WHATSAPP_NOTIFICATIONS", "true")
    monkeypatch.setenv("WHATSAPP_WEBHOOK_URL", "https://n8n.example.com/webhook/appointments")
    monkeypatch.setenv("WHATSAPP_WEBHOOK_SECRET", "super-secret-token")

    mock_resp = MagicMock()
    mock_resp.status_code = 200

    with patch("app.notifications.httpx.post", return_value=mock_resp) as mock_post:
        res = send_booking_notifications(_sample_appointment(), event_type="booked")

    assert res["whatsapp"] == "sent"
    mock_post.assert_called_once()
    call_kwargs = mock_post.call_args.kwargs
    assert call_kwargs["follow_redirects"] is False
    assert call_kwargs["timeout"] == 5.0
    assert call_kwargs["headers"]["X-Webhook-Secret"] == "super-secret-token"
    assert set(call_kwargs["json"].keys()) == {
        "event_type",
        "reference_code",
        "customer_name",
        "phone",
        "customer_email",
        "service",
        "date",
        "time_pkt",
        "message_text",
    }
    assert call_kwargs["json"]["event_type"] == "BOOKED"
    assert call_kwargs["json"]["phone"] == "+923001234567"
    assert call_kwargs["json"]["customer_email"] == "customer@example.com"
    assert call_kwargs["json"]["time_pkt"] == "14:30"

    # RESCHEDULED and CANCELLED payloads use uppercase event_type and HH:MM time_pkt
    with patch("app.notifications.httpx.post", return_value=mock_resp) as mock_post_events:
        res_resched = send_booking_notifications(_sample_appointment("rescheduled"), event_type="rescheduled")
        res_cancel = send_booking_notifications(_sample_appointment("booked"), event_type="cancelled")
    assert res_resched["whatsapp"] == "sent"
    assert res_cancel["whatsapp"] == "sent"
    assert mock_post_events.call_args_list[0].kwargs["json"]["event_type"] == "RESCHEDULED"
    assert mock_post_events.call_args_list[0].kwargs["json"]["time_pkt"] == "15:30"
    assert mock_post_events.call_args_list[1].kwargs["json"]["event_type"] == "CANCELLED"

    # Without secret, header omitted
    monkeypatch.delenv("WHATSAPP_WEBHOOK_SECRET", raising=False)
    with patch("app.notifications.httpx.post", return_value=mock_resp) as mock_post_nosec:
        send_booking_notifications(_sample_appointment(), event_type="booked")
    assert "X-Webhook-Secret" not in mock_post_nosec.call_args.kwargs["headers"]

    # Non-local http:// URL refused without calling httpx.post
    monkeypatch.setenv("WHATSAPP_WEBHOOK_URL", "http://n8n.example.com/webhook")
    with patch("app.notifications.httpx.post") as mock_post_refused:
        res_bad = send_booking_notifications(_sample_appointment(), event_type="booked")
    assert res_bad["whatsapp"] == "failed"
    mock_post_refused.assert_not_called()


def test_failure_isolation_and_no_notification_fields_in_tool_result(notif_db, monkeypatch):
    """SMTP/webhook failures never fail or roll back book_appointment or reschedule_appointment."""
    monkeypatch.setenv("ENABLE_EMAIL_NOTIFICATIONS", "true")
    monkeypatch.setenv("ENABLE_WHATSAPP_NOTIFICATIONS", "true")
    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USER", "noreply@example.com")
    monkeypatch.setenv("SMTP_PASSWORD", "secret")
    monkeypatch.setenv("WHATSAPP_WEBHOOK_URL", "https://n8n.example.com/webhook")

    with patch("app.notifications.smtplib.SMTP", side_effect=TimeoutError("SMTP timed out")), patch(
        "app.notifications.httpx.post", side_effect=RuntimeError("Webhook error")
    ):
        future_date = _future_date_str(8)
        booked = book_appointment(
            customer_name="Test Customer",
            customer_phone="03001234567",
            customer_email="customer@example.com",
            service_type="Custom AI Solutions",
            date=future_date,
            time_slot="11:00",
            db_path=notif_db,
        )
        assert booked["success"] is True
        assert "notification" not in str(booked).lower()

        resched = reschedule_appointment(
            reference_code=booked["data"]["reference_code"],
            verification_contact="03001234567",
            new_date=_future_date_str(9),
            new_time_slot="11:00",
            db_path=notif_db,
        )
        assert resched["success"] is True
        assert "notification" not in str(resched).lower()

    with get_db(notif_db) as conn:
        row = conn.execute(
            "SELECT status FROM appointments WHERE reference_code = ?",
            (resched["data"]["new_reference_code"],),
        ).fetchone()
    assert row is not None and row["status"] == "booked"


def test_booking_returns_without_waiting_for_slow_async_sender(notif_db, monkeypatch):
    """notify_async runs in background thread so book_appointment returns immediately."""
    monkeypatch.setenv("ENABLE_EMAIL_NOTIFICATIONS", "true")
    started = []
    finished = []

    def slow_sender(appointment, event_type="booked"):
        started.append(event_type)
        time.sleep(0.4)
        finished.append(event_type)
        return {"email": "sent", "whatsapp": "skipped_disabled"}

    with patch("app.notifications.send_booking_notifications", side_effect=slow_sender):
        t0 = time.perf_counter()
        booked = book_appointment(
            customer_name="Async User",
            customer_phone="03001234567",
            customer_email="customer@example.com",
            service_type="RAG Systems",
            date=_future_date_str(10),
            time_slot="12:00",
            db_path=notif_db,
        )
        elapsed = time.perf_counter() - t0
        assert booked["success"] is True
        assert elapsed < 0.35

        # Wait briefly for background thread to complete
        deadline = time.time() + 2.0
        while not finished and time.time() < deadline:
            time.sleep(0.05)
        assert finished == ["booked"]


def test_pii_masked_in_logs_and_security_events_on_failure(notif_db, monkeypatch, caplog):
    """Forced failures must never leak raw phone, raw email, secrets, or exception message text."""
    monkeypatch.setenv("ENABLE_EMAIL_NOTIFICATIONS", "true")
    monkeypatch.setenv("ENABLE_WHATSAPP_NOTIFICATIONS", "true")
    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USER", "noreply@example.com")
    monkeypatch.setenv("SMTP_PASSWORD", "top-secret-smtp-pw")
    monkeypatch.setenv("WHATSAPP_WEBHOOK_URL", "https://n8n.example.com/webhook")
    monkeypatch.setenv("WHATSAPP_WEBHOOK_SECRET", "top-secret-webhook")

    caplog.set_level(logging.WARNING, logger="app.notifications")

    with patch(
        "app.notifications.smtplib.SMTP",
        side_effect=RuntimeError("RAW_ERR_LEAK customer@example.com 03001234567"),
    ), patch(
        "app.notifications.httpx.post",
        side_effect=OSError("RAW_ERR_LEAK +923001234567"),
    ):
        res = send_booking_notifications(_sample_appointment(), event_type="booked")

    assert res == {"email": "failed", "whatsapp": "failed"}

    log_text = caplog.text
    sec_events = get_security_events(db_path=notif_db)
    sec_text = " ".join(str(e["detail"]) for e in sec_events)
    combined = log_text + " " + sec_text

    assert "customer@example.com" not in combined
    assert "03001234567" not in combined
    assert "+923001234567" not in combined
    assert "RAW_ERR_LEAK" not in combined
    assert "top-secret-smtp-pw" not in combined
    assert "top-secret-webhook" not in combined
    assert "RuntimeError" in combined
    assert "OSError" in combined


def test_cancel_appointment_fires_cancelled_webhook(notif_db, monkeypatch):
    """cancel_appointment commits and fires CANCELLED webhook payload with customer_email."""
    monkeypatch.setenv("ENABLE_WHATSAPP_NOTIFICATIONS", "true")
    monkeypatch.setenv("WHATSAPP_WEBHOOK_URL", "http://localhost:5678/webhook/test")

    mock_resp = MagicMock()
    mock_resp.status_code = 200

    with patch("app.notifications.httpx.post", return_value=mock_resp) as mock_post:
        booked = book_appointment(
            customer_name="Cancel Webhook User",
            customer_phone="03001234567",
            customer_email="customer@example.com",
            service_type="Custom AI Solutions",
            date=_future_date_str(11),
            time_slot="13:00",
            db_path=notif_db,
        )
        assert booked["success"] is True

        canceled = cancel_appointment(
            reference_code=booked["data"]["reference_code"],
            verification_contact="03001234567",
            db_path=notif_db,
        )
        assert canceled["success"] is True

        # Wait briefly for async thread pool calls to complete
        deadline = time.time() + 2.0
        while mock_post.call_count < 2 and time.time() < deadline:
            time.sleep(0.05)

    assert mock_post.call_count == 2
    events = [c.kwargs["json"]["event_type"] for c in mock_post.call_args_list]
    assert events == ["BOOKED", "CANCELLED"]
    assert mock_post.call_args_list[1].kwargs["json"]["customer_email"] == "customer@example.com"
