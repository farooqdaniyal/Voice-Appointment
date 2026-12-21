"""
Optional, Non-Blocking Dual-Channel Notification Service
Channels:
- Email via SMTP (with STARTTLS / SSL and RFC 5545 .ics calendar attachment)
- WhatsApp / n8n via HTTP/HTTPS webhook

All channels are disabled by default and fail-safe: exceptions never propagate
to callers, and logs/security events strictly mask all customer PII and secrets.
"""

from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
import logging
import os
import re
import smtplib
import ssl
from typing import Any, Dict, Optional
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import httpx

from app.database import create_security_event
from app.validation import normalize_phone

logger = logging.getLogger(__name__)

# Small module-level thread pool so notification I/O never blocks booking responses
_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="apex-notify")

_PKT_TZ = ZoneInfo("Asia/Karachi")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_SIMPLE_EMAIL_RE = re.compile(r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$")
_E164_RE = re.compile(r"^\+[1-9]\d{7,14}$")

_TYPO_DOMAIN_SUGGESTIONS: Dict[str, str] = {
    "gmial.com": "gmail.com",
    "gamil.com": "gmail.com",
    "yaho.com": "yahoo.com",
    "gmail.con": "gmail.com",
    "hotmial.com": "hotmail.com",
}


def _is_enabled(env_name: str) -> bool:
    """Return True only when an env flag is explicitly truthy."""
    val = os.getenv(env_name, "false").strip().lower()
    return val in {"1", "true", "yes", "on"}


def _strip_control_chars(value: Any) -> str:
    """Remove CR, LF, and ASCII control characters from user-supplied text."""
    if value is None:
        return ""
    return _CONTROL_CHARS_RE.sub(" ", str(value)).strip()


def _escape_ics_text(value: str) -> str:
    """Escape text values according to RFC 5545 (backslash, semicolon, comma, newline)."""
    text = str(value or "")
    text = text.replace("\\", "\\\\")
    text = text.replace("\r\n", "\\n").replace("\n", "\\n").replace("\r", "\\n")
    text = text.replace(";", "\\;").replace(",", "\\,")
    return text


def _format_time_12h(time_str: str) -> str:
    """Convert 24-hour HH:MM string to 12-hour AM/PM display."""
    if not time_str or ":" not in str(time_str):
        return str(time_str or "")
    hour_str, minute_str = str(time_str).strip().split(":", 1)
    hour = int(hour_str)
    minute = int(minute_str)
    suffix = "AM" if hour < 12 else "PM"
    h12 = hour % 12 or 12
    return f"{h12}:{minute:02d} {suffix}"


def _mask_email_safe(email: str) -> str:
    """Mask email locally for audit logs without importing circular dependencies."""
    clean = (email or "").strip()
    if "@" not in clean:
        return "***"
    local, domain = clean.split("@", 1)
    prefix = local[0] if local else "*"
    return f"{prefix}***@{domain}"


def _mask_phone_safe(phone: str) -> str:
    """Mask phone number keeping at most prefix and last 4 digits."""
    digits = re.sub(r"\D", "", phone or "")
    if len(digits) <= 4:
        return "****"
    return f"***{digits[-4:]}"


def normalize_whatsapp_phone(phone: str) -> Optional[str]:
    """
    Thin alias over app.validation.normalize_phone for WhatsApp notifications.
    Also supports 10-digit 3XXXXXXXXX shorthand for backward compatibility.
    """
    if isinstance(phone, str):
        compact = re.sub(r"[\s\-\(\)\.]+", "", phone.strip())
        if re.fullmatch(r"3\d{9}", compact):
            return f"+92{compact}"
    return normalize_phone(phone)


def _log_notification_issue(
    channel: str,
    status: str,
    reference_code: str,
    masked_recipient: str,
    error_class: str = "",
    extra: str = "",
) -> None:
    """Record a strictly PII-masked notification warning to logger and security_events."""
    parts = [
        f"channel={channel}",
        f"status={status}",
        f"ref={reference_code or 'unknown'}",
        f"recipient={masked_recipient}",
    ]
    if error_class:
        parts.append(f"error_type={error_class}")
    if extra:
        parts.append(extra)
    detail = " ".join(parts)

    logger.warning("Notification issue: %s", detail)
    try:
        create_security_event(
            event_type="notification_error",
            detail=detail,
        )
    except Exception:
        pass


def _build_ics_attachment(appointment: Dict[str, Any], event_type: str) -> bytes:
    """Build an RFC 5545 .ics calendar invite with CRLF line endings and UTC timestamps."""
    date_str = str(appointment.get("date") or "").strip()
    time_str = str(appointment.get("time_slot") or "").strip()
    service = _strip_control_chars(appointment.get("service_type") or "Appointment")
    ref_code = _strip_control_chars(appointment.get("reference_code") or "")

    # Stable UID derived from the original reference code across reschedules
    uid_ref = _strip_control_chars(
        appointment.get("rescheduled_from")
        or appointment.get("previous_reference_code")
        or ref_code
    )
    sequence = 1 if event_type == "rescheduled" else 0

    start_pkt = datetime.strptime(f"{date_str} {time_str}", "%Y-%m-%d %H:%M").replace(tzinfo=_PKT_TZ)
    from app.tools import SLOT_MINUTES

    start_utc = start_pkt.astimezone(timezone.utc)
    end_utc = start_utc + timedelta(minutes=SLOT_MINUTES)
    dtstamp_utc = datetime.now(timezone.utc)

    fmt = "%Y%m%dT%H%M%SZ"
    summary_escaped = _escape_ics_text(f"Apex AI Solutions: {service}")
    desc_escaped = _escape_ics_text(f"Reference: {ref_code} | Service: {service}")

    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//Apex AI Solutions//Appointment Agent//EN",
        "METHOD:REQUEST",
        "BEGIN:VEVENT",
        f"UID:{uid_ref}@apexaisolutions",
        f"SEQUENCE:{sequence}",
        f"DTSTAMP:{dtstamp_utc.strftime(fmt)}",
        f"DTSTART:{start_utc.strftime(fmt)}",
        f"DTEND:{end_utc.strftime(fmt)}",
        f"SUMMARY:{summary_escaped}",
        f"DESCRIPTION:{desc_escaped}",
        "STATUS:CONFIRMED",
        "END:VEVENT",
        "END:VCALENDAR",
        "",
    ]
    return "\r\n".join(lines).encode("utf-8")


def _send_email_notification(appointment: Dict[str, Any], event_type: str) -> str:
    """Send booking/reschedule confirmation email with .ics attachment."""
    if not _is_enabled("ENABLE_EMAIL_NOTIFICATIONS"):
        return "skipped_disabled"

    ref_code = _strip_control_chars(appointment.get("reference_code") or "")
    raw_email = (appointment.get("customer_email") or "").strip()
    masked_email = _mask_email_safe(raw_email)

    if not raw_email or _CONTROL_CHARS_RE.search(raw_email) or not _SIMPLE_EMAIL_RE.fullmatch(raw_email):
        _log_notification_issue("email", "invalid_recipient", ref_code, masked_email)
        return "invalid_recipient"

    domain = raw_email.rsplit("@", 1)[1].lower()
    if domain in _TYPO_DOMAIN_SUGGESTIONS:
        suggested = _TYPO_DOMAIN_SUGGESTIONS[domain]
        _log_notification_issue(
            "email",
            "invalid_recipient",
            ref_code,
            masked_email,
            extra=f"suggested_domain={suggested}",
        )
        return "invalid_recipient"

    smtp_host = os.getenv("SMTP_HOST", "").strip()
    smtp_port_raw = os.getenv("SMTP_PORT", "587").strip()
    smtp_user = os.getenv("SMTP_USER", "").strip()
    smtp_password = os.getenv("SMTP_PASSWORD", "")
    smtp_from = os.getenv("SMTP_FROM", "").strip() or smtp_user

    try:
        smtp_port = int(smtp_port_raw)
        if not (1 <= smtp_port <= 65535):
            raise ValueError("port out of range")
    except Exception as exc:
        _log_notification_issue("email", "failed", ref_code, masked_email, error_class=type(exc).__name__)
        return "failed"

    if not smtp_host or not smtp_user or not smtp_password or not smtp_from:
        _log_notification_issue("email", "failed", ref_code, masked_email, error_class="ConfigurationError")
        return "failed"

    try:
        customer_name = _strip_control_chars(appointment.get("customer_name") or "Customer")
        service = _strip_control_chars(appointment.get("service_type") or "Consultation")
        date_str = _strip_control_chars(appointment.get("date") or "")
        time_24h = _strip_control_chars(appointment.get("time_slot") or "")
        time_12h = _format_time_12h(time_24h)

        action_label = "Rescheduled" if event_type == "rescheduled" else "Confirmed"
        msg = EmailMessage()
        msg["Subject"] = f"Appointment {action_label}: {service} ({ref_code})"
        msg["From"] = _strip_control_chars(smtp_from)
        msg["To"] = raw_email

        body = (
            f"Hello {customer_name},\n\n"
            f"Your appointment with Apex AI Solutions has been {action_label.lower()}.\n\n"
            f"Reference Code: {ref_code}\n"
            f"Service: {service}\n"
            f"Date: {date_str}\n"
            f"Time: {time_12h} PKT\n\n"
            f"To reschedule or cancel, please provide your reference code ({ref_code}) "
            f"along with the phone number or email address used to book.\n"
        )
        msg.set_content(body)

        ics_bytes = _build_ics_attachment(appointment, event_type)
        msg.add_attachment(
            ics_bytes,
            maintype="text",
            subtype="calendar",
            filename=f"appointment-{ref_code or 'invite'}.ics",
        )

        ctx = ssl.create_default_context()
        if smtp_port == 465:
            with smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=10, context=ctx) as server:
                server.login(smtp_user, smtp_password)
                server.send_message(msg)
        else:
            with smtplib.SMTP(smtp_host, smtp_port, timeout=10) as server:
                server.starttls(context=ctx)
                server.login(smtp_user, smtp_password)
                server.send_message(msg)

        return "sent"
    except Exception as exc:
        _log_notification_issue("email", "failed", ref_code, masked_email, error_class=type(exc).__name__)
        return "failed"


def _is_allowed_webhook_url(url: str) -> bool:
    """Require https://, allowing http:// only for localhost or 127.0.0.1."""
    if not url:
        return False
    parsed = urlparse(url)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if scheme == "https" and bool(host):
        return True
    if scheme == "http" and host in {"localhost", "127.0.0.1"}:
        return True
    return False


def _send_whatsapp_notification(appointment: Dict[str, Any], event_type: str) -> str:
    """Send booking/reschedule/cancellation payload via HTTP webhook (n8n)."""
    if not _is_enabled("ENABLE_WHATSAPP_NOTIFICATIONS"):
        return "skipped_disabled"

    ref_code = _strip_control_chars(appointment.get("reference_code") or "")
    raw_phone = str(appointment.get("customer_phone") or "")
    masked_phone = _mask_phone_safe(raw_phone)

    normalized_phone = normalize_whatsapp_phone(raw_phone)
    if not normalized_phone:
        _log_notification_issue("whatsapp", "invalid_recipient", ref_code, masked_phone)
        return "invalid_recipient"

    webhook_url = os.getenv("WHATSAPP_WEBHOOK_URL", "").strip()
    if not _is_allowed_webhook_url(webhook_url):
        _log_notification_issue("whatsapp", "failed", ref_code, masked_phone, error_class="InvalidWebhookURL")
        return "failed"

    webhook_secret = os.getenv("WHATSAPP_WEBHOOK_SECRET", "").strip()

    try:
        customer_name = _strip_control_chars(appointment.get("customer_name") or "Customer")
        customer_email = _strip_control_chars(appointment.get("customer_email") or "")
        service = _strip_control_chars(appointment.get("service_type") or "Consultation")
        date_str = _strip_control_chars(appointment.get("date") or "")
        time_24h = _strip_control_chars(appointment.get("time_slot") or "")
        time_12h = _format_time_12h(time_24h)
        webhook_event_type = event_type.upper()

        if event_type == "cancelled":
            action_word = "cancelled"
        elif event_type == "rescheduled":
            action_word = "rescheduled"
        else:
            action_word = "confirmed"

        message_text = (
            f"Hello {customer_name}, your {service} appointment ({ref_code}) is {action_word} "
            f"for {date_str} at {time_12h} PKT."
        )

        payload = {
            "event_type": webhook_event_type,
            "reference_code": ref_code,
            "customer_name": customer_name,
            "phone": normalized_phone,
            "customer_email": customer_email,
            "service": service,
            "date": date_str,
            "time_pkt": time_24h,
            "message_text": message_text,
        }

        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if webhook_secret:
            headers["X-Webhook-Secret"] = webhook_secret

        resp = httpx.post(
            webhook_url,
            json=payload,
            headers=headers,
            timeout=5.0,
            follow_redirects=False,
        )
        if 200 <= resp.status_code < 300:
            console_msg = (
                f"[webhook] event={webhook_event_type} ref={ref_code or 'unknown'} "
                f"recipient={masked_phone} status={resp.status_code}"
            )
            logger.info(console_msg)
            print(console_msg, flush=True)
            return "sent"

        console_msg = (
            f"[webhook] event={webhook_event_type} ref={ref_code or 'unknown'} "
            f"recipient={masked_phone} status={resp.status_code} error=HTTP{resp.status_code}"
        )
        print(console_msg, flush=True)
        _log_notification_issue(
            "whatsapp",
            "failed",
            ref_code,
            masked_phone,
            error_class=f"HTTP{resp.status_code}",
        )
        return "failed"
    except Exception as exc:
        console_msg = (
            f"[webhook] event={event_type.upper()} ref={ref_code or 'unknown'} "
            f"recipient={masked_phone} error={type(exc).__name__}"
        )
        print(console_msg, flush=True)
        _log_notification_issue("whatsapp", "failed", ref_code, masked_phone, error_class=type(exc).__name__)
        return "failed"


def jls_extract_def():
    return """
        Send enabled notifications synchronously and return per-channel status.
        Never raises an exception.
        """


def send_booking_notifications(
    appointment: Dict[str, Any], event_type: str = "booked"
) -> Dict[str, str]:
    norm_event = event_type if event_type in ("booked", "rescheduled", "cancelled") else "booked"
    return {
        "email": _send_email_notification(appointment, norm_event),
        "whatsapp": _send_whatsapp_notification(appointment, norm_event),
    }


def notify_async(appointment: Dict[str, Any], event_type: str = "booked") -> Optional[Future]:
    """
    Dispatch booking notifications asynchronously on the module-level ThreadPoolExecutor.
    Never blocks the caller and never lets an exception escape.
    """
    if not _is_enabled("ENABLE_EMAIL_NOTIFICATIONS") and not _is_enabled("ENABLE_WHATSAPP_NOTIFICATIONS"):
        return None

    snapshot = dict(appointment or {})

    def _safe_runner() -> Dict[str, str]:
        try:
            return send_booking_notifications(snapshot, event_type=event_type)
        except Exception as exc:
            logger.warning("Unexpected notification worker error: %s", type(exc).__name__)
            return {"email": "failed", "whatsapp": "failed"}

    try:
        return _EXECUTOR.submit(_safe_runner)
    except Exception as exc:
        logger.warning("Could not schedule notification task: %s", type(exc).__name__)
        return None