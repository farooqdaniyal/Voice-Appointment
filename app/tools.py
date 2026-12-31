"""
Core Booking Business Logic & Tool Definitions
Enterprise Voice & Text-Controlled AI Appointment & Support Agent

Features:
- Pure, deterministic tools returning structured responses: `{"success": bool, "message": str, "data": Any}`.
- Never raises uncaught exceptions for user validation errors.
- Strict working hours: 11:00 to 21:00 PKT (Asia/Karachi) in 60-minute slots (10 slots daily, 11:00 to 20:00 start times).
- Date and time validation against PKT current time; rejects past dates and expired slots today.
- Normalized phone (7-15 digits) and regex email validation.
- PII masking helpers for secure logging and display (`mask_phone`, `mask_email`).
- Enumeration-safe contact verification for cancel & reschedule actions.
- Atomic rescheduling with rollback protection under `BEGIN IMMEDIATE`.
- OpenAI/Groq-compatible JSON tool schemas (`BOOKING_TOOLS_SCHEMA`).
"""

import re
import secrets
import sqlite3
from datetime import date as date_type, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

# Timezone resolution: Asia/Karachi (PKT, UTC+5)
try:
    from zoneinfo import ZoneInfo
    PKT_ZONE = ZoneInfo("Asia/Karachi")
except Exception:
    from datetime import timedelta
    PKT_ZONE = timezone(timedelta(hours=5), name="PKT")

from app.database import (
    DoubleBookingError,
    generate_reference_code,
    get_db,
    get_utc_now,
)
from app.notifications import notify_async
from app.validation import (
    BOOKING_WINDOW_DAYS,
    BUSINESS_END,
    BUSINESS_START,
    DAILY_SLOTS,
    LAST_SLOT_START,
    SERVICES,
    SLOT_MINUTES,
    format_date_option_label,
    format_human_date,
    max_booking_date,
    normalize_phone as strict_normalize_phone,
    today_pkt,
    validate_booking_date,
    validate_email,
)

# ==============================================================================
# Domain Constants
# ==============================================================================
VALID_SERVICES = SERVICES


def format_time_12h(time_24h: str) -> str:
    """Convert 24-hour HH:MM string to 12-hour AM/PM display (e.g. '20:00' -> '8:00 PM')."""
    if not time_24h or ":" not in str(time_24h):
        return str(time_24h or "")
    hour_str, minute_str = str(time_24h).strip().split(":", 1)
    hour = int(hour_str)
    minute = int(minute_str)
    suffix = "AM" if hour < 12 else "PM"
    h12 = hour % 12 or 12
    return f"{h12}:{minute:02d} {suffix}"


def _minutes_to_12h(total_minutes: int) -> str:
    """Convert minutes since midnight (mod 1440) to 12-hour AM/PM string without leading zero."""
    wrapped = total_minutes % (24 * 60)
    hour = wrapped // 60
    minute = wrapped % 60
    suffix = "AM" if hour < 12 else "PM"
    h12 = hour % 12 or 12
    return f"{h12}:{minute:02d} {suffix}"


def format_slot_range(time_slot: str) -> str:
    """
    Format a 24-hour 'HH:MM' start time as a full slot range using SLOT_MINUTES:
    e.g. '12:00' -> '12:00 PM \u2013 1:00 PM PKT'.
    Returns the original input unchanged if invalid, empty, or not 'HH:MM'.
    """
    if not isinstance(time_slot, str) or not time_slot:
        return time_slot if time_slot is not None else ""
    clean = time_slot.strip()
    if not re.fullmatch(r"\d{2}:\d{2}", clean):
        return time_slot
    start_min = _slot_to_minutes(clean)
    if start_min is None:
        return time_slot
    end_min = start_min + SLOT_MINUTES
    return f"{_minutes_to_12h(start_min)} \u2013 {_minutes_to_12h(end_min)} PKT"


def _slot_to_minutes(time_str: str) -> Optional[int]:
    """Parse HH:MM into minutes since midnight, returning None if malformed."""
    if not time_str or ":" not in str(time_str):
        return None
    parts = str(time_str).strip().split(":", 1)
    if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
        return None
    hour, minute = int(parts[0]), int(parts[1])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    return hour * 60 + minute


def _slots_overlap(start_a: str, start_b: str, duration_minutes: int = SLOT_MINUTES) -> bool:
    """Return True if two [start, start + duration_minutes) windows overlap."""
    a = _slot_to_minutes(start_a)
    b = _slot_to_minutes(start_b)
    if a is None or b is None:
        return start_a.strip() == start_b.strip()
    return (a < b + duration_minutes) and (b < a + duration_minutes)


def verify_contact(
    record: Optional[Dict[str, Any]],
    phone: Optional[str] = None,
    email: Optional[str] = None,
) -> bool:
    """
    Strictly verify a booking record against a supplied phone or email.

    - Returns True ONLY if a supplied, non-empty phone matches after normalize_phone
      on both sides, OR a supplied, non-empty email matches exactly after
      strip().lower() on both sides using secrets.compare_digest.
    - Never compares masked, truncated, or fuzzy values.
    - Missing, empty, whitespace-only, or malformed inputs always return False.
    """
    if not record:
        return False

    phone_ok = False
    if isinstance(phone, str) and phone.strip():
        norm_in = strict_normalize_phone(phone)
        norm_stored = strict_normalize_phone(str(record.get("customer_phone") or ""))
        if norm_in and norm_stored:
            phone_ok = secrets.compare_digest(norm_in, norm_stored)

    email_ok = False
    if isinstance(email, str) and email.strip():
        clean_in = email.strip().lower()
        clean_stored = str(record.get("customer_email") or "").strip().lower()
        if clean_in and clean_stored and "@" in clean_in and "@" in clean_stored:
            email_ok = secrets.compare_digest(clean_in, clean_stored)

    return bool(phone_ok or email_ok)


def _verify_booking_contact(contact_input: str, stored_phone: str, stored_email: str) -> bool:
    """Enumeration-safe contact verification matching normalized phone or case-insensitive email."""
    if not contact_input or not isinstance(contact_input, str) or not contact_input.strip():
        return False
    rec = {"customer_phone": stored_phone, "customer_email": stored_email}
    if "@" in contact_input:
        return verify_contact(rec, email=contact_input)
    return verify_contact(rec, phone=contact_input)

# Generic security error message to prevent enumeration attacks
GENERIC_MISMATCH_MSG = "The details provided do not match our records"


# ==============================================================================
# Time & Validation Helpers
# ==============================================================================
def get_now_pkt() -> datetime:
    """Return the current datetime localized to Asia/Karachi (PKT)."""
    return datetime.now(PKT_ZONE)


def normalize_phone(phone: str) -> str:
    """
    Normalize phone number by stripping spaces, dashes, parentheses, dots,
    and leading '+' characters.
    """
    if not phone:
        return ""
    clean = re.sub(r"[\s\-\(\)\.]", "", str(phone).strip())
    return clean.lstrip("+")


def phones_match(p1: str, p2: str) -> bool:
    """
    Compare two phone numbers accommodating national and international formats
    (e.g., 03001234567 vs +92-300-1234567 vs 923001234567) using normalized
    forms on both sides and constant-time comparison.
    """
    n1 = strict_normalize_phone(p1)
    n2 = strict_normalize_phone(p2)
    if n1 and n2:
        return secrets.compare_digest(n1, n2)

    c1 = normalize_phone(p1)
    c2 = normalize_phone(p2)
    if not c1 or not c2:
        return False
    return secrets.compare_digest(c1, c2)


def mask_phone(phone: str) -> str:
    """
    Mask phone number for safe display/logging.
    Example: '03001234567' -> '0300-XXXXXXX'
             '+92-300-1234567' -> '0300-XXXXXXX'
    """
    if not phone:
        return "***"
    raw = str(phone).strip()
    clean = re.sub(r"[\s\-\(\)\.]", "", raw)
    
    # Normalize Pakistani numbers starting with +92 or 92 to 0XXX-XXXXXXX
    if clean.startswith("+92") and len(clean) >= 6:
        national = "0" + clean[3:]
        prefix = national[:4]
        masked = "X" * (len(national) - 4)
        return f"{prefix}-{masked}"
    elif clean.startswith("92") and len(clean) >= 5 and not raw.startswith("+"):
        national = "0" + clean[2:]
        prefix = national[:4]
        masked = "X" * (len(national) - 4)
        return f"{prefix}-{masked}"

    # General standard formatting
    digits_only = clean.lstrip("+")
    if len(digits_only) < 4:
        return "***"
    prefix = digits_only[:4]
    masked = "X" * (len(digits_only) - 4)
    has_plus = clean.startswith("+")
    return f"{'+' if has_plus else ''}{prefix}-{masked}"


def mask_email(email: str) -> str:
    """
    Mask email address for safe display/logging.
    Example: 'alice@gmail.com' -> 'a***@gmail.com'
    """
    if not email or "@" not in email:
        return "***"
    parts = email.strip().split("@", 1)
    username, domain = parts[0], parts[1]
    if not username:
        return f"***@{domain}"
    return f"{username[0]}***@{domain}"


def is_valid_email(email: str) -> bool:
    """Verify email passes shared structural and Tier A typo validation."""
    return validate_email(email).ok


def is_valid_phone(phone: str) -> bool:
    """Verify phone passes strict Pakistani / E.164 validation."""
    return strict_normalize_phone(phone) is not None


def parse_and_validate_date(date_str: str) -> Union[datetime, str]:
    """
    Parse YYYY-MM-DD date and validate against PKT current date.
    Returns datetime object on success or error message string on failure.
    """
    if not date_str or not isinstance(date_str, str):
        return "Date string is required."
    try:
        parsed_date = datetime.strptime(date_str.strip(), "%Y-%m-%d")
    except ValueError:
        return "Invalid date format. Expected YYYY-MM-DD."

    now_pkt = get_now_pkt()
    res = validate_booking_date(parsed_date.date(), reference_today=now_pkt.date())
    if res.status != "ok":
        return res.message or "Invalid appointment date."

    return parsed_date


# ==============================================================================
# Core Booking Tools
# ==============================================================================
def check_available_slots(date: str, db_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """
    Check available 60-minute appointment slots for a given date (11:00 to 20:00 PKT, ending 21:00).
    
    Filters:
    - Rejects invalid date format or past dates.
    - If date is today in PKT, filters out slots whose start time is not later than current PKT time.
    - Queries SQLite for active ('booked') slots and excludes any slot overlapped by a 60-minute window.
    """
    date_val = parse_and_validate_date(date)
    if isinstance(date_val, str):
        return {"success": False, "message": date_val, "data": None}

    clean_date = date.strip()
    now_pkt = get_now_pkt()
    is_today = (date_val.date() == now_pkt.date())
    current_time_str = now_pkt.strftime("%H:%M")

    # Fetch currently booked active slots
    with get_db(db_path=db_path) as conn:
        rows = conn.execute(
            """
            SELECT time_slot FROM appointments 
            WHERE date = ? AND status = 'booked'
            """,
            (clean_date,),
        ).fetchall()
        booked_slots = [row["time_slot"] for row in rows]

    # Filter out booked/overlapped slots, and past slots if booking for today
    available_slots: List[str] = []
    slot_reasons: Dict[str, Optional[str]] = {}
    for slot in DAILY_SLOTS:
        if any(_slots_overlap(slot, existing) for existing in booked_slots):
            slot_reasons[slot] = "booked"
            continue
        if is_today and slot <= current_time_str:
            slot_reasons[slot] = "past"
            continue
        slot_reasons[slot] = None
        available_slots.append(slot)

    weekday_name = date_val.strftime("%A")
    formatted_date = f"{weekday_name}, {clean_date}"

    available_set = set(available_slots)
    human_date = format_human_date(clean_date)
    open_date_options = get_open_dates_in_window(limit=5, db_path=db_path)
    slot_picker = {
        "date": clean_date,
        "date_human": human_date,
        "header_display": f"{human_date} · PKT",
        "timezone": "PKT",
        "date_options": open_date_options,
        "slots": [
            {
                "start": s,
                "display": format_slot_range(s),
                "available": s in available_set,
                "reason": slot_reasons.get(s),
            }
            for s in DAILY_SLOTS
        ],
    }

    return {
        "success": True,
        "message": f"Found {len(available_slots)} available slot(s) for {formatted_date}.",
        "data": {
            "date": clean_date,
            "date_human": human_date,
            "weekday": weekday_name,
            "formatted_date": formatted_date,
            "available_slots": available_slots,
            "available_slots_display": [format_slot_range(s) for s in available_slots],
            "total_available": len(available_slots),
            "slot_picker": slot_picker,
        },
    }


def get_open_dates_in_window(
    start_date: Optional[date_type] = None,
    limit: int = 5,
    db_path: Optional[Union[str, Path]] = None,
    mark_next_available: bool = False,
) -> List[Dict[str, str]]:
    """
    Find up to `limit` dates inside the 40-day PKT booking window that have >= 1 available slot,
    computed with ONE single SQLite range query (zero N+1 queries).
    """
    now_pkt = get_now_pkt()
    today = now_pkt.date()
    current_time_str = now_pkt.strftime("%H:%M")
    max_d = today + timedelta(days=BOOKING_WINDOW_DAYS)
    cur = start_date if (start_date and start_date >= today) else today
    if cur > max_d:
        return []

    start_iso = cur.strftime("%Y-%m-%d")
    end_iso = max_d.strftime("%Y-%m-%d")

    booked_by_date: Dict[str, List[str]] = {}
    with get_db(db_path=db_path) as conn:
        rows = conn.execute(
            """
            SELECT date, time_slot FROM appointments
            WHERE date >= ? AND date <= ? AND status = 'booked'
            """,
            (start_iso, end_iso),
        ).fetchall()
        for row in rows:
            booked_by_date.setdefault(row["date"], []).append(row["time_slot"])

    options: List[Dict[str, str]] = []
    first_non_adjacent_marked = False
    while cur <= max_d and len(options) < limit:
        d_iso = cur.strftime("%Y-%m-%d")
        day_booked = booked_by_date.get(d_iso, [])
        is_today = (cur == today)
        has_open = any(
            not any(_slots_overlap(slot, existing) for existing in day_booked)
            and not (is_today and slot <= current_time_str)
            for slot in DAILY_SLOTS
        )
        if has_open:
            is_adj = (cur == today or cur == today + timedelta(days=1))
            use_next_avail = bool(mark_next_available and not is_adj and not first_non_adjacent_marked)
            if use_next_avail:
                first_non_adjacent_marked = True
            options.append({
                "date": d_iso,
                "label": format_date_option_label(
                    d_iso, today=today, is_first_non_adjacent=use_next_avail
                ),
            })
        cur += timedelta(days=1)
    return options


def build_slot_picker(date_str: str, db_path: Optional[Union[str, Path]] = None) -> Optional[Dict[str, Any]]:
    """Build the UI slot_picker payload using check_available_slots (no PII)."""
    res = check_available_slots(date_str, db_path=db_path)
    if not res.get("success"):
        return None
    return (res.get("data") or {}).get("slot_picker")


def book_appointment(
    customer_name: str,
    customer_phone: str,
    customer_email: str,
    service_type: str,
    date: str,
    time_slot: str,
    rescheduled_from: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Book a new appointment with strict double-booking protection and validation.
    
    Concurrency Protection:
    - Uses `with get_db(write=True)` which issues `BEGIN IMMEDIATE;`.
    - Guarantees serialized slot locking and avoids "database is locked" deadlocks.
    - Catches sqlite3.IntegrityError / DoubleBookingError gracefully on slot collision.
    """
    # 1. Input Validation
    if not customer_name or not customer_name.strip():
        return {"success": False, "message": "Customer name is required.", "data": None}

    clean_name = customer_name.strip()
    if len(clean_name) > 100:
        return {
            "success": False,
            "message": "Customer name exceeds maximum allowed length of 100 characters.",
            "data": None,
        }

    clean_service = service_type.strip() if service_type else ""

    if clean_service not in VALID_SERVICES:
        return {
            "success": False,
            "message": f"Invalid service type '{service_type}'. Must be one of: {', '.join(VALID_SERVICES)}.",
            "data": None,
        }

    raw_phone = customer_phone.strip() if customer_phone else ""
    raw_email = customer_email.strip() if customer_email else ""

    if not raw_phone and not raw_email:
        return {
            "success": False,
            "message": "Phone number and email address are required before booking. Please ask the user for their phone number and email address first.",
            "data": None,
        }
    if not raw_phone:
        return {
            "success": False,
            "message": "Phone number is required (at least 7 digits) before booking. Please ask the user for their phone number first.",
            "data": None,
        }
    if len(raw_phone) > 20:
        return {
            "success": False,
            "message": (
                "Invalid phone number (exceeds 20 characters). Please provide a valid phone number "
                "(for example, an 11-digit Pakistani number like 03XXXXXXXXX or +923XXXXXXXXX)."
            ),
            "data": None,
        }
    normalized_phone = strict_normalize_phone(raw_phone) if raw_phone else None
    if normalized_phone is None:
        return {
            "success": False,
            "message": (
                "Please provide a valid phone number (for example, an 11-digit Pakistani number "
                "like 03XXXXXXXXX or +923XXXXXXXXX). For an international number, start with + "
                "and the country code."
            ),
            "data": None,
        }

    if not raw_email:
        return {
            "success": False,
            "message": "Email address is required before booking. Please ask the user for their email address first.",
            "data": None,
        }
    email_res = validate_email(raw_email)
    if not email_res.ok or not email_res.email_normalized:
        if email_res.reason == "typo_tier_a" and email_res.suggested_domain:
            return {
                "success": False,
                "message": (
                    f"Invalid email address - did you mean @{email_res.suggested_domain}? "
                    "Please provide a valid email address."
                ),
                "data": None,
            }
        return {
            "success": False,
            "message": "Invalid email address format (must contain '@' and a valid domain, max 254 characters). Please ask the user for a valid email address first.",
            "data": None,
        }
    normalized_email = email_res.email_normalized

    date_val = parse_and_validate_date(date)
    if isinstance(date_val, str):
        return {"success": False, "message": date_val, "data": None}

    clean_date = date.strip()
    clean_slot = time_slot.strip() if time_slot else ""

    if clean_slot not in DAILY_SLOTS:
        return {
            "success": False,
            "message": (
                f"Invalid time slot '{time_slot}'. Available {SLOT_MINUTES}-minute slots are whole hours "
                f"from {BUSINESS_START} to {LAST_SLOT_START} (ending at {BUSINESS_END} PKT)."
            ),
            "data": None,
        }

    now_pkt = get_now_pkt()
    if date_val.date() == now_pkt.date() and clean_slot <= now_pkt.strftime("%H:%M"):
        return {
            "success": False,
            "message": f"Time slot {clean_slot} has already passed for today.",
            "data": None,
        }

    # 2. Database Insertion under BEGIN IMMEDIATE (with overlap check inside transaction)
    try:
        with get_db(db_path=db_path, write=True) as conn:
            existing_rows = conn.execute(
                """
                SELECT time_slot FROM appointments
                WHERE date = ? AND status = 'booked'
                """,
                (clean_date,),
            ).fetchall()
            if any(_slots_overlap(clean_slot, r["time_slot"]) for r in existing_rows):
                weekday_name = date_val.strftime("%A")
                return {
                    "success": False,
                    "message": f"Slot {weekday_name}, {clean_date} at {clean_slot} is already booked. Please choose another time.",
                    "data": None,
                }

            ref_code = generate_reference_code(conn)
            created_at = get_utc_now()
            cursor = conn.execute(
                """
                INSERT INTO appointments (
                    reference_code,
                    customer_name,
                    customer_phone,
                    customer_email,
                    service_type,
                    date,
                    time_slot,
                    status,
                    rescheduled_from,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'booked', ?, ?)
                """,
                (
                    ref_code,
                    clean_name,
                    normalized_phone,
                    normalized_email,
                    clean_service,
                    clean_date,
                    clean_slot,
                    rescheduled_from,
                    created_at,
                ),
            )
            row_id = cursor.lastrowid
            row = conn.execute("SELECT * FROM appointments WHERE id = ?", (row_id,)).fetchone()

            weekday_name = date_val.strftime("%A")
            formatted_date = f"{weekday_name}, {clean_date}"

            slot_display = format_slot_range(row["time_slot"])
            result_payload = {
                "success": True,
                "message": f"Appointment successfully booked for {formatted_date} at {slot_display} with reference {ref_code}.",
                "data": {
                    "id": row["id"],
                    "reference_code": ref_code,
                    "customer_name": row["customer_name"],
                    "customer_phone_masked": mask_phone(row["customer_phone"]),
                    "customer_email_masked": mask_email(row["customer_email"]),
                    "service_type": row["service_type"],
                    "date": row["date"],
                    "weekday": weekday_name,
                    "formatted_date": formatted_date,
                    "time_slot": row["time_slot"],
                    "time_display": slot_display,
                    "status": row["status"],
                    "rescheduled_from": row["rescheduled_from"],
                    "created_at": row["created_at"],
                },
            }
            notify_payload = {
                "reference_code": ref_code,
                "customer_name": row["customer_name"],
                "customer_phone": row["customer_phone"],
                "customer_email": row["customer_email"],
                "service_type": row["service_type"],
                "date": row["date"],
                "time_slot": row["time_slot"],
                "rescheduled_from": row["rescheduled_from"],
            }

        notify_async(notify_payload, event_type="booked")
        return result_payload
    except (sqlite3.IntegrityError, DoubleBookingError):
        weekday_name = date_val.strftime("%A")
        return {
            "success": False,
            "message": f"Slot {weekday_name}, {clean_date} at {clean_slot} is already booked. Please choose another time.",
            "data": None,
        }
    except Exception as exc:
        return {
            "success": False,
            "message": f"Booking failed due to an unexpected database error: {str(exc)}",
            "data": None,
        }


def cancel_appointment(
    reference_code: str,
    verification_contact: str,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Cancel an existing appointment by reference code with enumeration-safe verification.
    
    Security & Anti-Enumeration:
    - If reference_code does not exist or status is not 'booked', returns GENERIC_MISMATCH_MSG.
    - If verification_contact does not match the customer's phone or email, returns GENERIC_MISMATCH_MSG.
    - Prevents attackers from probing which reference codes are valid.
    """
    if not reference_code or not verification_contact:
        return {"success": False, "message": GENERIC_MISMATCH_MSG, "data": None}

    clean_ref = reference_code.strip().upper()
    contact_input = verification_contact.strip()
    norm_contact_email = contact_input.lower()

    try:
        with get_db(db_path=db_path, write=True) as conn:
            row = conn.execute(
                """
                SELECT * FROM appointments 
                WHERE reference_code = ? AND status = 'booked'
                """,
                (clean_ref,),
            ).fetchone()

            if not row:
                return {"success": False, "message": GENERIC_MISMATCH_MSG, "data": None}

            if not _verify_booking_contact(contact_input, row["customer_phone"], row["customer_email"]):
                return {"success": False, "message": GENERIC_MISMATCH_MSG, "data": None}

            conn.execute(
                "UPDATE appointments SET status = 'canceled' WHERE id = ?",
                (row["id"],),
            )

            notify_payload = {
                "reference_code": clean_ref,
                "customer_name": row["customer_name"],
                "customer_email": row["customer_email"],
                "customer_phone": row["customer_phone"],
                "service_type": row["service_type"],
                "date": row["date"],
                "time_slot": row["time_slot"],
            }
            result_payload = {
                "success": True,
                "message": f"Appointment {clean_ref} has been successfully canceled.",
                "data": {
                    "reference_code": clean_ref,
                    "status": "canceled",
                    "date": row["date"],
                    "time_slot": row["time_slot"],
                    "time_display": format_slot_range(row["time_slot"]),
                },
            }

        notify_async(notify_payload, event_type="cancelled")
        return result_payload
    except Exception as exc:
        return {
            "success": False,
            "message": f"Cancellation failed due to an internal error: {str(exc)}",
            "data": None,
        }


def reschedule_appointment(
    reference_code: str,
    verification_contact: str,
    new_date: str,
    new_time_slot: str,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Atomically reschedule an appointment to a new date and time slot.
    
    Transactional Guarantees:
    - Verified under the same enumeration-safe check.
    - Inside a single `BEGIN IMMEDIATE;` transaction:
      1. Validates new slot and checks availability.
      2. Marks old appointment as 'canceled'.
      3. Inserts new appointment with `rescheduled_from = reference_code`.
    - If the target slot is taken or an error occurs, the transaction rolls back
      completely, keeping the original appointment intact.
    """
    if not reference_code or not verification_contact:
        return {"success": False, "message": GENERIC_MISMATCH_MSG, "data": None}

    clean_ref = reference_code.strip().upper()
    contact_input = verification_contact.strip()

    try:
        with get_db(db_path=db_path, write=True) as conn:
            # 1. Verify existing active booking FIRST (enumeration-safe)
            row = conn.execute(
                """
                SELECT * FROM appointments 
                WHERE reference_code = ? AND status = 'booked'
                """,
                (clean_ref,),
            ).fetchone()

            if not row:
                return {"success": False, "message": GENERIC_MISMATCH_MSG, "data": None}

            if not _verify_booking_contact(contact_input, row["customer_phone"], row["customer_email"]):
                return {"success": False, "message": GENERIC_MISMATCH_MSG, "data": None}

            # 2. Validate target date and slot
            date_val = parse_and_validate_date(new_date)
            if isinstance(date_val, str):
                return {"success": False, "message": date_val, "data": None}

            clean_new_date = new_date.strip()
            clean_new_slot = new_time_slot.strip() if new_time_slot else ""

            if clean_new_slot not in DAILY_SLOTS:
                return {
                    "success": False,
                    "message": (
                        f"Invalid time slot '{new_time_slot}'. Available {SLOT_MINUTES}-minute slots are whole hours "
                        f"from {BUSINESS_START} to {LAST_SLOT_START} (ending at {BUSINESS_END} PKT)."
                    ),
                    "data": None,
                }

            now_pkt = get_now_pkt()
            if date_val.date() == now_pkt.date() and clean_new_slot <= now_pkt.strftime("%H:%M"):
                return {
                    "success": False,
                    "message": f"Time slot {clean_new_slot} has already passed for today.",
                    "data": None,
                }

            # Reject rescheduling to the exact same slot
            if clean_new_date == row["date"] and clean_new_slot == row["time_slot"]:
                return {
                    "success": False,
                    "message": f"Appointment {clean_ref} is already scheduled for {clean_new_date} at {clean_new_slot}. Please choose a different date or time.",
                    "data": None,
                }

            # 3. Check if target slot is occupied or overlapped by another active booking
            existing_rows = conn.execute(
                """
                SELECT id, time_slot FROM appointments 
                WHERE date = ? AND status = 'booked' AND id != ?
                """,
                (clean_new_date, row["id"]),
            ).fetchall()

            if any(_slots_overlap(clean_new_slot, r["time_slot"]) for r in existing_rows):
                return {
                    "success": False,
                    "message": f"Target slot {clean_new_date} at {clean_new_slot} is already booked.",
                    "data": None,
                }

            # 3. Mark old appointment canceled
            conn.execute(
                "UPDATE appointments SET status = 'canceled' WHERE id = ?",
                (row["id"],),
            )

            # 4. Insert new appointment
            new_ref = generate_reference_code(conn)
            created_at = get_utc_now()
            cursor = conn.execute(
                """
                INSERT INTO appointments (
                    reference_code,
                    customer_name,
                    customer_phone,
                    customer_email,
                    service_type,
                    date,
                    time_slot,
                    status,
                    rescheduled_from,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'booked', ?, ?)
                """,
                (
                    new_ref,
                    row["customer_name"],
                    row["customer_phone"],
                    row["customer_email"],
                    row["service_type"],
                    clean_new_date,
                    clean_new_slot,
                    clean_ref,
                    created_at,
                ),
            )
            new_id = cursor.lastrowid
            new_row = conn.execute("SELECT * FROM appointments WHERE id = ?", (new_id,)).fetchone()

            weekday_name = date_val.strftime("%A")
            formatted_date = f"{weekday_name}, {clean_new_date}"

            new_slot_display = format_slot_range(new_row["time_slot"])
            result_payload = {
                "success": True,
                "message": f"Appointment successfully rescheduled to {formatted_date} at {new_slot_display}. New reference code: {new_ref}.",
                "data": {
                    "previous_reference_code": clean_ref,
                    "new_reference_code": new_ref,
                    "customer_name": new_row["customer_name"],
                    "customer_phone_masked": mask_phone(new_row["customer_phone"]),
                    "customer_email_masked": mask_email(new_row["customer_email"]),
                    "service_type": new_row["service_type"],
                    "date": new_row["date"],
                    "weekday": weekday_name,
                    "formatted_date": formatted_date,
                    "time_slot": new_row["time_slot"],
                    "time_display": new_slot_display,
                    "status": new_row["status"],
                    "rescheduled_from": clean_ref,
                    "created_at": new_row["created_at"],
                },
            }
            notify_payload = {
                "reference_code": new_ref,
                "previous_reference_code": clean_ref,
                "rescheduled_from": clean_ref,
                "customer_name": new_row["customer_name"],
                "customer_phone": new_row["customer_phone"],
                "customer_email": new_row["customer_email"],
                "service_type": new_row["service_type"],
                "date": new_row["date"],
                "time_slot": new_row["time_slot"],
            }

        notify_async(notify_payload, event_type="rescheduled")
        return result_payload
    except (sqlite3.IntegrityError, DoubleBookingError):
        weekday_name = date_val.strftime("%A")
        return {
            "success": False,
            "message": f"Target slot {weekday_name}, {clean_new_date} at {clean_new_slot} is already booked.",
            "data": None,
        }
    except Exception as exc:
        return {
            "success": False,
            "message": f"Rescheduling failed due to an internal error: {str(exc)}",
            "data": None,
        }


# ==============================================================================
# OpenAI / Groq Compatible Tool Schemas
# ==============================================================================
# Note: `rescheduled_from` is intentionally NOT exposed in `book_appointment` schema.
# It is exclusively set internally by `reschedule_appointment`.
BOOKING_TOOLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "check_available_slots",
            "description": f"Check available {SLOT_MINUTES}-minute appointment slots for a given date ({BUSINESS_START} to {LAST_SLOT_START} PKT, ending {BUSINESS_END}).",
            "parameters": {
                "type": "object",
                "properties": {
                    "date": {
                        "type": "string",
                        "description": "The appointment date in YYYY-MM-DD format.",
                    }
                },
                "required": ["date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "book_appointment",
            "description": "Book a new appointment for a client with confirmation reference code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_name": {
                        "type": "string",
                        "description": "Full name of the customer.",
                    },
                    "customer_phone": {
                        "type": "string",
                        "description": "Customer phone number (7 to 15 digits).",
                    },
                    "customer_email": {
                        "type": "string",
                        "description": "Customer email address.",
                    },
                    "service_type": {
                        "type": "string",
                        "enum": list(VALID_SERVICES),
                        "description": "Type of service requested.",
                    },
                    "date": {
                        "type": "string",
                        "description": "Date of appointment in YYYY-MM-DD format.",
                    },
                    "time_slot": {
                        "type": "string",
                        "description": f"Time slot in HH:MM format between {BUSINESS_START} and {LAST_SLOT_START} (whole hours only).",
                    },
                },
                "required": [
                    "customer_name",
                    "customer_phone",
                    "customer_email",
                    "service_type",
                    "date",
                    "time_slot",
                ],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_appointment",
            "description": "Cancel an existing appointment by reference code and contact verification.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reference_code": {
                        "type": "string",
                        "description": "Appointment reference code (e.g., APT-H7K9X2).",
                    },
                    "verification_contact": {
                        "type": "string",
                        "description": "Customer email or phone number used when booking to verify ownership.",
                    },
                },
                "required": ["reference_code", "verification_contact"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reschedule_appointment",
            "description": "Reschedule an existing appointment to a new date and time slot.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reference_code": {
                        "type": "string",
                        "description": "Existing appointment reference code (e.g., APT-H7K9X2).",
                    },
                    "verification_contact": {
                        "type": "string",
                        "description": "Customer email or phone number used when booking to verify ownership.",
                    },
                    "new_date": {
                        "type": "string",
                        "description": "New appointment date in YYYY-MM-DD format.",
                    },
                    "new_time_slot": {
                        "type": "string",
                        "description": f"New appointment time slot in HH:MM format between {BUSINESS_START} and {LAST_SLOT_START} (whole hours only).",
                    },
                },
                "required": [
                    "reference_code",
                    "verification_contact",
                    "new_date",
                    "new_time_slot",
                ],
            },
        },
    },
]
