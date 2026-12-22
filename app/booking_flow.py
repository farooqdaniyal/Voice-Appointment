"""
Deterministic Booking State Machine

Manages multi-turn appointment booking state per session in Python so a mid-booking
conversation never loses context and never depends on the LLM to collect, validate,
summarize, or confirm the 6 required booking fields.
"""

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
import logging
import re
import threading
import time as _time
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.tools import (
    BUSINESS_END,
    BUSINESS_START,
    DAILY_SLOTS,
    LAST_SLOT_START,
    VALID_SERVICES,
    book_appointment as tool_book_appointment,
    check_available_slots as tool_check_available_slots,
    format_time_12h,
    get_now_pkt,
    is_valid_email,
    parse_and_validate_date,
)
from app.validation import normalize_phone as strict_normalize_phone

logger = logging.getLogger(__name__)

INVALID_PHONE_MSG = (
    "Please provide a valid phone number (for example, an 11-digit Pakistani number "
    "like 03001234567 or +923001234567). For an international number, start with + "
    "and the country code."
)

# Typo domain suggestions aligned with app/notifications.py
TYPO_DOMAIN_SUGGESTIONS: Dict[str, str] = {
    "gmial.com": "gmail.com",
    "gamil.com": "gmail.com",
    "yaho.com": "yahoo.com",
    "gmail.con": "gmail.com",
    "hotmial.com": "hotmail.com",
}

FIELD_ORDER: Tuple[str, ...] = ("name", "service", "date", "time", "phone", "email")

SERVICE_ALIASES: Tuple[Tuple[str, str], ...] = (
    ("custom ai solutions", "Custom AI Solutions"),
    ("custom ai solution", "Custom AI Solutions"),
    ("custom ai", "Custom AI Solutions"),
    ("rag systems", "RAG Systems"),
    ("rag system", "RAG Systems"),
    ("rag", "RAG Systems"),
    ("agentic workflows", "Agentic Workflows"),
    ("agentic workflow", "Agentic Workflows"),
    ("agentic", "Agentic Workflows"),
    ("ai agents", "Agentic Workflows"),
    ("full-stack web dev", "Full-Stack Web Dev"),
    ("full stack web dev", "Full-Stack Web Dev"),
    ("full stack web", "Full-Stack Web Dev"),
    ("full-stack", "Full-Stack Web Dev"),
    ("full stack", "Full-Stack Web Dev"),
    ("fullstack", "Full-Stack Web Dev"),
    ("web dev", "Full-Stack Web Dev"),
    ("workflow automation", "Workflow Automation"),
    ("workflow automations", "Workflow Automation"),
    ("automation", "Workflow Automation"),
)

_MONTH_MAP: Dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_MONTH_PATTERN = "|".join(sorted(_MONTH_MAP.keys(), key=len, reverse=True))
_DAY_MONTH_RE = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_PATTERN})(?:\s*,?\s*(\d{{4}}))?\b",
    re.IGNORECASE,
)
_MONTH_DAY_RE = re.compile(
    rf"\b({_MONTH_PATTERN})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:\s*,?\s*(\d{{4}}))?\b",
    re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")

_TIME_AMPM_RE = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", re.IGNORECASE)
_TIME_24H_RE = re.compile(r"\b(\d{1,2}):(\d{2})\b")
_TIME_BAJE_RE = re.compile(r"\b(\d{1,2})\s*baje\b", re.IGNORECASE)
_BARE_HOUR_RE = re.compile(r"^\s*(\d{1,2})\s*$")

_EMAIL_RE = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
_PHONE_SCAN_RE = re.compile(r"\+?\d[\d\s\-\(\)\.]{5,}\d")

_ESCAPE_RE = re.compile(
    r"\b(?:start\s+over|new\s+booking|cancel\s+this|stop|never\s*mind|nevermind|menu|chh?or\s*do|chh?odo|reh?ne\s*do|leave\s+it|forget\s+it|exit|quit|abort)\b",
    re.IGNORECASE,
)

_RESCHEDULE_OR_CANCEL_RE = re.compile(
    r"\b(?:reschedul\w*|cancel\s+(?:my\s+)?(?:existing\s+)?(?:appointment|booking)|APT-[A-Z0-9]{4,}|mansookh|tabdeel\w*|badal\w*)\b",
    re.IGNORECASE,
)

_BOOKING_INTENT_RE = re.compile(
    r"\b(?:"
    r"book(?:\s+(?:an?\s+)?(?:appointment|consultation|slot|session|meeting))?|"
    r"schedule\s+(?:an?\s+)?(?:appointment|consultation|session|meeting)|"
    r"make\s+(?:an?\s+)?appointment|"
    r"want\s+to\s+book|"
    r"like\s+to\s+book|"
    r"need\s+(?:an?\s+)?(?:appointment|consultation)|"
    r"booking\s+karni\s+hai|"
    r"appointment\s+(?:book|lena|leni|chahiye|karna|karni)|"
    r"book\s+(?:karna|karni|karwao|kar\s+do)|"
    r"consultation\s+(?:chahiye|leni|lena)"
    r")\b",
    re.IGNORECASE,
)

_INFO_QUESTION_RE = re.compile(
    r"(?:\?\s*$|^\s*(?:what|when|where|how|which|who|why|do\s+you|can\s+you|are\s+you|tell\s+me\s+about)\b)",
    re.IGNORECASE,
)

_AVAILABILITY_Q_RE = re.compile(
    r"\b(?:slots?|times?|timings?|available|availability|open|free)\b",
    re.IGNORECASE,
)


def _is_availability_question(text: str) -> bool:
    """Return True when user is asking which slots/times are available."""
    clean = (text or "").strip()
    if not clean:
        return False
    return bool(_INFO_QUESTION_RE.search(clean) and _AVAILABILITY_Q_RE.search(clean))

_CONFIRM_YES_RE = re.compile(
    r"^(?:yes|y|yeah|yep|yup|confirm(?:ed)?|haan|han|ji|ok|okay)[\s.!]*$",
    re.IGNORECASE,
)
_CONFIRM_NO_RE = re.compile(
    r"^(?:no|n|nope|nahi|nah)[\s.!]*$",
    re.IGNORECASE,
)

_CHANGE_FIELD_RE = re.compile(
    r"\b(?:change|update|modify|edit|switch|make\s+it)\b",
    re.IGNORECASE,
)

_NAME_PREFIX_RE = re.compile(
    r"^(?:my\s+name\s+is|i\s+am|i'm|im|this\s+is|name\s+is|mera\s+naam|naam)\s+",
    re.IGNORECASE,
)
_NAME_ALPHA_RE = re.compile(r"^[A-Za-z][A-Za-z\s'.-]{0,98}[A-Za-z.]?$")
_NON_NAME_WORDS = {
    "yes", "y", "yeah", "yep", "yup", "no", "n", "nope", "nahi", "nah",
    "ok", "okay", "sure", "haan", "han", "ji", "book", "booking", "appointment",
    "consultation", "slot", "schedule", "reschedule", "cancel", "hello", "hi", "hey",
    "today", "tomorrow", "kal", "parso", "parson",
}
_BOOKING_WORD_IN_NAME_RE = re.compile(
    r"\b(?:book|booking|appointment|slot|slots|consultation|schedule)\b",
    re.IGNORECASE,
)

_FILLER_STRIP_RE = re.compile(
    r"^(?:no\s+problem|no\s+worries|no\s+issue|koi\s+masla\s+nahi|theek\s+hai|thik\s+hai|alright|accha|okay|sure|ok)[\s,!.\-:;]*",
    re.IGNORECASE,
)


def _strip_fillers(text: str) -> str:
    clean = (text or "").strip()
    while clean:
        m = _FILLER_STRIP_RE.match(clean)
        if not m:
            break
        rest = clean[m.end():].strip()
        if not rest:
            break
        clean = rest
    return clean


@dataclass
class BookingState:
    active: bool = False
    name: Optional[str] = None
    service: Optional[str] = None
    date: Optional[str] = None
    time: Optional[str] = None
    phone: Optional[str] = None
    email: Optional[str] = None
    expected_field: Optional[str] = None
    pending_confirmation: bool = False
    pending_summary: Optional[str] = None
    invalid_phone_attempts: int = 0
    last_active: float = field(default_factory=_time.time)

    def missing_fields(self) -> List[str]:
        return [f for f in FIELD_ORDER if not getattr(self, f)]

    def next_missing_field(self) -> Optional[str]:
        missing = self.missing_fields()
        return missing[0] if missing else None


@dataclass
class BookingFlowResult:
    handled: bool
    reply: Optional[str] = None
    booking_data: Optional[Dict[str, Any]] = None
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    pending_confirmation: bool = False
    pass_to_llm_with_reask: Optional[str] = None


def extract_service(text: str) -> Optional[str]:
    """Match an allowed service name or common short alias."""
    low = (text or "").lower()
    if not low.strip():
        return None
    for alias, canonical in SERVICE_ALIASES:
        if re.search(rf"\b{re.escape(alias)}\b", low):
            return canonical
    return None


def extract_name(text: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Validate and extract a customer name from a reply.
    Returns (name, error_message).
    """
    cleaned = _strip_fillers(text)
    cleaned = _NAME_PREFIX_RE.sub("", cleaned).strip()
    cleaned = re.sub(r"\s+(?:hai|he)$", "", cleaned, flags=re.IGNORECASE).strip()

    if not cleaned:
        return None, "Please share your full name using letters only. What is your name?"
    if len(cleaned) > 100:
        return None, "That name is too long (max 100 characters). What is your name?"
    if "@" in cleaned or re.search(r"\d", cleaned):
        return None, "Please provide a valid name without numbers or email addresses. What is your name?"
    if extract_service(cleaned) is not None:
        return None, "That looks like a service name rather than your name. What is your full name?"
    if _BOOKING_WORD_IN_NAME_RE.search(cleaned):
        return None, "Please share your full name (for example, Abdullah Khan). What is your name?"
    if extract_date(cleaned)[2] or extract_time(cleaned)[2]:
        return None, "That looks like a date or time rather than your name. What is your full name?"
    words = cleaned.split()
    if len(words) > 4 or not _NAME_ALPHA_RE.match(cleaned):
        return None, "Please provide a short alphabetic name (up to 4 words, for example, Abdullah Khan). What is your name?"
    if len(words) == 1 and cleaned.lower() in _NON_NAME_WORDS:
        return None, "Please provide your full name so I can include it on your booking."
    return cleaned, None


def _next_occurrence_date(month: int, day: int, now_date: date) -> Optional[date]:
    """Return the next occurrence of (month, day) on or after now_date."""
    for yr in (now_date.year, now_date.year + 1, now_date.year + 2):
        try:
            candidate = date(yr, month, day)
        except ValueError:
            continue
        if candidate >= now_date:
            return candidate
    return None


def extract_date(text: str) -> Tuple[Optional[str], Optional[str], bool]:
    """
    Extract and validate a date in YYYY-MM-DD against Asia/Karachi today.
    Returns (iso_date, error_message, attempted_date_parse).
    """
    raw = (text or "").strip()
    if not raw:
        return None, None, False

    now_pkt = get_now_pkt()
    today_pkt = now_pkt.date()
    candidate_iso: Optional[str] = None
    attempted = False

    m_iso = _ISO_DATE_RE.search(raw)
    if m_iso:
        attempted = True
        candidate_iso = m_iso.group(1)
    elif re.search(r"\b(?:day\s+after\s+tomorrow|parso|parson)\b", raw, re.IGNORECASE):
        attempted = True
        candidate_iso = (today_pkt + timedelta(days=2)).strftime("%Y-%m-%d")
    elif re.search(r"\b(?:tomorrow|kal)\b", raw, re.IGNORECASE):
        attempted = True
        candidate_iso = (today_pkt + timedelta(days=1)).strftime("%Y-%m-%d")
    elif re.search(r"\b(?:today|aaj)\b", raw, re.IGNORECASE):
        attempted = True
        candidate_iso = today_pkt.strftime("%Y-%m-%d")
    else:
        m_dm = _DAY_MONTH_RE.search(raw)
        m_md = _MONTH_DAY_RE.search(raw)
        if m_dm:
            attempted = True
            day_num = int(m_dm.group(1))
            month_num = _MONTH_MAP[m_dm.group(2).lower()]
            year_str = m_dm.group(3)
        elif m_md:
            attempted = True
            month_num = _MONTH_MAP[m_md.group(1).lower()]
            day_num = int(m_md.group(2))
            year_str = m_md.group(3)
        else:
            return None, None, False

        if year_str:
            try:
                candidate_iso = date(int(year_str), month_num, day_num).strftime("%Y-%m-%d")
            except ValueError:
                return None, "That calendar date does not exist. Please provide a valid date.", True
        else:
            nxt = _next_occurrence_date(month_num, day_num, today_pkt)
            if nxt is None:
                return None, "That calendar date does not exist. Please provide a valid date.", True
            candidate_iso = nxt.strftime("%Y-%m-%d")

    validated = parse_and_validate_date(candidate_iso)
    if isinstance(validated, str):
        return None, validated, True
    return candidate_iso, None, True


def extract_time(text: str, allow_bare_hour: bool = False) -> Tuple[Optional[str], Optional[str], bool]:
    """
    Extract and validate a time slot (whole hour between 11:00 and 20:00 PKT).
    Returns (hh_mm, error_message, attempted_time_parse).
    """
    raw = (text or "").strip()
    if not raw:
        return None, None, False

    hour: Optional[int] = None
    minute: int = 0
    attempted = False

    m_ampm = _TIME_AMPM_RE.search(raw)
    if m_ampm:
        attempted = True
        h = int(m_ampm.group(1))
        minute = int(m_ampm.group(2) or 0)
        ampm = m_ampm.group(3).lower()
        if not (1 <= h <= 12 and 0 <= minute <= 59):
            return None, "Invalid time format. Please choose a whole-hour slot between 11:00 AM and 8:00 PM PKT.", True
        if ampm == "am":
            hour = 0 if h == 12 else h
        else:
            hour = 12 if h == 12 else h + 12
    else:
        m_24 = _TIME_24H_RE.search(raw)
        if m_24:
            attempted = True
            h = int(m_24.group(1))
            minute = int(m_24.group(2))
            if not (0 <= h <= 23 and 0 <= minute <= 59):
                return None, "Invalid time format. Please choose a whole-hour slot between 11:00 AM and 8:00 PM PKT.", True
            if 1 <= h <= 8:
                hour = h + 12
            else:
                hour = h
        else:
            m_baje = _TIME_BAJE_RE.search(raw)
            if m_baje:
                attempted = True
                h = int(m_baje.group(1))
                hour = h + 12 if 1 <= h <= 8 else h
            elif allow_bare_hour:
                m_bare = _BARE_HOUR_RE.match(_strip_fillers(raw))
                if m_bare:
                    attempted = True
                    h = int(m_bare.group(1))
                    if 1 <= h <= 8:
                        hour = h + 12
                    else:
                        hour = h

    if not attempted or hour is None:
        return None, None, False

    if minute != 0:
        return (
            None,
            (
                f"Appointments are 60-minute whole-hour slots only (not :{minute:02d}). "
                f"Please choose a whole-hour time between {format_time_12h(BUSINESS_START)} and {format_time_12h(LAST_SLOT_START)} PKT."
            ),
            True,
        )

    slot_24 = f"{hour:02d}:00"
    if slot_24 not in DAILY_SLOTS:
        return (
            None,
            (
                f"That time is outside our business hours ({format_time_12h(BUSINESS_START)} to {format_time_12h(BUSINESS_END)} PKT; "
                f"last slot starts at {format_time_12h(LAST_SLOT_START)}). "
                f"Please choose a whole-hour time between {format_time_12h(BUSINESS_START)} and {format_time_12h(LAST_SLOT_START)} PKT."
            ),
            True,
        )

    return slot_24, None, True


def extract_phone(text: str) -> Tuple[Optional[str], Optional[str], bool]:
    """
    Extract and strictly validate a Pakistani or international E.164 phone number.
    Returns (normalized_phone, error_message, attempted_phone_parse).
    """
    raw = (text or "").strip()
    if not raw:
        return None, None, False

    scan = _ISO_DATE_RE.sub(" ", raw)
    scan = _TIME_24H_RE.sub(" ", scan)

    for m in _PHONE_SCAN_RE.finditer(scan):
        candidate = m.group(0).strip()
        normalized = strict_normalize_phone(candidate)
        if normalized is not None:
            return normalized, None, True

    direct_norm = strict_normalize_phone(scan)
    if direct_norm is not None:
        return direct_norm, None, True

    digits_only = re.sub(r"\D", "", scan)
    if digits_only:
        return None, INVALID_PHONE_MSG, True
    return None, None, False


def _normalize_spoken_email(text: str) -> str:
    """Normalize spoken 'at' and 'dot' into '@' and '.' when formatted like a spoken email."""
    low = (text or "").strip()
    if "@" in low:
        return low
    if not re.search(r"\bat\b", low, re.IGNORECASE) or not re.search(r"\bdot\b", low, re.IGNORECASE):
        return low
    # Replace spoken separators around email tokens
    normalized = re.sub(r"\s+\bat\b\s+", "@", low, count=1, flags=re.IGNORECASE)
    normalized = re.sub(r"\s+\bdot\b\s+", ".", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\s*@\s*", "@", normalized)
    normalized = re.sub(r"\s*\.\s*", ".", normalized)
    return normalized


def extract_email(text: str, allow_spoken: bool = False) -> Tuple[Optional[str], Optional[str], bool]:
    """
    Extract and validate an email address, rejecting known typo domains.
    Returns (email_lower, error_message, attempted_email_parse).
    """
    raw = (text or "").strip()
    if not raw:
        return None, None, False

    candidate_source = _normalize_spoken_email(raw) if (allow_spoken or (" at " in raw.lower() and " dot " in raw.lower())) else raw
    m = _EMAIL_RE.search(candidate_source)
    if m:
        candidate = m.group(0).strip().lower()
        _, domain = candidate.rsplit("@", 1)
        if domain in TYPO_DOMAIN_SUGGESTIONS:
            suggested = TYPO_DOMAIN_SUGGESTIONS[domain]
            return (
                None,
                f"That email domain looks like a typo (did you mean {suggested} instead of {domain}?). Please re-enter your email address.",
                True,
            )
        if len(candidate) <= 254 and is_valid_email(candidate):
            return candidate, None, True
        return None, "Invalid email address format. Please provide a valid email address (for example, name@example.com).", True

    if "@" in raw:
        return None, "Invalid email address format. Please provide a valid email address (for example, name@example.com).", True
    return None, None, False


def build_booking_summary(state: BookingState) -> str:
    """Build the deterministic 6-field confirmation summary."""
    assert state.date and state.time
    dt = datetime.strptime(state.date, "%Y-%m-%d")
    weekday = dt.strftime("%A")
    time_12h = format_time_12h(state.time)
    return (
        "Please confirm your booking details:\n"
        f"Name: {state.name}\n"
        f"Service: {state.service}\n"
        f"Date: {weekday}, {state.date}\n"
        f"Time: {time_12h} PKT\n"
        f"Phone: {state.phone}\n"
        f"Email: {state.email}\n"
        "Please confirm (yes/no)."
    )


def prompt_for_field(field_name: str) -> str:
    """Return a clear, voice-friendly prompt for the given booking field."""
    prompts = {
        "name": "Sure, I can help you book an appointment. What is your full name?",
        "service": (
            "Which service would you like to book? We offer: "
            + ", ".join(VALID_SERVICES)
            + "."
        ),
        "date": "What date would you like for your appointment?",
        "time": (
            f"What time slot would you like? Our hours are {format_time_12h(BUSINESS_START)} "
            f"to {format_time_12h(BUSINESS_END)} PKT (whole-hour slots from {format_time_12h(BUSINESS_START)} to {format_time_12h(LAST_SLOT_START)})."
        ),
        "phone": "Could you please share your phone number?",
        "email": "Could you please share your email address?",
    }
    return prompts[field_name]


def _format_available_slots_12h(slots: List[str]) -> str:
    return ", ".join(format_time_12h(s) for s in slots)


class BookingFlowManager:
    """Thread-safe per-session booking state machine with TTL eviction."""

    def __init__(self, ttl_seconds: float = 1800.0):
        self.ttl_seconds = ttl_seconds
        self._manager_lock = threading.Lock()
        self._sessions: Dict[str, Tuple[threading.RLock, BookingState]] = {}

    def _prune_expired_locked(self, now: float) -> None:
        expired = [
            sid
            for sid, (_, st) in self._sessions.items()
            if now - st.last_active > self.ttl_seconds
        ]
        for sid in expired:
            del self._sessions[sid]

    def _get_session_entry(self, session_id: str) -> Tuple[threading.RLock, BookingState]:
        now = _time.time()
        with self._manager_lock:
            self._prune_expired_locked(now)
            if session_id not in self._sessions:
                self._sessions[session_id] = (threading.RLock(), BookingState(last_active=now))
            lock, state = self._sessions[session_id]
            state.last_active = now
            return lock, state

    def get_state_snapshot(self, session_id: str) -> Optional[BookingState]:
        """Return a shallow copy of session BookingState if active/present."""
        now = _time.time()
        with self._manager_lock:
            self._prune_expired_locked(now)
            entry = self._sessions.get(session_id)
            if not entry:
                return None
            lock, state = entry
        with lock:
            return BookingState(
                active=state.active,
                name=state.name,
                service=state.service,
                date=state.date,
                time=state.time,
                phone=state.phone,
                email=state.email,
                expected_field=state.expected_field,
                pending_confirmation=state.pending_confirmation,
                pending_summary=state.pending_summary,
                last_active=state.last_active,
            )

    def is_active(self, session_id: str) -> bool:
        """Return True if session_id currently has an active booking flow."""
        snap = self.get_state_snapshot(session_id)
        return bool(snap and snap.active)

    def reset_state(self, session_id: str) -> None:
        """Clear booking state for session_id."""
        with self._manager_lock:
            entry = self._sessions.get(session_id)
        if not entry:
            return
        lock, state = entry
        with lock:
            state.active = False
            state.name = None
            state.service = None
            state.date = None
            state.time = None
            state.phone = None
            state.email = None
            state.expected_field = None
            state.pending_confirmation = False
            state.pending_summary = None
            state.invalid_phone_attempts = 0

    @staticmethod
    def _is_booking_entry(user_text: str) -> bool:
        clean = _strip_fillers(user_text)
        if not clean:
            return False
        if _RESCHEDULE_OR_CANCEL_RE.search(clean) or _ESCAPE_RE.search(clean):
            return False
        if _INFO_QUESTION_RE.search(clean) and not re.search(r"\bbook\b", clean, re.IGNORECASE):
            return False
        # Do not hijack single-turn confirmation utterances like "Yes, book it." or "Confirm..." when no flow is active
        if re.match(r"^(?:yes|yeah|yep|yup|haan|han|ji|confirm)\b", clean, re.IGNORECASE):
            return False
        if _BOOKING_INTENT_RE.search(clean):
            return True
        if extract_service(clean) is not None and "?" not in clean:
            return True
        # Slot-pick entry from Check Slots (e.g. "I'd like the 6:00 PM slot on 2026-12-22")
        if "?" not in clean:
            _, _, date_att = extract_date(clean)
            _, _, time_att = extract_time(clean)
            if date_att and time_att:
                return True
        return False

    @staticmethod
    def _is_interruption_question(text: str, expected_field: Optional[str]) -> bool:
        clean = (text or "").strip()
        if not clean:
            return False
        if not _INFO_QUESTION_RE.search(clean):
            return False
        # If user is asking about slots/hours/services/location/pricing rather than answering expected_field
        if expected_field == "email" and "@" in clean:
            return False
        if expected_field == "phone" and re.search(r"\d{7,}", re.sub(r"\D", "", clean)):
            return False
        if expected_field == "date" and extract_date(clean)[0] is not None:
            return False
        if expected_field == "time" and extract_time(clean)[0] is not None:
            return False
        return True

    def _validate_slot_availability(self, state: BookingState) -> Optional[str]:
        """
        When both state.date and state.time are set, verify via check_available_slots.
        Returns an error/re-ask message if invalid/unavailable, or None if slot is available.
        """
        if not state.date or not state.time:
            return None
        res = tool_check_available_slots(state.date)
        if not res.get("success"):
            err = res.get("message") or "Please choose a valid future date."
            state.date = None
            state.time = None
            state.expected_field = "date"
            return err

        available = (res.get("data") or {}).get("available_slots") or []
        if state.time in available:
            return None

        chosen_12h = format_time_12h(state.time)
        state.time = None
        if not available:
            failed_date = state.date
            state.date = None
            state.expected_field = "date"
            return f"Sorry, no slots are available on {failed_date}. Please choose another date."
        state.expected_field = "time"
        return (
            f"Sorry, {chosen_12h} on {state.date} is not available. "
            f"Available slots for {state.date}: {_format_available_slots_12h(available)}. "
            "Which time slot would you like?"
        )

    def _extract_unambiguous_fields(
        self, text: str, state: BookingState, is_change: bool = False
    ) -> Tuple[Optional[str], Dict[str, bool], str]:
        """
        Extract any unambiguous fields (service, date, time, phone, email) from text.
        Returns (error_message, info_dict, remainder_text).
        """
        info: Dict[str, bool] = {"extracted_any": False, "service_replaced": False}
        remainder = text

        svc = extract_service(text)
        if svc is not None:
            info["extracted_any"] = True
            if state.service is not None and state.service != svc:
                info["service_replaced"] = True
            if state.service is None or is_change or info["service_replaced"]:
                state.service = svc
            for alias, _ in SERVICE_ALIASES:
                remainder = re.sub(rf"\b{re.escape(alias)}\b", " ", remainder, flags=re.IGNORECASE)

        iso_date, date_err, date_attempted = extract_date(text)
        if date_err:
            state.expected_field = "date"
            return date_err, info, remainder
        if iso_date is not None:
            info["extracted_any"] = True
            if state.date is None or is_change:
                state.date = iso_date
            remainder = _ISO_DATE_RE.sub(" ", remainder)
            remainder = _DAY_MONTH_RE.sub(" ", remainder)
            remainder = _MONTH_DAY_RE.sub(" ", remainder)
            remainder = re.sub(r"\b(?:day\s+after\s+tomorrow|tomorrow|today|aaj|kal|parson?)\b", " ", remainder, flags=re.IGNORECASE)

        allow_bare = (state.expected_field == "time") and not date_attempted
        hh_mm, time_err, time_attempted = extract_time(text, allow_bare_hour=allow_bare)
        if time_err:
            state.expected_field = "time"
            return time_err, info, remainder
        if hh_mm is not None:
            info["extracted_any"] = True
            if state.time is None or is_change:
                state.time = hh_mm
            remainder = _TIME_AMPM_RE.sub(" ", remainder)
            remainder = _TIME_24H_RE.sub(" ", remainder)
            remainder = _TIME_BAJE_RE.sub(" ", remainder)
            if allow_bare:
                remainder = _BARE_HOUR_RE.sub(" ", remainder)

        email_val, email_err, _ = extract_email(text, allow_spoken=(state.expected_field == "email"))
        if email_err:
            state.expected_field = "email"
            return email_err, info, remainder
        if email_val is not None:
            info["extracted_any"] = True
            if state.email is None or is_change:
                state.email = email_val
            remainder = _EMAIL_RE.sub(" ", remainder)

        # Only scan for phone if not strictly answering date unless phone-like digits exist
        if not (date_attempted and not _PHONE_SCAN_RE.search(_ISO_DATE_RE.sub(" ", text))):
            phone_val, phone_err, _ = extract_phone(text)
            if phone_val is not None:
                info["extracted_any"] = True
                if state.phone is None or is_change:
                    state.phone = phone_val
                    state.invalid_phone_attempts = 0
                remainder = _PHONE_SCAN_RE.sub(" ", remainder)
            elif phone_err and state.expected_field == "phone":
                state.expected_field = "phone"
                state.invalid_phone_attempts += 1
                logger.info(
                    "Booking flow phone validation failed attempts=%d",
                    state.invalid_phone_attempts,
                )
                if state.invalid_phone_attempts >= 3:
                    return (
                        f"{phone_err}\n"
                        "If you are having trouble, you can ask me to connect you with a person."
                    ), info, remainder
                return phone_err, info, remainder

        # Clean booking boilerplate and punctuation from remainder
        remainder = re.sub(
            r"\b(?:i'?d\s+like(?:\s+to)?|i\s+want(?:\s+to)?|i\s+need(?:\s+to)?|please|can\s+i|book(?:\s+an?)?|schedule(?:\s+an?)?|appointment|consultation|slot|slots|for|on|at|the|with|and|my|phone|number|is|email|address)\b",
            " ",
            remainder,
            flags=re.IGNORECASE,
        )
        remainder = re.sub(r"[,.;:!?\s]+", " ", remainder).strip()
        return None, info, remainder

    def _advance_or_summarize(self, state: BookingState) -> str:
        """Validate slot if date+time known, then either ask next missing field or build summary."""
        slot_err = self._validate_slot_availability(state)
        if slot_err:
            state.pending_confirmation = False
            state.pending_summary = None
            return slot_err

        next_field = state.next_missing_field()
        if next_field is not None:
            state.expected_field = next_field
            state.pending_confirmation = False
            state.pending_summary = None
            if next_field == "name":
                return "Got it. What is your full name?" if any(
                    getattr(state, f) for f in ("service", "date", "time", "phone", "email")
                ) else prompt_for_field("name")
            return prompt_for_field(next_field)

        summary = build_booking_summary(state)
        state.expected_field = None
        state.pending_confirmation = True
        state.pending_summary = summary
        return summary

    def handle_turn(
        self,
        session_id: str,
        user_text: str,
        confirmation_reply_builder: Optional[Callable[[Dict[str, Any]], str]] = None,
    ) -> BookingFlowResult:
        """
        Process one user turn through the deterministic booking state machine.
        Never logs raw phone or email.
        """
        clean_text = (user_text or "").strip()
        if not clean_text:
            return BookingFlowResult(handled=False)

        lock, state = self._get_session_entry(session_id)
        with lock:
            # 1. If not active, check if this message enters the booking flow
            if not state.active:
                if not self._is_booking_entry(clean_text):
                    return BookingFlowResult(handled=False)
                state.active = True
                err, _, remainder = self._extract_unambiguous_fields(clean_text, state, is_change=False)
                if err:
                    return BookingFlowResult(handled=True, reply=err, pending_confirmation=False)
                if remainder and state.name is None and not re.search(r"['’]", remainder):
                    name_val, _ = extract_name(remainder)
                    if name_val is not None:
                        state.name = name_val
                reply = self._advance_or_summarize(state)
                return BookingFlowResult(
                    handled=True,
                    reply=reply,
                    pending_confirmation=state.pending_confirmation,
                )

            # 2. Active flow: handle escape words and reschedule/cancel switch
            if _ESCAPE_RE.search(clean_text):
                self.reset_state(session_id)
                return BookingFlowResult(
                    handled=True,
                    reply="Booking canceled. How else can I help you today? Would you like to book, reschedule, or cancel an appointment?",
                    pending_confirmation=False,
                )

            if _RESCHEDULE_OR_CANCEL_RE.search(clean_text):
                self.reset_state(session_id)
                return BookingFlowResult(handled=False)

            # 3. Pending confirmation branch
            if state.pending_confirmation and state.pending_summary:
                if _CONFIRM_YES_RE.match(_strip_fillers(clean_text)) or _CONFIRM_YES_RE.match(clean_text):
                    # Execute booking directly in Python with user_confirmed=True
                    args = {
                        "customer_name": state.name or "",
                        "customer_phone": state.phone or "",
                        "customer_email": state.email or "",
                        "service_type": state.service or "",
                        "date": state.date or "",
                        "time_slot": state.time or "",
                        "user_confirmed": True,
                    }
                    result = tool_book_appointment(
                        customer_name=args["customer_name"],
                        customer_phone=args["customer_phone"],
                        customer_email=args["customer_email"],
                        service_type=args["service_type"],
                        date=args["date"],
                        time_slot=args["time_slot"],
                    )
                    if result.get("success"):
                        data = result.get("data") or {}
                        self.reset_state(session_id)
                        if confirmation_reply_builder is not None:
                            reply = confirmation_reply_builder(data)
                        else:
                            ref = data.get("reference_code", "")
                            t12 = format_time_12h(data.get("time_slot", ""))
                            reply = (
                                f"Your {data.get('service_type', 'appointment')} appointment is confirmed "
                                f"for {data.get('formatted_date') or data.get('date', '')} at {t12} PKT. "
                                f"Reference code: {ref}."
                            )
                        return BookingFlowResult(
                            handled=True,
                            reply=reply,
                            booking_data=data,
                            tool_calls=[{"name": "book_appointment", "arguments": args}],
                            pending_confirmation=False,
                        )

                    # Slot taken or late validation failure: keep other fields, ask for another time
                    msg = str(result.get("message") or "")
                    state.pending_confirmation = False
                    state.pending_summary = None
                    if "already booked" in msg.lower() or "slot" in msg.lower():
                        state.time = None
                        state.expected_field = "time"
                        avail_res = tool_check_available_slots(state.date or "")
                        avail = (avail_res.get("data") or {}).get("available_slots") or []
                        if avail:
                            reply = (
                                f"{msg} Available slots for {state.date}: "
                                f"{_format_available_slots_12h(avail)}. Which time slot would you like?"
                            )
                        else:
                            state.date = None
                            state.expected_field = "date"
                            reply = f"{msg} Please choose another date."
                        return BookingFlowResult(handled=True, reply=reply, pending_confirmation=False)

                    return BookingFlowResult(handled=True, reply=msg, pending_confirmation=False)

                if _CONFIRM_NO_RE.match(clean_text):
                    self.reset_state(session_id)
                    return BookingFlowResult(
                        handled=True,
                        reply="Okay, I have canceled this booking request. Let me know if you'd like to start over or need anything else.",
                        pending_confirmation=False,
                    )

                # Allow field updates while summary is pending (e.g. "change the time to 5 PM" or quick-reply service pill)
                if _CHANGE_FIELD_RE.search(clean_text) or extract_service(clean_text) is not None:
                    state.pending_confirmation = False
                    state.pending_summary = None
                    err, _, _ = self._extract_unambiguous_fields(clean_text, state, is_change=True)
                    if err:
                        return BookingFlowResult(handled=True, reply=err, pending_confirmation=False)
                    reply = self._advance_or_summarize(state)
                    return BookingFlowResult(
                        handled=True,
                        reply=reply,
                        pending_confirmation=state.pending_confirmation,
                    )

                if self._is_interruption_question(clean_text, None):
                    return BookingFlowResult(
                        handled=False,
                        pending_confirmation=True,
                        pass_to_llm_with_reask=state.pending_summary,
                    )

                return BookingFlowResult(
                    handled=True,
                    reply="Please answer yes to confirm or no to cancel.",
                    pending_confirmation=True,
                )

            # 4. Handle availability questions deterministically without overwriting stored date
            if _is_availability_question(clean_text):
                q_date, date_err, date_att = extract_date(clean_text)
                if date_err:
                    return BookingFlowResult(handled=True, reply=date_err, pending_confirmation=state.pending_confirmation)
                target_date = q_date if date_att and q_date else state.date
                if not target_date:
                    target_date = get_now_pkt().strftime("%Y-%m-%d")
                avail_res = tool_check_available_slots(target_date)
                if not avail_res.get("success"):
                    return BookingFlowResult(
                        handled=True,
                        reply=str(avail_res.get("message") or "Please choose a valid future date."),
                        pending_confirmation=state.pending_confirmation,
                    )
                avail = (avail_res.get("data") or {}).get("available_slots") or []
                if not avail:
                    return BookingFlowResult(
                        handled=True,
                        reply=f"No slots are left on {target_date}. Please choose another date.",
                        pending_confirmation=state.pending_confirmation,
                    )
                avail_str = _format_available_slots_12h(avail)
                return BookingFlowResult(
                    handled=True,
                    reply=f"Available times on {target_date}: {avail_str}. Which time would you like?",
                    pending_confirmation=state.pending_confirmation,
                )

            # 5. Handle interruption questions mid-flow without losing state
            if self._is_interruption_question(clean_text, state.expected_field):
                reask = prompt_for_field(state.expected_field) if state.expected_field else prompt_for_field(
                    state.next_missing_field() or "name"
                )
                return BookingFlowResult(
                    handled=False,
                    pending_confirmation=False,
                    pass_to_llm_with_reask=reask,
                )

            # 5. Extract every unambiguous field from the whole message FIRST (idempotent merge)
            is_change = bool(_CHANGE_FIELD_RE.search(clean_text))
            if is_change and re.search(r"\bname\b", clean_text, re.IGNORECASE):
                name_val, name_err = extract_name(re.sub(r"^.*\bname\s+(?:to|is)\s+", "", clean_text, flags=re.IGNORECASE))
                if name_err:
                    state.expected_field = "name"
                    return BookingFlowResult(handled=True, reply=name_err, pending_confirmation=False)
                state.name = name_val
                reply = self._advance_or_summarize(state)
                return BookingFlowResult(handled=True, reply=reply, pending_confirmation=state.pending_confirmation)

            err, info, remainder = self._extract_unambiguous_fields(clean_text, state, is_change=is_change)
            if err:
                return BookingFlowResult(handled=True, reply=err, pending_confirmation=False)

            service_ack = f"Updated service to {state.service}. " if info.get("service_replaced") and state.service else ""

            # If message contained unambiguous fields and no meaningful non-field remainder, advance immediately
            if info.get("extracted_any") and not remainder:
                reply = self._advance_or_summarize(state)
                return BookingFlowResult(
                    handled=True,
                    reply=f"{service_ack}{reply}".strip(),
                    pending_confirmation=state.pending_confirmation,
                )

            # 6. Treat only the remainder (or clean_text if nothing extracted) as the answer for expected_field
            candidate_for_expected = remainder if info.get("extracted_any") else clean_text
            expected = state.expected_field

            if expected == "name":
                name_val, name_err = extract_name(candidate_for_expected)
                if name_val is not None:
                    state.name = name_val
                    reply = self._advance_or_summarize(state)
                    return BookingFlowResult(
                        handled=True,
                        reply=f"{service_ack}{reply}".strip(),
                        pending_confirmation=state.pending_confirmation,
                    )
                return BookingFlowResult(
                    handled=True,
                    reply=f"{service_ack}{name_err or prompt_for_field('name')}".strip(),
                    pending_confirmation=False,
                )

            if expected == "service":
                if state.service is None:
                    return BookingFlowResult(
                        handled=True,
                        reply=(
                            "Unknown service. Please choose one of our services: "
                            + ", ".join(VALID_SERVICES)
                            + "."
                        ),
                        pending_confirmation=False,
                    )
                reply = self._advance_or_summarize(state)
                return BookingFlowResult(
                    handled=True,
                    reply=f"{service_ack}{reply}".strip(),
                    pending_confirmation=state.pending_confirmation,
                )

            if expected == "date":
                if state.date is None:
                    return BookingFlowResult(
                        handled=True,
                        reply="Please provide a valid date (for example, 2026-12-25, Dec 25, or tomorrow).",
                        pending_confirmation=False,
                    )
                reply = self._advance_or_summarize(state)
                return BookingFlowResult(
                    handled=True,
                    reply=f"{service_ack}{reply}".strip(),
                    pending_confirmation=state.pending_confirmation,
                )

            if expected == "time":
                if state.time is None:
                    return BookingFlowResult(
                        handled=True,
                        reply=(
                            f"Please choose a valid whole-hour time between "
                            f"{format_time_12h(BUSINESS_START)} and {format_time_12h(LAST_SLOT_START)} PKT "
                            "(for example, 1:00 PM or 4:00 PM)."
                        ),
                        pending_confirmation=False,
                    )
                reply = self._advance_or_summarize(state)
                return BookingFlowResult(
                    handled=True,
                    reply=f"{service_ack}{reply}".strip(),
                    pending_confirmation=state.pending_confirmation,
                )

            if expected == "phone":
                if state.phone is None:
                    state.invalid_phone_attempts += 1
                    logger.info(
                        "Booking flow phone validation failed attempts=%d",
                        state.invalid_phone_attempts,
                    )
                    msg = INVALID_PHONE_MSG
                    if state.invalid_phone_attempts >= 3:
                        msg = (
                            f"{msg}\n"
                            "If you are having trouble, you can ask me to connect you with a person."
                        )
                    return BookingFlowResult(
                        handled=True,
                        reply=msg,
                        pending_confirmation=False,
                    )
                reply = self._advance_or_summarize(state)
                return BookingFlowResult(
                    handled=True,
                    reply=f"{service_ack}{reply}".strip(),
                    pending_confirmation=state.pending_confirmation,
                )

            if expected == "email":
                if state.email is None:
                    return BookingFlowResult(
                        handled=True,
                        reply="Invalid email address. Please provide a valid email address (for example, name@example.com).",
                        pending_confirmation=False,
                    )
                reply = self._advance_or_summarize(state)
                return BookingFlowResult(
                    handled=True,
                    reply=f"{service_ack}{reply}".strip(),
                    pending_confirmation=state.pending_confirmation,
                )

            # 7. Fallback advance when active without expected_field
            reply = self._advance_or_summarize(state)
            return BookingFlowResult(
                handled=True,
                reply=f"{service_ack}{reply}".strip(),
                pending_confirmation=state.pending_confirmation,
            )
