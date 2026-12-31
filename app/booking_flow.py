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
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from app.copy_constants import (
    ASK_DATE_PROMPT,
    ASK_NAME_PROMPT,
    ASK_SERVICE_PROMPT,
    CHANGE_DATE_PROMPT,
    NO_SLOTS_IN_WINDOW_PROMPT,
    booking_confirmed_reply,
    no_slots_left_prompt,
    pick_time_prompt,
)
from app.tools import (
    BOOKING_WINDOW_DAYS,
    BUSINESS_END,
    BUSINESS_START,
    DAILY_SLOTS,
    LAST_SLOT_START,
    VALID_SERVICES,
    book_appointment as tool_book_appointment,
    build_slot_picker,
    check_available_slots as tool_check_available_slots,
    format_slot_range,
    format_time_12h,
    get_now_pkt,
    get_open_dates_in_window,
    mask_email,
    mask_phone,
    parse_and_validate_date,
)
from app.validation import (
    _BARE_HOUR_RE as _VAL_BARE_HOUR_RE,
    _TIME_24H_RE as _VAL_TIME_24H_RE,
    _TIME_AMPM_RE as _VAL_TIME_AMPM_RE,
    _TIME_BAJE_RE as _VAL_TIME_BAJE_RE,
    EmailValidationResult,
    format_human_date,
    normalize_phone as strict_normalize_phone,
    parse_time,
    validate_email,
)

logger = logging.getLogger(__name__)

INVALID_PHONE_MSG = (
    "Please provide a valid phone number (for example, an 11-digit Pakistani number "
    "like 03XXXXXXXXX or +923XXXXXXXXX). For an international number, start with + "
    "and the country code."
)

_CONFIRM_TYPED_EMAIL_RE = re.compile(
    r"\b(?:keep|typed|original|first|mine|my\s+email|as\s+is|confirm\s+(?:the\s+)?(?:one|typed|it)|no|nope|nahi|correct|same)\b",
    re.IGNORECASE,
)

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
_SLASH_DM_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{4}))?\b")
_WEEKDAY_MAP: Dict[str, int] = {
    "monday": 0, "mon": 0,
    "tuesday": 1, "tue": 1, "tues": 1,
    "wednesday": 2, "wed": 2,
    "thursday": 3, "thu": 3, "thur": 3, "thurs": 3,
    "friday": 4, "fri": 4,
    "saturday": 5, "sat": 5,
    "sunday": 6, "sun": 6,
}
_WEEKDAY_PATTERN = "|".join(sorted(_WEEKDAY_MAP.keys(), key=len, reverse=True))
_WEEKDAY_RE = re.compile(
    rf"\b(?:(next|this)\s+)?({_WEEKDAY_PATTERN})\b",
    re.IGNORECASE,
)
_CHANGE_DATE_CMD_RE = re.compile(
    r"^\s*(?:change\s+(?:the\s+)?date|other\s+date|different\s+day)\s*[.!?]*\s*$",
    re.IGNORECASE,
)

_TIME_AMPM_RE = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", re.IGNORECASE)
_TIME_24H_RE = re.compile(r"\b(\d{1,2}):(\d{2})\b")
_TIME_BAJE_RE = re.compile(r"\b(\d{1,2})\s*baje\b", re.IGNORECASE)
_BARE_HOUR_RE = re.compile(r"^\s*(\d{1,2})\s*$")

_PHONE_SCAN_RE = re.compile(r"\+?\d[\d\s\-\(\)\.]{5,}\d")

_ESCAPE_RE = re.compile(
    r"\b(?:start\s+over|new\s+booking|cancel\s+this|stop|never\s*mind|nevermind|menu|chh?or\s*do|chh?odo|reh?ne\s*do|leave\s+it|forget\s+it|exit|quit|abort)\b",
    re.IGNORECASE,
)

_RESCHEDULE_OR_CANCEL_RE = re.compile(
    r"\b(?:reschedul\w*|cancel\s+(?:my\s+)?(?:existing\s+)?appointment|APT[\s\-]+[A-Z0-9]{4,}|mansookh|tabdeel\w*|badal\w*)\b",
    re.IGNORECASE,
)

_CANCEL_BOOKING_ABANDON_RE = re.compile(
    r"^\s*(?:cancel|cancel\s+(?:this\s+)?booking)\s*[.!?]*\s*$",
    re.IGNORECASE,
)

_BOOKING_INTENT_RE = re.compile(
    r"\b(?:"
    r"book(?:ing|in)?(?:\s+(?:an?\s+)?(?:appointment|apointment|appoinment|appointmnt|consultation|slot|session|meeting))?|"
    r"schedule\s+(?:an?\s+)?(?:appointment|apointment|appoinment|consultation|session|meeting)|"
    r"make\s+(?:an?\s+)?(?:appointment|apointment|appoinment)|"
    r"want\s+to\s+book(?:ing|in)?|"
    r"like\s+to\s+book(?:ing|in)?|"
    r"need\s+(?:an?\s+)?(?:appointment|apointment|appoinment|consultation)|"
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

_EXPLICIT_BOOK_MESSAGES = frozenset({
    "book appointment",
    "i want to book an appointment",
    "i'd like to book an appointment",
    "booking karni hai",
})
_EXPLICIT_RESCHEDULE_MESSAGES = frozenset({
    "reschedule",
    "i want to reschedule my appointment",
    "i want to reschedule or cancel my appointment",
})
_EXPLICIT_CANCEL_MESSAGES = frozenset({
    "cancel appointment",
    "i want to cancel my appointment",
})
_EXPLICIT_CHECK_SLOTS_MESSAGES = frozenset({
    "check slots",
    "check available slots",
    "check slot",
    "available slots",
    "show slots",
})
_EXPLICIT_MENU_MESSAGES = frozenset({
    "menu",
    "start over",
    "main menu",
})

_INTENT_TYPO_KEYWORDS: Tuple[Tuple[str, str], ...] = (
    ("reschedule", "reschedule"),
    ("rescheduling", "reschedule"),
    ("cancel", "cancel"),
    ("cancellation", "cancel"),
    ("appointment", "book"),
    ("booking", "book"),
    ("book", "book"),
)
_INTENT_TYPO_NEGATIVES = frozenset({"candle", "candles", "schedule", "scheduled", "schedules"})


def _damerau_levenshtein(a: str, b: str) -> int:
    """Compute Damerau-Levenshtein distance (adjacent transpositions count as 1)."""
    la, lb = len(a), len(b)
    if a == b:
        return 0
    if la == 0:
        return lb
    if lb == 0:
        return la
    d = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        d[i][0] = i
    for j in range(lb + 1):
        d[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(
                d[i - 1][j] + 1,
                d[i][j - 1] + 1,
                d[i - 1][j - 1] + cost,
            )
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[la][lb]


def _match_intent_with_typos(clean: str) -> Optional[str]:
    """
    Match allow-listed intent keywords with edit distance 1 (2 for words >= 8 chars).
    Returns 'reschedule', 'cancel', or 'book', or None.
    """
    tokens = re.findall(r"[a-zA-Z]{4,}", (clean or "").lower())
    if not tokens:
        return None
    for tok in tokens:
        if tok in _INTENT_TYPO_NEGATIVES:
            continue
        for keyword, intent in _INTENT_TYPO_KEYWORDS:
            if tok == keyword:
                continue
            max_dist = 2 if len(keyword) >= 8 else 1
            if abs(len(tok) - len(keyword)) > max_dist:
                continue
            if _damerau_levenshtein(tok, keyword) <= max_dist:
                return intent
    return None


def detect_top_level_intent(text: str, allow_typos: bool = True) -> Optional[str]:
    """
    Detect an explicit top-level flow intent
    ('book' | 'reschedule' | 'cancel' | 'modify' | 'ref_code' | 'check_slots' | 'menu').
    Returns None for normal field answers (names, emails, yes/no, times, etc.).
    """
    clean = _strip_fillers(text or "")
    if not clean:
        return None
    low = clean.lower().rstrip(".!? ")
    if low in _EXPLICIT_MENU_MESSAGES:
        return "menu"
    if low in _EXPLICIT_CHECK_SLOTS_MESSAGES or re.match(
        r"^(?:check\s+(?:available\s+)?slots?|available\s+slots?)(?:\s+(?:for|on|today|tomorrow)\b.*)$",
        low,
    ):
        return "check_slots"
    if low in _EXPLICIT_BOOK_MESSAGES:
        return "book"
    if low in _EXPLICIT_RESCHEDULE_MESSAGES:
        return "reschedule"
    if low in _EXPLICIT_CANCEL_MESSAGES:
        return "cancel"
    if _RESCHEDULE_OR_CANCEL_RE.search(clean) and not _ESCAPE_RE.search(clean):
        if re.search(r"\bAPT[\s\-]+[A-Z0-9]{4,}\b", clean, re.IGNORECASE) and not re.search(
            r"\b(?:reschedul\w*|cancel|mansookh|tabdeel\w*|badal\w*)\b", clean, re.IGNORECASE
        ):
            return "ref_code"
        return "modify"
    if _BOOKING_INTENT_RE.search(clean) and not _RESCHEDULE_OR_CANCEL_RE.search(clean):
        return "book"
    if allow_typos and not _ESCAPE_RE.search(clean):
        typo_intent = _match_intent_with_typos(clean)
        if typo_intent is not None:
            return typo_intent
    return None


def _is_availability_question(text: str) -> bool:
    """Return True when user is asking which slots/times are available."""
    clean = (text or "").strip()
    if not clean:
        return False
    return bool(_INFO_QUESTION_RE.search(clean) and _AVAILABILITY_Q_RE.search(clean))

_CONFIRM_YES_RE = re.compile(
    r"^(?:yes|y|yeah|yep|confirm(?:ed)?|haan|ji|ok\s+yes|ok|okay)[\s.!]*$",
    re.IGNORECASE,
)
_CONFIRM_NO_RE = re.compile(
    r"^(?:no|n|nope|nahi|nah)[\s.!]*$",
    re.IGNORECASE,
)

_CHANGE_FIELD_RE = re.compile(
    r"\b(?:change|update|modify|edit|switch|fix|correct|make\s+it)\b",
    re.IGNORECASE,
)

_EDIT_OR_WRONG_RE = re.compile(
    r"\b(?:wrong|incorrect|mistake|typo|galat|ghalat|sahi\s+nahi|change|update|modify|edit|fix|correct|switch)\b",
    re.IGNORECASE,
)

_PUSHBACK_RE = re.compile(
    r"\b(?:you\s+(?:already\s+)?have\s+(?:my|that|it)|i\s+(?:already\s+)?(?:gave|shared|provided|sent|told)\s+(?:you\s+)?(?:my|that|it)?|already\s+(?:gave|provided|shared|sent)|pehle\s+(?:de|bata)\s+diya)\b",
    re.IGNORECASE,
)

_FIELD_KEYWORD_PATTERNS: Tuple[Tuple[str, re.Pattern], ...] = (
    ("name", re.compile(r"\b(?:name|naam)\b", re.IGNORECASE)),
    ("service", re.compile(r"\b(?:service|services|kaam)\b", re.IGNORECASE)),
    ("date", re.compile(r"\b(?:date|day|tarikh|din)\b", re.IGNORECASE)),
    ("time", re.compile(r"\b(?:time|slot|timing|timings|waqt)\b", re.IGNORECASE)),
    ("phone", re.compile(r"\b(?:phone|number|mobile|contact|raabta)\b", re.IGNORECASE)),
    ("email", re.compile(r"\b(?:email|e-mail|mail|gmail)\b", re.IGNORECASE)),
)

MAX_EDITS_PER_BOOKING = 5

_NAME_PREFIX_RE = re.compile(
    r"^(?:my\s+name\s+is|i\s+am|i'm|im|this\s+is|name\s+is|mera\s+naam|naam)\s+",
    re.IGNORECASE,
)
_NAME_ALPHA_RE = re.compile(r"^[A-Za-z][A-Za-z\s'.-]{0,98}[A-Za-z.]?$")
_NON_NAME_WORDS = {
    "yes", "y", "yeah", "yep", "yup", "no", "n", "nope", "nahi", "nah",
    "ok", "okay", "sure", "haan", "han", "ji", "book", "bookin", "booking",
    "appointment", "appoinemnt", "appoinment", "apointment", "appointmnt",
    "consultation", "slot", "slots", "schedule", "reschedule", "reshedule",
    "reschedual", "cancel", "cancle", "cancell", "hello", "hi", "hey",
    "today", "tomorrow", "kal", "parso", "parson",
}
_BOOKING_WORD_IN_NAME_RE = re.compile(
    r"\b(?:book|bookin|booking|appointment|appoinemnt|appoinment|apointment|appointmnt|slot|slots|consultation|schedule|reschedule|reshedule|reschedual|cancel|cancle|cancell)\b",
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
    user_confirmed: bool = False
    edit_count: int = 0
    awaiting_edit_field_choice: bool = False
    pushback_fields: Set[str] = field(default_factory=set)
    invalid_phone_attempts: int = 0
    invalid_email_attempts: int = 0
    pending_email_typed: Optional[str] = None
    pending_email_suggested: Optional[str] = None
    pending_email_tier: Optional[str] = None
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
    ui_hint: Optional[str] = None
    options: Optional[List[str]] = None
    slot_picker: Optional[Dict[str, Any]] = None
    date_options: Optional[List[Dict[str, str]]] = None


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
    if _BOOKING_WORD_IN_NAME_RE.search(cleaned) or _match_intent_with_typos(cleaned) is not None:
        return None, "Please share your full name (for example, Abdullah Khan). What is your name?"
    if extract_date(cleaned)[2] or extract_time(cleaned)[2]:
        return None, "That looks like a date or time rather than your name. What is your full name?"
    words = cleaned.split()
    if len(words) > 4 or not _NAME_ALPHA_RE.match(cleaned):
        return None, "Please provide a short alphabetic name (up to 4 words, for example, Abdullah Khan). What is your name?"
    if len(words) == 1 and cleaned.lower() in _NON_NAME_WORDS:
        return None, "Please provide your full name so I can include it on your booking."
    return cleaned, None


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
        m_slash = _SLASH_DM_RE.search(raw)
        m_wd = _WEEKDAY_RE.search(raw)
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
        elif m_slash:
            attempted = True
            day_num = int(m_slash.group(1))
            month_num = int(m_slash.group(2))
            year_str = m_slash.group(3)
        elif m_wd:
            attempted = True
            prefix_wd = (m_wd.group(1) or "").lower()
            target_wd = _WEEKDAY_MAP[m_wd.group(2).lower()]
            delta = (target_wd - today_pkt.weekday()) % 7
            if delta == 0 or (prefix_wd == "next" and delta == 0):
                delta = 7
            cand_date = today_pkt + timedelta(days=delta)
            candidate_iso = cand_date.strftime("%Y-%m-%d")
            validated = parse_and_validate_date(candidate_iso)
            if isinstance(validated, str):
                return None, validated, True
            return candidate_iso, None, True
        else:
            return None, None, False

        target_year = int(year_str) if year_str else today_pkt.year
        try:
            cand_date = date(target_year, month_num, day_num)
            if not year_str and cand_date < today_pkt:
                next_year_date = date(today_pkt.year + 1, month_num, day_num)
                if next_year_date <= today_pkt + timedelta(days=BOOKING_WINDOW_DAYS):
                    cand_date = next_year_date
            candidate_iso = cand_date.strftime("%Y-%m-%d")
        except ValueError:
            return None, "That calendar date does not exist. Please provide a valid date.", True

    validated = parse_and_validate_date(candidate_iso)
    if isinstance(validated, str):
        return None, validated, True
    return candidate_iso, None, True


def extract_time(text: str, allow_bare_hour: bool = False) -> Tuple[Optional[str], Optional[str], bool]:
    """
    Extract and validate a time slot (whole hour between 11:00 and 20:00 PKT).
    Delegates to shared app.validation.parse_time.
    Returns (hh_mm, error_message, attempted_time_parse).
    """
    raw = (text or "").strip()
    if not raw:
        return None, None, False

    candidate = _strip_fillers(raw) if allow_bare_hour else raw
    res = parse_time(candidate, allow_bare_hour=allow_bare_hour)
    if not res.attempted:
        return None, None, False

    if res.status == "ok":
        return res.time, None, True

    slots_list = _format_available_slots_12h(DAILY_SLOTS)
    if res.status == "out_of_hours":
        return (
            None,
            (
                f"That time is outside our business hours. "
                f"We're open {format_time_12h(BUSINESS_START)} to {format_time_12h(BUSINESS_END)} PKT "
                f"(last slot starts {format_time_12h(LAST_SLOT_START)}). "
                f"Valid whole-hour slots: {slots_list}."
            ),
            True,
        )

    if res.status == "ambiguous_multiple":
        opts = ", ".join(format_slot_range(t) if ":" in t else t for t in res.times)
        return (
            None,
            f"I noticed multiple times ({opts}). Which time slot would you like?",
            True,
        )

    # not_whole_hour or invalid
    return (
        None,
        (
            f"Please choose a whole-hour slot between {format_time_12h(BUSINESS_START)} "
            f"and {format_time_12h(LAST_SLOT_START)} PKT. Valid slots: {slots_list}."
        ),
        True,
    )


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


def extract_email_result(
    text: str, allow_spoken: bool = False
) -> Tuple[Optional[EmailValidationResult], Optional[str], bool]:
    """
    Extract an email candidate from text and validate via shared validate_email().
    Returns (EmailValidationResult | None, raw_token_used | None, attempted_email_parse).
    """
    raw = (text or "").strip()
    if not raw:
        return None, None, False

    candidate_source = (
        _normalize_spoken_email(raw)
        if (allow_spoken or (" at " in raw.lower() and " dot " in raw.lower()))
        else raw
    )
    if "@" not in candidate_source:
        return None, None, False

    # Strip leading email boilerplate ("my email is ...", "email: ...") before validating
    stripped = re.sub(
        r"^(?:my\s+)?(?:e-?mail(?:\s+address)?\s*(?:is|:)?|it\s+is|use)\s+",
        "",
        candidate_source,
        flags=re.IGNORECASE,
    ).strip()

    tokens = stripped.split()
    if len(tokens) == 1:
        candidate = tokens[0]
        return validate_email(candidate), candidate, True

    at_tokens = [t for t in tokens if "@" in t]
    if len(at_tokens) == 1:
        # Reject space-inside-email like "a b@x.com" where a short non-stopword precedes "@token"
        if (
            len(tokens) == 2
            and tokens[1] == at_tokens[0]
            and len(tokens[0]) <= 3
            and re.fullmatch(r"[A-Za-z0-9._-]+", tokens[0])
            and tokens[0].lower() not in {"is", "at", "use", "to", "for", "and", "or", "my", "it"}
        ):
            return validate_email(stripped), stripped, True
        candidate = at_tokens[0]
        return validate_email(candidate), candidate, True

    return validate_email(stripped), stripped, True


def extract_email(text: str, allow_spoken: bool = False) -> Tuple[Optional[str], Optional[str], bool]:
    """
    Extract and validate an email address via shared validate_email().
    Returns (email_normalized, error_message, attempted_email_parse).
    """
    res, _, attempted = extract_email_result(text, allow_spoken=allow_spoken)
    if not attempted or res is None:
        return None, None, False
    if res.ok and res.email_normalized:
        return res.email_normalized, None, True
    if res.reason == "typo_tier_a" and res.suggested_domain:
        return (
            None,
            f"Invalid email address - did you mean @{res.suggested_domain}? Please provide a valid email address.",
            True,
        )
    return (
        None,
        "Invalid email address format. Please provide a valid email address (for example, name@example.com).",
        True,
    )


def build_booking_summary(state: BookingState, mask_contacts: bool = False) -> str:
    """Build the deterministic 6-field confirmation summary (optionally masking PII)."""
    date_part = state.date or "Not set"
    if state.date:
        dt = datetime.strptime(state.date, "%Y-%m-%d")
        date_part = f"{dt.strftime('%A')}, {state.date}"
    time_part = format_slot_range(state.time) if state.time else "Not set"
    phone_val = mask_phone(state.phone) if (mask_contacts and state.phone) else (state.phone or "Not set")
    email_val = mask_email(state.email) if (mask_contacts and state.email) else (state.email or "Not set")
    prompt_line = "Confirm (yes/no), or tell me which detail to change." if mask_contacts else "Please confirm (yes/no)."
    return (
        "Please confirm your booking details:\n"
        f"Name: {state.name or 'Not set'}\n"
        f"Service: {state.service or 'Not set'}\n"
        f"Date: {date_part}\n"
        f"Time: {time_part}\n"
        f"Phone: {phone_val}\n"
        f"Email: {email_val}\n"
        f"{prompt_line}"
    )


def prompt_for_field(field_name: str, state: Optional[BookingState] = None) -> str:
    """Return a clear, voice-friendly prompt for the given booking field."""
    if field_name == "time" and state and state.date:
        return pick_time_prompt(format_human_date(state.date))
    prompts = {
        "name": ASK_NAME_PROMPT,
        "service": (
            f"{ASK_SERVICE_PROMPT} We offer: "
            + ", ".join(VALID_SERVICES)
            + "."
        ),
        "date": ASK_DATE_PROMPT,
        "time": (
            f"What time slot would you like? Our hours are {format_time_12h(BUSINESS_START)} "
            f"to {format_time_12h(BUSINESS_END)} PKT (whole-hour slots from {format_time_12h(BUSINESS_START)} to {format_time_12h(LAST_SLOT_START)})."
        ),
        "phone": "Could you please share your phone number?",
        "email": "Could you please share your email address?",
    }
    return prompts[field_name]


def _format_available_slots_12h(slots: List[str]) -> str:
    return ", ".join(format_slot_range(s) for s in slots)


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

    def get_booking_state_dict(self, session_id: str) -> Dict[str, Any]:
        """Return sanitized session booking_state dict for the UI summary panel."""
        snap = self.get_state_snapshot(session_id)
        if not snap or not snap.active:
            return {
                "mode": "book",
                "step": "idle",
                "service": None,
                "date": None,
                "time_slot": None,
                "time_display": None,
                "name": None,
                "phone": None,
                "email": None,
                "pending_confirmation": False,
            }
        step = "confirm" if snap.pending_confirmation else (snap.expected_field or "service")
        return {
            "mode": "book",
            "step": step,
            "service": snap.service,
            "date": snap.date,
            "time_slot": snap.time,
            "time_display": format_slot_range(snap.time) if snap.time else None,
            "name": snap.name,
            "phone": snap.phone,
            "email": snap.email,
            "pending_confirmation": bool(snap.pending_confirmation),
        }

    @staticmethod
    def _clear_state_fields(state: BookingState) -> None:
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
        state.user_confirmed = False
        state.edit_count = 0
        state.awaiting_edit_field_choice = False
        state.pushback_fields.clear()
        state.invalid_phone_attempts = 0
        state.invalid_email_attempts = 0
        state.pending_email_typed = None
        state.pending_email_suggested = None
        state.pending_email_tier = None

    def reset_state(self, session_id: str) -> None:
        """Clear booking state for session_id."""
        with self._manager_lock:
            entry = self._sessions.get(session_id)
        if not entry:
            return
        lock, state = entry
        with lock:
            self._clear_state_fields(state)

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
        if _BOOKING_INTENT_RE.search(clean) or detect_top_level_intent(clean, allow_typos=True) == "book":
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

        chosen_12h = format_slot_range(state.time)
        state.time = None
        if not available:
            failed_date = state.date
            state.date = None
            state.expected_field = "date"
            return f"Sorry, no slots are available on {failed_date}. Please choose another date."
        state.expected_field = "time"
        return (
            f"That slot was just taken ({chosen_12h} on {state.date} is not available). "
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
            if state.expected_field != "time":
                state.expected_field = "date"
            return date_err, info, remainder
        if iso_date is not None:
            info["extracted_any"] = True
            if state.date is None or is_change or state.expected_field == "time":
                if state.date != iso_date:
                    state.time = None
                state.date = iso_date
            remainder = _ISO_DATE_RE.sub(" ", remainder)
            remainder = _DAY_MONTH_RE.sub(" ", remainder)
            remainder = _MONTH_DAY_RE.sub(" ", remainder)
            remainder = _SLASH_DM_RE.sub(" ", remainder)
            remainder = _WEEKDAY_RE.sub(" ", remainder)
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
            remainder = _VAL_TIME_AMPM_RE.sub(" ", remainder)
            remainder = _VAL_TIME_24H_RE.sub(" ", remainder)
            remainder = _VAL_TIME_BAJE_RE.sub(" ", remainder)
            if allow_bare:
                remainder = _VAL_BARE_HOUR_RE.sub(" ", remainder)

        email_res, email_tok, email_attempted = extract_email_result(
            text, allow_spoken=(state.expected_field == "email")
        )
        if email_attempted and email_res is not None:
            if not email_res.ok:
                state.expected_field = "email"
                state.invalid_email_attempts += 1
                if email_res.reason == "typo_tier_a" and email_res.suggestion and email_res.suggested_domain:
                    if state.invalid_email_attempts >= 5:
                        state.pending_email_typed = None
                        state.pending_email_suggested = None
                        state.pending_email_tier = None
                        return (
                            "You've entered an invalid email address several times. "
                            "You can say 'start over' to restart or ask to talk to a human."
                        ), info, remainder
                    state.pending_email_typed = email_res.email_normalized
                    state.pending_email_suggested = email_res.suggestion
                    state.pending_email_tier = "tier_a"
                    return (
                        f"Invalid email address - did you mean @{email_res.suggested_domain}? "
                        "Please provide a valid email address."
                    ), info, remainder
                state.pending_email_typed = None
                state.pending_email_suggested = None
                state.pending_email_tier = None
                if state.invalid_email_attempts >= 5:
                    return (
                        "You've entered an invalid email address several times. "
                        "You can say 'start over' to restart or ask to talk to a human."
                    ), info, remainder
                return (
                    "Invalid email address format. Please provide a valid email address (for example, name@example.com)."
                ), info, remainder

            if email_res.email_normalized is not None:
                info["extracted_any"] = True
                if state.email is None or is_change:
                    if email_res.reason == "typo_tier_b" and email_res.suggestion:
                        state.pending_email_typed = email_res.email_normalized
                        state.pending_email_suggested = email_res.suggestion
                        state.pending_email_tier = "tier_b"
                        state.expected_field = "email"
                        return (
                            f"Did you mean {email_res.suggestion}? Reply yes to use it, or confirm the one you typed.",
                            info,
                            remainder,
                        )
                    state.email = email_res.email_normalized
                    state.invalid_email_attempts = 0
                    state.pending_email_typed = None
                    state.pending_email_suggested = None
                    state.pending_email_tier = None
                if email_tok:
                    remainder = remainder.replace(email_tok, " ")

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
                if state.invalid_phone_attempts >= 5:
                    return (
                        "You've entered an invalid phone number several times. "
                        "You can say 'start over' to restart or ask to talk to a human."
                    ), info, remainder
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

    @staticmethod
    def _detect_named_field(text: str) -> Optional[str]:
        """Detect which booking field the user is referring to via English/Roman Urdu keywords."""
        for fname, pat in _FIELD_KEYWORD_PATTERNS:
            if pat.search(text or ""):
                return fname
        return None

    def next_step(self, state: BookingState, prefix: str = "", time_added: bool = False) -> BookingFlowResult:
        """
        Single shared routing function for normal & edit flows:
        - Re-validates slot availability (working hours, not-in-past, check_available_slots)
          whenever date and time are present.
        - Finds the first missing field in FIELD_ORDER; if all 6 are valid, builds the
          confirmation summary and sets pending_confirmation=True, user_confirmed=False.
        """
        slot_err = self._validate_slot_availability(state)
        if slot_err:
            state.pending_confirmation = False
            state.pending_summary = None
            state.user_confirmed = False
            ui_hint, options, slot_picker = self._ui_hint_for_state(state)
            return BookingFlowResult(
                handled=True,
                reply=f"{prefix}{slot_err}".strip(),
                pending_confirmation=False,
                ui_hint=ui_hint,
                options=options,
                slot_picker=slot_picker,
            )

        next_field = state.next_missing_field()
        if next_field is not None:
            if next_field != "email":
                state.pending_email_typed = None
                state.pending_email_suggested = None
                state.pending_email_tier = None
            state.expected_field = next_field
            state.pending_confirmation = False
            state.pending_summary = None
            state.user_confirmed = False
            if next_field == "time" and state.date:
                picker = build_slot_picker(state.date)
                if picker is not None and not any(s.get("available") for s in picker.get("slots", [])):
                    human_d = format_human_date(state.date)
                    state.date = None
                    state.expected_field = "date"
                    opts = get_open_dates_in_window(limit=5, mark_next_available=True)
                    if not opts:
                        return BookingFlowResult(
                            handled=True,
                            reply=NO_SLOTS_IN_WINDOW_PROMPT,
                            pending_confirmation=False,
                        )
                    return BookingFlowResult(
                        handled=True,
                        reply=f"{prefix}{no_slots_left_prompt(human_d)}".strip(),
                        pending_confirmation=False,
                        ui_hint="date_choice",
                        date_options=opts,
                    )
            if next_field == "name":
                prompt_txt = (
                    "Got it. What is your full name?"
                    if any(getattr(state, f) for f in ("service", "date", "time", "phone", "email"))
                    else prompt_for_field("name", state)
                )
            else:
                prompt_txt = prompt_for_field(next_field, state)
            if time_added and state.time and "Got it," not in prefix:
                prefix = f"{prefix}Got it, {format_slot_range(state.time)}. "
            ui_hint, options, slot_picker = self._ui_hint_for_state(state)
            return BookingFlowResult(
                handled=True,
                reply=f"{prefix}{prompt_txt}".strip(),
                pending_confirmation=False,
                ui_hint=ui_hint,
                options=options,
                slot_picker=slot_picker,
            )

        summary = build_booking_summary(state)
        state.expected_field = None
        state.pending_confirmation = True
        state.pending_summary = summary
        state.user_confirmed = False
        return BookingFlowResult(
            handled=True,
            reply=f"{prefix}{summary}".strip(),
            pending_confirmation=True,
        )

    def _advance_or_summarize(self, state: BookingState) -> str:
        """Compatibility wrapper returning reply text from next_step(state)."""
        return self.next_step(state).reply or ""

    @staticmethod
    def _ui_hint_for_state(
        state: BookingState,
    ) -> Tuple[Optional[str], Optional[List[str]], Optional[Dict[str, Any]]]:
        if state.active and not state.pending_confirmation:
            if state.expected_field == "service":
                return "service_choice", list(VALID_SERVICES), None
            if state.expected_field == "time" and state.date:
                picker = build_slot_picker(state.date)
                if picker is not None:
                    return "time_choice", None, picker
        return None, None, None

    @staticmethod
    def _service_ui_hint(state: BookingState) -> Tuple[Optional[str], Optional[List[str]]]:
        if state.active and not state.pending_confirmation and state.expected_field == "service":
            return "service_choice", list(VALID_SERVICES)
        return None, None

    def _handle_confirmation_edit(self, clean_text: str, state: BookingState) -> BookingFlowResult:
        """Handle inline field edit requests while pending_confirmation is active."""
        if state.edit_count >= MAX_EDITS_PER_BOOKING:
            return BookingFlowResult(
                handled=True,
                reply=(
                    f"{state.pending_summary}\n"
                    f"You have reached the maximum number of edits ({MAX_EDITS_PER_BOOKING}). "
                    "You can confirm above, say 'start over' to restart, or ask to speak with a human."
                ),
                pending_confirmation=True,
            )

        # Any edit invalidates prior confirmation
        state.pending_confirmation = False
        state.pending_summary = None
        state.user_confirmed = False
        state.awaiting_edit_field_choice = False

        named_field = self._detect_named_field(clean_text)
        # Also infer field if user directly supplied a service/date/time/phone/email without naming it
        if named_field is None and extract_service(clean_text) is not None:
            named_field = "service"

        if named_field is None:
            state.awaiting_edit_field_choice = True
            return BookingFlowResult(
                handled=True,
                reply="Which detail would you like to change: name, service, date, time, phone or email?",
                pending_confirmation=False,
            )

        # Handle name edit (e.g. "change name to Ali" vs "name is wrong")
        if named_field == "name":
            stripped = re.sub(
                r"^.*\b(?:name|naam)\s+(?:to|is|ko|should\s+be)\s+",
                "",
                clean_text,
                flags=re.IGNORECASE,
            ).strip()
            has_inline_name = (
                stripped != clean_text.strip()
                and stripped
                and not _EDIT_OR_WRONG_RE.search(stripped)
            )
            state.name = None
            state.expected_field = "name"
            if has_inline_name:
                name_val, name_err = extract_name(stripped)
                if name_err:
                    return BookingFlowResult(handled=True, reply=name_err, pending_confirmation=False)
                state.name = name_val
                state.edit_count += 1
            return self.next_step(state)

        # Clear the target field so next_step asks only for it if no new value was provided
        setattr(state, named_field, None)
        state.expected_field = named_field

        # Check if the same message already includes a new value for that field
        has_inline_candidate = False
        if named_field == "service":
            has_inline_candidate = extract_service(clean_text) is not None
        elif named_field == "date":
            has_inline_candidate = extract_date(clean_text)[2]
        elif named_field == "time":
            has_inline_candidate = extract_time(clean_text, allow_bare_hour=False)[2]
        elif named_field == "phone":
            has_inline_candidate = bool(re.search(r"\d{3,}", clean_text))
        elif named_field == "email":
            has_inline_candidate = "@" in clean_text or (" at " in clean_text.lower() and " dot " in clean_text.lower())

        if has_inline_candidate:
            err, info, _ = self._extract_unambiguous_fields(clean_text, state, is_change=True)
            if err:
                return BookingFlowResult(handled=True, reply=err, pending_confirmation=False)
            if getattr(state, named_field) is not None:
                state.edit_count += 1
                return self.next_step(state, time_added=(state.time is not None))

        # No new value in this message (e.g. "sorry email is wrong"): count edit and ask only for that field
        state.edit_count += 1
        return self.next_step(state)

    def _handle_pushback(self, clean_text: str, state: BookingState) -> Optional[BookingFlowResult]:
        """Handle user pushback ('you have my number', 'I already gave it') without repeating or escalating."""
        target_field = self._detect_named_field(clean_text) or state.expected_field
        if not target_field:
            return None
        val = getattr(state, target_field, None)
        if not val:
            return None

        if target_field in state.pushback_fields:
            missing = state.next_missing_field()
            if missing is None:
                state.pending_confirmation = True
                state.pending_summary = build_booking_summary(state)
                return BookingFlowResult(
                    handled=True,
                    reply="Please reply yes to confirm, no to cancel, or name the detail you would like to update.",
                    pending_confirmation=True,
                )
            state.expected_field = missing
            return BookingFlowResult(
                handled=True,
                reply=f"I still need your {missing} to complete the booking. {prompt_for_field(missing)}",
                pending_confirmation=False,
            )

        state.pushback_fields.add(target_field)
        masked_summary = build_booking_summary(state, mask_contacts=True)
        if state.next_missing_field() is None:
            state.pending_confirmation = True
            state.pending_summary = build_booking_summary(state)
        return BookingFlowResult(
            handled=True,
            reply=masked_summary,
            pending_confirmation=state.pending_confirmation,
        )

    def handle_slot_handoff(
        self,
        session_id: str,
        date: Optional[str],
        time_slot: Optional[str],
    ) -> BookingFlowResult:
        """
        Handle structured Check-Slots -> 'Book this slot' handoff through /chat.
        Treats client values as untrusted; validates date, time_slot, and availability.
        """
        parsed_dt = parse_and_validate_date((date or "").strip())
        if isinstance(parsed_dt, str):
            return BookingFlowResult(
                handled=True,
                reply=parsed_dt,
                pending_confirmation=False,
            )
        clean_date = parsed_dt.strftime("%Y-%m-%d")

        t_res = parse_time((time_slot or "").strip(), allow_bare_hour=False)
        if t_res.status != "ok" or not t_res.time:
            picker = build_slot_picker(clean_date)
            if t_res.status == "out_of_hours":
                msg = (
                    f"We're open {format_time_12h(BUSINESS_START)} to {format_time_12h(BUSINESS_END)} PKT "
                    f"(last slot starts {format_time_12h(LAST_SLOT_START)}). Please choose a valid slot."
                )
            else:
                msg = (
                    f"Please choose a whole-hour slot between {format_time_12h(BUSINESS_START)} "
                    f"and {format_time_12h(LAST_SLOT_START)} PKT."
                )
            return BookingFlowResult(
                handled=True,
                reply=msg,
                pending_confirmation=False,
                ui_hint="time_choice" if picker else None,
                slot_picker=picker,
            )

        clean_time = t_res.time
        avail_res = tool_check_available_slots(clean_date)
        if not avail_res.get("success"):
            return BookingFlowResult(
                handled=True,
                reply=str(avail_res.get("message") or "Please choose a valid future date."),
                pending_confirmation=False,
            )

        available = (avail_res.get("data") or {}).get("available_slots") or []
        if clean_time not in available:
            picker = (avail_res.get("data") or {}).get("slot_picker")
            chosen_disp = format_slot_range(clean_time)
            return BookingFlowResult(
                handled=True,
                reply=(
                    f"That slot was just taken ({chosen_disp} on {clean_date} is not available). "
                    "Please choose another available slot."
                ),
                pending_confirmation=False,
                ui_hint="time_choice" if picker else None,
                slot_picker=picker,
            )

        lock, state = self._get_session_entry(session_id)
        with lock:
            self._clear_state_fields(state)
            state.active = True
            state.date = clean_date
            state.time = clean_time
            state.expected_field = "name"
            prefix = f"Got it, {format_slot_range(clean_time)} on {clean_date}. "
            return BookingFlowResult(
                handled=True,
                reply=f"{prefix}What is your full name?",
                pending_confirmation=False,
                ui_hint=None,
                slot_picker=None,
            )

    def handle_turn(
        self,
        session_id: str,
        user_text: str,
        confirmation_reply_builder: Optional[Callable[[Dict[str, Any]], str]] = None,
        selected_date: Optional[str] = None,
        selected_time: Optional[str] = None,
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
                self._clear_state_fields(state)
                state.active = True
                err, _, remainder = self._extract_unambiguous_fields(clean_text, state, is_change=False)
                if err:
                    return BookingFlowResult(handled=True, reply=err, pending_confirmation=False)
                if remainder and state.name is None and not re.search(r"['’]", remainder):
                    name_val, _ = extract_name(remainder)
                    if name_val is not None:
                        state.name = name_val
                return self.next_step(state, time_added=(state.time is not None))

            # 2. Active flow: handle plain cancel booking, escape words, and reschedule/cancel switch
            if _CANCEL_BOOKING_ABANDON_RE.match(clean_text):
                self.reset_state(session_id)
                return BookingFlowResult(
                    handled=True,
                    reply="Okay, I've stopped this booking. Anything else?",
                    pending_confirmation=False,
                )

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
                    state.user_confirmed = True
                    # Execute booking directly in Python with user_confirmed=True
                    args = {
                        "customer_name": state.name or "",
                        "customer_phone": state.phone or "",
                        "customer_email": state.email or "",
                        "service_type": state.service or "",
                        "date": state.date or "",
                        "time_slot": state.time or "",
                        "user_confirmed": state.user_confirmed,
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
                            t_disp = data.get("time_display") or format_slot_range(data.get("time_slot", ""))
                            reply = (
                                f"Your {data.get('service_type', 'appointment')} appointment is confirmed "
                                f"for {data.get('formatted_date') or data.get('date', '')} at {t_disp}. "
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
                                f"That slot was just taken — {msg} Available slots for {state.date}: "
                                f"{_format_available_slots_12h(avail)}. Which time slot would you like?"
                            )
                            return BookingFlowResult(
                                handled=True,
                                reply=reply,
                                pending_confirmation=False,
                                ui_hint="time_choice",
                                slot_picker=(avail_res.get("data") or {}).get("slot_picker"),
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

                # Inline field edits / wrong-field corrections while pending_confirmation is active
                if (
                    _EDIT_OR_WRONG_RE.search(clean_text)
                    or _CHANGE_FIELD_RE.search(clean_text)
                    or extract_service(clean_text) is not None
                ):
                    return self._handle_confirmation_edit(clean_text, state)

                if _PUSHBACK_RE.search(clean_text):
                    pb = self._handle_pushback(clean_text, state)
                    if pb is not None:
                        return pb

                if self._is_interruption_question(clean_text, None):
                    return BookingFlowResult(
                        handled=False,
                        pending_confirmation=True,
                        pass_to_llm_with_reask=state.pending_summary,
                    )

                return BookingFlowResult(
                    handled=True,
                    reply="Please reply yes to confirm, or tell me what to change.",
                    pending_confirmation=True,
                )

            # 3b. Awaiting which field to edit after vague "something is wrong"
            if state.awaiting_edit_field_choice:
                return self._handle_confirmation_edit(clean_text, state)

            # 3c. Pushback / already-provided guard mid-flow
            if re.search(r"\b(?:have|got|know)\s+my\s+name\b|\bmy\s+name\s*\?", clean_text, re.IGNORECASE):
                if state.name:
                    next_f = state.expected_field or state.next_missing_field() or "service"
                    state.expected_field = next_f
                    return BookingFlowResult(
                        handled=True,
                        reply=f"Yes, I have your name as {state.name}. {prompt_for_field(next_f)}",
                        pending_confirmation=False,
                    )
                state.expected_field = "name"
                return BookingFlowResult(
                    handled=True,
                    reply="I don't have your name yet. What is your full name?",
                    pending_confirmation=False,
                )

            if _PUSHBACK_RE.search(clean_text):
                pb = self._handle_pushback(clean_text, state)
                if pb is not None:
                    return pb

            # 3d. Handle pending email typo confirmation (asks once, never loops)
            if state.pending_email_typed and state.pending_email_suggested:
                typed_email = state.pending_email_typed
                suggested_email = state.pending_email_suggested
                pending_tier = state.pending_email_tier or "tier_b"
                state.pending_email_typed = None
                state.pending_email_suggested = None
                state.pending_email_tier = None

                if _CONFIRM_YES_RE.match(_strip_fillers(clean_text)) or clean_text.strip().lower() == suggested_email.lower():
                    state.email = suggested_email
                    state.invalid_email_attempts = 0
                    return self.next_step(state)
                if pending_tier == "tier_b" and (
                    clean_text.strip().lower() == typed_email.lower()
                    or (_CONFIRM_TYPED_EMAIL_RE.search(clean_text) and "@" not in clean_text)
                ):
                    state.email = typed_email
                    state.invalid_email_attempts = 0
                    return self.next_step(state)
                # Otherwise fall through so a newly typed email is extracted and validated normally

            # 3e. Stale slot-picker safety when client sends select_slot with date + time_slot
            if selected_date and state.date and selected_date.strip() != state.date:
                picker = build_slot_picker(state.date)
                human_d = format_human_date(state.date)
                return BookingFlowResult(
                    handled=True,
                    reply=f"That slot list was for an earlier date. {pick_time_prompt(human_d)}",
                    pending_confirmation=False,
                    ui_hint="time_choice" if picker else None,
                    slot_picker=picker,
                )

            # 3f. "Change date" at the time step (keeps all other collected fields)
            if not state.pending_confirmation and _CHANGE_DATE_CMD_RE.match(clean_text):
                state.time = None
                state.expected_field = "date"
                opts = get_open_dates_in_window(limit=5, mark_next_available=True)
                if not opts:
                    return BookingFlowResult(
                        handled=True,
                        reply=NO_SLOTS_IN_WINDOW_PROMPT,
                        pending_confirmation=False,
                    )
                return BookingFlowResult(
                    handled=True,
                    reply=CHANGE_DATE_PROMPT,
                    pending_confirmation=False,
                    ui_hint="date_choice",
                    date_options=opts,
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
                    ui_hint="time_choice" if not state.pending_confirmation else None,
                    slot_picker=(avail_res.get("data") or {}).get("slot_picker") if not state.pending_confirmation else None,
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
                return self.next_step(state, time_added=(state.time is not None))

            prev_time = state.time
            err, info, remainder = self._extract_unambiguous_fields(clean_text, state, is_change=is_change)
            if err:
                ui_hint, options, slot_picker = self._ui_hint_for_state(state)
                return BookingFlowResult(
                    handled=True,
                    reply=err,
                    pending_confirmation=False,
                    ui_hint=ui_hint,
                    options=options,
                    slot_picker=slot_picker,
                )

            time_added = (prev_time is None and state.time is not None)
            service_ack = f"Updated service to {state.service}. " if info.get("service_replaced") and state.service else ""

            # If message contained unambiguous fields and no meaningful non-field remainder, advance immediately
            if info.get("extracted_any") and not remainder:
                return self.next_step(state, prefix=service_ack, time_added=time_added)

            # 6. Treat only the remainder (or clean_text if nothing extracted) as the answer for expected_field
            candidate_for_expected = remainder if info.get("extracted_any") else clean_text
            expected = state.expected_field

            if expected == "name":
                name_val, name_err = extract_name(candidate_for_expected)
                if name_val is not None:
                    state.name = name_val
                    return self.next_step(state, prefix=service_ack)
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
                        ui_hint="service_choice",
                        options=list(VALID_SERVICES),
                    )
                return self.next_step(state, prefix=service_ack)

            if expected == "date":
                if state.date is None:
                    return BookingFlowResult(
                        handled=True,
                        reply="Please provide a valid date (for example, 2026-12-25, Dec 25, or tomorrow).",
                        pending_confirmation=False,
                    )
                return self.next_step(state, prefix=service_ack)

            if expected == "time":
                if state.time is None:
                    slots_list = _format_available_slots_12h(DAILY_SLOTS)
                    ui_hint, options, slot_picker = self._ui_hint_for_state(state)
                    return BookingFlowResult(
                        handled=True,
                        reply=(
                            f"Please choose a whole-hour slot between "
                            f"{format_time_12h(BUSINESS_START)} and {format_time_12h(LAST_SLOT_START)} PKT. "
                            f"Valid slots: {slots_list}."
                        ),
                        pending_confirmation=False,
                        ui_hint=ui_hint,
                        options=options,
                        slot_picker=slot_picker,
                    )
                return self.next_step(state, prefix=service_ack, time_added=time_added)

            if expected == "phone":
                if state.phone is None:
                    state.invalid_phone_attempts += 1
                    logger.info(
                        "Booking flow phone validation failed attempts=%d",
                        state.invalid_phone_attempts,
                    )
                    if state.invalid_phone_attempts >= 5:
                        msg = (
                            "You've entered an invalid phone number several times. "
                            "You can say 'start over' to restart or ask to talk to a human."
                        )
                    else:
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
                return self.next_step(state, prefix=service_ack)

            if expected == "email":
                if state.email is None:
                    state.invalid_email_attempts += 1
                    if state.invalid_email_attempts >= 5:
                        email_msg = (
                            "You've entered an invalid email address several times. "
                            "You can say 'start over' to restart or ask to talk to a human."
                        )
                    else:
                        email_msg = "Invalid email address. Please provide a valid email address (for example, name@example.com)."
                    return BookingFlowResult(
                        handled=True,
                        reply=email_msg,
                        pending_confirmation=False,
                    )
                return self.next_step(state, prefix=service_ack)

            # 7. Fallback advance when active without expected_field
            return self.next_step(state, prefix=service_ack)
