"""
Shared Pure Input Validators

Pure validation and normalization helpers with zero I/O and no imports
from app.notifications or app.tools.
"""

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

try:
    from zoneinfo import ZoneInfo
    PKT_ZONE = ZoneInfo("Asia/Karachi")
except Exception:
    PKT_ZONE = timezone(timedelta(hours=5), name="PKT")

# Single source of truth for supported services across DB, tools, booking_flow, /chat, and UI
SERVICES: Tuple[str, ...] = (
    "Custom AI Solutions",
    "RAG Systems",
    "Agentic Workflows",
    "Full-Stack Web Dev",
    "Workflow Automation",
)

SERVICE_DESCRIPTIONS: Dict[str, str] = {
    "Custom AI Solutions": "Tailored machine learning models and AI systems built for your business workflows.",
    "RAG Systems": "Retrieval-augmented generation pipelines grounded in your private documents and knowledge base.",
    "Agentic Workflows": "Autonomous multi-step AI agents that plan, use tools, and complete complex tasks safely.",
    "Full-Stack Web Dev": "Production web applications, APIs, and responsive user interfaces engineered end-to-end.",
    "Workflow Automation": "Automated integrations connecting your CRM, notifications, and internal tools.",
}

# Single source of truth for business hours, slot duration, and advance booking window (PKT)
SLOT_MINUTES = 60
BUSINESS_START = "11:00"
LAST_SLOT_START = "20:00"
BUSINESS_END = "21:00"
BOOKING_WINDOW_DAYS = 40

DAILY_SLOTS: List[str] = [
    f"{hour:02d}:00"
    for hour in range(
        int(BUSINESS_START.split(":")[0]),
        int(LAST_SLOT_START.split(":")[0]) + 1,
    )
]


def now_pkt() -> datetime:
    """Return the current datetime localized to Asia/Karachi (PKT)."""
    return datetime.now(PKT_ZONE)


def today_pkt() -> date:
    """Return today's calendar date in Asia/Karachi (PKT)."""
    return now_pkt().date()


def max_booking_date(reference_today: Optional[date] = None) -> date:
    """Return the maximum bookable date (inclusive): today_pkt() + BOOKING_WINDOW_DAYS."""
    base = reference_today if reference_today is not None else today_pkt()
    return base + timedelta(days=BOOKING_WINDOW_DAYS)


@dataclass(frozen=True)
class DateValidationResult:
    """Structured result from validate_booking_date."""

    status: str  # "ok" | "past" | "too_far"
    max_date: str
    message: Optional[str] = None


def validate_booking_date(
    d: date, reference_today: Optional[date] = None
) -> DateValidationResult:
    """Validate that date d falls within [today_pkt(), max_booking_date()] inclusive."""
    base = reference_today if reference_today is not None else today_pkt()
    max_d = max_booking_date(reference_today=base)
    max_iso = max_d.isoformat()

    if d < base:
        return DateValidationResult(
            status="past",
            max_date=max_iso,
            message="That date has already passed. Please choose today or a future date.",
        )
    if d > max_d:
        return DateValidationResult(
            status="too_far",
            max_date=max_iso,
            message=(
                f"Appointments can only be booked up to {BOOKING_WINDOW_DAYS} days in advance, "
                f"until {max_iso}. Please choose an earlier date."
            ),
        )
    return DateValidationResult(status="ok", max_date=max_iso)


EMAIL_TYPO_DOMAINS: Dict[str, str] = {
    "gnail.com": "gmail.com",
    "gmial.com": "gmail.com",
    "gamil.com": "gmail.com",
    "gmal.com": "gmail.com",
    "gmai.com": "gmail.com",
    "gmail.co": "gmail.com",
    "gmail.con": "gmail.com",
    "yaho.com": "yahoo.com",
    "yahooo.com": "yahoo.com",
    "outlok.com": "outlook.com",
    "outllook.com": "outlook.com",
    "hotmial.com": "hotmail.com",
    "hotmal.com": "hotmail.com",
}


def suggest_email_typo(email: str) -> Optional[str]:
    """Return suggested corrected email if domain is a common typo, else None."""
    clean = (email or "").strip().lower()
    if "@" not in clean:
        return None
    local, domain = clean.rsplit("@", 1)
    corrected = EMAIL_TYPO_DOMAINS.get(domain)
    if not corrected:
        return None
    return f"{local}@{corrected}"

_E164_RE = re.compile(r"^\+[1-9]\d{7,14}$")


def normalize_phone(raw: str) -> Optional[str]:
    """
    Normalize and strictly validate a phone number.

    Rules:
    - Strip spaces, dashes, dots, and parentheses.
    - Pakistani mobile numbers in forms 03XXXXXXXXX (11 digits), 923XXXXXXXXX,
      00923XXXXXXXXX, and +923XXXXXXXXX normalize to +923XXXXXXXXX.
    - Any other number must start with '+' and be valid E.164
      (8 to 15 digits, first digit after '+' not 0).
    - Everything else returns None.
    """
    if not raw or not isinstance(raw, str):
        return None
    compact = re.sub(r"[\s\-\(\)\.]+", "", raw.strip())
    if not compact:
        return None

    # Pakistani mobile forms -> +923XXXXXXXXX
    if re.fullmatch(r"03\d{9}", compact):
        return f"+92{compact[1:]}"
    if re.fullmatch(r"923\d{9}", compact):
        return f"+{compact}"
    if re.fullmatch(r"00923\d{9}", compact):
        return f"+{compact[2:]}"
    if re.fullmatch(r"\+923\d{9}", compact):
        return compact

    # International E.164 (+ followed by 8-15 digits, first digit 1-9)
    if _E164_RE.fullmatch(compact) and not compact.startswith("+92"):
        return compact

    return None


_NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
}
_NUM_WORD_PAT = "|".join(_NUMBER_WORDS.keys())

_TIME_AMPM_RE = re.compile(
    rf"(?<![a-zA-Z0-9])(\d{{1,2}}|{_NUM_WORD_PAT})(?::(\d{{2}}))?\s*(a\.?\s*m\.?|p\.?\s*m\.?)(?!\w)",
    re.IGNORECASE,
)
_TIME_BAJE_RE = re.compile(
    rf"(?<![a-zA-Z0-9])(\d{{1,2}}|{_NUM_WORD_PAT})\s*baje\b",
    re.IGNORECASE,
)
_TIME_24H_RE = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)")
_BARE_HOUR_RE = re.compile(rf"^\s*(\d+|{_NUM_WORD_PAT})\s*$", re.IGNORECASE)


def _parse_hour_token(token: str) -> Optional[int]:
    low = token.strip().lower()
    if low in _NUMBER_WORDS:
        return _NUMBER_WORDS[low]
    if low.isdigit():
        return int(low)
    return None


@dataclass(frozen=True)
class TimeParseResult:
    """Structured result from parse_time."""

    status: str  # "ok" | "out_of_hours" | "not_whole_hour" | "invalid" | "ambiguous_multiple"
    time: Optional[str] = None
    times: Tuple[str, ...] = ()
    minute: Optional[int] = None
    attempted: bool = False


def parse_time(text: str, allow_bare_hour: bool = False) -> TimeParseResult:
    """
    Shared time parser for booking and reschedule flows.
    Uses DAILY_SLOTS (11:00–20:00 PKT, whole hours only).
    """
    raw = (text or "").strip()
    if not raw:
        return TimeParseResult(status="invalid", attempted=False)

    # Collect non-overlapping explicit time matches in text order
    candidates: List[Tuple[int, int, str, int, int, Optional[str]]] = []
    occupied: List[Tuple[int, int]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in occupied)

    for m in _TIME_AMPM_RE.finditer(raw):
        s, e = m.span()
        h = _parse_hour_token(m.group(1))
        minute = int(m.group(2) or 0)
        ampm_raw = re.sub(r"[^a-z]", "", m.group(3).lower())
        if h is not None:
            candidates.append((s, e, "ampm", h, minute, ampm_raw))
            occupied.append((s, e))

    for m in _TIME_BAJE_RE.finditer(raw):
        s, e = m.span()
        if _overlaps(s, e):
            continue
        h = _parse_hour_token(m.group(1))
        if h is not None:
            candidates.append((s, e, "baje", h, 0, None))
            occupied.append((s, e))

    for m in _TIME_24H_RE.finditer(raw):
        s, e = m.span()
        if _overlaps(s, e):
            continue
        h = int(m.group(1))
        minute = int(m.group(2))
        candidates.append((s, e, "24h", h, minute, None))
        occupied.append((s, e))

    if not candidates and allow_bare_hour:
        m_bare = _BARE_HOUR_RE.match(raw)
        if m_bare:
            h = _parse_hour_token(m_bare.group(1))
            if h is not None:
                candidates.append((0, len(raw), "bare", h, 0, None))

    if not candidates:
        return TimeParseResult(status="invalid", attempted=False)

    candidates.sort(key=lambda item: item[0])

    evaluated: List[TimeParseResult] = []
    for _, _, kind, h, minute, ampm in candidates:
        if kind == "ampm":
            if not (1 <= h <= 12 and 0 <= minute <= 59):
                evaluated.append(TimeParseResult(status="invalid", minute=minute, attempted=True))
                continue
            hour = (0 if h == 12 else h) if ampm == "am" else (12 if h == 12 else h + 12)
        elif kind == "24h":
            if not (0 <= h <= 23 and 0 <= minute <= 59):
                evaluated.append(TimeParseResult(status="invalid", minute=minute, attempted=True))
                continue
            hour = h + 12 if 1 <= h <= 8 else h
        else:
            # bare or baje: 1-8 -> PM (13:00-20:00); 11-20 -> as-is; 0, 9, 10, 21+ -> out_of_hours
            hour = h + 12 if 1 <= h <= 8 else h

        if minute != 0:
            evaluated.append(TimeParseResult(status="not_whole_hour", minute=minute, attempted=True))
            continue

        slot_24 = f"{hour:02d}:00"
        if slot_24 not in DAILY_SLOTS:
            evaluated.append(TimeParseResult(status="out_of_hours", time=slot_24, attempted=True))
            continue

        evaluated.append(TimeParseResult(status="ok", time=slot_24, attempted=True))

    if len(evaluated) > 1:
        distinct_times: List[str] = []
        for idx, res in enumerate(evaluated):
            label = res.time or raw[candidates[idx][0]:candidates[idx][1]]
            if label not in distinct_times:
                distinct_times.append(label)
        if len(distinct_times) > 1:
            return TimeParseResult(
                status="ambiguous_multiple",
                times=tuple(distinct_times),
                attempted=True,
            )

    return evaluated[0]
