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


TIER_A_EMAIL_TYPO_DOMAINS: Dict[str, str] = {
    # Gmail
    "gmail.om": "gmail.com",
    "gmail.con": "gmail.com",
    "gmail.co": "gmail.com",
    "gmail.cm": "gmail.com",
    "gmail.comm": "gmail.com",
    "gmail.cim": "gmail.com",
    "gmail.vom": "gmail.com",
    "gmail.xom": "gmail.com",
    "gamil.com": "gmail.com",
    "gmial.com": "gmail.com",
    "gmai.com": "gmail.com",
    "gmaill.com": "gmail.com",
    "gnail.com": "gmail.com",
    "gmal.com": "gmail.com",
    "gmail.coml": "gmail.com",
    # Yahoo
    "yahoo.om": "yahoo.com",
    "yahoo.con": "yahoo.com",
    "yahoo.co": "yahoo.com",
    "yaho.com": "yahoo.com",
    "yahooo.com": "yahoo.com",
    "yahho.com": "yahoo.com",
    # Hotmail
    "hotmail.om": "hotmail.com",
    "hotmail.con": "hotmail.com",
    "hotmial.com": "hotmail.com",
    "hotmal.com": "hotmail.com",
    "homail.com": "hotmail.com",
    # Outlook
    "outlook.om": "outlook.com",
    "outlook.con": "outlook.com",
    "outlok.com": "outlook.com",
    "outllook.com": "outlook.com",
    "outook.com": "outlook.com",
    # iCloud
    "icloud.om": "icloud.com",
    "icloud.con": "icloud.com",
    "iclould.com": "icloud.com",
}

EMAIL_TYPO_DOMAINS = TIER_A_EMAIL_TYPO_DOMAINS

TIER_B_PROVIDER_DOMAINS: Tuple[str, ...] = (
    "gmail.com",
    "yahoo.com",
    "hotmail.com",
    "outlook.com",
    "icloud.com",
)

_EMAIL_LOCAL_RE = re.compile(r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+$")
_DOMAIN_LABEL_RE = re.compile(r"^[a-z0-9-]+$")


@dataclass(frozen=True)
class EmailValidationResult:
    ok: bool
    email_normalized: Optional[str]
    reason: Optional[str]
    suggestion: Optional[str] = None
    suggested_domain: Optional[str] = None


def _domain_edit_distance(a: str, b: str) -> int:
    """Compute Damerau-Levenshtein distance between two domain strings."""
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


def validate_email(raw: str) -> EmailValidationResult:
    """
    Validate and normalize an email address without network/DNS lookups.
    - Strips surrounding whitespace and punctuation/angle brackets; lowercases domain only.
    - Enforces structural rules (single '@', local 1-64, total <= 254, no spaces/'..'/edge dots,
      valid domain labels 1-63, TLD letters-only >= 2).
    - Tier A: rejects exact known provider typos with suggestion.
    - Tier B: flags edit-distance <= 1 near-misses to major providers as ask-once suggestions.
    """
    if not raw or not isinstance(raw, str):
        return EmailValidationResult(ok=False, email_normalized=None, reason="empty")

    clean = raw.strip().strip("<>\"'()[]{}").rstrip(".,;:!?")
    if not clean:
        return EmailValidationResult(ok=False, email_normalized=None, reason="empty")

    if any(ch.isspace() for ch in clean) or len(clean) > 254 or clean.count("@") != 1:
        return EmailValidationResult(ok=False, email_normalized=None, reason="invalid_format")

    local, domain = clean.split("@", 1)
    if not (1 <= len(local) <= 64):
        return EmailValidationResult(ok=False, email_normalized=None, reason="invalid_format")
    if local.startswith(".") or local.endswith(".") or ".." in local:
        return EmailValidationResult(ok=False, email_normalized=None, reason="invalid_format")
    if not _EMAIL_LOCAL_RE.match(local):
        return EmailValidationResult(ok=False, email_normalized=None, reason="invalid_format")

    domain_low = domain.lower()
    if (
        not domain_low
        or len(domain_low) > 253
        or domain_low.startswith(".")
        or domain_low.endswith(".")
        or ".." in domain_low
    ):
        return EmailValidationResult(ok=False, email_normalized=None, reason="invalid_format")

    labels = domain_low.split(".")
    if len(labels) < 2:
        return EmailValidationResult(ok=False, email_normalized=None, reason="invalid_format")
    for lbl in labels:
        if not (1 <= len(lbl) <= 63) or lbl.startswith("-") or lbl.endswith("-") or not _DOMAIN_LABEL_RE.match(lbl):
            return EmailValidationResult(ok=False, email_normalized=None, reason="invalid_format")

    tld = labels[-1]
    if len(tld) < 2 or not (tld.isascii() and tld.isalpha()):
        return EmailValidationResult(ok=False, email_normalized=None, reason="invalid_format")

    normalized = f"{local}@{domain_low}"

    # Tier A: exact full-domain provider typo -> reject with suggestion
    tier_a_domain = TIER_A_EMAIL_TYPO_DOMAINS.get(domain_low)
    if tier_a_domain:
        return EmailValidationResult(
            ok=False,
            email_normalized=normalized,
            reason="typo_tier_a",
            suggestion=f"{local}@{tier_a_domain}",
            suggested_domain=tier_a_domain,
        )

    # Tier B: near-miss (edit distance <= 1) to major provider domain -> ask-once
    if domain_low not in TIER_B_PROVIDER_DOMAINS:
        for provider in TIER_B_PROVIDER_DOMAINS:
            if abs(len(domain_low) - len(provider)) <= 1 and _domain_edit_distance(domain_low, provider) <= 1:
                return EmailValidationResult(
                    ok=True,
                    email_normalized=normalized,
                    reason="typo_tier_b",
                    suggestion=f"{local}@{provider}",
                    suggested_domain=provider,
                )

    return EmailValidationResult(ok=True, email_normalized=normalized, reason=None)


def suggest_email_typo(email: str) -> Optional[str]:
    """Return suggested corrected email if domain is a Tier A/B typo, else None."""
    return validate_email(email).suggestion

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


def format_human_date(iso_date: str) -> str:
    """Format YYYY-MM-DD as 'Fri, 1 Jan 2027' (cross-platform, no leading zero on day)."""
    try:
        dt = datetime.strptime(str(iso_date).strip(), "%Y-%m-%d").date()
        return f"{dt.strftime('%a')}, {dt.day} {dt.strftime('%b')} {dt.year}"
    except Exception:
        return str(iso_date or "")


def format_date_option_label(iso_date: str, today: Optional[date] = None, is_first_non_adjacent: bool = False) -> str:
    """Format a quick-pick date option label ('Today, Thu 31 Dec', 'Tomorrow, Fri 1 Jan', 'Sun 3 Jan')."""
    try:
        d = datetime.strptime(str(iso_date).strip(), "%Y-%m-%d").date()
    except Exception:
        return str(iso_date or "")
    ref_today = today or today_pkt()
    if d == ref_today:
        return f"Today, {d.strftime('%a')} {d.day} {d.strftime('%b')}"
    if d == ref_today + timedelta(days=1):
        return f"Tomorrow, {d.strftime('%a')} {d.day} {d.strftime('%b')}"
    if is_first_non_adjacent:
        return f"Next available, {d.strftime('%a')} {d.day} {d.strftime('%b')}"
    return f"{d.strftime('%a')} {d.day} {d.strftime('%b')}"
