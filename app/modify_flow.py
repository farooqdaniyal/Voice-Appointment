"""
Deterministic Reschedule & Cancel Verification Controller

Enforces immediate contact verification against SQLite before advancing to
new date/time selection or confirmation summary, with per-session and
per-reference lockout tracking and zero PII in logs.
"""

from dataclasses import dataclass, field
import re
import threading
import time as _time
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.booking_flow import (
    _CHANGE_DATE_CMD_RE,
    _CONFIRM_NO_RE,
    _CONFIRM_YES_RE,
    _ESCAPE_RE,
    _format_available_slots_12h,
    extract_date,
    extract_email_result,
    extract_time,
)
from app.copy_constants import (
    CHANGE_DATE_PROMPT,
    NO_SLOTS_IN_WINDOW_PROMPT,
    no_slots_left_prompt,
    pick_time_prompt,
)
from app.database import get_appointment_by_ref
from app.security import verification_lockout
from app.tools import (
    BUSINESS_START,
    DAILY_SLOTS,
    GENERIC_MISMATCH_MSG,
    LAST_SLOT_START,
    build_slot_picker,
    cancel_appointment as tool_cancel_appointment,
    check_available_slots as tool_check_available_slots,
    format_slot_range,
    format_time_12h,
    get_open_dates_in_window,
    mask_email,
    mask_phone,
    reschedule_appointment as tool_reschedule_appointment,
    verify_contact,
)
from app.validation import format_human_date, normalize_phone as strict_normalize_phone

_REF_CODE_RE = re.compile(r"\bAPT[\s\-]+([A-Z0-9]{4,})\b", re.IGNORECASE)
_CANCEL_INTENT_RE = re.compile(r"\b(?:cancel|cancle|cancell|cancellation|mansookh)\b", re.IGNORECASE)
_RESCHEDULE_INTENT_RE = re.compile(
    r"\b(?:reschedul\w*|reshedule|reschedual|change\s+(?:my\s+)?(?:appointment|booking)|move\s+(?:my\s+)?(?:appointment|booking)|tabdeel\w*|badal\w*)\b",
    re.IGNORECASE,
)
_CONFIRM_CANCEL_ABORT_RE = re.compile(
    r"^\s*cancel(?:\s+(?:it|this|reschedule|cancellation))?[\s.!]*$",
    re.IGNORECASE,
)
_PHONE_SCAN_RE = re.compile(r"\+?\d[\d\s\-\(\)\.]{4,}\d")
_DIGITS_ONLY_RE = re.compile(r"^\+?\d[\d\s\-\(\)\.]{3,}$")
_MISSING_AT_EMAIL_RE = re.compile(
    r"(?:^|\s)[a-zA-Z0-9_.+-]*(?:gmail|yahoo|hotmail|outlook|icloud|protonmail|live|example)\.(?:com|net|org|pk|io|co)\b"
    r"|\b[a-zA-Z0-9_.+-]+\.(?:com|net|org|pk|io|edu)\b",
    re.IGNORECASE,
)


def _extract_ref_code(text: str) -> Optional[str]:
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    cleaned = cleaned.rstrip(".,!?;:")
    m = _REF_CODE_RE.search(cleaned)
    return f"APT-{m.group(1).upper()}" if m else None


def _extract_contact_candidate(text: str) -> Tuple[Optional[str], str]:
    """
    Extract a valid email or strictly normalized phone from text.
    Returns (valid_contact, issue_kind_or_message).
    """
    raw = (text or "").strip()
    if not raw:
        return None, ""

    email_res, _, email_attempted = extract_email_result(raw, allow_spoken=False)
    if email_attempted and email_res is not None:
        if email_res.ok and email_res.email_normalized:
            return email_res.email_normalized, ""
        if email_res.reason == "typo_tier_a" and email_res.suggested_domain:
            return (
                None,
                f"invalid_email_hint:Invalid email address - did you mean @{email_res.suggested_domain}? Please provide a valid email address.",
            )
        return (
            None,
            "invalid_email_hint:Invalid email address format. Please provide a valid email address (for example, name@example.com).",
        )

    if "@" not in raw and _MISSING_AT_EMAIL_RE.search(raw):
        return None, "missing_at_email"

    scan = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", raw)
    scan = re.sub(r"\b\d{1,2}:\d{2}\b", " ", scan)

    for m in _PHONE_SCAN_RE.finditer(scan):
        norm = strict_normalize_phone(m.group(0))
        if norm is not None:
            return norm, ""

    direct_norm = strict_normalize_phone(scan)
    if direct_norm is not None:
        return direct_norm, ""

    # Check if user entered digits that look like a malformed/incomplete phone
    stripped_digits = re.sub(r"[\s\-\(\)\.]", "", scan)
    if _DIGITS_ONLY_RE.match(stripped_digits) or (
        re.search(r"\d{5,}", re.sub(r"\D", "", scan)) and not _REF_CODE_RE.search(raw)
    ):
        return None, "malformed_phone"

    return None, ""


def _lockout_message(retry_after: int) -> str:
    return (
        "Verification is temporarily locked due to multiple failed attempts. "
        f"Please try again in {retry_after} seconds or contact our team directly."
    )


@dataclass
class ModifyState:
    active: bool = False
    action: Optional[str] = None  # "reschedule" or "cancel"
    reference_code: Optional[str] = None
    verified: bool = False
    verification_failed_active: bool = False
    new_date: Optional[str] = None
    new_time: Optional[str] = None
    pending_confirmation: bool = False
    pending_summary: Optional[str] = None
    last_active: float = field(default_factory=_time.time)


@dataclass
class ModifyFlowResult:
    handled: bool
    reply: Optional[str] = None
    booking_data: Optional[Dict[str, Any]] = None
    canceled_data: Optional[Dict[str, Any]] = None
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    pending_confirmation: bool = False
    verification_failed_active: bool = False
    ui_hint: Optional[str] = None
    slot_picker: Optional[Dict[str, Any]] = None
    date_options: Optional[List[Dict[str, str]]] = None


class ModifyFlowManager:
    """Thread-safe per-session reschedule/cancel verification controller."""

    def __init__(self, ttl_seconds: float = 1800.0):
        self.ttl_seconds = ttl_seconds
        self._manager_lock = threading.Lock()
        self._sessions: Dict[str, Tuple[threading.RLock, ModifyState]] = {}

    def _prune_expired_locked(self, now: float) -> None:
        expired = [
            sid
            for sid, (_, st) in self._sessions.items()
            if now - st.last_active > self.ttl_seconds
        ]
        for sid in expired:
            del self._sessions[sid]

    def _get_entry(self, session_id: str) -> Tuple[threading.RLock, ModifyState]:
        now = _time.time()
        with self._manager_lock:
            self._prune_expired_locked(now)
            if session_id not in self._sessions:
                self._sessions[session_id] = (threading.RLock(), ModifyState(last_active=now))
            lock, state = self._sessions[session_id]
            state.last_active = now
            return lock, state

    def is_active(self, session_id: str) -> bool:
        now = _time.time()
        with self._manager_lock:
            self._prune_expired_locked(now)
            entry = self._sessions.get(session_id)
            if not entry:
                return False
            lock, state = entry
        with lock:
            return state.active

    def is_verification_failed(self, session_id: str) -> bool:
        with self._manager_lock:
            entry = self._sessions.get(session_id)
            if not entry:
                return False
            lock, state = entry
        with lock:
            return bool(state.active and state.verification_failed_active)

    def get_modify_state_dict(self, session_id: str) -> Optional[Dict[str, Any]]:
        """
        Return enumeration-safe booking_state for an active reschedule/cancel flow.
        Before verification passes, returns ONLY mode, step, and reference_code (no PII or DB fields).
        After verification passes, returns masked phone/email and appointment details.
        """
        with self._manager_lock:
            entry = self._sessions.get(session_id)
            if not entry:
                return None
            lock, state = entry
        with lock:
            if not state.active:
                return None
            mode = state.action or "reschedule"
            if not state.verified:
                return {
                    "mode": mode,
                    "step": "verify" if state.reference_code else "reference",
                    "reference_code": state.reference_code,
                    "pending_confirmation": False,
                }

            apt = get_appointment_by_ref(state.reference_code) if state.reference_code else None
            if not apt or apt.get("status") != "booked":
                return {
                    "mode": mode,
                    "step": "verify",
                    "reference_code": state.reference_code,
                    "pending_confirmation": False,
                }

            if state.pending_confirmation:
                step = "confirm"
            elif mode == "reschedule":
                step = "new_datetime"
            else:
                step = "confirm"

            return {
                "mode": mode,
                "step": step,
                "reference_code": state.reference_code,
                "name": apt.get("customer_name"),
                "service": apt.get("service_type"),
                "date": apt.get("date"),
                "time_slot": apt.get("time_slot"),
                "time_display": format_slot_range(apt["time_slot"]) if apt.get("time_slot") else None,
                "new_date": state.new_date,
                "new_time_slot": state.new_time,
                "new_time_display": format_slot_range(state.new_time) if state.new_time else None,
                "phone_masked": mask_phone(apt.get("customer_phone", "")),
                "email_masked": mask_email(apt.get("customer_email", "")),
                "pending_confirmation": bool(state.pending_confirmation),
            }

    def reset_state(self, session_id: str) -> None:
        with self._manager_lock:
            entry = self._sessions.get(session_id)
        if not entry:
            return
        lock, state = entry
        with lock:
            state.active = False
            state.action = None
            state.reference_code = None
            state.verified = False
            state.verification_failed_active = False
            state.new_date = None
            state.new_time = None
            state.pending_confirmation = False
            state.pending_summary = None

    def _build_reschedule_summary(
        self,
        reference_code: str,
        new_date: str,
        new_time_slot: str,
        service_type: Optional[str] = None,
    ) -> str:
        time_disp = format_slot_range(new_time_slot)
        svc_part = f"{service_type} " if service_type else ""
        return (
            f"You are rescheduling {svc_part}appointment {reference_code} to {new_date} at {time_disp}. "
            "Reply yes to confirm or no to cancel."
        )

    def handle_turn(
        self,
        session_id: str,
        user_text: str,
        reschedule_reply_builder: Optional[Callable[[Dict[str, Any]], str]] = None,
        selected_date: Optional[str] = None,
        selected_time: Optional[str] = None,
    ) -> ModifyFlowResult:
        clean_text = (user_text or "").strip()
        if not clean_text:
            return ModifyFlowResult(handled=False)

        lock, state = self._get_entry(session_id)
        with lock:
            # 1. Determine if we should enter ModifyFlow when inactive
            if not state.active:
                is_cancel = bool(_CANCEL_INTENT_RE.search(clean_text))
                is_resched = bool(_RESCHEDULE_INTENT_RE.search(clean_text))
                if not (is_cancel or is_resched):
                    return ModifyFlowResult(handled=False)

                ref = _extract_ref_code(clean_text)
                contact, _ = _extract_contact_candidate(clean_text)

                # Preserve single-turn LLM tool-calling unit tests where both ref and contact
                # arrive in the first message, or where a fake ref without DB row is given on Turn 1.
                if ref is not None:
                    existing = get_appointment_by_ref(ref)
                    if existing is None or contact is not None:
                        return ModifyFlowResult(handled=False)

                state.active = True
                state.action = "cancel" if is_cancel and not is_resched else "reschedule"
                state.reference_code = ref
                state.verified = False
                state.verification_failed_active = False

                if not state.reference_code:
                    return ModifyFlowResult(
                        handled=True,
                        reply="Please share your appointment reference code (for example, APT-XXXXXX).",
                        pending_confirmation=False,
                    )

                return ModifyFlowResult(
                    handled=True,
                    reply="Please share the phone number or email address used for booking so I can verify your appointment.",
                    pending_confirmation=False,
                )

            # 2. Active flow: handle escape words
            if _ESCAPE_RE.search(clean_text):
                self.reset_state(session_id)
                return ModifyFlowResult(
                    handled=True,
                    reply="Request canceled. How else can I help you today?",
                    pending_confirmation=False,
                )

            # Allow changing reference code mid-flow (resets verification state)
            new_ref = _extract_ref_code(clean_text)
            if new_ref and new_ref != state.reference_code:
                state.reference_code = new_ref
                state.verified = False
                state.verification_failed_active = False
                state.new_date = None
                state.new_time = None
                state.pending_confirmation = False
                state.pending_summary = None
                if not state.verified:
                    contact_same_turn, _ = _extract_contact_candidate(clean_text)
                    if contact_same_turn is None:
                        return ModifyFlowResult(
                            handled=True,
                            reply="Please share the phone number or email address used for booking so I can verify your appointment.",
                            pending_confirmation=False,
                        )

            if not state.reference_code:
                return ModifyFlowResult(
                    handled=True,
                    reply="Please share your appointment reference code (for example, APT-XXXXXX).",
                    pending_confirmation=False,
                )

            # 3. Verification step (MUST succeed before showing details or advancing to date/time)
            if not state.verified:
                locked_sess, retry_sess = verification_lockout.is_locked(session_id, None)
                if locked_sess:
                    return ModifyFlowResult(
                        handled=True,
                        reply=_lockout_message(retry_sess),
                        pending_confirmation=False,
                        verification_failed_active=True,
                    )
                locked_ref, retry_ref = verification_lockout.is_ref_locked(state.reference_code)
                if locked_ref:
                    return ModifyFlowResult(
                        handled=True,
                        reply=_lockout_message(retry_ref),
                        pending_confirmation=False,
                        verification_failed_active=True,
                    )

                contact, issue_kind = _extract_contact_candidate(clean_text)
                if issue_kind.startswith("invalid_email_hint:"):
                    hint_msg = issue_kind.split(":", 1)[1]
                    return ModifyFlowResult(
                        handled=True,
                        reply=hint_msg,
                        pending_confirmation=False,
                        verification_failed_active=state.verification_failed_active,
                    )
                if issue_kind == "missing_at_email":
                    return ModifyFlowResult(
                        handled=True,
                        reply=(
                            "It looks like your email address may be missing '@' (for example, name@example.com). "
                            "Please include '@' in your email address or share the phone number used for booking."
                        ),
                        pending_confirmation=False,
                        verification_failed_active=state.verification_failed_active,
                    )
                if issue_kind == "malformed_phone":
                    return ModifyFlowResult(
                        handled=True,
                        reply=(
                            "Please provide a valid phone number (for example, an 11-digit Pakistani number "
                            "like 03XXXXXXXXX or +923XXXXXXXXX) or your email address."
                        ),
                        pending_confirmation=False,
                        verification_failed_active=state.verification_failed_active,
                    )

                if contact is None:
                    return ModifyFlowResult(
                        handled=True,
                        reply="Please share the phone number or email address used for booking so I can verify your appointment.",
                        pending_confirmation=False,
                        verification_failed_active=state.verification_failed_active,
                    )

                apt = get_appointment_by_ref(state.reference_code)
                is_match = bool(
                    apt
                    and apt.get("status") == "booked"
                    and verify_contact(
                        dict(apt),
                        phone=contact if "@" not in contact else None,
                        email=contact if "@" in contact else None,
                    )
                )
                if not is_match:
                    state.verification_failed_active = True
                    verification_lockout.record_failure(session_id, None)
                    verification_lockout.record_ref_failure(state.reference_code, session_id=session_id)
                    return ModifyFlowResult(
                        handled=True,
                        reply=GENERIC_MISMATCH_MSG,
                        pending_confirmation=False,
                        verification_failed_active=True,
                    )

                # Verification succeeded: clear failure state and lockout counters
                state.verified = True
                state.verification_failed_active = False
                state._verified_contact = contact  # type: ignore[attr-defined]
                verification_lockout.reset_session(session_id)
                verification_lockout.reset_ref(state.reference_code)

                if state.action == "cancel":
                    summary = (
                        f"Your appointment {state.reference_code} is verified. "
                        "Reply yes to confirm canceling it or no to keep it."
                    )
                    state.pending_confirmation = True
                    state.pending_summary = summary
                    return ModifyFlowResult(
                        handled=True,
                        reply=summary,
                        pending_confirmation=True,
                        verification_failed_active=False,
                    )

                return ModifyFlowResult(
                    handled=True,
                    reply="Thank you, your appointment is verified. What new date and time would you like?",
                    pending_confirmation=False,
                    verification_failed_active=False,
                )

            # 4. Pending confirmation step
            verified_contact = getattr(state, "_verified_contact", "")
            if state.pending_confirmation and state.pending_summary:
                if _CONFIRM_YES_RE.match(clean_text):
                    if state.action == "cancel":
                        res = tool_cancel_appointment(
                            reference_code=state.reference_code,
                            verification_contact=verified_contact,
                        )
                        if res.get("success"):
                            data = res.get("data") or {}
                            ref = data.get("reference_code", state.reference_code)
                            self.reset_state(session_id)
                            return ModifyFlowResult(
                                handled=True,
                                reply=f"Your appointment (reference {ref}) has been canceled.",
                                canceled_data=data,
                                tool_calls=[{
                                    "name": "cancel_appointment",
                                    "arguments": {
                                        "reference_code": ref,
                                        "verification_contact": verified_contact,
                                        "user_confirmed": True,
                                    },
                                }],
                                pending_confirmation=False,
                            )
                        return ModifyFlowResult(
                            handled=True,
                            reply=str(res.get("message") or GENERIC_MISMATCH_MSG),
                            pending_confirmation=False,
                        )

                    # Reschedule execution
                    res = tool_reschedule_appointment(
                        reference_code=state.reference_code,
                        verification_contact=verified_contact,
                        new_date=state.new_date or "",
                        new_time_slot=state.new_time or "",
                    )
                    if res.get("success"):
                        data = res.get("data") or {}
                        self.reset_state(session_id)
                        if reschedule_reply_builder is not None:
                            reply = reschedule_reply_builder(data)
                        else:
                            reply = str(res.get("message") or "Appointment rescheduled.")
                        return ModifyFlowResult(
                            handled=True,
                            reply=reply,
                            booking_data=data,
                            tool_calls=[{
                                "name": "reschedule_appointment",
                                "arguments": {
                                    "reference_code": data.get("previous_reference_code", ""),
                                    "verification_contact": verified_contact,
                                    "new_date": data.get("date", ""),
                                    "new_time_slot": data.get("time_slot", ""),
                                    "user_confirmed": True,
                                },
                            }],
                            pending_confirmation=False,
                        )

                    msg = str(res.get("message") or "")
                    state.pending_confirmation = False
                    state.pending_summary = None
                    state.new_time = None
                    if ("already booked" in msg.lower() or "slot" in msg.lower()) and state.new_date:
                        picker = build_slot_picker(state.new_date)
                        return ModifyFlowResult(
                            handled=True,
                            reply=f"That slot was just taken! {msg}",
                            pending_confirmation=False,
                            ui_hint="time_choice" if picker else None,
                            slot_picker=picker,
                        )
                    return ModifyFlowResult(handled=True, reply=msg, pending_confirmation=False)

                if _CONFIRM_NO_RE.match(clean_text) or _CONFIRM_CANCEL_ABORT_RE.match(clean_text):
                    self.reset_state(session_id)
                    return ModifyFlowResult(
                        handled=True,
                        reply="Okay, your existing appointment remains unchanged.",
                        pending_confirmation=False,
                    )

                return ModifyFlowResult(
                    handled=True,
                    reply="Reply yes to confirm or no to cancel.",
                    pending_confirmation=True,
                )

            # 5. Verified reschedule: collect new_date and new_time
            if selected_date and state.new_date and selected_date.strip() != state.new_date:
                picker = build_slot_picker(state.new_date)
                human_d = format_human_date(state.new_date)
                return ModifyFlowResult(
                    handled=True,
                    reply=f"That slot list was for an earlier date. {pick_time_prompt(human_d)}",
                    pending_confirmation=False,
                    ui_hint="time_choice" if picker else None,
                    slot_picker=picker,
                )

            if _CHANGE_DATE_CMD_RE.match(clean_text):
                state.new_date = None
                state.new_time = None
                opts = get_open_dates_in_window(limit=5, mark_next_available=True)
                if not opts:
                    return ModifyFlowResult(
                        handled=True,
                        reply=NO_SLOTS_IN_WINDOW_PROMPT,
                        pending_confirmation=False,
                    )
                return ModifyFlowResult(
                    handled=True,
                    reply=CHANGE_DATE_PROMPT,
                    pending_confirmation=False,
                    ui_hint="date_choice",
                    date_options=opts,
                )

            had_date_before = bool(state.new_date)
            iso_date, date_err, _ = extract_date(clean_text)
            if date_err:
                picker = build_slot_picker(state.new_date) if state.new_date else None
                return ModifyFlowResult(
                    handled=True,
                    reply=date_err,
                    pending_confirmation=False,
                    ui_hint="time_choice" if picker else None,
                    slot_picker=picker,
                )
            if iso_date:
                if state.new_date != iso_date:
                    state.new_time = None
                state.new_date = iso_date

            hh_mm, time_err, time_att = extract_time(clean_text, allow_bare_hour=bool(state.new_date and not state.new_time))
            if time_err:
                picker = build_slot_picker(state.new_date) if state.new_date else None
                return ModifyFlowResult(
                    handled=True,
                    reply=time_err,
                    pending_confirmation=False,
                    ui_hint="time_choice" if picker else None,
                    slot_picker=picker,
                )
            if hh_mm:
                state.new_time = hh_mm

            if not state.new_date and not state.new_time:
                return ModifyFlowResult(
                    handled=True,
                    reply="What new date and time would you like?",
                    pending_confirmation=False,
                )
            if not state.new_date:
                return ModifyFlowResult(
                    handled=True,
                    reply="What new date would you like?",
                    pending_confirmation=False,
                )
            if not state.new_time:
                picker = build_slot_picker(state.new_date)
                if picker is not None and not any(s.get("available") for s in picker.get("slots", [])):
                    human_d = format_human_date(state.new_date)
                    state.new_date = None
                    opts = get_open_dates_in_window(limit=5, mark_next_available=True)
                    if not opts:
                        return ModifyFlowResult(
                            handled=True,
                            reply=NO_SLOTS_IN_WINDOW_PROMPT,
                            pending_confirmation=False,
                        )
                    return ModifyFlowResult(
                        handled=True,
                        reply=no_slots_left_prompt(human_d),
                        pending_confirmation=False,
                        ui_hint="date_choice",
                        date_options=opts,
                    )
                if had_date_before and not iso_date and not time_att:
                    slots_list = _format_available_slots_12h(DAILY_SLOTS)
                    return ModifyFlowResult(
                        handled=True,
                        reply=(
                            f"Please choose a whole-hour slot between {format_time_12h(BUSINESS_START)} "
                            f"and {format_time_12h(LAST_SLOT_START)} PKT. Valid slots: {slots_list}."
                        ),
                        pending_confirmation=False,
                        ui_hint="time_choice" if picker else None,
                        slot_picker=picker,
                    )
                return ModifyFlowResult(
                    handled=True,
                    reply=pick_time_prompt(format_human_date(state.new_date)),
                    pending_confirmation=False,
                    ui_hint="time_choice" if picker else None,
                    slot_picker=picker,
                )

            avail_res = tool_check_available_slots(state.new_date)
            if not avail_res.get("success"):
                state.new_date = None
                state.new_time = None
                return ModifyFlowResult(
                    handled=True,
                    reply=str(avail_res.get("message") or "Please choose a valid future date."),
                    pending_confirmation=False,
                )
            available = (avail_res.get("data") or {}).get("available_slots") or []
            if state.new_time not in available:
                chosen_12h = format_slot_range(state.new_time)
                state.new_time = None
                if not available:
                    failed_d = state.new_date
                    state.new_date = None
                    return ModifyFlowResult(
                        handled=True,
                        reply=f"Sorry, no slots are available on {failed_d}. Please choose another date.",
                        pending_confirmation=False,
                    )
                avail_str = ", ".join(format_slot_range(s) for s in available)
                picker = (avail_res.get("data") or {}).get("slot_picker")
                return ModifyFlowResult(
                    handled=True,
                    reply=f"That slot was just taken ({chosen_12h} on {state.new_date} is not available). Available times on {state.new_date}: {avail_str}. Which time would you like?",
                    pending_confirmation=False,
                    ui_hint="time_choice" if picker else None,
                    slot_picker=picker,
                )

            apt = get_appointment_by_ref(state.reference_code)
            summary = self._build_reschedule_summary(
                state.reference_code,
                state.new_date,
                state.new_time,
                service_type=apt.get("service_type") if apt else None,
            )
            state.pending_confirmation = True
            state.pending_summary = summary
            return ModifyFlowResult(
                handled=True,
                reply=summary,
                pending_confirmation=True,
            )
