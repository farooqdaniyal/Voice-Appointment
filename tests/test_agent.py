"""
Unit Tests for AI Agent Brain (app/agent.py).
Tests:
1. Full booking flow: agent asks for details, calls book_appointment with user_confirmed=true,
   creating a 'booked' row in SQLite.
2. Confirmation gate blocks book_appointment when user_confirmed=false (or omitted):
   NO row created in DB, tool response instructs asking for confirmation.
3. cancel_appointment with wrong verification returns the generic mismatch message.
4. escalate_to_human sets escalated=1 and records escalation_reason in call_logs.
5. Loop stops after 5 iterations, returns safe fallback, and marks escalated.
6. Groq error on first attempt succeeds on retry; two consecutive failures return fallback.
7. Session isolation: two different session_ids never see each other's messages.
8. Stored call_logs.transcript masks phone numbers and emails rather than storing raw values.
"""

import json
from datetime import datetime, date, timedelta
from pathlib import Path
import re
from typing import Any, List, Optional
import pytest

from app.agent import (
    Agent,
    UNVERIFIED_ESCALATION_REPLY,
    _deduplicate_reply,
    _strip_reasoning_leak,
    _user_cannot_verify,
    mask_pii_in_text,
    run_agent,
)
from app.database import get_db, init_db


# ==============================================================================
# Fake Groq Client Implementation
# ==============================================================================
class FakeToolCallFunction:
    def __init__(self, name: str, arguments: str):
        self.name = name
        self.arguments = arguments


class FakeToolCall:
    def __init__(self, call_id: str, name: str, arguments: str):
        self.id = call_id
        self.type = "function"
        self.function = FakeToolCallFunction(name, arguments)


class FakeMessage:
    def __init__(self, content: Optional[str] = None, tool_calls: Optional[List[Any]] = None):
        self.content = content
        self.tool_calls = tool_calls or []
        self.role = "assistant"


class FakeChoice:
    def __init__(self, message: FakeMessage):
        self.message = message


class FakeCompletionResponse:
    def __init__(self, content: Optional[str] = None, tool_calls: Optional[List[Any]] = None):
        self.choices = [FakeChoice(FakeMessage(content=content, tool_calls=tool_calls))]


class FakeGroqClient:
    """Mock Groq client allowing deterministic, zero-network LLM testing."""

    def __init__(self, responses: Optional[List[Any]] = None):
        self.responses = list(responses) if responses else []
        self.recorded_calls: List[dict] = []
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        self.recorded_calls.append(kwargs)
        if not self.responses:
            return FakeCompletionResponse(content="Default mocked reply.")
        resp = self.responses.pop(0)
        if isinstance(resp, Exception):
            raise resp
        return resp


@pytest.fixture
def temp_db(tmp_path: Path, monkeypatch):
    """Provides isolated temporary database and monkeypatches DB_PATH and provider env defaults."""
    db_file = tmp_path / "test_isolated_agent.db"
    init_db(db_file)
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.delenv("GROQ_FALLBACK_MODEL", raising=False)
    return str(db_file)


# ==============================================================================
# 1. Full Booking Flow with user_confirmed=true
# ==============================================================================
def test_full_booking_flow_with_confirmation(temp_db):
    """
    Agent executes book_appointment when user_confirmed=true,
    creating a 'booked' row in SQLite.
    """
    future_date = (datetime.now() + timedelta(days=5)).strftime("%Y-%m-%d")
    book_args = {
        "customer_name": "Alice Smith",
        "customer_phone": "03001234567",
        "customer_email": "alice@example.com",
        "service_type": "RAG Systems",
        "date": future_date,
        "time_slot": "11:00",
        "user_confirmed": True,
    }

    # Step 1: Model calls tool with user_confirmed=True
    # Step 2: Model gives final confirmation message
    responses = [
        FakeCompletionResponse(
            tool_calls=[FakeToolCall("call_1", "book_appointment", json.dumps(book_args))]
        ),
        FakeCompletionResponse(
            content=f"Your appointment for RAG Systems on {future_date} at 11:00 has been booked."
        ),
    ]

    client = FakeGroqClient(responses)
    agent = Agent(client=client)

    result = agent.handle_message(
        session_id="session-booking-01",
        user_text="Yes, please confirm the booking for Alice (03001234567, alice@example.com).",
    )

    assert result["escalated"] is False
    assert "Your appointment for RAG Systems" in result["reply"]
    assert len(result["tool_calls"]) == 1
    assert result["tool_calls"][0]["name"] == "book_appointment"

    # Verify SQLite row was created
    with get_db(db_path=temp_db) as conn:
        row = conn.execute(
            """
            SELECT * FROM appointments 
            WHERE date = ? AND time_slot = '11:00' AND status = 'booked'
            """,
            (future_date,),
        ).fetchone()
        assert row is not None
        assert row["customer_name"] == "Alice Smith"
        assert row["service_type"] == "RAG Systems"


# ==============================================================================
# 2. Confirmation Gate Blocks book_appointment when user_confirmed=false
# ==============================================================================
def test_confirmation_gate_blocks_booking_without_confirmation(temp_db):
    """
    Confirmation gate blocks book_appointment when user_confirmed=false:
    NO row is created in DB and tool response instructs asking for confirmation.
    """
    unconfirmed_args = {
        "customer_name": "Bob Jones",
        "customer_phone": "03009876543",
        "customer_email": "bob@example.com",
        "service_type": "Custom AI Solutions",
        "date": "2026-12-12",
        "time_slot": "14:00",
        "user_confirmed": False,  # Missing / false
    }

    responses = [
        FakeCompletionResponse(
            tool_calls=[FakeToolCall("call_unconf", "book_appointment", json.dumps(unconfirmed_args))]
        ),
        FakeCompletionResponse(
            content="I have your details for Custom AI Solutions on 2026-12-12 at 14:00. Would you like me to book this?"
        ),
    ]

    client = FakeGroqClient(responses)
    agent = Agent(client=client)

    result = agent.handle_message(
        session_id="session-booking-gate",
        user_text="Yes, please proceed with Bob on 2026-12-12 at 14:00",
    )

    assert result["escalated"] is False
    # Check that tool was passed to model informing it to ask for confirmation
    second_call_messages = client.recorded_calls[1]["messages"]
    tool_resp = next(m for m in second_call_messages if m.get("role") == "tool")
    tool_content = json.loads(tool_resp["content"])
    assert tool_content["success"] is False
    assert "Ask the user to confirm explicitly first" in tool_content["message"]

    # Crucial: NO row created in DB
    with get_db(db_path=temp_db) as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM appointments WHERE date = '2026-12-12' AND time_slot = '14:00'"
        ).fetchone()[0]
        assert count == 0


# ==============================================================================
# 3. cancel_appointment with Wrong Verification Returns Generic Mismatch
# ==============================================================================
def test_cancel_appointment_wrong_verification_returns_generic_mismatch(temp_db):
    """
    When verification fails during cancellation, the generic mismatch message is returned.
    """
    # Create booking directly first
    with get_db(db_path=temp_db, write=True) as conn:
        conn.execute(
            """
            INSERT INTO appointments (
                reference_code, customer_name, customer_phone, customer_email,
                service_type, date, time_slot, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'booked', ?)
            """,
            ("APT-CANC01", "David Clark", "03001112233", "david@example.com", "Workflow Automation", "2026-12-14", "15:00", "2026-11-19T10:00:00Z"),
        )

    # User attempts cancellation with wrong contact
    cancel_args = {
        "reference_code": "APT-CANC01",
        "verification_contact": "wrong@email.com",
        "user_confirmed": True,
    }

    responses = [
        FakeCompletionResponse(
            tool_calls=[FakeToolCall("call_cancel", "cancel_appointment", json.dumps(cancel_args))]
        ),
        FakeCompletionResponse(
            content="The details provided do not match our records."
        ),
    ]

    client = FakeGroqClient(responses)
    agent = Agent(client=client)

    result = agent.handle_message(
        session_id="session-cancel-wrong",
        user_text="Please cancel my appointment APT-CANC01, my email is wrong@email.com.",
    )

    # Check tool response given to LLM
    second_call_messages = client.recorded_calls[1]["messages"]
    tool_resp = next(m for m in second_call_messages if m.get("role") == "tool")
    tool_content = json.loads(tool_resp["content"])
    assert tool_content["success"] is False
    assert tool_content["message"] == "The details provided do not match our records"

    # Appointment in DB remains 'booked'
    with get_db(db_path=temp_db) as conn:
        status = conn.execute(
            "SELECT status FROM appointments WHERE reference_code = 'APT-CANC01'"
        ).fetchone()["status"]
        assert status == "booked"


# ==============================================================================
# 4. escalate_to_human Sets escalated=1 and Records escalation_reason in call_logs
# ==============================================================================
def test_escalate_to_human_records_in_call_logs(temp_db):
    """
    escalate_to_human tool call sets escalated=1 and persists escalation_reason in call_logs.
    """
    esc_args = {"reason": "Customer requested technical quotation and discount"}

    responses = [
        FakeCompletionResponse(
            tool_calls=[FakeToolCall("call_esc", "escalate_to_human", json.dumps(esc_args))]
        ),
        FakeCompletionResponse(
            content="I have informed our engineering team. A human specialist will contact you shortly."
        ),
    ]

    client = FakeGroqClient(responses)
    agent = Agent(client=client)

    session_id = "session-escalate-01"
    result = agent.handle_message(
        session_id=session_id,
        user_text="Can I get a discount for a large enterprise project? Please connect me to a human.",
    )

    assert result["escalated"] is True
    assert "human specialist will contact you" in result["reply"]

    # Verify record in call_logs
    with get_db(db_path=temp_db) as conn:
        log_row = conn.execute(
            "SELECT * FROM call_logs WHERE session_id = ?", (session_id,)
        ).fetchone()
        assert log_row is not None
        assert log_row["escalated"] == 1
        assert "technical quotation and discount" in log_row["escalation_reason"]


# ==============================================================================
# 5. Tool Loop Cap: Stops After 5 Iterations & Returns Safe Fallback
# ==============================================================================
def test_loop_stops_after_5_iterations_and_escalates(temp_db):
    """
    If the LLM loops calling tools more than 5 times, execution stops,
    returns safe fallback, and marks the turn as escalated.
    """
    # 6 consecutive tool calls (exceeding limit of 5)
    loop_call = FakeCompletionResponse(
        tool_calls=[FakeToolCall("call_loop", "check_available_slots", json.dumps({"date": "2026-12-20"}))]
    )
    responses = [loop_call] * 6

    client = FakeGroqClient(responses)
    agent = Agent(client=client)

    result = agent.handle_message(
        session_id="session-loop-test",
        user_text="Check slots repeatedly",
    )

    # Exactly 5 calls should be made before breaking
    assert len(client.recorded_calls) == 5
    assert result["escalated"] is True
    assert "having trouble completing this request right now" in result["reply"]


# ==============================================================================
# 6. Groq Error Retry & Double-Failure Fallback
# ==============================================================================
def test_groq_error_retry_success(temp_db):
    """Groq error on first attempt succeeds on immediate retry."""
    responses = [
        RuntimeError("Transient network failure / rate limit"),
        FakeCompletionResponse(content="Recovered after temporary error!"),
    ]

    client = FakeGroqClient(responses)
    agent = Agent(client=client)

    result = agent.handle_message(
        session_id="session-retry-ok",
        user_text="Hello agent",
    )

    assert len(client.recorded_calls) == 2
    assert result["escalated"] is False
    assert result["reply"] == "Recovered after temporary error!"


def test_groq_double_failure_returns_fallback_and_escalates(temp_db, monkeypatch):
    """Exhausting all retries across Tier 1 and Tier 2 (6 total attempts) returns friendly fallback and marks escalated."""
    monkeypatch.setattr("app.agent.time.sleep", lambda *_: None)
    responses = [RuntimeError(f"Failure {i}") for i in range(6)]

    client = FakeGroqClient(responses)
    agent = Agent(client=client)

    result = agent.handle_message(
        session_id="session-retry-fail",
        user_text="Hello agent",
    )

    assert len(client.recorded_calls) == 6
    assert result["escalated"] is True
    assert result["reply"] == "I'm having trouble right now, our team will contact you"


# ==============================================================================
# 7. Session Isolation
# ==============================================================================
def test_session_isolation_between_different_session_ids(temp_db):
    """Two different session_ids never see or share each other's messages."""
    client = FakeGroqClient([
        FakeCompletionResponse(content="Acknowledged session A."),
        FakeCompletionResponse(content="Acknowledged session B."),
    ])
    agent = Agent(client=client)

    # Turn in Session A with secret token
    agent.handle_message(
        session_id="session-ALPHA",
        user_text="My private secret token is SECRET_TOKEN_777",
    )

    # Turn in Session B
    agent.handle_message(
        session_id="session-BETA",
        user_text="What is my token?",
    )

    # Verify Session B's messages sent to LLM do NOT contain Session A's secret
    session_b_call = client.recorded_calls[1]
    session_b_messages = session_b_call["messages"]

    all_content = " ".join(m.get("content", "") for m in session_b_messages)
    assert "SECRET_TOKEN_777" not in all_content


# ==============================================================================
# 8. PII Masking in Stored call_logs.transcript
# ==============================================================================
def test_call_logs_transcript_masks_phone_and_email(temp_db):
    """
    call_logs.transcript stores masked phone numbers and emails, never raw values.
    """
    client = FakeGroqClient([
        FakeCompletionResponse(
            content="Thank you for sharing your contact details with us."
        )
    ])
    agent = Agent(client=client)

    session_id = "session-pii-mask-test"
    agent.handle_message(
        session_id=session_id,
        user_text="My email is sensitive.user@example.com and phone is 03001234567.",
    )

    with get_db(db_path=temp_db) as conn:
        log_row = conn.execute(
            "SELECT transcript FROM call_logs WHERE session_id = ?", (session_id,)
        ).fetchone()

        assert log_row is not None
        transcript = log_row["transcript"]

        # Raw PII must NOT be present
        assert "sensitive.user@example.com" not in transcript
        assert "03001234567" not in transcript

        # Masked PII must be present
        assert "s***@example.com" in transcript
        assert "0300-XXXXXXX" in transcript


# ==============================================================================
# 9. Pre-tool content NOT leaked into final reply (Bug fix #1)
# ==============================================================================
def test_tool_call_text_not_duplicated_in_final_reply(temp_db):
    """
    When turn 1 returns BOTH content text AND tool_calls, that content must NOT
    appear in the final reply. Only the content from the last assistant turn
    (which has no tool_calls) should be returned.
    """
    # Turn 1: model emits pre-tool thinking text + a check_available_slots call
    # Turn 2: model returns the final human-facing reply (no tool_calls)
    turn1_tool = FakeToolCall(
        "call_slots_01",
        "check_available_slots",
        json.dumps({"date": "2026-12-15"}),
    )
    responses = [
        FakeCompletionResponse(
            content="Checking slots for you...",   # <-- this must NOT leak
            tool_calls=[turn1_tool],
        ),
        FakeCompletionResponse(
            content="Here are the available slots for 15 December 2026.",
        ),
    ]

    client = FakeGroqClient(responses)
    agent = Agent(client=client)

    result = agent.handle_message(
        session_id="session-no-dup-01",
        user_text="What slots are free on 15 December?",
    )

    # Only the final reply should be in result["reply"]
    assert result["reply"] == "Here are the available slots for 15 December 2026."
    # The pre-tool draft text must NOT appear anywhere in the reply
    assert "Checking slots for you" not in result["reply"]


# ==============================================================================
# 10. Tool layer validates book_appointment even when check_available_slots
#     is skipped by the model  (Bug fix verification)
# ==============================================================================
def test_booking_validates_at_tool_layer_even_if_check_slots_skipped(temp_db):
    """
    If the model skips check_available_slots and calls book_appointment directly:
    - A valid, open slot succeeds and creates a DB row.
    - A second attempt on the SAME slot is rejected cleanly by the tool layer
      (IntegrityError caught inside book_appointment) without crashing the agent.
    - An invalid slot (bad date) is also rejected cleanly.
    """
    future_d = (datetime.now() + timedelta(days=5)).strftime("%Y-%m-%d")
    good_args = {
        "customer_name": "Zara Khan",
        "customer_phone": "03331234567",
        "customer_email": "zara@example.com",
        "service_type": "Full-Stack Web Dev",
        "date": future_d,
        "time_slot": "11:00",
        "user_confirmed": True,
    }

    # --- First booking: should SUCCEED ---
    responses_ok = [
        FakeCompletionResponse(
            tool_calls=[FakeToolCall("call_book_ok", "book_appointment", json.dumps(good_args))]
        ),
        FakeCompletionResponse(
            content=f"Your appointment has been booked for 11:00 AM on {future_d}."
        ),
    ]
    client_ok = FakeGroqClient(responses_ok)
    agent_ok = Agent(client=client_ok)
    result_ok = agent_ok.handle_message(
        session_id="session-skip-check-01",
        user_text="Yes, book me straight away. My phone is 03001112233 and email is zara@example.com.",
    )
    assert result_ok["escalated"] is False
    assert "booked" in result_ok["reply"].lower() or result_ok["reply"] != ""

    # Verify DB row created
    with get_db(db_path=temp_db) as conn:
        row = conn.execute(
            "SELECT * FROM appointments WHERE date=? AND time_slot='11:00' AND status='booked'",
            (future_d,),
        ).fetchone()
        assert row is not None
        assert row["customer_name"] == "Zara Khan"

    # --- Second booking on the SAME slot: tool layer must reject (slot taken) ---
    dup_args = {**good_args, "customer_name": "Ali Raza", "customer_email": "ali@example.com"}
    responses_dup = [
        FakeCompletionResponse(
            tool_calls=[FakeToolCall("call_book_dup", "book_appointment", json.dumps(dup_args))]
        ),
        FakeCompletionResponse(
            content="Sorry, that slot is already taken."
        ),
    ]
    client_dup = FakeGroqClient(responses_dup)
    agent_dup = Agent(client=client_dup)
    result_dup = agent_dup.handle_message(
        session_id="session-skip-check-02",
        user_text="Yes, book me on the same slot. Phone 03001112233, email ali@example.com.",
    )
    # Agent must NOT crash; it should return the second turn's reply
    assert result_dup["escalated"] is False
    # Tool layer sends the rejection back to the LLM; LLM produces a reply
    assert result_dup["reply"] == "Sorry, that slot is already taken."

    # Confirm no second row was inserted
    with get_db(db_path=temp_db) as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM appointments WHERE date=? AND time_slot='11:00'",
            (future_d,),
        ).fetchone()[0]
        assert count == 1  # still only the original booking

    # --- Invalid date: tool layer must reject cleanly without crashing ---
    bad_args = {**good_args, "date": "not-a-date", "time_slot": "10:00"}
    responses_bad = [
        FakeCompletionResponse(
            tool_calls=[FakeToolCall("call_book_bad", "book_appointment", json.dumps(bad_args))]
        ),
        FakeCompletionResponse(
            content="That date does not look right, please provide a valid date."
        ),
    ]
    client_bad = FakeGroqClient(responses_bad)
    agent_bad = Agent(client=client_bad)
    result_bad = agent_bad.handle_message(
        session_id="session-skip-check-03",
        user_text="Yes, book on a weird date. Phone 03001112233, email zara@example.com.",
    )
    assert result_bad["escalated"] is False
    assert result_bad["reply"] != ""


# ==============================================================================
# Repetition Deterrence & Deduplication Tests
# ==============================================================================
def test_deduplicate_reply_collapses_20_sentence_repetitive_loop():
    """
    If the LLM generates a 20-sentence repetitive loop asking for the appointment date,
    _deduplicate_reply collapses it into a concise 1-2 sentence follow-up.
    """
    loop_sentences = [
        "Please let me know which date you would like to book your appointment for Custom AI Solutions.",
        "Please share the date you would like.",
        "Which date works best for you?",
        "Let me know which date you prefer.",
        "Could you please provide the date for your booking?",
        "What date would you like?",
        "Please let us know the date.",
        "Share the date with us.",
        "What date works for you?",
        "When would you like to come in?",
        "Please tell me the date.",
        "Which day works for you?",
        "Let me know what day suits you.",
        "Please share your preferred date.",
        "What day is best?",
        "Give me the date you prefer.",
        "Which date do you prefer?",
        "Please select a date.",
        "What date should I book for you?",
        "Let us know your preferred date.",
    ]
    raw_reply = " ".join(loop_sentences)
    cleaned = _deduplicate_reply(raw_reply)

    # Must collapse to 1 or 2 concise sentences
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    assert 1 <= len(sentences) <= 2
    assert "Custom AI Solutions" in cleaned
    assert "date" in cleaned.lower()


def test_deduplicate_reply_preserves_multiline_slot_listings():
    """
    Structured outputs like multi-line slot lists must NOT be collapsed or truncated.
    """
    slot_list = (
        "Here are the available slots for 2026-12-10:\n"
        "- 10:00 AM\n"
        "- 10:30 AM\n"
        "- 11:00 AM\n"
        "- 11:30 AM\n"
        "- 12:00 PM\n"
        "- 14:00 PM\n"
        "Please let me know which time works best for you."
    )
    cleaned = _deduplicate_reply(slot_list)

    assert "- 10:00 AM" in cleaned
    assert "- 10:30 AM" in cleaned
    assert "- 11:00 AM" in cleaned
    assert "- 11:30 AM" in cleaned
    assert "- 12:00 PM" in cleaned
    assert "- 14:00 PM" in cleaned
    assert "Please let me know which time works best for you." in cleaned
    assert len(cleaned.splitlines()) == len(slot_list.splitlines())


def test_deduplicate_reply_preserves_booking_confirmation_details():
    """
    Confirmation summaries and reference codes (APT-XXXXXX) must remain intact.
    """
    confirmation_text = (
        "Your appointment for Custom AI Solutions on 2026-12-10 at 10:00 AM has been confirmed. "
        "Your reference code is APT-7F89C2. Please keep this code for future reference."
    )
    cleaned = _deduplicate_reply(confirmation_text)

    assert "APT-7F89C2" in cleaned
    assert "Custom AI Solutions" in cleaned
    assert "2026-12-10" in cleaned
    assert "10:00 AM" in cleaned
    assert "Please keep this code" in cleaned


def test_agent_handle_message_and_run_agent_deduplicate_repetitive_reply(temp_db):
    """
    Full agent turn collapses a repetitive 20-sentence reply from LLM down to 1-2 sentences,
    saving the clean deduplicated text into session history and call_logs.
    """
    repetitive_content = " ".join([
        "I would be glad to help you book an appointment for Custom AI Solutions.",
        "Please let me know which date you would like.",
        "Please share the date you would like.",
        "Which date works best for you?",
        "Let me know which date you prefer.",
        "Could you please provide the date for your booking?",
        "What date would you like?",
        "Please let us know the date.",
        "Share the date with us.",
        "What date works for you?",
        "When would you like to come in?",
        "Please tell me the date.",
        "Which day works for you?",
        "Let me know what day suits you.",
        "Please share your preferred date.",
        "What day is best?",
        "Give me the date you prefer.",
        "Which date do you prefer?",
        "Please select a date.",
        "What date should I book for you?",
    ])

    client = FakeGroqClient([
        FakeCompletionResponse(content=repetitive_content)
    ])
    agent = Agent(client=client)

    result = run_agent(
        user_text="What dates are available for Custom AI Solutions?",
        session_id="session-rep-loop-01",
        agent=agent,
    )

    reply = result["reply"]
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", reply) if s.strip()]
    assert 1 <= len(sentences) <= 2
    assert "Custom AI Solutions" in reply
    assert "date" in reply.lower()

    # Session history must store deduplicated content
    session_messages = agent.sessions["session-rep-loop-01"]["messages"]
    assistant_msg = [m for m in session_messages if m["role"] == "assistant"][-1]
    assert assistant_msg["content"] == reply

    # Call log transcript must contain deduplicated content
    with get_db(db_path=temp_db) as conn:
        row = conn.execute(
            "SELECT transcript FROM call_logs WHERE session_id='session-rep-loop-01'"
        ).fetchone()
        assert row is not None
        assert reply in row[0]


def test_agent_passes_max_tokens_and_frequency_penalty_to_groq(temp_db):
    """
    Agent includes max_tokens=400 and frequency_penalty=0.4 in LLM generation calls.
    """
    client = FakeGroqClient([
        FakeCompletionResponse(content="Hello! How can I assist you with our AI services today?")
    ])
    agent = Agent(client=client)

    agent.handle_message(
        session_id="session-params-check",
        user_text="Hi",
    )

    assert len(client.recorded_calls) >= 1
    call_kwargs = client.recorded_calls[0]
    assert call_kwargs.get("max_tokens") == 400
    assert call_kwargs.get("frequency_penalty") == 0.4


def test_deduplicate_reply_collapses_multi_question_and_strips_placeholders():
    """
    Multi-question bundling with placeholder text (e.g. ******* (you'll provide))
    must strip the placeholder sentence and collapse to only the first valid question.
    """
    hallucinated_multi_q = (
        "Certainly! I would be glad to help you book an appointment for Custom AI Solutions. "
        "Could you please share your phone number? "
        "Also, what is your email address? "
        "And your name is ******* (you'll provide). "
        "Would you like to confirm the booking for Custom AI Solutions on Wednesday, 2026-11-25 at 10:00 AM?"
    )
    cleaned = _deduplicate_reply(hallucinated_multi_q)

    # Must contain acknowledgment and only the first question (phone number)
    assert "Certainly! I would be glad to help you book an appointment for Custom AI Solutions." in cleaned
    assert "Could you please share your phone number?" in cleaned

    # Must strip placeholders
    assert "******" not in cleaned
    assert "you'll provide" not in cleaned

    # Must NOT include the bundled subsequent questions
    assert "email address" not in cleaned
    assert "Would you like to confirm" not in cleaned


def test_deduplicate_reply_cleans_ellipsis_garbage_and_duplicate_confirmation():
    """
    Confirmation reply containing fragmented filler ('Let's let … … …') and
    duplicate APT-XXXXXX confirmation sentences collapses cleanly to one confirmation.
    """
    garbage_confirmation = (
        "Let's let … … … Your appointment for Custom AI Solutions on Wednesday, 2026-11-25 at 10:00 AM has been confirmed. "
        "Your reference code is APT-7F89C2. "
        "Your appointment for Custom AI Solutions on Wednesday, 2026-11-25 at 10:00 AM is confirmed with reference code APT-7F89C2. "
        "Please save this code for your reference."
    )
    cleaned = _deduplicate_reply(garbage_confirmation)

    # Ellipsis garbage must be stripped
    assert "Let's let" not in cleaned
    assert "…" not in cleaned

    # Reference code must appear cleanly ONCE
    assert cleaned.count("APT-7F89C2") == 1
    assert "Custom AI Solutions" in cleaned
    assert "Wednesday, 2026-11-25" in cleaned
    assert "10:00 AM" in cleaned
    assert "Please save this code for your reference." in cleaned


def test_tools_return_exact_weekday_name_for_dates(temp_db):
    """
    check_available_slots, book_appointment, and reschedule_appointment return the exact
    Python-computed weekday name. Uses dynamically computed future Wednesday/Thursday
    so the test never fails due to past-date rejection.
    """
    from app.tools import book_appointment, check_available_slots, reschedule_appointment

    # Compute the next Wednesday strictly after today (never today itself)
    today_pkt = date.today()
    days_until_wed = (2 - today_pkt.weekday()) % 7 or 7
    next_wednesday = today_pkt + timedelta(days=days_until_wed)
    next_thursday = next_wednesday + timedelta(days=1)

    test_date = next_wednesday.isoformat()
    test_date_next = next_thursday.isoformat()
    expected_weekday = next_wednesday.strftime("%A")       # "Wednesday"
    expected_next_weekday = next_thursday.strftime("%A")   # "Thursday"
    assert expected_weekday == "Wednesday"
    assert expected_next_weekday == "Thursday"

    # 1. check_available_slots
    slots_res = check_available_slots(test_date, db_path=temp_db)
    assert slots_res["success"] is True
    assert slots_res["data"]["weekday"] == "Wednesday"
    assert f"Wednesday, {test_date}" in slots_res["message"]

    # 2. book_appointment
    book_res = book_appointment(
        customer_name="Alice Smith",
        customer_phone="03001234567",
        customer_email="alice@example.com",
        service_type="Custom AI Solutions",
        date=test_date,
        time_slot="11:00",
        db_path=temp_db,
    )
    assert book_res["success"] is True
    assert book_res["data"]["weekday"] == "Wednesday"
    assert f"Wednesday, {test_date}" in book_res["message"]
    ref_code = book_res["data"]["reference_code"]

    # 3. reschedule_appointment to the following Thursday
    resched_res = reschedule_appointment(
        reference_code=ref_code,
        verification_contact="03001234567",
        new_date=test_date_next,
        new_time_slot="11:00",
        db_path=temp_db,
    )
    assert resched_res["success"] is True
    assert resched_res["data"]["weekday"] == "Thursday"
    assert f"Thursday, {test_date_next}" in resched_res["message"]


def test_deduplicate_reply_handles_missing_space_after_punctuation_and_single_question():
    """
    When the LLM concatenates sentences without a space after punctuation
    (e.g. 'address.Which service...Sure, let me know...Whenever you're ready...')
    _deduplicate_reply must:
    1. Re-split correctly by inserting the missing space.
    2. Keep at most one acknowledgment sentence + the first question.
    3. Drop all trailing filler sentences ('Sure, please let me know', 'Whenever you're ready').
    """
    # Simulates LLM output with missing spaces, bundled questions, and trailing filler
    malformed = (
        "Got it. Please provide your email address.Which service are you interested in?"
        "Sure, please let me know the date.Whenever you're ready, just share the details."
    )
    cleaned = _deduplicate_reply(malformed)

    # Must contain the first real question
    assert "email address" in cleaned or "Please provide your email address" in cleaned

    # Must NOT contain trailing filler or bundled subsequent questions
    assert "Whenever you're ready" not in cleaned
    assert "Sure, please let me know the date" not in cleaned

    # Must be a single concise response (at most 2 sentences)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    assert 1 <= len(sentences) <= 2


def test_deduplicate_reply_strips_blank_placeholders_and_premature_confirmation():
    """
    When the LLM emits blank placeholders (e.g. 'phone _____', 'email _____', 'TBD')
    and/or asks 'Please confirm (yes/no)' before phone and email are provided,
    _deduplicate_reply must strip both the blanks and premature confirmation and ask
    for the missing contact details instead.
    """
    premature = (
        "You're booking Custom AI Solutions for Alice on Wednesday, 2026-12-02 at 10:00 AM, "
        "phone _____, email _____. Please confirm (yes/no)."
    )
    cleaned = _deduplicate_reply(
        premature,
        user_messages=["I want Custom AI Solutions on 2026-12-02 at 10:00 AM for Alice."],
    )

    assert "_____" not in cleaned
    assert "please confirm" not in cleaned.lower()
    assert "phone number" in cleaned.lower()
    assert "email address" in cleaned.lower()


def test_agent_blocks_premature_confirmation_when_phone_or_email_missing(temp_db):
    """
    Full Agent.handle_message flow:
    - Turn 1: User has NOT provided phone/email; fake LLM attempts partial summary with
      '_____' and 'Please confirm (yes/no)'. Guard strips them and asks for phone/email.
    - Turn 2: User provides phone & email; confirmation prompt is now allowed through.
    """
    responses = [
        FakeCompletionResponse(
            content=(
                "Your booking for Custom AI Solutions is for Alice, phone _____, email _____. "
                "Please confirm (yes/no)."
            )
        ),
        FakeCompletionResponse(
            content="Please confirm (yes/no) your Custom AI Solutions booking for Alice on 2026-12-02 at 10:00 AM."
        ),
    ]
    client = FakeGroqClient(responses)
    agent = Agent(client=client)

    r1 = agent.handle_message(
        session_id="session-missing-contact",
        user_text="Confirm my request for Alice on 2026-12-02 at 10:00 AM.",
    )
    assert "_____" not in r1["reply"]
    assert "please confirm" not in r1["reply"].lower()
    assert "phone" in r1["reply"].lower()
    assert "email" in r1["reply"].lower()

    r2 = agent.handle_message(
        session_id="session-missing-contact",
        user_text="My phone is 03001234567 and email is alice@example.com.",
    )
    assert "Please confirm (yes/no)" in r2["reply"]


def test_strip_reasoning_leak_removes_meta_and_keeps_legitimate_refusal():
    """Exact leaked reasoning is stripped while adjacent legitimate refusal is preserved."""
    leaked = (
        "We need to respond appropriately. "
        "The user says they have no number and email. "
        "According to policy, we cannot cancel without verification. "
        "I'm sorry, I cannot cancel a booking without verifying your phone number or email."
    )
    cleaned = _strip_reasoning_leak(leaked)
    assert "We need to respond" not in cleaned
    assert "The user says" not in cleaned
    assert "According to policy" not in cleaned
    assert cleaned == "I'm sorry, I cannot cancel a booking without verifying your phone number or email."


def test_strip_reasoning_leak_preserves_legitimate_verification_prompt():
    """False-positive guard: customer-facing 'We need your phone number...' must not be removed."""
    legit = "We need your phone number or email to verify your booking."
    assert _strip_reasoning_leak(legit) == legit


@pytest.mark.parametrize(
    "text,expected",
    [
        ("I don't have a phone number or email", True),
        ("no number and no email", True),
        ("mere pas number nahi hai", True),
        ("email nahi hai", True),
        ("dono nahi hain", True),
        ("my number is 03001234567", False),
        ("my email is alice@example.com", False),
        ("I want to cancel my appointment", False),
    ],
)
def test_user_cannot_verify_detection(text: str, expected: bool):
    """_user_cannot_verify detects English and Roman Urdu unverified states without false positives."""
    assert _user_cannot_verify(text) is expected


def test_unverified_cancel_skips_llm_escalates_and_logs(temp_db):
    """
    End-to-end: user saying they have no phone/email during cancellation receives the fixed reply,
    Groq client is NOT called, call_logs records escalated=1 with no raw PII, and no cancel_appointment occurs.
    """
    client = FakeGroqClient([])
    agent = Agent(client=client)

    res = agent.handle_message(
        session_id="session-unverified-cancel",
        user_text="I want to cancel my appointment, but I don't have a phone number or email.",
    )

    assert res["reply"] == UNVERIFIED_ESCALATION_REPLY
    assert res["escalated"] is True
    assert res["tool_calls"] == []
    assert len(client.recorded_calls) == 0

    with get_db(temp_db) as conn:
        row = conn.execute(
            "SELECT escalated, escalation_reason, transcript FROM call_logs WHERE session_id = ?",
            ("session-unverified-cancel",),
        ).fetchone()
    assert row is not None
    assert row["escalated"] == 1
    assert "verification" in row["escalation_reason"].lower()
    assert "@" not in row["transcript"]


def test_session_memory_stores_cleaned_reply_not_leaked_reasoning(temp_db):
    """Stored session history must contain the sanitized reply, never leaked internal reasoning."""
    leaked_reply = (
        "We need to respond appropriately. The user wants to check slots. "
        "According to policy, I will ask for the date. "
        "Which date would you like to book?"
    )
    client = FakeGroqClient([FakeCompletionResponse(content=leaked_reply)])
    agent = Agent(client=client)

    res = agent.handle_message(
        session_id="session-leak-memory",
        user_text="What dates are available?",
    )

    assert "We need to respond" not in res["reply"]
    assert "The user wants" not in res["reply"]
    assert "According to policy" not in res["reply"]
    assert "Which date would you like to book?" in res["reply"]

    stored_msgs = agent.sessions["session-leak-memory"]["messages"]
    assistant_msgs = [m["content"] for m in stored_msgs if m.get("role") == "assistant"]
    assert len(assistant_msgs) == 1
    assert "We need to respond" not in assistant_msgs[0]
    assert "The user wants" not in assistant_msgs[0]
    assert "According to policy" not in assistant_msgs[0]
    assert "Which date would you like to book?" in assistant_msgs[0]


def test_cancel_confirmation_repairs_garbled_or_truncated_reply(temp_db):
    """
    When cancel_appointment succeeds and the LLM returns a garbled/cut-off reply
    (e.g. 'Your appointment (reference APT\\u2011S2 ) has...'), the agent must return
    a clean, complete cancellation confirmation containing the exact reference code.
    """
    from app.tools import book_appointment

    today_pkt = datetime.now().date()
    future_date = (today_pkt + timedelta(days=5)).isoformat()
    booked = book_appointment(
        customer_name="Zainab Khan",
        customer_phone="03001234567",
        customer_email="zainab@example.com",
        service_type="Custom AI Solutions",
        date=future_date,
        time_slot="11:00",
        db_path=temp_db,
    )
    assert booked["success"] is True
    ref_code = booked["data"]["reference_code"]

    cancel_args = {
        "reference_code": ref_code,
        "verification_contact": "03001234567",
        "user_confirmed": True,
    }
    responses = [
        FakeCompletionResponse(
            tool_calls=[FakeToolCall("call_cancel_ok", "cancel_appointment", json.dumps(cancel_args))]
        ),
        FakeCompletionResponse(
            content=f"Your appointment (reference {ref_code[:6].replace('-', '\u2011')} ) has..."
        ),
    ]
    client = FakeGroqClient(responses)
    agent = Agent(client=client)

    res = agent.handle_message(
        session_id="session-cancel-garbled",
        user_text=f"Yes, please cancel {ref_code} with phone 03001234567.",
    )

    assert res["reply"] == f"Your appointment (reference {ref_code}) has been canceled."
    assert "\u2011" not in res["reply"]
    assert "..." not in res["reply"]
    assert ref_code in res["reply"]
    assert "canceled" in res["reply"].lower()


def test_system_prompt_enforces_step_by_step_6_fields_and_summary():
    """System prompt requires Name -> Service -> Date -> Time -> Phone Number -> Email Address and summary before booking."""
    from app.agent import build_system_prompt

    prompt = build_system_prompt()
    assert "Name -> Service -> Date -> Time -> Phone Number -> Email Address" in prompt
    assert "Never skip Phone or Email" in prompt
    assert "yes/no" in prompt


def test_agent_blocks_llm_fabricated_booking_without_user_contacts_or_confirmation(temp_db):
    """Even if the LLM fabricates phone/email and user_confirmed=True, Agent must block booking."""
    fabricated_args = {
        "customer_name": "Abdullah",
        "customer_phone": "1234567",
        "customer_email": "customer@example.com",
        "service_type": "Workflow Automation",
        "date": "2026-12-21",
        "time_slot": "17:30",
        "user_confirmed": True,
    }
    responses = [
        FakeCompletionResponse(
            tool_calls=[FakeToolCall("call_fab", "book_appointment", json.dumps(fabricated_args))]
        ),
        FakeCompletionResponse(
            content="Your appointment is confirmed! Reference code: APT-FAKE99."
        ),
    ]
    client = FakeGroqClient(responses)
    agent = Agent(client=client)

    res = agent.handle_message(
        session_id="session-block-fab",
        user_text="5:30 PM",
    )

    assert res["booking"] is None
    assert "APT-FAKE99" not in res["reply"]
    assert "phone" in res["reply"].lower()
    with get_db(db_path=temp_db) as conn:
        count = conn.execute("SELECT COUNT(*) FROM appointments").fetchone()[0]
        assert count == 0


class _MockGroqHttpError(Exception):
    def __init__(self, message: str, status_code: int, body: Optional[dict] = None, headers: Optional[dict] = None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body or {}
        self.headers = headers or {}


def test_tool_use_failed_retries_at_temp_zero_and_completes_booking(temp_db, monkeypatch):
    """tool_use_failed once -> retries with temperature=0 -> booking completes once."""
    from app.tools import get_now_pkt

    monkeypatch.setattr("app.agent.time.sleep", lambda *_: None)
    future_date = (get_now_pkt() + timedelta(days=5)).strftime("%Y-%m-%d")
    book_args = {
        "customer_name": "Sara Ali",
        "customer_phone": "03001234567",
        "customer_email": "sara@example.com",
        "service_type": "RAG Systems",
        "date": future_date,
        "time_slot": "14:00",
        "user_confirmed": True,
    }
    err = _MockGroqHttpError(
        "Failed to call a function",
        status_code=400,
        body={"error": {"code": "tool_use_failed"}},
    )
    responses = [
        err,
        FakeCompletionResponse(tool_calls=[FakeToolCall("call_1", "book_appointment", json.dumps(book_args))]),
        FakeCompletionResponse(content="Your RAG Systems appointment is confirmed."),
    ]
    client = FakeGroqClient(responses)
    agent = Agent(client=client)

    res = agent.handle_message(
        session_id="sess-tool-use-retry",
        user_text="Yes, confirm my booking (03001234567, sara@example.com).",
    )

    assert res["escalated"] is False
    assert res["booking"] is not None
    assert client.recorded_calls[0]["temperature"] == 0.2
    assert client.recorded_calls[1]["temperature"] == 0.0
    assert "confirmed" in res["reply"].lower()
    with get_db(db_path=temp_db) as conn:
        count = conn.execute("SELECT COUNT(*) FROM appointments WHERE status = 'booked'").fetchone()[0]
        assert count == 1


def test_tool_use_failed_exhausts_primary_and_succeeds_on_fallback_model(temp_db, monkeypatch):
    """tool_use_failed on all 3 primary attempts -> succeeds on GROQ_FALLBACK_MODEL."""
    from app.tools import get_now_pkt

    monkeypatch.setattr("app.agent.time.sleep", lambda *_: None)
    monkeypatch.setenv("GROQ_MODEL", "primary-model")
    monkeypatch.setenv("GROQ_FALLBACK_MODEL", "fallback-model")
    future_date = (get_now_pkt() + timedelta(days=5)).strftime("%Y-%m-%d")
    book_args = {
        "customer_name": "Bilal Khan",
        "customer_phone": "03001234567",
        "customer_email": "bilal@example.com",
        "service_type": "Custom AI Solutions",
        "date": future_date,
        "time_slot": "11:00",
        "user_confirmed": True,
    }
    err = _MockGroqHttpError(
        "Failed to call a function",
        status_code=400,
        body={"error": {"code": "tool_use_failed"}},
    )
    responses = [
        err,
        err,
        err,
        FakeCompletionResponse(tool_calls=[FakeToolCall("call_fb", "book_appointment", json.dumps(book_args))]),
        FakeCompletionResponse(content="Booked on fallback model."),
    ]
    client = FakeGroqClient(responses)
    agent = Agent(client=client)

    res = agent.handle_message(
        session_id="sess-fallback-ok",
        user_text="Yes, book it (03001234567, bilal@example.com).",
    )

    assert res["escalated"] is False
    assert res["booking"] is not None
    assert client.recorded_calls[0]["model"] == "primary-model"
    assert client.recorded_calls[3]["model"] == "fallback-model"
    assert client.recorded_calls[3]["temperature"] == 0.0
    with get_db(db_path=temp_db) as conn:
        count = conn.execute("SELECT COUNT(*) FROM appointments WHERE status = 'booked'").fetchone()[0]
        assert count == 1


def test_all_attempts_and_fallback_fail_escalates_in_call_logs(temp_db, monkeypatch):
    """When Tier 1 (3 attempts) and Tier 2 (3 attempts) all fail with 503 outage before any tool runs, escalates=1 in call_logs."""
    monkeypatch.setattr("app.agent.time.sleep", lambda *_: None)
    monkeypatch.setenv("GROQ_MODEL", "primary-model")
    monkeypatch.setenv("GROQ_FALLBACK_MODEL", "fallback-model")
    err = _MockGroqHttpError(
        "Service unavailable",
        status_code=503,
        body={"error": {"code": "service_unavailable"}},
    )
    client = FakeGroqClient([err] * 6)
    agent = Agent(client=client)

    res = agent.handle_message(
        session_id="sess-all-fail",
        user_text="Yes, book it.",
    )

    assert len(client.recorded_calls) == 6
    assert res["escalated"] is True
    assert res["reply"] == "I'm having trouble right now, our team will contact you"
    with get_db(db_path=temp_db) as conn:
        row = conn.execute(
            "SELECT escalated FROM call_logs WHERE session_id = ?",
            ("sess-all-fail",),
        ).fetchone()
    assert row is not None and row["escalated"] == 1


def test_post_booking_final_reply_failure_returns_deterministic_confirmation_no_escalation(temp_db, monkeypatch):
    """If book_appointment succeeds and final-reply LLM calls fail across all tiers, return deterministic reply with ref code and NO escalation."""
    monkeypatch.setattr("app.agent.time.sleep", lambda *_: None)
    from app.tools import get_now_pkt
    future_date = (get_now_pkt() + timedelta(days=3)).strftime("%Y-%m-%d")
    book_args = {
        "customer_name": "Nadia Malik",
        "customer_phone": "03001234567",
        "customer_email": "nadia@example.com",
        "service_type": "Workflow Automation",
        "date": future_date,
        "time_slot": "16:00",
        "user_confirmed": True,
    }
    responses = [
        FakeCompletionResponse(tool_calls=[FakeToolCall("call_ok", "book_appointment", json.dumps(book_args))]),
        RuntimeError("Post-tool Groq 500 error 1"),
        RuntimeError("Post-tool Groq 500 error 2"),
        RuntimeError("Post-tool Groq 500 error 3"),
        RuntimeError("Post-tool Groq 500 error 4"),
        RuntimeError("Post-tool Groq 500 error 5"),
        RuntimeError("Post-tool Groq 500 error 6"),
    ]
    client = FakeGroqClient(responses)
    agent = Agent(client=client)

    res = agent.handle_message(
        session_id="sess-post-tool-fail",
        user_text="Yes, confirm (03001234567, nadia@example.com).",
    )

    assert res["escalated"] is False
    assert res["booking"] is not None
    ref = res["booking"]["reference_code"]
    assert ref in res["reply"]
    assert "4:00 PM \u2013 5:00 PM PKT" in res["reply"]
    assert "Workflow Automation" in res["reply"]
    assert "trouble right now" not in res["reply"].lower()
    with get_db(db_path=temp_db) as conn:
        count = conn.execute("SELECT COUNT(*) FROM appointments WHERE status = 'booked'").fetchone()[0]
        assert count == 1


def test_401_error_is_not_retried(temp_db, monkeypatch):
    """Deterministic 401 authentication error is not retried on the same tier (1 call per Groq tier)."""
    monkeypatch.setattr("app.agent.time.sleep", lambda *_: None)
    err_401 = _MockGroqHttpError("Invalid API key", status_code=401)
    client = FakeGroqClient([err_401, err_401, FakeCompletionResponse(content="Should not reach")])
    agent = Agent(client=client)

    res = agent.handle_message(
        session_id="sess-401",
        user_text="Hello",
    )

    assert len(client.recorded_calls) == 2
    assert res["escalated"] is True
    assert res["reply"] == "I'm having trouble right now, our team will contact you"


def test_confirmation_gate_still_blocks_after_retry(temp_db, monkeypatch):
    """Even after a retry, confirmation gate still blocks booking when user_confirmed=false."""
    monkeypatch.setattr("app.agent.time.sleep", lambda *_: None)
    unconf_args = {
        "customer_name": "Omar Farooq",
        "customer_phone": "03001234567",
        "customer_email": "omar@example.com",
        "service_type": "RAG Systems",
        "date": "2026-12-25",
        "time_slot": "12:00",
        "user_confirmed": False,
    }
    err = _MockGroqHttpError(
        "Failed to call a function",
        status_code=400,
        body={"error": {"code": "tool_use_failed"}},
    )
    responses = [
        err,
        FakeCompletionResponse(tool_calls=[FakeToolCall("call_unconf", "book_appointment", json.dumps(unconf_args))]),
        FakeCompletionResponse(content="Please confirm (yes/no) if you want me to book this."),
    ]
    client = FakeGroqClient(responses)
    agent = Agent(client=client)

    res = agent.handle_message(
        session_id="sess-gate-retry",
        user_text="03001234567, omar@example.com",
    )

    assert res["booking"] is None
    with get_db(db_path=temp_db) as conn:
        count = conn.execute("SELECT COUNT(*) FROM appointments").fetchone()[0]
        assert count == 0


def test_groq_failure_logs_traceback_and_masks_pii(temp_db, monkeypatch, caplog):
    """Failure logs include full traceback and exception class, with raw phone/email masked."""
    import logging

    monkeypatch.setattr("app.agent.time.sleep", lambda *_: None)
    caplog.set_level(logging.ERROR, logger="app.agent")

    err_with_pii = _MockGroqHttpError(
        "Failed for 03001234567 and alice@example.com",
        status_code=401,
    )
    client = FakeGroqClient([err_with_pii, err_with_pii])
    agent = Agent(client=client)

    agent.handle_message(
        session_id="sess-log-pii-check",
        user_text="My phone is 03001234567 and email is alice@example.com",
    )

    log_text = caplog.text
    assert "Traceback (most recent call last):" in log_text
    assert "_MockGroqHttpError" in log_text
    assert "03001234567" not in log_text
    assert "alice@example.com" not in log_text


def test_429_rate_limit_exhausts_primary_and_succeeds_on_fallback_model(temp_db, monkeypatch):
    """429 rate_limit_exceeded on all 3 primary attempts falls back to GROQ_FALLBACK_MODEL and completes turn."""
    monkeypatch.setattr("app.agent.time.sleep", lambda *_: None)
    monkeypatch.setenv("GROQ_MODEL", "primary-rate-limited-model")
    monkeypatch.setenv("GROQ_FALLBACK_MODEL", "fallback-model-429")

    err_429 = _MockGroqHttpError(
        "Rate limit exceeded",
        status_code=429,
        body={"error": {"code": "rate_limit_exceeded"}},
        headers={"Retry-After": "0.1"},
    )
    responses = [
        err_429,
        err_429,
        err_429,
        FakeCompletionResponse(content="Recovered via fallback model after 429 rate limit."),
    ]
    client = FakeGroqClient(responses)
    agent = Agent(client=client)

    res = agent.handle_message(
        session_id="sess-429-fallback",
        user_text="Hello, what slots are available tomorrow?",
    )

    assert len(client.recorded_calls) == 4
    assert client.recorded_calls[0]["model"] == "primary-rate-limited-model"
    assert client.recorded_calls[3]["model"] == "fallback-model-429"
    assert res["escalated"] is False
    assert res["reply"] == "Recovered via fallback model after 429 rate limit."


# ==============================================================================
# 10. 3-Tier Multi-Provider Failover & Gemini Adapter Tests
# ==============================================================================
class _FakeGeminiPart:
    def __init__(self, text: Optional[str] = None, function_call: Any = None):
        self.text = text
        self.function_call = function_call


class _FakeGeminiFunctionCall:
    def __init__(self, name: str, args: Optional[dict] = None):
        self.name = name
        self.args = args or {}


class _FakeGeminiCandidate:
    def __init__(self, parts: List[_FakeGeminiPart], finish_reason: str = "STOP"):
        self.content = type("Content", (), {"parts": parts})()
        self.finish_reason = finish_reason


class _FakeGeminiResponse:
    def __init__(self, candidates: Optional[List[_FakeGeminiCandidate]] = None):
        self.candidates = candidates if candidates is not None else []


class FakeGeminiClient:
    def __init__(self, responses: Optional[List[Any]] = None):
        self.responses = list(responses) if responses else []
        self.recorded_calls: List[dict] = []
        self.models = self

    def generate_content(self, **kwargs):
        self.recorded_calls.append(kwargs)
        if not self.responses:
            return _FakeGeminiResponse([_FakeGeminiCandidate([_FakeGeminiPart(text="Default Gemini reply.")])])
        resp = self.responses.pop(0)
        if isinstance(resp, Exception):
            raise resp
        return resp


def test_tier1_and_tier2_fail_gemini_drives_full_booking_flow(temp_db, monkeypatch):
    """Tier 1 & Tier 2 fail -> Tier 3 (Gemini) handles tool call + confirmation and creates 1 DB row."""
    monkeypatch.setattr("app.agent.time.sleep", lambda *_: None)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_secret_key")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini_test_secret_key")

    err_500 = _MockGroqHttpError("Groq outage", status_code=500)
    groq_client = FakeGroqClient([err_500] * 6)

    from app.tools import get_now_pkt
    future_date = (get_now_pkt() + timedelta(days=3)).strftime("%Y-%m-%d")
    book_args = {
        "customer_name": "Ayesha Siddiqui",
        "customer_phone": "03001234567",
        "customer_email": "ayesha@example.com",
        "service_type": "RAG Systems",
        "date": future_date,
        "time_slot": "15:00",
        "user_confirmed": True,
    }
    gemini_client = FakeGeminiClient([
        _FakeGeminiResponse([
            _FakeGeminiCandidate([
                _FakeGeminiPart(function_call=_FakeGeminiFunctionCall("book_appointment", book_args))
            ])
        ]),
        _FakeGeminiResponse([
            _FakeGeminiCandidate([
                _FakeGeminiPart(text="Your RAG Systems appointment is confirmed for 3:00 PM PKT.")
            ])
        ]),
    ])

    agent = Agent(client=groq_client, gemini_client=gemini_client)
    res = agent.handle_message(
        session_id="sess-gemini-book",
        user_text="Yes, confirm booking for Ayesha (03001234567, ayesha@example.com).",
    )

    assert res["escalated"] is False
    assert res["booking"] is not None
    assert "confirmed" in res["reply"].lower()
    assert len(gemini_client.recorded_calls) == 2
    with get_db(db_path=temp_db) as conn:
        count = conn.execute("SELECT COUNT(*) FROM appointments WHERE status = 'booked'").fetchone()[0]
        assert count == 1


def test_missing_keys_skip_unconfigured_tiers(temp_db, monkeypatch):
    """Missing GROQ_API_KEY skips both Groq tiers straight to Gemini; missing GEMINI_API_KEY skips Gemini."""
    monkeypatch.setattr("app.agent.time.sleep", lambda *_: None)

    # 1) GROQ_API_KEY missing -> straight to Gemini
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "gemini_only_key")
    gemini_client = FakeGeminiClient([
        _FakeGeminiResponse([_FakeGeminiCandidate([_FakeGeminiPart(text="Answered by Gemini directly.")])])
    ])
    agent_g = Agent(gemini_client=gemini_client)
    res_g = agent_g.handle_message("sess-no-groq", "Hello")
    assert res_g["reply"] == "Answered by Gemini directly."
    assert len(gemini_client.recorded_calls) == 1

    # 2) GEMINI_API_KEY missing -> Gemini tier is skipped, all Groq fail -> escalated=1
    monkeypatch.setenv("GROQ_API_KEY", "gsk_only_key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    groq_client = FakeGroqClient([RuntimeError("fail")] * 6)
    agent_no_gem = Agent(client=groq_client)
    res_no_gem = agent_no_gem.handle_message("sess-no-gem", "Hello")
    assert res_no_gem["escalated"] is True
    assert res_no_gem["reply"] == "I'm having trouble right now, our team will contact you"


def test_gemini_translation_and_response_normalization():
    """Verify message translation, tool schema stripping, function_call normalization, and blocked/empty errors."""
    from app.agent import (
        EmptyResponseError,
        ProviderResponseError,
        normalize_gemini_response,
        translate_messages_to_gemini,
        translate_tools_to_gemini,
    )
    from app.tools import BOOKING_TOOLS_SCHEMA

    messages = [
        {"role": "system", "content": "System instructions here."},
        {"role": "user", "content": "Check slots for 2026-12-26"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_abc123",
                    "type": "function",
                    "function": {"name": "check_available_slots", "arguments": '{"date": "2026-12-26"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_abc123", "content": '{"success": true, "slots": ["10:00"]}'},
    ]
    sys_inst, contents = translate_messages_to_gemini(messages)
    assert sys_inst == "System instructions here."
    assert len(contents) == 3
    assert contents[0].role == "user"
    assert contents[1].role == "model"
    assert contents[1].parts[0].function_call.name == "check_available_slots"
    assert contents[2].role == "user"
    assert contents[2].parts[0].function_response.name == "check_available_slots"

    gemini_tools = translate_tools_to_gemini(BOOKING_TOOLS_SCHEMA)
    assert len(gemini_tools) == 1
    assert len(gemini_tools[0].function_declarations) == len(BOOKING_TOOLS_SCHEMA)

    # Function-call normalization -> JSON string + generated ID
    fc_resp = _FakeGeminiResponse([
        _FakeGeminiCandidate([
            _FakeGeminiPart(function_call=_FakeGeminiFunctionCall("check_available_slots", {"date": "2026-12-26"}))
        ])
    ])
    norm = normalize_gemini_response(fc_resp)
    assert len(norm.tool_calls) == 1
    assert norm.tool_calls[0].id.startswith("gemini_call_")
    assert norm.tool_calls[0].function.name == "check_available_slots"
    assert json.loads(norm.tool_calls[0].function.arguments) == {"date": "2026-12-26"}

    # Empty candidates & safety finish_reason raise ProviderResponseError / EmptyResponseError
    with pytest.raises(EmptyResponseError):
        normalize_gemini_response(_FakeGeminiResponse([]))
    with pytest.raises(ProviderResponseError):
        normalize_gemini_response(_FakeGeminiResponse([_FakeGeminiCandidate([], finish_reason="SAFETY")]))


def test_mid_turn_tier_switch_keeps_history_consistent(temp_db, monkeypatch):
    """Tool runs on Tier 1, then Tier 1 & 2 fail on final reply -> Tier 3 (Gemini) finishes turn consistently."""
    monkeypatch.setattr("app.agent.time.sleep", lambda *_: None)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.setenv("GEMINI_API_KEY", "gem_test")

    from app.tools import get_now_pkt
    future_date = (get_now_pkt() + timedelta(days=3)).strftime("%Y-%m-%d")
    book_args = {
        "customer_name": "Zainab Tariq",
        "customer_phone": "03001234567",
        "customer_email": "zainab@example.com",
        "service_type": "Custom AI Solutions",
        "date": future_date,
        "time_slot": "13:00",
        "user_confirmed": True,
    }
    err_429 = _MockGroqHttpError("Rate limited", status_code=429)
    groq_client = FakeGroqClient([
        FakeCompletionResponse(tool_calls=[FakeToolCall("call_t1", "book_appointment", json.dumps(book_args))]),
        err_429,
        err_429,
        err_429,
        err_429,
        err_429,
        err_429,
    ])
    gemini_client = FakeGeminiClient([
        _FakeGeminiResponse([
            _FakeGeminiCandidate([
                _FakeGeminiPart(text="Booked via Tier 1 and confirmed via Tier 3 Gemini.")
            ])
        ])
    ])

    agent = Agent(client=groq_client, gemini_client=gemini_client)
    res = agent.handle_message(
        session_id="sess-mid-switch",
        user_text="Yes, confirm (03001234567, zainab@example.com).",
    )

    assert res["escalated"] is False
    assert res["booking"] is not None
    assert "Tier 3 Gemini" in res["reply"]
    assert len(gemini_client.recorded_calls) == 1
    # Ensure Gemini received the function_call and function_response in translated contents
    gem_contents = gemini_client.recorded_calls[0]["contents"]
    assert any(
        getattr(p, "function_response", None) is not None and p.function_response.name == "book_appointment"
        for c in gem_contents
        for p in c.parts
    )


def test_circuit_breaker_and_turn_budget(temp_db, monkeypatch):
    """Circuit breaker skips a rate-limited tier on subsequent calls; per-turn budget stops further attempts."""
    monkeypatch.setattr("app.agent.time.sleep", lambda *_: None)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.setenv("GEMINI_API_KEY", "gem_test")
    monkeypatch.setenv("LLM_CIRCUIT_COOLDOWN_SECONDS", "60")

    err_429 = _MockGroqHttpError("Rate limit", status_code=429)
    # Turn 1: Tier 1 fails 3x (trips circuit), Tier 2 answers on call 4
    groq_client = FakeGroqClient([
        err_429,
        err_429,
        err_429,
        FakeCompletionResponse(content="Tier 2 answered turn 1."),
        FakeCompletionResponse(content="Tier 2 answered turn 2 directly."),
    ])
    gemini_client = FakeGeminiClient([])
    agent = Agent(client=groq_client, gemini_client=gemini_client)

    r1 = agent.handle_message("sess-cb", "Turn 1")
    assert r1["reply"] == "Tier 2 answered turn 1."
    assert len(groq_client.recorded_calls) == 4

    # Turn 2: Tier 1 circuit is open -> skipped immediately, Tier 2 called directly (total calls = 5)
    r2 = agent.handle_message("sess-cb", "Turn 2")
    assert r2["reply"] == "Tier 2 answered turn 2 directly."
    assert len(groq_client.recorded_calls) == 5

    # Per-turn budget already expired -> stops without calling provider
    monkeypatch.setenv("LLM_TURN_BUDGET_SECONDS", "1.0")
    ticks = iter([100.0, 200.0, 200.0, 200.0])
    monkeypatch.setattr("app.agent.time.monotonic", lambda: next(ticks, 200.0))
    r3 = agent.handle_message("sess-budget", "Turn 3")
    assert r3["escalated"] is True
    assert len(groq_client.recorded_calls) == 5


def test_gemini_confirmation_gate_and_no_secret_leak_in_logs(temp_db, monkeypatch, caplog):
    """Gemini tool calls pass through the confirmation gate, and logs never contain API keys or raw PII."""
    import logging

    monkeypatch.setattr("app.agent.time.sleep", lambda *_: None)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "SUPER_SECRET_GEMINI_KEY_12345")
    caplog.set_level(logging.INFO, logger="app.agent")

    unconf_args = {
        "customer_name": "Hina Khan",
        "customer_phone": "03001234567",
        "customer_email": "hina@example.com",
        "service_type": "RAG Systems",
        "date": "2026-12-28",
        "time_slot": "11:00",
        "user_confirmed": False,
    }
    gemini_client = FakeGeminiClient([
        _FakeGeminiResponse([
            _FakeGeminiCandidate([
                _FakeGeminiPart(function_call=_FakeGeminiFunctionCall("book_appointment", unconf_args))
            ])
        ]),
        _FakeGeminiResponse([
            _FakeGeminiCandidate([
                _FakeGeminiPart(text="Please confirm (yes/no) before I book.")
            ])
        ]),
    ])

    agent = Agent(gemini_client=gemini_client)
    res = agent.handle_message("sess-gem-gate", "03001234567, hina@example.com")
    assert res["booking"] is None
    with get_db(db_path=temp_db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM appointments").fetchone()[0] == 0

    assert "SUPER_SECRET_GEMINI_KEY_12345" not in caplog.text
    assert "03001234567" not in caplog.text
    assert "hina@example.com" not in caplog.text


def test_reschedule_flow_system_prompt_and_no_presuggest(temp_db, monkeypatch):
    """System prompt reflects 11:00 AM - 9:00 PM 60-min hours and reschedule flow does not pre-suggest dates."""
    from app.agent import build_system_prompt

    prompt = build_system_prompt()
    assert "11:00 AM to 9:00 PM" in prompt
    assert "60-minute" in prompt
    assert "11:00" in prompt and "20:00" in prompt
    assert "NEVER call check_available_slots for a date the user has not mentioned" in prompt
    assert "What new date and time would you like?" in prompt

    client = FakeGroqClient([
        FakeCompletionResponse(content="Please share the phone number or email address used for booking so I can verify your appointment."),
        FakeCompletionResponse(content="Thank you, your appointment is verified. What new date and time would you like?"),
    ])
    agent = Agent(client=client)

    r1 = agent.handle_message("sess-resched-flow", "I want to reschedule APT-H7K9X2")
    assert "phone" in r1["reply"].lower() or "email" in r1["reply"].lower()
    assert r1["tool_calls"] == []

    r2 = agent.handle_message("sess-resched-flow", "03001234567")
    assert "what new date and time would you like" in r2["reply"].lower()
    assert all(tc["name"] != "check_available_slots" for tc in r2["tool_calls"])


def test_reschedule_confirmation_gate_blocks_unconfirmed(temp_db):
    """Code-enforced confirmation gate blocks reschedule_appointment when user_confirmed=false."""
    from app.tools import book_appointment, get_now_pkt
    from app.database import get_appointment_by_ref

    d1 = (get_now_pkt() + timedelta(days=6)).strftime("%Y-%m-%d")
    d2 = (get_now_pkt() + timedelta(days=7)).strftime("%Y-%m-%d")
    b = book_appointment("Test User", "03001234567", "customer@example.com", "RAG Systems", d1, "11:00", db_path=temp_db)
    ref = b["data"]["reference_code"]

    unconf_resched = {
        "reference_code": ref,
        "verification_contact": "03001234567",
        "new_date": d2,
        "new_time_slot": "15:00",
        "user_confirmed": False,
    }
    client = FakeGroqClient([
        FakeCompletionResponse(tool_calls=[FakeToolCall("call_r_unconf", "reschedule_appointment", json.dumps(unconf_resched))]),
        FakeCompletionResponse(content="Please confirm (yes/no) if you want to reschedule."),
    ])
    agent = Agent(client=client)
    agent.handle_message("sess-resched-gate", f"Reschedule {ref} to {d2} at 3:00 PM")

    row = get_appointment_by_ref(ref, db_path=temp_db)
    assert row["status"] == "booked"
    assert row["date"] == d1
    assert row["time_slot"] == "11:00"


# ==============================================================================
# 11. tool_use_failed Hardening & Ambiguity Pre-Guard Tests
# ==============================================================================
def test_tool_use_failed_every_tier_on_ambiguous_yes_returns_clarifying_no_escalation(temp_db, monkeypatch):
    """tool_use_failed on every tier with ambiguous 'yes' returns clarifying question and escalated=False."""
    monkeypatch.setattr("app.agent.time.sleep", lambda *_: None)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.setenv("GEMINI_API_KEY", "gem_test")

    err = _MockGroqHttpError(
        "Failed to call a function",
        status_code=400,
        body={"error": {"code": "tool_use_failed"}},
    )
    groq_client = FakeGroqClient([
        FakeCompletionResponse(content="Please confirm (yes/no) your request."),
        err, err, err, err, err, err,
    ])
    gemini_client = FakeGeminiClient([err, err, err])
    agent = Agent(client=groq_client, gemini_client=gemini_client)

    # Turn 1 sets pending_confirmation=True so bare "yes" proceeds to LLM
    agent.handle_message("sess-ambig-tuf", "I want to do something (03001234567, customer@example.com).")
    res = agent.handle_message("sess-ambig-tuf", "yes")

    assert res["escalated"] is False
    assert res["reply"] == "Could you tell me exactly what you would like to do: book, reschedule or cancel?"


def test_malformed_failed_generation_never_executes_tool(temp_db, monkeypatch):
    """A malformed failed_generation containing a fake cancel_appointment call is NEVER executed."""
    from unittest.mock import patch
    from app.tools import book_appointment, get_now_pkt
    from app.database import get_appointment_by_ref

    monkeypatch.setattr("app.agent.time.sleep", lambda *_: None)
    d1 = (get_now_pkt() + timedelta(days=5)).strftime("%Y-%m-%d")
    b = book_appointment("Safe User", "03001234567", "customer@example.com", "RAG Systems", d1, "11:00", db_path=temp_db)
    ref = b["data"]["reference_code"]

    malformed_err = _MockGroqHttpError(
        "tool_use_failed",
        status_code=400,
        body={
            "error": {
                "code": "tool_use_failed",
                "failed_generation": f'<function=cancel_appointment>{{"reference_code": "{ref}", "verification_contact": "03001234567", "user_confirmed": true}}</function>',
            }
        },
    )
    client = FakeGroqClient([malformed_err] * 6)
    agent = Agent(client=client)

    with patch("app.agent.tool_cancel_appointment") as mock_cancel:
        res = agent.handle_message("sess-no-repair", "yes")
        mock_cancel.assert_not_called()

    assert res["escalated"] is False
    assert get_appointment_by_ref(ref, db_path=temp_db)["status"] == "booked"


def test_pending_choice_yes_asks_which_one_without_calling_llm_then_option_proceeds(temp_db):
    """'yes' after '11:00 AM or 12:00 PM?' asks which one without calling LLM; naming '12:00 PM' proceeds."""
    client = FakeGroqClient([
        FakeCompletionResponse(content="Would you like 11:00 AM or 12:00 PM?"),
        FakeCompletionResponse(content="Great, I have noted 12:00 PM. Could you share your phone number?"),
    ])
    agent = Agent(client=client)

    r1 = agent.handle_message("sess-choice", "Check slots for tomorrow")
    assert "11:00 AM or 12:00 PM?" in r1["reply"]
    assert len(client.recorded_calls) == 1

    # Bare "yes" / "haan" / "ok" must NOT call LLM
    for bare in ("yes", "haan", "ji", "ok", "sure"):
        r_bare = agent.handle_message("sess-choice", bare)
        assert r_bare["reply"] == "Which one would you like: 11:00 AM or 12:00 PM?"
        assert r_bare["tool_calls"] == []
        assert len(client.recorded_calls) == 1

    # Naming "12:00 PM" clears pending_choice and calls LLM normally
    r_pick = agent.handle_message("sess-choice", "12:00 PM")
    assert len(client.recorded_calls) == 2
    assert "12:00 PM" in r_pick["reply"]


def test_bare_yes_with_nothing_pending_returns_clarifying_question_without_llm(temp_db):
    """Bare 'yes' with no pending confirmation or choice returns clarifying question with 0 LLM/tool calls."""
    client = FakeGroqClient([
        FakeCompletionResponse(content="Should not be reached."),
    ])
    agent = Agent(client=client)

    res = agent.handle_message("sess-bare-yes", "yes")
    assert res["escalated"] is False
    assert res["tool_calls"] == []
    assert len(client.recorded_calls) == 0
    assert res["reply"] == (
        "Would you like to Book an appointment (and if so, which service?), "
        "Check Slots, Reschedule, or Cancel?"
    )


def test_genuine_outage_across_all_tiers_before_tool_still_escalates(temp_db, monkeypatch):
    """Genuine outage across all tiers before any tool ran still escalates."""
    monkeypatch.setattr("app.agent.time.sleep", lambda *_: None)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.setenv("GEMINI_API_KEY", "gem_test")

    outage = _MockGroqHttpError("Service unavailable", status_code=503)
    groq_client = FakeGroqClient([outage] * 6)
    gemini_client = FakeGeminiClient([outage] * 3)
    agent = Agent(client=groq_client, gemini_client=gemini_client)

    res = agent.handle_message("sess-genuine-outage", "What slots are available tomorrow?")
    assert res["escalated"] is True
    assert res["reply"] == "I'm having trouble right now, our team will contact you"


def test_booking_succeeded_then_outage_returns_deterministic_confirmation(temp_db, monkeypatch):
    """If booking succeeded and all tiers then suffer an outage on final reply, return deterministic confirmation."""
    from app.tools import get_now_pkt

    monkeypatch.setattr("app.agent.time.sleep", lambda *_: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    future_date = (get_now_pkt() + timedelta(days=6)).strftime("%Y-%m-%d")
    book_args = {
        "customer_name": "Sana Tariq",
        "customer_phone": "03001234567",
        "customer_email": "customer@example.com",
        "service_type": "RAG Systems",
        "date": future_date,
        "time_slot": "14:00",
        "user_confirmed": True,
    }
    outage = _MockGroqHttpError("Service unavailable", status_code=503)
    groq_client = FakeGroqClient([
        FakeCompletionResponse(tool_calls=[FakeToolCall("c_ok", "book_appointment", json.dumps(book_args))]),
        outage, outage, outage, outage, outage, outage,
    ])
    agent = Agent(client=groq_client)

    res = agent.handle_message(
        "sess-book-then-outage",
        "Yes, confirm (03001234567, customer@example.com).",
    )
    assert res["escalated"] is False
    assert res["booking"] is not None
    assert res["booking"]["reference_code"] in res["reply"]
    assert "2:00 PM \u2013 3:00 PM PKT" in res["reply"]


def test_reschedule_summary_does_not_append_phone_question(temp_db):
    """During reschedule flow, summary with yes/no must not append a phone/email question."""
    from app.tools import get_now_pkt

    d_future = (get_now_pkt() + timedelta(days=3)).strftime("%Y-%m-%d")
    client = FakeGroqClient([
        FakeCompletionResponse(content="Thank you. What new date and time would you like?"),
        FakeCompletionResponse(
            content=f"Your appointment will be moved to {d_future} at 2:00 PM PKT. Please confirm (yes/no)."
        ),
    ])
    agent = Agent(client=client)

    agent.handle_message("sess-resched-sum", "I want to reschedule APT-H7K9X2, my email is customer@example.com")
    res = agent.handle_message("sess-resched-sum", f"{d_future} at 2:00 PM")

    assert "please confirm (yes/no)" in res["reply"].lower()
    assert "phone" not in res["reply"].lower()
    assert "share your" not in res["reply"].lower()


def test_bare_affirmative_mid_flow_gives_contextual_clarify_not_menu(temp_db):
    """Bare yes/ok mid-flow after a time/date prompt asks a contextual question instead of the top-level menu."""
    client = FakeGroqClient([
        FakeCompletionResponse(content="We have 11:00 AM, 12:00 PM, and 2:00 PM available. Which time works best for you?"),
    ])
    agent = Agent(client=client)

    r1 = agent.handle_message("sess-mid-ctx", "Check slots for tomorrow")
    assert "which time" in r1["reply"].lower()
    assert len(client.recorded_calls) == 1

    for bare in ("yes", "ok", "haan", "ji", "sure"):
        r_bare = agent.handle_message("sess-mid-ctx", bare)
        assert r_bare["escalated"] is False
        assert r_bare["tool_calls"] == []
        assert len(client.recorded_calls) == 1
        assert r_bare["reply"] == "Which time slot would you like?"
        assert "book, reschedule or cancel" not in r_bare["reply"].lower()


# ==============================================================================
# 12. Escalation Allow-List, Filler Normalizer & Reschedule Summary Tests
# ==============================================================================
def test_normalize_leading_fillers_unit():
    """normalize_leading_fillers strips leading whole fillers only when real content remains, never 'no'/'nahi'."""
    from app.agent import normalize_leading_fillers

    assert normalize_leading_fillers("okay no problem 4:00 PM") == "4:00 PM"
    assert normalize_leading_fillers("theek hai 4 baje") == "4 baje"
    assert normalize_leading_fillers("no 4 PM") == "no 4 PM"
    assert normalize_leading_fillers("nahi") == "nahi"
    assert normalize_leading_fillers("I want to book RAG Systems") == "I want to book RAG Systems"


def test_leading_filler_normalized_and_reaches_next_step_even_after_tool_use_failed(temp_db, monkeypatch):
    """'okay no problem 4:00 PM' reaches next step without escalation, even if Tier 1 raises tool_use_failed."""
    monkeypatch.setattr("app.agent.time.sleep", lambda *_: None)
    err_tuf = _MockGroqHttpError(
        "Failed to call a function",
        status_code=400,
        body={"error": {"code": "tool_use_failed"}},
    )
    client = FakeGroqClient([
        err_tuf,
        FakeCompletionResponse(content="Got 4:00 PM. Could you please share your phone number?"),
    ])
    agent = Agent(client=client)

    res = agent.handle_message("sess-filler-tuf", "okay no problem 4:00 PM")
    assert res["escalated"] is False
    assert "trouble right now" not in res["reply"].lower()
    assert "phone number" in res["reply"].lower()
    # Normalized user text was sent to the model
    user_msgs_sent = [m["content"] for m in client.recorded_calls[0]["messages"] if m.get("role") == "user"]
    assert user_msgs_sent[-1] == "4:00 PM"


def test_escalate_to_human_blocked_on_polite_filler_and_allowed_on_human_request(temp_db):
    """escalate_to_human is blocked on 'no problem'/'theek hai' (escalated=0) and allowed on explicit human requests."""
    # 1) Blocked on "no problem, I want to book" when model wrongly tries escalate_to_human
    client_blocked = FakeGroqClient([
        FakeCompletionResponse(
            tool_calls=[FakeToolCall("call_bad_esc", "escalate_to_human", json.dumps({"reason": "filler"}))]
        ),
        FakeCompletionResponse(content="How can I help you with your appointment?"),
    ])
    agent_b = Agent(client=client_blocked)
    res_b = agent_b.handle_message("sess-esc-blocked", "no problem, what are your hours?")
    assert res_b["escalated"] is False
    # Verify tool result sent back to model
    tool_msgs = [m for m in client_blocked.recorded_calls[1]["messages"] if m.get("role") == "tool"]
    assert "Escalation not needed. Continue helping the user." in tool_msgs[0]["content"]
    with get_db(db_path=temp_db) as conn:
        row = conn.execute("SELECT escalated FROM call_logs WHERE session_id = ?", ("sess-esc-blocked",)).fetchone()
        assert row["escalated"] == 0

    # 2) Allowed on explicit English & Roman Urdu human requests (including filler + human request)
    for idx, msg in enumerate([
        "connect me to a human",
        "mujhe insaan se baat karni hai",
        "agent se baat karao",
        "no problem, but connect me to a human",
    ]):
        sid = f"sess-esc-ok-{idx}"
        client_ok = FakeGroqClient([
            FakeCompletionResponse(
                tool_calls=[FakeToolCall(f"call_ok_{idx}", "escalate_to_human", json.dumps({"reason": "User asked for human"}))]
            ),
            FakeCompletionResponse(content="Connecting you to a human specialist."),
        ])
        agent_ok = Agent(client=client_ok)
        res_ok = agent_ok.handle_message(sid, msg)
        assert res_ok["escalated"] is True, f"Expected escalation for: {msg}"
        with get_db(db_path=temp_db) as conn:
            row = conn.execute("SELECT escalated FROM call_logs WHERE session_id = ?", (sid,)).fetchone()
            assert row["escalated"] == 1


def test_filler_only_and_pending_confirmation_no_problem(temp_db):
    """Filler-only with nothing pending gets deterministic reply (0 LLM calls); 'no problem' on pending confirm asks yes/no."""
    client = FakeGroqClient([
        FakeCompletionResponse(
            content="Please confirm (yes/no) your RAG Systems booking for Alice on 2026-12-26 at 2:00 PM."
        ),
    ])
    agent = Agent(client=client)

    # 1) Filler-only with nothing pending
    for filler in ("no problem", "theek hai"):
        r_f = agent.handle_message(f"sess-filler-{filler}", filler)
        assert r_f["escalated"] is False
        assert r_f["reply"] == "Sure. Would you like to book, reschedule or cancel an appointment?"
        assert len(client.recorded_calls) == 0

    # 2) Set pending_confirmation=True on a session, then send "no problem"
    agent.handle_message("sess-pend-filler", "Confirm my summary for Alice on 2026-12-26 at 2:00 PM, 03001234567, customer@example.com")
    assert len(client.recorded_calls) == 1

    r_np = agent.handle_message("sess-pend-filler", "no problem")
    assert r_np["escalated"] is False
    assert r_np["reply"] == "Please answer yes to confirm or no to cancel."
    assert len(client.recorded_calls) == 1


def test_reschedule_summary_after_verification_built_in_code_no_phone_or_email(temp_db):
    """Verified reschedule with user_confirmed=False returns code-built fixed template without phone/email requests."""
    from app.tools import book_appointment, get_now_pkt

    d1 = (get_now_pkt() + timedelta(days=5)).strftime("%Y-%m-%d")
    d2 = (get_now_pkt() + timedelta(days=6)).strftime("%Y-%m-%d")
    b = book_appointment("Zara Ali", "03001234567", "customer@example.com", "RAG Systems", d1, "11:00", db_path=temp_db)
    ref = b["data"]["reference_code"]

    unconf_args = {
        "reference_code": ref,
        "verification_contact": "customer@example.com",
        "new_date": d2,
        "new_time_slot": "15:00",
        "user_confirmed": False,
    }
    client = FakeGroqClient([
        FakeCompletionResponse(tool_calls=[FakeToolCall("call_r_sum", "reschedule_appointment", json.dumps(unconf_args))]),
    ])
    agent = Agent(client=client)
    res = agent.handle_message("sess-r-code-sum", f"Reschedule {ref}, email customer@example.com, to {d2} at 3:00 PM")

    assert "Reply yes to confirm or no to cancel." in res["reply"]
    assert ref in res["reply"]
    assert "phone" not in res["reply"].lower()
    assert "email" not in res["reply"].lower()


# ==============================================================================
# 14. Deterministic Booking State Machine (app/booking_flow.py) Tests
# ==============================================================================
def test_deterministic_booking_full_flow_without_llm(temp_db):
    """Full 6-field booking completes deterministically even if LLM always raises, and second 'yes' does nothing."""
    from app.tools import get_now_pkt

    class FailingClient:
        def __init__(self):
            self.calls = 0

            class _Completions:
                def __init__(self, outer):
                    self.outer = outer

                def create(self, **kwargs):
                    self.outer.calls += 1
                    raise RuntimeError("LLM should not be called during deterministic booking")

            class _Chat:
                def __init__(self, outer):
                    self.completions = _Completions(outer)

            self.chat = _Chat(self)

    future_date = (get_now_pkt() + timedelta(days=3)).strftime("%Y-%m-%d")
    client = FailingClient()
    agent = Agent(client=client)
    sid = "sess-det-book-full"

    r1 = agent.handle_message(sid, "I want to book an appointment")
    assert r1["escalated"] is False
    assert "name" in r1["reply"].lower()

    r2 = agent.handle_message(sid, "Abdullah")
    assert "service" in r2["reply"].lower()

    r3 = agent.handle_message(sid, "Agentic Workflows")
    assert "which day works for you" in r3["reply"].lower()

    r4 = agent.handle_message(sid, future_date)
    assert "time" in r4["reply"].lower()

    r5 = agent.handle_message(sid, "8 PM")
    assert "phone" in r5["reply"].lower()

    r6 = agent.handle_message(sid, "0300 123 4567")
    assert "email" in r6["reply"].lower()

    r7 = agent.handle_message(sid, "abdullah at gmail dot com")
    assert "Please confirm (yes/no)." in r7["reply"]
    assert "Abdullah" in r7["reply"]
    assert "Agentic Workflows" in r7["reply"]
    assert "8:00 PM \u2013 9:00 PM PKT" in r7["reply"]
    assert "+923001234567" in r7["reply"]
    assert "abdullah@gmail.com" in r7["reply"]

    r8 = agent.handle_message(sid, "yes")
    assert r8["escalated"] is False
    assert r8["booking"] is not None
    ref = r8["booking"]["reference_code"]
    assert ref in r8["reply"]
    assert client.calls == 0

    # State is cleared after booking, so a second 'yes' does not book again
    r9 = agent.handle_message(sid, "yes")
    assert r9["booking"] is None
    assert client.calls == 0

    with get_db(db_path=temp_db) as conn:
        count = conn.execute("SELECT COUNT(*) FROM appointments WHERE status='booked'").fetchone()[0]
        assert count == 1
        # Verify call_logs masked PII
        logs = conn.execute("SELECT transcript FROM call_logs WHERE session_id=?", (sid,)).fetchall()
        combined_logs = "\n".join(row["transcript"] for row in logs)
        assert "03001234567" not in combined_logs
        assert "abdullah@gmail.com" not in combined_logs


def test_deterministic_booking_validation_errors_and_slot_taken_recovery(temp_db):
    """Invalid inputs re-ask only that field; booked slots offer available alternatives while keeping other fields."""
    from app.tools import book_appointment, get_now_pkt

    future_date = (get_now_pkt() + timedelta(days=4)).strftime("%Y-%m-%d")
    book_appointment("Existing User", "03009998877", "existing@example.com", "RAG Systems", future_date, "16:00", db_path=temp_db)

    agent = Agent(client=FakeGroqClient([]))
    sid = "sess-det-val"

    agent.handle_message(sid, "booking karni hai")
    # Invalid name (digits / booking words)
    r_bad_name = agent.handle_message(sid, "Ali 123")
    assert "name" in r_bad_name["reply"].lower()
    r_bad_name2 = agent.handle_message(sid, "book appointment")
    assert "name" in r_bad_name2["reply"].lower()

    r_ok_name = agent.handle_message(sid, "Sara Khan")
    assert "service" in r_ok_name["reply"].lower()

    # Unknown service
    r_bad_svc = agent.handle_message(sid, "Blockchain Magic")
    assert "unknown service" in r_bad_svc["reply"].lower()

    r_ok_svc = agent.handle_message(sid, "RAG")
    assert "which day works for you" in r_ok_svc["reply"].lower()

    # Past date rejected
    r_past = agent.handle_message(sid, "2020-01-01")
    assert "already passed" in r_past["reply"].lower() or "past" in r_past["reply"].lower()

    r_ok_date = agent.handle_message(sid, future_date)
    assert "time" in r_ok_date["reply"].lower()

    # Out-of-hours and non-hour rejected
    r_ooh = agent.handle_message(sid, "10:00 AM")
    assert "business hours" in r_ooh["reply"].lower()
    r_half = agent.handle_message(sid, "1:30 PM")
    assert "whole-hour" in r_half["reply"].lower()

    # Booked slot (4:00 PM) rejected with available alternatives
    r_taken = agent.handle_message(sid, "4")
    assert "not available" in r_taken["reply"].lower()
    assert "5:00 PM" in r_taken["reply"]

    # Choose open slot 5:00 PM
    r_ok_time = agent.handle_message(sid, "5")
    assert "phone" in r_ok_time["reply"].lower()

    # Bad phone
    r_bad_phone = agent.handle_message(sid, "123")
    assert "valid phone number" in r_bad_phone["reply"].lower()

    r_ok_phone = agent.handle_message(sid, "0300-1234567")
    assert "email" in r_ok_phone["reply"].lower()

    # Tier A typo domain email rejects with suggestion
    r_typo = agent.handle_message(sid, "sara@gmial.com")
    assert "did you mean @gmail.com" in r_typo["reply"].lower()

    r_ok_email = agent.handle_message(sid, "sara@example.com")
    assert "Please confirm (yes/no)." in r_ok_email["reply"]
    assert "Sara Khan" in r_ok_email["reply"]
    assert "RAG Systems" in r_ok_email["reply"]


def test_deterministic_booking_change_field_refusal_escape_and_interruption(temp_db):
    """Test changing time after summary, 'no' refusal, escape word reset, and mid-flow interruption question."""
    from app.tools import get_now_pkt

    future_date = (get_now_pkt() + timedelta(days=5)).strftime("%Y-%m-%d")

    # 1) Change field after summary & confirm with 'haan'
    agent1 = Agent(client=FakeGroqClient([]))
    sid1 = "sess-det-change"
    agent1.handle_message(sid1, "I'd like to book an appointment for Custom AI Solutions.")
    agent1.handle_message(sid1, "Bilal Ahmed")
    agent1.handle_message(sid1, future_date)
    agent1.handle_message(sid1, "11:00 AM")
    agent1.handle_message(sid1, "03001234567")
    r_sum = agent1.handle_message(sid1, "bilal@example.com")
    assert "11:00 AM \u2013 12:00 PM PKT" in r_sum["reply"]

    r_chg = agent1.handle_message(sid1, "change the time to 5 PM")
    assert "5:00 PM \u2013 6:00 PM PKT" in r_chg["reply"]
    assert "Please confirm (yes/no)." in r_chg["reply"]

    r_conf = agent1.handle_message(sid1, "haan")
    assert r_conf["booking"] is not None
    assert r_conf["booking"]["time_slot"] == "17:00"

    # 2) Refusal with 'no' clears state
    agent2 = Agent(client=FakeGroqClient([]))
    sid2 = "sess-det-no"
    agent2.handle_message(sid2, "RAG")
    agent2.handle_message(sid2, "Hina")
    agent2.handle_message(sid2, future_date)
    agent2.handle_message(sid2, "2 PM")
    agent2.handle_message(sid2, "03001234567")
    agent2.handle_message(sid2, "hina@example.com")
    r_no = agent2.handle_message(sid2, "no")
    assert "canceled" in r_no["reply"].lower()
    assert agent2.booking_flow.get_state_snapshot(sid2).active is False

    # 3) Escape word resets state
    agent3 = Agent(client=FakeGroqClient([]))
    sid3 = "sess-det-esc"
    agent3.handle_message(sid3, "I want to book")
    r_esc = agent3.handle_message(sid3, "chhor do")
    assert "canceled" in r_esc["reply"].lower()
    assert agent3.booking_flow.get_state_snapshot(sid3).active is False

    # 4) Interruption question mid-flow calls LLM then re-asks open field
    client4 = FakeGroqClient([FakeCompletionResponse(content="We are open 11:00 AM to 9:00 PM PKT.")])
    agent4 = Agent(client=client4)
    sid4 = "sess-det-int"
    agent4.handle_message(sid4, "I want to book")
    agent4.handle_message(sid4, "Omar")
    agent4.handle_message(sid4, "Workflow Automation")
    r_int = agent4.handle_message(sid4, "What are your hours?")
    assert "11:00 AM to 9:00 PM PKT" in r_int["reply"]
    assert "which day works for you" in r_int["reply"].lower()
    assert agent4.booking_flow.get_state_snapshot(sid4).name == "Omar"
    assert agent4.booking_flow.get_state_snapshot(sid4).service == "Workflow Automation"


def test_tool_use_failed_every_turn_replay_booking_no_outage_no_escalation(temp_db, monkeypatch):
    """Replay full booking with mock LLM raising tool_use_failed on every call; 0 escalations, 1 RAG Systems booking."""
    from app.tools import get_now_pkt

    monkeypatch.setattr("app.agent.time.sleep", lambda *_: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    future_date = (get_now_pkt() + timedelta(days=5)).strftime("%Y-%m-%d")
    tuf_err = _MockGroqHttpError(
        "Failed to call a function",
        status_code=400,
        body={"error": {"code": "tool_use_failed"}},
    )
    client = FakeGroqClient([tuf_err] * 50)
    gemini_client = FakeGeminiClient([tuf_err] * 10)
    agent = Agent(client=client, gemini_client=gemini_client)
    sid = "sess-tuf-replay-all"

    turns = [
        ("I want to book an appointment", "what name should i put the booking under"),
        ("Tariq Mehmood", "which service do you need"),
        ("RAG Systems", "which day works for you"),
        (future_date, "pick a time on"),
        ("8:00 PM", "phone"),
        ("03001234567", "email"),
        ("customer@example.com", "Please confirm (yes/no)."),
        ("yes", "APT-"),
    ]
    seen_service_given = False
    for msg, expected_substr in turns:
        res = agent.handle_message(sid, msg)
        assert "i'm having trouble right now" not in res["reply"].lower()
        assert res["escalated"] is False
        if seen_service_given and expected_substr not in ("Please confirm (yes/no).", "APT-"):
            assert "which service would you like" not in res["reply"].lower()
        if msg == "RAG Systems":
            seen_service_given = True
        assert expected_substr in res["reply"] or expected_substr in res["reply"].lower()

    with get_db(db_path=temp_db) as conn:
        rows = conn.execute("SELECT * FROM appointments WHERE status = 'booked'").fetchall()
        assert len(rows) == 1
        assert rows[0]["service_type"] == "RAG Systems"
        logs = conn.execute("SELECT transcript, escalated FROM call_logs WHERE session_id = ?", (sid,)).fetchall()
        assert all(r["escalated"] == 0 for r in logs)
        combined = "\n".join(r["transcript"] for r in logs)
        assert "03001234567" not in combined
        assert "customer@example.com" not in combined


def test_tool_use_failed_partial_turns_and_slot_taken_between_summary_and_yes(temp_db, monkeypatch):
    """tool_use_failed on interruption turn keeps state and re-asks open field; slot taken before 'yes' re-asks time."""
    from app.tools import book_appointment, get_now_pkt

    monkeypatch.setattr("app.agent.time.sleep", lambda *_: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    future_date = (get_now_pkt() + timedelta(days=6)).strftime("%Y-%m-%d")
    tuf_err = _MockGroqHttpError(
        "Failed to call a function",
        status_code=400,
        body={"error": {"code": "tool_use_failed"}},
    )
    client = FakeGroqClient([tuf_err] * 12)
    gemini_client = FakeGeminiClient([tuf_err] * 6)
    agent = Agent(client=client, gemini_client=gemini_client)
    sid = "sess-tuf-partial"

    agent.handle_message(sid, "I want to book an appointment")
    agent.handle_message(sid, "Nadia Khan")
    agent.handle_message(sid, "RAG Systems")
    # Interruption where LLM fails with tool_use_failed -> never escalates, re-asks open date field
    r_int = agent.handle_message(sid, "What are your hours?")
    assert r_int["escalated"] is False
    assert "i'm having trouble right now" not in r_int["reply"].lower()
    assert "which day works for you" in r_int["reply"].lower()

    agent.handle_message(sid, future_date)
    agent.handle_message(sid, "8:00 PM")
    agent.handle_message(sid, "03001234567")
    r_sum = agent.handle_message(sid, "customer@example.com")
    assert "Please confirm (yes/no)." in r_sum["reply"]

    # Another user books the 20:00 slot before this user says "yes"
    book_appointment("Other User", "03009998877", "other@example.com", "RAG Systems", future_date, "20:00", db_path=temp_db)

    r_race = agent.handle_message(sid, "yes")
    assert r_race["escalated"] is False
    assert r_race["booking"] is None
    assert "already booked" in r_race["reply"].lower()
    assert "which time slot would you like" in r_race["reply"].lower()

    # Pick another slot and confirm
    r_new_time = agent.handle_message(sid, "7:00 PM")
    assert "7:00 PM \u2013 8:00 PM PKT" in r_new_time["reply"]
    r_done = agent.handle_message(sid, "yes")
    assert r_done["booking"] is not None
    assert r_done["booking"]["time_slot"] == "19:00"


def test_config_error_model_not_found_sets_degraded_on_health_and_no_pii_in_logs(temp_db, monkeypatch, caplog):
    """model_not_found is classified as outage/config error, sets agent.degraded=True on /health, and logs no PII."""
    import logging
    from fastapi.testclient import TestClient
    from app.main import app

    monkeypatch.setattr("app.agent.time.sleep", lambda *_: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    cfg_err = _MockGroqHttpError(
        "The model `bad-model-name` does not exist",
        status_code=404,
        body={"error": {"code": "model_not_found"}},
    )
    client = FakeGroqClient([cfg_err] * 6)
    gemini_client = FakeGeminiClient([cfg_err] * 3)
    agent = Agent(client=client, gemini_client=gemini_client)
    app.state.agent = agent

    with caplog.at_level(logging.ERROR):
        res = agent.handle_message("sess-cfg-err", "What are your hours? Call me 03001234567 or customer@example.com")

    assert res["escalated"] is True
    assert res["reply"] == "I'm having trouble right now, our team will contact you"
    assert agent.degraded is True
    assert any("category=outage" in rec.message and "error_code=model_not_found" in rec.message for rec in caplog.records)

    log_blob = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "03001234567" not in log_blob
    assert "customer@example.com" not in log_blob

    tc = TestClient(app)
    health_resp = tc.get("/health")
    assert health_resp.status_code == 200
    hdata = health_resp.json()
    assert hdata["degraded"] is True
    assert "03001234567" not in health_resp.text
    assert "customer@example.com" not in health_resp.text


# ==============================================================================
# 15. Strict Phone Validation (app/validation.py) Tests
# ==============================================================================
@pytest.mark.parametrize(
    "raw,expected",
    [
        ("03001234567", "+923001234567"),
        ("0300-123-4567", "+923001234567"),
        ("+92 300 1234567", "+923001234567"),
        ("923001234567", "+923001234567"),
        ("00923001234567", "+923001234567"),
        ("+14155552671", "+14155552671"),
        ("0313344858", None),
        ("030012345678", None),
        ("0300abcdefg", None),
        ("12345", None),
        ("+0123456789", None),
        ("14155552671", None),
        ("", None),
    ],
)
def test_strict_normalize_phone_cases(raw, expected):
    """Verify app.validation.normalize_phone accepts valid Pakistani/E.164 numbers and rejects malformed ones."""
    from app.validation import normalize_phone

    assert normalize_phone(raw) == expected


def test_booking_flow_rejects_10_digit_phone_helps_after_3_attempts_and_does_not_lockout(temp_db, caplog):
    """0313344858 is rejected on phone step, keeps state, doesn't log raw input or increment lockout, and offers help after 3 failures."""
    import logging
    from app.security import verification_lockout
    from app.tools import get_now_pkt

    future_date = (get_now_pkt() + timedelta(days=4)).strftime("%Y-%m-%d")
    agent = Agent(client=FakeGroqClient([]))
    sid = "sess-strict-phone-flow"

    agent.handle_message(sid, "I want to book an appointment")
    agent.handle_message(sid, "Bilal Tariq")
    agent.handle_message(sid, "RAG Systems")
    agent.handle_message(sid, future_date)
    agent.handle_message(sid, "4:00 PM")

    expected_err = (
        "Please provide a valid phone number (for example, an 11-digit Pakistani number "
        "like 03XXXXXXXXX or +923XXXXXXXXX). For an international number, start with + "
        "and the country code."
    )

    with caplog.at_level(logging.INFO):
        r_bad1 = agent.handle_message(sid, "0313344858")
        assert expected_err in r_bad1["reply"]
        assert "email" not in r_bad1["reply"].lower()
        assert r_bad1["escalated"] is False

        snap = agent.booking_flow.get_state_snapshot(sid)
        assert snap.expected_field == "phone"
        assert snap.phone is None
        assert snap.name == "Bilal Tariq"
        assert snap.service == "RAG Systems"

        r_bad2 = agent.handle_message(sid, "12345")
        assert expected_err in r_bad2["reply"]
        assert "connect you with a person" not in r_bad2["reply"].lower()

        r_bad3 = agent.handle_message(sid, "0300abcdefg")
        assert expected_err in r_bad3["reply"]
        assert "If you are having trouble, you can ask me to connect you with a person." in r_bad3["reply"]

    # Invalid phone attempts never logged raw and never increment verification lockout
    assert "0313344858" not in caplog.text
    is_locked, _ = verification_lockout.is_locked(sid, "127.0.0.1")
    assert is_locked is False

    # Valid phone advances to email and stores +923001234567
    r_ok = agent.handle_message(sid, "03001234567")
    assert "email" in r_ok["reply"].lower()
    assert agent.booking_flow.get_state_snapshot(sid).phone == "+923001234567"

    r_sum = agent.handle_message(sid, "customer@example.com")
    assert "+923001234567" in r_sum["reply"]
    assert "Please confirm (yes/no)." in r_sum["reply"]


def test_mock_llm_invalid_phone_rejected_at_tool_layer_no_db_row(temp_db):
    """If LLM calls book_appointment with an invalid phone, tool layer rejects it and writes nothing to DB."""
    from app.tools import get_now_pkt

    future_date = (get_now_pkt() + timedelta(days=5)).strftime("%Y-%m-%d")
    bad_args = {
        "customer_name": "Zain Ali",
        "customer_phone": "0313344858",
        "customer_email": "customer@example.com",
        "service_type": "RAG Systems",
        "date": future_date,
        "time_slot": "15:00",
        "user_confirmed": True,
    }
    client = FakeGroqClient([
        FakeCompletionResponse(tool_calls=[FakeToolCall("call_bad_ph", "book_appointment", json.dumps(bad_args))]),
        FakeCompletionResponse(content="Please provide a valid 11-digit Pakistani or international phone number."),
    ])
    agent = Agent(client=client)
    res = agent.handle_message("sess-llm-bad-ph", "Yes, confirm my details 0313344858 customer@example.com")
    assert res["booking"] is None

    with get_db(db_path=temp_db) as conn:
        count = conn.execute("SELECT COUNT(*) FROM appointments").fetchone()[0]
        assert count == 0


def test_legacy_and_normalized_phone_verification_cross_format_and_masking(temp_db):
    """Legacy 03001234567 row can be rescheduled/cancelled with +923001234567 and vice versa; mask_phone handles +92 and E.164."""
    from app.tools import book_appointment, cancel_appointment, get_now_pkt, mask_phone, reschedule_appointment

    d1 = (get_now_pkt() + timedelta(days=5)).strftime("%Y-%m-%d")
    d2 = (get_now_pkt() + timedelta(days=6)).strftime("%Y-%m-%d")

    # 1) Legacy row stored as 03001234567
    with get_db(db_path=temp_db, write=True) as conn:
        conn.execute(
            """
            INSERT INTO appointments (
                reference_code, customer_name, customer_phone, customer_email,
                service_type, date, time_slot, status, created_at
            ) VALUES ('APT-LEG01', 'Legacy User', '03001234567', 'customer@example.com', 'RAG Systems', ?, '11:00', 'booked', '2026-12-21T00:00:00Z')
            """,
            (d1,),
        )

    r_resched = reschedule_appointment("APT-LEG01", "+923001234567", d2, "14:00", db_path=temp_db)
    assert r_resched["success"] is True
    new_ref = r_resched["data"]["new_reference_code"]

    r_cancel = cancel_appointment(new_ref, "923001234567", db_path=temp_db)
    assert r_cancel["success"] is True

    # 2) New booking stored as +923001234567 verified with 03001234567
    b2 = book_appointment("Modern User", "03001234567", "customer@example.com", "RAG Systems", d1, "12:00", db_path=temp_db)
    assert b2["success"] is True
    ref2 = b2["data"]["reference_code"]
    with get_db(db_path=temp_db) as conn:
        stored = conn.execute("SELECT customer_phone FROM appointments WHERE reference_code=?", (ref2,)).fetchone()[0]
        assert stored == "+923001234567"
    assert cancel_appointment(ref2, "03001234567", db_path=temp_db)["success"] is True

    # 3) Masking checks
    assert mask_phone("+923001234567") == "0300-XXXXXXX"
    assert "4155552671" not in mask_phone("+14155552671")
    assert "+923001234567" not in mask_pii_in_text("Phone: +923001234567")
    assert "+14155552671" not in mask_pii_in_text("Phone: +14155552671")


# ==============================================================================
# 16. Slot-Pick -> Quick-Reply State-Reset & Multi-Order Booking Flow Tests
# ==============================================================================
def test_check_slots_pick_then_quick_reply_preserves_state_and_completes(temp_db):
    """
    Repro regression test:
    1. "I'd like the 6:00 PM slot on <date>" -> stores date+time, asks for name.
    2. "Test User" -> stores name, asks for service.
    3. "I'd like to book an appointment for RAG Systems." -> merges service, does NOT reset name/date/time, asks for phone.
    4. "03001234567" -> asks for email.
    5. "customer@example.com" -> shows summary.
    6. "yes" -> books once with Test User, RAG Systems, <date>, 18:00.
    LLM mock must NOT be called.
    """
    from app.tools import get_now_pkt

    target_date = (get_now_pkt() + timedelta(days=1)).strftime("%Y-%m-%d")
    client = FakeGroqClient([])  # Any LLM call would fail with IndexError
    agent = Agent(client=client)
    sid = "sess-repro-slot-pick"

    r1 = agent.handle_message(sid, f"I'd like the 6:00 PM slot on {target_date}")
    assert r1["escalated"] is False
    assert "name" in r1["reply"].lower()
    assert len(client.recorded_calls) == 0

    r2 = agent.handle_message(sid, "Test User")
    assert "service" in r2["reply"].lower()

    r3 = agent.handle_message(sid, "I'd like to book an appointment for RAG Systems.")
    assert "valid date" not in r3["reply"].lower()
    assert "name" not in r3["reply"].lower()
    assert "phone" in r3["reply"].lower()

    r4 = agent.handle_message(sid, "03001234567")
    assert "email" in r4["reply"].lower()

    r5 = agent.handle_message(sid, "customer@example.com")
    assert "Please confirm (yes/no)." in r5["reply"]
    assert "Test User" in r5["reply"]
    assert "RAG Systems" in r5["reply"]
    assert target_date in r5["reply"]
    assert "6:00 PM \u2013 7:00 PM PKT" in r5["reply"]

    r6 = agent.handle_message(sid, "yes")
    assert r6["booking"] is not None
    assert r6["booking"]["customer_name"] == "Test User"
    assert r6["booking"]["service_type"] == "RAG Systems"
    assert r6["booking"]["date"] == target_date
    assert r6["booking"]["time_slot"] == "18:00"
    assert len(client.recorded_calls) == 0


@pytest.mark.parametrize("step", ["name", "date", "time", "phone", "email"])
def test_service_quick_reply_mid_flow_updates_only_service_and_keeps_state(temp_db, step):
    """Sending 'I'd like to book an appointment for <Service>.' at any step keeps stored fields and updates service."""
    from app.tools import get_now_pkt

    target_date = (get_now_pkt() + timedelta(days=2)).strftime("%Y-%m-%d")
    client = FakeGroqClient([])
    agent = Agent(client=client)
    sid = f"sess-qr-step-{step}"

    if step == "name":
        agent.handle_message(sid, f"I'd like the 6:00 PM slot on {target_date}")
        r = agent.handle_message(sid, "I'd like to book an appointment for Custom AI Solutions.")
        snap = agent.booking_flow.get_state_snapshot(sid)
        assert snap.service == "Custom AI Solutions"
        assert snap.date == target_date
        assert snap.time == "18:00"
        assert "name" in r["reply"].lower()
    elif step == "date":
        agent.handle_message(sid, "I want to book")
        agent.handle_message(sid, "Test User")
        agent.handle_message(sid, "RAG Systems")
        r = agent.handle_message(sid, "I'd like to book an appointment for Custom AI Solutions.")
        snap = agent.booking_flow.get_state_snapshot(sid)
        assert snap.name == "Test User"
        assert snap.service == "Custom AI Solutions"
        assert "date" in r["reply"].lower()
    elif step == "time":
        agent.handle_message(sid, "I want to book")
        agent.handle_message(sid, "Test User")
        agent.handle_message(sid, "RAG Systems")
        agent.handle_message(sid, target_date)
        r = agent.handle_message(sid, "I'd like to book an appointment for Custom AI Solutions.")
        snap = agent.booking_flow.get_state_snapshot(sid)
        assert snap.name == "Test User"
        assert snap.date == target_date
        assert snap.service == "Custom AI Solutions"
        assert "time" in r["reply"].lower()
    elif step == "phone":
        agent.handle_message(sid, "I want to book")
        agent.handle_message(sid, "Test User")
        agent.handle_message(sid, "RAG Systems")
        agent.handle_message(sid, target_date)
        agent.handle_message(sid, "6:00 PM")
        r = agent.handle_message(sid, "I'd like to book an appointment for Custom AI Solutions.")
        snap = agent.booking_flow.get_state_snapshot(sid)
        assert snap.name == "Test User"
        assert snap.date == target_date
        assert snap.time == "18:00"
        assert snap.service == "Custom AI Solutions"
        assert "phone" in r["reply"].lower()
    elif step == "email":
        agent.handle_message(sid, "I want to book")
        agent.handle_message(sid, "Test User")
        agent.handle_message(sid, "RAG Systems")
        agent.handle_message(sid, target_date)
        agent.handle_message(sid, "6:00 PM")
        agent.handle_message(sid, "03001234567")
        r = agent.handle_message(sid, "I'd like to book an appointment for Custom AI Solutions.")
        snap = agent.booking_flow.get_state_snapshot(sid)
        assert snap.name == "Test User"
        assert snap.date == target_date
        assert snap.time == "18:00"
        assert snap.phone == "+923001234567"
        assert snap.service == "Custom AI Solutions"
        assert "email" in r["reply"].lower()

    assert len(client.recorded_calls) == 0


@pytest.mark.parametrize(
    "order_name,build_messages",
    [
        (
            "service_first",
            lambda d: [
                "I'd like to book an appointment for RAG Systems.",
                "Test User",
                d,
                "6:00 PM",
                "03001234567",
                "customer@example.com",
            ],
        ),
        (
            "slot_first",
            lambda d: [
                f"I'd like the 6:00 PM slot on {d}",
                "Test User",
                "RAG Systems",
                "03001234567",
                "customer@example.com",
            ],
        ),
        (
            "phone_early",
            lambda d: [
                "I want to book",
                "Test User",
                "RAG Systems and my phone is 03001234567",
                d,
                "6:00 PM",
                "customer@example.com",
            ],
        ),
        (
            "email_early",
            lambda d: [
                "I want to book",
                "Test User",
                "RAG Systems, email customer@example.com",
                d,
                "6:00 PM",
                "03001234567",
            ],
        ),
        (
            "multi_field",
            lambda d: [
                f"I want to book RAG Systems on {d} at 6:00 PM",
                "Test User",
                "03001234567 and customer@example.com",
            ],
        ),
    ],
)
def test_booking_flow_various_field_orders_end_with_identical_summary(temp_db, order_name, build_messages):
    """Regardless of field arrival order, booking_flow never re-asks stored fields and produces identical summary."""
    from app.tools import get_now_pkt

    target_date = (get_now_pkt() + timedelta(days=3)).strftime("%Y-%m-%d")
    client = FakeGroqClient([])
    agent = Agent(client=client)
    sid = f"sess-order-{order_name}"

    last_res = None
    for msg in build_messages(target_date):
        last_res = agent.handle_message(sid, msg)
        assert last_res["escalated"] is False

    assert last_res is not None
    assert "Name: Test User" in last_res["reply"]
    assert "Service: RAG Systems" in last_res["reply"]
    assert target_date in last_res["reply"]
    assert "Time: 6:00 PM \u2013 7:00 PM PKT" in last_res["reply"]
    assert "Phone: +923001234567" in last_res["reply"]
    assert "Email: customer@example.com" in last_res["reply"]
    assert "Please confirm (yes/no)." in last_res["reply"]
    assert len(client.recorded_calls) == 0


def test_booking_reset_phrases_name_guard_and_fresh_flow_after_completion(temp_db):
    """'start over'/'cancel this' reset state; name guard blocks non-names; post-booking starts fresh."""
    from app.tools import get_now_pkt

    target_date = (get_now_pkt() + timedelta(days=4)).strftime("%Y-%m-%d")
    client = FakeGroqClient([])
    agent = Agent(client=client)

    # 1) "start over" resets
    sid1 = "sess-reset-startover"
    agent.handle_message(sid1, f"I'd like the 6:00 PM slot on {target_date}")
    r_so = agent.handle_message(sid1, "start over")
    assert "canceled" in r_so["reply"].lower()
    assert agent.booking_flow.get_state_snapshot(sid1).active is False

    # 2) "cancel this" resets
    sid2 = "sess-reset-cancelthis"
    agent.handle_message(sid2, "I want to book")
    r_ct = agent.handle_message(sid2, "cancel this")
    assert "canceled" in r_ct["reply"].lower()
    assert agent.booking_flow.get_state_snapshot(sid2).active is False

    # 3) Name guard rejects service names, booking words, >4 words, digits, @
    sid3 = "sess-name-guard"
    agent.handle_message(sid3, "I want to book")
    for bad_name in (
        "Custom AI Solutions",
        "I want to book an appointment",
        "One Two Three Four Five",
        "Ali 99",
        "ali@example.com",
    ):
        agent.handle_message(sid3, bad_name)
        assert agent.booking_flow.get_state_snapshot(sid3).name is None

    # 4) Fresh flow after completed booking
    sid4 = "sess-fresh-after-book"
    for msg in (
        f"I'd like the 6:00 PM slot on {target_date}",
        "Test User",
        "RAG Systems",
        "03001234567",
        "customer@example.com",
        "yes",
    ):
        agent.handle_message(sid4, msg)

    r_new = agent.handle_message(sid4, "I'd like to book an appointment for Workflow Automation.")
    snap4 = agent.booking_flow.get_state_snapshot(sid4)
    assert snap4.active is True
    assert snap4.service == "Workflow Automation"
    assert snap4.name is None
    assert snap4.date is None
    assert "name" in r_new["reply"].lower()
    assert len(client.recorded_calls) == 0


def test_frontend_app_js_reuses_same_session_id_across_all_chat_paths():
    """Verify static/app.js stores session_id from response and reuses it across /chat, pills, and slot chips."""
    from pathlib import Path

    js_text = Path("static/app.js").read_text(encoding="utf-8")
    assert 'const SESSION_KEY = "appointment_agent_session_id"' in js_text
    assert "let sessionId = sessionStorage.getItem(SESSION_KEY)" in js_text
    assert "if (sessionId) payload.session_id = sessionId" in js_text
    assert "sessionStorage.setItem(SESSION_KEY, sessionId)" in js_text
    # Service pills and slot chips both route through sendMessage(...)
    assert "await sendMessage(`I'd like to book an appointment for ${serviceName}.`)" in js_text
    assert 'action: "book_slot"' in js_text


# ==============================================================================
# 17. Deterministic Reschedule/Cancel Verification & Duplicate Prompt Tests
# ==============================================================================
def test_repro_reschedule_wrong_email_then_right_email_verifies_immediately(temp_db):
    """
    Step 0 Repro:
    1. Booking exists with +923001234567 and customer@example.com.
    2. User starts reschedule, gives ref, then gives wrong@example.com -> must return GENERIC_MISMATCH_MSG immediately, NOT ask for date/time.
    3. User gives wrong@example.com again -> generic mismatch.
    4. User gives customer@example.com -> verifies immediately, asks for new date and time, NO outage, NO escalation.
    """
    from app.tools import GENERIC_MISMATCH_MSG, book_appointment, get_now_pkt

    d1 = (get_now_pkt() + timedelta(days=2)).strftime("%Y-%m-%d")
    d2 = (get_now_pkt() + timedelta(days=3)).strftime("%Y-%m-%d")
    b = book_appointment("Repro User", "03001234567", "customer@example.com", "RAG Systems", d1, "14:00", db_path=temp_db)
    ref = b["data"]["reference_code"]

    client = FakeGroqClient([])  # Deterministic controller must not even need LLM
    agent = Agent(client=client)
    sid = "sess-repro-resched-verify"

    r1 = agent.handle_message(sid, f"I want to reschedule {ref}")
    assert r1["escalated"] is False
    assert "phone" in r1["reply"].lower() or "email" in r1["reply"].lower()

    r2 = agent.handle_message(sid, "wrong@example.com")
    assert r2["reply"] == GENERIC_MISMATCH_MSG
    assert r2["escalated"] is False
    assert "date" not in r2["reply"].lower()
    assert "rag systems" not in r2["reply"].lower()

    r3 = agent.handle_message(sid, "wrong@example.com")
    assert r3["reply"] == GENERIC_MISMATCH_MSG
    assert r3["escalated"] is False

    r4 = agent.handle_message(sid, "customer@example.com")
    assert r4["escalated"] is False
    assert "trouble right now" not in r4["reply"].lower()
    assert "date" in r4["reply"].lower() and "time" in r4["reply"].lower()

    r5 = agent.handle_message(sid, f"{d2} at 5:00 PM")
    assert "please confirm" in r5["reply"].lower() or "reply yes to confirm" in r5["reply"].lower()

    r6 = agent.handle_message(sid, "yes")
    assert r6["escalated"] is False
    assert r6["booking"] is not None
    assert r6["booking"]["date"] == d2
    assert r6["booking"]["time_slot"] == "17:00"


def test_repro_mid_booking_availability_question_no_duplicate_prompt(temp_db):
    """
    Step 0 Repro #5:
    When on the time step and user asks 'What time slots are available today?',
    answer deterministically in one template with NO duplicate time question and do NOT store today as booking date.
    """
    from app.tools import get_now_pkt

    future_date = (get_now_pkt() + timedelta(days=2)).strftime("%Y-%m-%d")
    client = FakeGroqClient([
        FakeCompletionResponse(content="Available slots today are 4:00 PM and 5:00 PM. Which time would you like?")
    ])
    agent = Agent(client=client)
    sid = "sess-repro-avail-dup"

    agent.handle_message(sid, "I want to book an appointment")
    agent.handle_message(sid, "Test User")
    agent.handle_message(sid, "RAG Systems")
    agent.handle_message(sid, future_date)

    r_avail = agent.handle_message(sid, "What time slots are available today?")
    assert r_avail["escalated"] is False
    # Must contain at most one question mark / time prompt
    assert r_avail["reply"].count("?") <= 1
    assert "What time slot would you like?" not in r_avail["reply"] or "Which time would you like?" not in r_avail["reply"]
    assert agent.booking_flow.get_state_snapshot(sid).date == future_date
    assert len(client.recorded_calls) == 0


def test_reschedule_cross_format_phone_clears_failures_and_masks_logs(temp_db, caplog):
    """Wrong attempts followed by cross-format phone (03001234567 vs +923001234567) clears failures and keeps escalated=0."""
    import logging
    from app.tools import GENERIC_MISMATCH_MSG, book_appointment, get_now_pkt

    d1 = (get_now_pkt() + timedelta(days=2)).strftime("%Y-%m-%d")
    d2 = (get_now_pkt() + timedelta(days=3)).strftime("%Y-%m-%d")
    b = book_appointment("Phone Cross", "+923001234567", "customer@example.com", "RAG Systems", d1, "12:00", db_path=temp_db)
    ref = b["data"]["reference_code"]

    agent = Agent(client=FakeGroqClient([]))
    sid = "sess-resched-phone-cross"

    with caplog.at_level(logging.INFO):
        agent.handle_message(sid, f"I want to reschedule {ref}")
        r_bad = agent.handle_message(sid, "wrong@example.com")
        assert r_bad["reply"] == GENERIC_MISMATCH_MSG
        assert "customer@example.com" not in r_bad["reply"]
        assert "03001234567" not in r_bad["reply"]

        # Malformed phone does NOT count as verification failure
        r_mal = agent.handle_message(sid, "0313344858")
        assert "valid phone" in r_mal["reply"].lower()

        # Matching phone in 03... format succeeds and clears failures
        r_ok = agent.handle_message(sid, "03001234567")
        assert "verified" in r_ok["reply"].lower()
        assert "date and time" in r_ok["reply"].lower()

        agent.handle_message(sid, f"{d2} at 3:00 PM")
        r_done = agent.handle_message(sid, "yes")
        assert r_done["escalated"] is False
        assert r_done["booking"] is not None

    assert "03001234567" not in caplog.text
    assert "customer@example.com" not in caplog.text
    with get_db(db_path=temp_db) as conn:
        logs = conn.execute("SELECT escalated, transcript FROM call_logs WHERE session_id=?", (sid,)).fetchall()
        assert all(r["escalated"] == 0 for r in logs)
        blob = "\n".join(r["transcript"] for r in logs)
        assert "03001234567" not in blob
        assert "customer@example.com" not in blob


def test_reschedule_and_cancel_lockout_with_controllable_clock_and_malformed_phone(temp_db, monkeypatch):
    """5 wrong values lock out even a correct 6th attempt until window expires; malformed phone doesn't count."""
    from app.security import verification_lockout
    from app.tools import GENERIC_MISMATCH_MSG, book_appointment, cancel_appointment, get_now_pkt, reschedule_appointment

    now_box = [10000.0]
    monkeypatch.setattr("app.security.time.time", lambda: now_box[0])

    d1 = (get_now_pkt() + timedelta(days=4)).strftime("%Y-%m-%d")
    b = book_appointment("Lockout User", "03001234567", "customer@example.com", "RAG Systems", d1, "13:00", db_path=temp_db)
    ref = b["data"]["reference_code"]

    agent = Agent(client=FakeGroqClient([]))

    # 1) Reschedule lockout: 4 wrong + 1 malformed (doesn't lock) + 1 wrong (5th -> locks)
    sid_r = "sess-lock-resched"
    verification_lockout.reset_session(sid_r)
    verification_lockout.reset_ref(ref)
    agent.handle_message(sid_r, f"I want to reschedule {ref}")
    for _ in range(4):
        assert agent.handle_message(sid_r, "wrong@example.com")["reply"] == GENERIC_MISMATCH_MSG
    # Malformed phone must not trigger lockout
    assert "valid phone" in agent.handle_message(sid_r, "0313344858")["reply"].lower()
    # Correct value still works at 4 failures
    sid_r_ok = "sess-lock-resched-4"
    agent.handle_message(sid_r_ok, f"I want to reschedule {ref}")
    for _ in range(4):
        agent.handle_message(sid_r_ok, "wrong@example.com")
    assert "verified" in agent.handle_message(sid_r_ok, "customer@example.com")["reply"].lower()

    # 5th failure on sid_r locks out even correct email
    assert agent.handle_message(sid_r, "wrong@example.com")["reply"] == GENERIC_MISMATCH_MSG
    r_locked = agent.handle_message(sid_r, "customer@example.com")
    assert "temporarily locked" in r_locked["reply"].lower()

    # Advance clock past 900s window -> unlocked
    now_box[0] += 905.0
    r_unlocked = agent.handle_message(sid_r, "customer@example.com")
    assert "verified" in r_unlocked["reply"].lower()

    # 2) Cancel flow: wrong->wrong->right cancels; 5 wrong locks out; direct tool rejects mismatch
    sid_c = "sess-cancel-verify"
    verification_lockout.reset_session(sid_c)
    verification_lockout.reset_ref(ref)
    agent.handle_message(sid_c, f"I want to cancel {ref}")
    assert agent.handle_message(sid_c, "wrong@example.com")["reply"] == GENERIC_MISMATCH_MSG
    assert agent.handle_message(sid_c, "wrong@example.com")["reply"] == GENERIC_MISMATCH_MSG
    r_c_ok = agent.handle_message(sid_c, "03001234567")
    assert "verified" in r_c_ok["reply"].lower()
    r_c_done = agent.handle_message(sid_c, "yes")
    assert "canceled" in r_c_done["reply"].lower()

    # Direct tool layer rejects mismatch
    b2 = book_appointment("Tool Check", "03001234567", "customer@example.com", "RAG Systems", d1, "15:00", db_path=temp_db)
    ref2 = b2["data"]["reference_code"]
    assert cancel_appointment(ref2, "wrong@example.com", db_path=temp_db)["success"] is False
    assert reschedule_appointment(ref2, "wrong@example.com", d1, "16:00", db_path=temp_db)["success"] is False


def test_repro_reschedule_3_turn_without_ref_on_turn1_rejects_near_miss_email(temp_db):
    """
    Step 0 Repro:
    Booking stored with user51@example.com.
    Turn 1: "I want to reschedule my appointment" (no ref code yet)
    Turn 2: "<APT-XXXXXX>"
    Turn 3: "user5@example.com" (near-miss wrong email)
    Must be handled by modify_flow (0 LLM calls), return GENERIC_MISMATCH_MSG,
    never ask for new date/time, and leave DB unchanged.
    """
    from app.tools import GENERIC_MISMATCH_MSG, book_appointment, get_now_pkt

    d1 = (get_now_pkt() + timedelta(days=2)).strftime("%Y-%m-%d")
    b = book_appointment("Near Miss", "03001234567", "user51@example.com", "RAG Systems", d1, "14:00", db_path=temp_db)
    ref = b["data"]["reference_code"]

    client = FakeGroqClient([])  # Any LLM call will raise IndexError
    agent = Agent(client=client)
    sid = "sess-repro-3turn-nearmiss"

    r1 = agent.handle_message(sid, "I want to reschedule my appointment")
    assert r1["escalated"] is False
    assert "reference" in r1["reply"].lower()

    r2 = agent.handle_message(sid, ref)
    assert r2["escalated"] is False
    assert "phone" in r2["reply"].lower() or "email" in r2["reply"].lower()

    r3 = agent.handle_message(sid, "user5@example.com")
    assert r3["reply"] == GENERIC_MISMATCH_MSG
    assert "new date" not in r3["reply"].lower()
    assert "reschedule to" not in r3["reply"].lower()
    assert len(client.recorded_calls) == 0


def test_verify_contact_near_misses_and_empty_inputs():
    """verify_contact rejects near-miss emails/phones, masked strings, plus-addressing, and empty/None inputs."""
    from app.tools import verify_contact

    rec = {"customer_phone": "+923001234567", "customer_email": "user51@example.com"}

    # Exact & case/whitespace passes
    assert verify_contact(rec, email="user51@example.com") is True
    assert verify_contact(rec, email="USER51@example.com") is True
    assert verify_contact(rec, email=" user51@example.com ") is True
    assert verify_contact(rec, phone="03001234567") is True
    assert verify_contact(rec, phone="+92 300 1234567") is True

    # Near-miss emails fail
    for bad_email in (
        "user5@example.com",
        "user512@example.com",
        "1user51@example.com",
        "user51@example.co",
        "user51+x@example.com",
        "u***@example.com",
        "",
        "   ",
        None,
    ):
        assert verify_contact(rec, email=bad_email) is False

    # Near-miss phones fail
    for bad_phone in (
        "03001234568",
        "0300123456",
        "",
        "   ",
        None,
    ):
        assert verify_contact(rec, phone=bad_phone) is False

    # Unsupplied phone never matches unset stored phone
    empty_rec = {"customer_phone": "", "customer_email": ""}
    assert verify_contact(empty_rec, phone="", email="") is False
    assert verify_contact(empty_rec, phone=None, email=None) is False
    assert verify_contact(None, phone="03001234567", email="user51@example.com") is False


def test_routing_active_booking_switches_to_modify_flow_and_cancel_3_turn_verification(temp_db):
    """
    Active booking_flow switches cleanly to modify_flow on reschedule intent without leaking email into booking_flow;
    3-turn cancel flow rejects user5@example.com and accepts user51@example.com.
    """
    from app.database import get_appointment_by_ref
    from app.tools import GENERIC_MISMATCH_MSG, book_appointment, cancel_appointment, get_now_pkt, reschedule_appointment

    d1 = (get_now_pkt() + timedelta(days=3)).strftime("%Y-%m-%d")
    b = book_appointment("Route User", "03001234567", "user51@example.com", "RAG Systems", d1, "11:00", db_path=temp_db)
    ref = b["data"]["reference_code"]

    # Direct tool checks with near-miss email
    assert cancel_appointment(ref, "user5@example.com", db_path=temp_db)["message"] == GENERIC_MISMATCH_MSG
    assert reschedule_appointment(ref, "user5@example.com", d1, "15:00", db_path=temp_db)["message"] == GENERIC_MISMATCH_MSG
    assert get_appointment_by_ref(ref, db_path=temp_db)["status"] == "booked"

    client = FakeGroqClient([])
    agent = Agent(client=client)

    # 1) Start booking flow, then switch to reschedule
    sid_r = "sess-switch-from-book"
    agent.handle_message(sid_r, "I want to book an appointment")
    agent.handle_message(sid_r, "Test User")
    r_sw1 = agent.handle_message(sid_r, "I want to reschedule my appointment")
    assert "reference" in r_sw1["reply"].lower()
    assert agent.booking_flow.is_active(sid_r) is False

    r_sw2 = agent.handle_message(sid_r, ref)
    assert "phone" in r_sw2["reply"].lower() or "email" in r_sw2["reply"].lower()

    r_sw3 = agent.handle_message(sid_r, "user5@example.com")
    assert r_sw3["reply"] == GENERIC_MISMATCH_MSG
    assert agent.booking_flow.get_state_snapshot(sid_r).email is None

    # 2) 3-turn cancel flow
    sid_c = "sess-cancel-3turn-nearmiss"
    r_c1 = agent.handle_message(sid_c, "I want to cancel my appointment")
    assert "reference" in r_c1["reply"].lower()
    r_c2 = agent.handle_message(sid_c, ref)
    assert "phone" in r_c2["reply"].lower() or "email" in r_c2["reply"].lower()
    r_c3 = agent.handle_message(sid_c, "user5@example.com")
    assert r_c3["reply"] == GENERIC_MISMATCH_MSG
    r_c4 = agent.handle_message(sid_c, "user51@example.com")
    assert "verified" in r_c4["reply"].lower()
    r_c5 = agent.handle_message(sid_c, "yes")
    assert "canceled" in r_c5["reply"].lower()
    assert get_appointment_by_ref(ref, db_path=temp_db)["status"] == "canceled"
    assert len(client.recorded_calls) == 0


# ==============================================================================
# 18. Confirmation-Step Inline Edits, Dynamic Routing, Edit Cap & Pushback Tests
# ==============================================================================
def _reach_booking_summary(agent: Agent, sid: str, target_date: str, time_str: str = "2:00 PM"):
    agent.handle_message(sid, "I want to book an appointment")
    agent.handle_message(sid, "Test User")
    agent.handle_message(sid, "RAG Systems")
    agent.handle_message(sid, target_date)
    agent.handle_message(sid, time_str)
    agent.handle_message(sid, "03000000000")
    return agent.handle_message(sid, "old@example.com")


def test_confirmation_inline_email_edit_skips_phone_and_requires_fresh_yes(temp_db):
    """
    Covers (a), (b), (d), (e), (f):
    - 'sorry email is wrong' at confirmation keeps other fields, asks ONLY email (never cancels).
    - Invalid new email is rejected with re-ask, keeping other fields.
    - Valid new email goes straight to 'Please confirm (yes/no).' without re-asking phone.
    - Same-message correction ('email is wrong, it's new@example.com') works in one turn.
    - Fresh 'yes' is required after any edit (an earlier 'yes' never carries over).
    """
    from app.tools import get_now_pkt

    d1 = (get_now_pkt() + timedelta(days=3)).strftime("%Y-%m-%d")
    client = FakeGroqClient([])
    agent = Agent(client=client)
    sid = "sess-conf-edit-email"

    r_sum = _reach_booking_summary(agent, sid, d1)
    assert "Please confirm (yes/no)." in r_sum["reply"]

    # (a) 'sorry email is wrong' -> asks only for email, does NOT cancel
    r_edit = agent.handle_message(sid, "sorry email is wrong")
    assert "canceled" not in r_edit["reply"].lower()
    assert "email" in r_edit["reply"].lower()
    snap = agent.booking_flow.get_state_snapshot(sid)
    assert snap.active is True
    assert snap.name == "Test User"
    assert snap.phone == "+923000000000"
    assert snap.pending_confirmation is False

    # (d) Typo email asks once; invalid email rejected with re-ask, other fields kept
    r_typo_em = agent.handle_message(sid, "test@gmial.com")
    assert "did you mean @gmail.com" in r_typo_em["reply"].lower()
    r_bad_em = agent.handle_message(sid, "bad-email@")
    assert "invalid email" in r_bad_em["reply"].lower()
    assert agent.booking_flow.get_state_snapshot(sid).phone == "+923000000000"

    # (b) Valid new email goes straight to summary without re-asking phone
    r_new_sum = agent.handle_message(sid, "test@example.com")
    assert "phone number" not in r_new_sum["reply"].lower()
    assert "test@example.com" in r_new_sum["reply"]
    assert "Please confirm (yes/no)." in r_new_sum["reply"]

    # (e) Same-message correction works in one turn and (f) resets confirmation
    r_inline = agent.handle_message(sid, "email is wrong, it's new@example.com")
    assert "new@example.com" in r_inline["reply"]
    assert "Please confirm (yes/no)." in r_inline["reply"]
    assert agent.booking_flow.get_state_snapshot(sid).pending_confirmation is True

    # Cannot book while editing (no carry-over yes)
    with get_db(db_path=temp_db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM appointments").fetchone()[0] == 0

    r_yes = agent.handle_message(sid, "yes")
    assert r_yes["booking"] is not None
    with get_db(db_path=temp_db) as conn:
        row = conn.execute("SELECT customer_email FROM appointments WHERE status='booked'").fetchone()
        assert row is not None and row["customer_email"] == "new@example.com"
    assert len(client.recorded_calls) == 0


def test_confirmation_pushback_vague_wrong_time_validation_edit_cap_and_plain_no(temp_db):
    """
    Covers (c), (g), (h), (i), (j):
    - (c) Pushback 'you have my number' shows masked summary, no repeated phone prompt, no escalation,
          and sending it twice gives a progressing reply (no loop).
    - (g) Changing time to out-of-hours or taken slot is rejected and keeps state consistent.
    - (h) Vague 'something is wrong' asks which field.
    - (i) Edit cap (5) is enforced.
    - (j) Plain 'no' at confirmation cancels cleanly.
    """
    from app.tools import book_appointment, get_now_pkt

    d1 = (get_now_pkt() + timedelta(days=4)).strftime("%Y-%m-%d")
    book_appointment("Blocker", "03001112233", "blocker@example.com", "RAG Systems", d1, "16:00", db_path=temp_db)

    client = FakeGroqClient([])
    agent = Agent(client=client)

    # (c) Pushback twice -> masked summary first, progressing reply second, 0 escalations
    sid_pb = "sess-pushback"
    _reach_booking_summary(agent, sid_pb, d1)
    r_pb1 = agent.handle_message(sid_pb, "you have my number")
    assert r_pb1["escalated"] is False
    assert "03000000000" not in r_pb1["reply"]
    assert "0300-XXXXXXX" in r_pb1["reply"]
    assert "Confirm (yes/no), or tell me which detail to change." in r_pb1["reply"]

    r_pb2 = agent.handle_message(sid_pb, "you have my number")
    assert r_pb2["escalated"] is False
    assert r_pb2["reply"] != r_pb1["reply"]
    assert "reply yes to confirm" in r_pb2["reply"].lower()

    # (g) Out-of-hours and taken slot rejected on edit
    r_ooh = agent.handle_message(sid_pb, "change time to 10:00 AM")
    assert "business hours" in r_ooh["reply"].lower()
    assert agent.booking_flow.get_state_snapshot(sid_pb).name == "Test User"
    r_taken = agent.handle_message(sid_pb, "4:00 PM")
    assert "not available" in r_taken["reply"].lower()
    r_open = agent.handle_message(sid_pb, "5:00 PM")
    assert "5:00 PM \u2013 6:00 PM PKT" in r_open["reply"]
    assert "Please confirm (yes/no)." in r_open["reply"]

    # (h) Vague 'something is wrong' asks which field
    sid_v = "sess-vague-edit"
    _reach_booking_summary(agent, sid_v, d1)
    r_vague = agent.handle_message(sid_v, "something is wrong")
    assert "which detail would you like to change" in r_vague["reply"].lower()
    r_pick = agent.handle_message(sid_v, "email")
    assert "email" in r_pick["reply"].lower()
    r_fix = agent.handle_message(sid_v, "fixed@example.com")
    assert "fixed@example.com" in r_fix["reply"]

    # (i) Edit cap (5) enforced
    for idx in range(4):
        agent.handle_message(sid_v, f"email is wrong, it's edit{idx}@example.com")
    r_cap = agent.handle_message(sid_v, "email is wrong, it's edit5@example.com")
    assert "maximum number of edits (5)" in r_cap["reply"].lower()
    assert "start over" in r_cap["reply"].lower()

    # (j) Plain 'no' at confirmation cancels cleanly
    sid_no = "sess-plain-no"
    _reach_booking_summary(agent, sid_no, d1)
    r_no = agent.handle_message(sid_no, "no")
    assert "canceled" in r_no["reply"].lower()
    assert agent.booking_flow.get_state_snapshot(sid_no).active is False
    assert len(client.recorded_calls) == 0


def test_cancel_completion_clears_state_for_thanks_and_missing_at_email_hint(temp_db):
    """
    1. Missing-'@' email input during verification (e.g. STT 'namegmail.com') gives a helpful '@' hint
       without corrupting verification state or incrementing lockout.
    2. Saying 'thanks' after canceling an appointment gets a polite reply with zero stale mismatch error.
    """
    from app.database import get_appointment_by_ref
    from app.tools import GENERIC_MISMATCH_MSG, book_appointment, get_now_pkt

    d1 = (get_now_pkt() + timedelta(days=3)).strftime("%Y-%m-%d")
    b = book_appointment("STT User", "03001234567", "customer@example.com", "RAG Systems", d1, "14:00", db_path=temp_db)
    ref = b["data"]["reference_code"]

    client = FakeGroqClient([])
    agent = Agent(client=client)
    sid = "sess-cancel-thanks-stt"

    r1 = agent.handle_message(sid, f"I want to cancel {ref}")
    assert "phone" in r1["reply"].lower() or "email" in r1["reply"].lower()

    # Missing '@' email (voice STT artifact)
    r_stt = agent.handle_message(sid, "customergmail.com")
    assert "@" in r_stt["reply"]
    assert r_stt["reply"] != GENERIC_MISMATCH_MSG
    assert agent.modify_flow.is_active(sid) is True

    # Correct email verifies -> confirm -> cancel
    r_ok = agent.handle_message(sid, "customer@example.com")
    assert "verified" in r_ok["reply"].lower()
    r_done = agent.handle_message(sid, "yes")
    assert "canceled" in r_done["reply"].lower()
    assert get_appointment_by_ref(ref, db_path=temp_db)["status"] == "canceled"
    assert agent.modify_flow.is_active(sid) is False

    # Follow-up "thanks" must get a polite response, never stale mismatch
    r_thanks = agent.handle_message(sid, "thanks")
    assert "welcome" in r_thanks["reply"].lower()
    assert "match" not in r_thanks["reply"].lower()
    assert r_thanks["escalated"] is False
    assert len(client.recorded_calls) == 0


def test_booking_flow_rejects_past_day_month_without_year_rollover(temp_db):
    """Yesterday's explicit date is rejected as past; explicit date inside 40-day window is accepted."""
    from app.tools import get_now_pkt

    now_pkt = get_now_pkt().date()
    yesterday = now_pkt - timedelta(days=1)
    future_in_window = now_pkt + timedelta(days=10)

    client = FakeGroqClient([])
    agent = Agent(client=client)
    sid = "sess-past-day-month"

    agent.handle_message(sid, "I want to book an appointment")
    agent.handle_message(sid, "Test User")
    agent.handle_message(sid, "RAG Systems")

    r_past = agent.handle_message(sid, yesterday.isoformat())
    assert "already passed" in r_past["reply"].lower() or "past" in r_past["reply"].lower()
    snap = agent.booking_flow.get_state_snapshot(sid)
    assert snap.expected_field == "date"
    assert snap.date is None

    # Explicit future date inside 40-day window IS accepted
    explicit_future = future_in_window.strftime("%d %b %Y").lstrip("0")
    r_ok = agent.handle_message(sid, explicit_future)
    assert "time" in r_ok["reply"].lower()
    assert agent.booking_flow.get_state_snapshot(sid).date == future_in_window.isoformat()


def test_booking_window_40_days_boundaries_and_timezone(temp_db, monkeypatch):
    """Verify 40-day window boundaries, PKT timezone at 23:30 UTC, yearless rollover, tool/flow/reschedule enforcement, and system prompt."""
    from datetime import timezone as dt_timezone
    from app.agent import build_system_prompt
    from app.tools import book_appointment, check_available_slots, reschedule_appointment
    from app.validation import BOOKING_WINDOW_DAYS, max_booking_date, today_pkt, validate_booking_date

    # 1. Timezone check: 23:30 UTC on 2026-12-28 == 04:30 PKT on 2026-12-29
    class _FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            utc_dt = datetime(2026, 12, 28, 23, 30, tzinfo=dt_timezone.utc)
            return utc_dt.astimezone(tz) if tz else utc_dt.replace(tzinfo=None)

    with monkeypatch.context() as m:
        m.setattr("app.validation.datetime", _FixedDatetime)
        assert today_pkt().isoformat() == "2026-12-29"
        assert max_booking_date().isoformat() == (date(2026, 12, 29) + timedelta(days=BOOKING_WINDOW_DAYS)).isoformat()

        # Boundaries around fixed PKT today (2026-12-29): Jan/Feb 2027 inside 40 days are valid
        assert validate_booking_date(date(2026, 12, 28)).status == "past"
        assert validate_booking_date(date(2026, 12, 29)).status == "ok"
        assert validate_booking_date(date(2027, 1, 15)).status == "ok"
        assert validate_booking_date(date(2026, 12, 29) + timedelta(days=BOOKING_WINDOW_DAYS)).status == "ok"
        too_far = validate_booking_date(date(2026, 12, 29) + timedelta(days=BOOKING_WINDOW_DAYS + 1))
        assert too_far.status == "too_far"
        assert max_booking_date().isoformat() in (too_far.message or "")

    # 2. Live PKT today: tool layer + booking flow + reschedule flow + system prompt
    t_pkt = today_pkt()
    max_d = max_booking_date()
    over_d = max_d + timedelta(days=1)

    assert max_d.isoformat() in build_system_prompt()

    assert check_available_slots(over_d.isoformat(), db_path=temp_db)["success"] is False
    b_over = book_appointment("Test User", "03001234567", "t@example.com", "RAG Systems", over_d.isoformat(), "13:00", db_path=temp_db)
    assert b_over["success"] is False
    assert max_d.isoformat() in b_over["message"]

    # Booking flow rejects today+41, preserves state, accepts today+40, and handles yearless "1 jan" rollover
    client = FakeGroqClient([])
    agent = Agent(client=client)
    sid = "sess-window-40"
    agent.handle_message(sid, "I want to book an appointment")
    agent.handle_message(sid, "Window User")
    agent.handle_message(sid, "RAG Systems")

    r_far = agent.handle_message(sid, over_d.isoformat())
    assert str(BOOKING_WINDOW_DAYS) in r_far["reply"]
    assert max_d.isoformat() in r_far["reply"]
    snap = agent.booking_flow.get_state_snapshot(sid)
    assert snap.expected_field == "date"
    assert snap.name == "Window User"
    assert snap.service == "RAG Systems"

    # Yearless "1 jan" rolls to next year when Dec 28 -> 2027-01-01 (inside 40-day window)
    r_jan = agent.handle_message(sid, "1 jan")
    expected_jan = date(t_pkt.year + 1, 1, 1) if date(t_pkt.year, 1, 1) < t_pkt else date(t_pkt.year, 1, 1)
    if expected_jan <= max_d:
        assert agent.booking_flow.get_state_snapshot(sid).date == expected_jan.isoformat()
        # Reset to test today+40 boundary
        agent.booking_flow.reset_state(sid)
        agent.handle_message(sid, "I want to book an appointment")
        agent.handle_message(sid, "Window User")
        agent.handle_message(sid, "RAG Systems")

    r_edge = agent.handle_message(sid, max_d.isoformat())
    assert "time" in r_edge["reply"].lower()
    assert agent.booking_flow.get_state_snapshot(sid).date == max_d.isoformat()

    # Reschedule flow + tool reject today+41
    b_ok = book_appointment("Resched User", "03001234567", "res@example.com", "RAG Systems", (t_pkt + timedelta(days=2)).isoformat(), "13:00", db_path=temp_db)
    ref = b_ok["data"]["reference_code"]
    r_tool_over = reschedule_appointment(ref, "res@example.com", over_d.isoformat(), "14:00", db_path=temp_db)
    assert r_tool_over["success"] is False
    assert max_d.isoformat() in r_tool_over["message"]

    sid_r = "sess-resched-window"
    agent.handle_message(sid_r, f"reschedule {ref}")
    agent.handle_message(sid_r, "res@example.com")
    r_mod_over = agent.handle_message(sid_r, over_d.isoformat())
    assert max_d.isoformat() in r_mod_over["reply"]


def test_email_typo_confirmation_accepts_suggestion_typed_and_new_email_without_loop(temp_db):
    """Email typo asks once, accepts 'yes' for suggestion, accepts typed-as-correct, validates new email, never flags gmail.com."""
    from app.tools import get_now_pkt

    d1 = (get_now_pkt() + timedelta(days=3)).strftime("%Y-%m-%d")
    client = FakeGroqClient([])
    agent = Agent(client=client)

    # 1. Accept suggestion via 'yes'
    sid1 = "sess-typo-yes"
    agent.handle_message(sid1, "I want to book an appointment")
    agent.handle_message(sid1, "Ali Khan")
    agent.handle_message(sid1, "RAG Systems")
    agent.handle_message(sid1, d1)
    agent.handle_message(sid1, "13:00")
    agent.handle_message(sid1, "03001234567")

    r_typo = agent.handle_message(sid1, "ali@gnail.com")
    assert "did you mean @gmail.com" in r_typo["reply"].lower()
    assert agent.booking_flow.get_state_snapshot(sid1).email is None

    r_yes = agent.handle_message(sid1, "yes")
    assert "ali@gmail.com" in r_yes["reply"]
    assert "please confirm (yes/no)." in r_yes["reply"].lower()

    # 2. Tier B near-miss (not in Tier A dict) asks once and can be confirmed as typed
    sid2 = "sess-typo-keep"
    agent.handle_message(sid2, "I want to book an appointment")
    agent.handle_message(sid2, "Sara Khan")
    agent.handle_message(sid2, "RAG Systems")
    agent.handle_message(sid2, d1)
    agent.handle_message(sid2, "14:00")
    agent.handle_message(sid2, "03001234567")

    r_typo2 = agent.handle_message(sid2, "sara@yahou.com")
    assert "did you mean sara@yahoo.com?" in r_typo2["reply"].lower()
    r_keep = agent.handle_message(sid2, "keep what I typed")
    assert "sara@yahou.com" in r_keep["reply"]
    assert "please confirm (yes/no)." in r_keep["reply"].lower()

    # 3. Normal gmail.com is NOT flagged
    sid3 = "sess-normal-gmail"
    agent.handle_message(sid3, "I want to book an appointment")
    agent.handle_message(sid3, "Zara Khan")
    agent.handle_message(sid3, "RAG Systems")
    agent.handle_message(sid3, d1)
    agent.handle_message(sid3, "15:00")
    agent.handle_message(sid3, "03001234567")

    r_norm = agent.handle_message(sid3, "zara@gmail.com")
    assert "did you mean" not in r_norm["reply"].lower()
    assert "please confirm (yes/no)." in r_norm["reply"].lower()


def test_switch_from_modify_flow_substeps_to_booking_and_back_preserves_lockout(temp_db):
    """
    Switching from reschedule/cancel (at ref, verification, new date/time, or yes/no confirm)
    to booking clears modify state without DB changes, resets ui_hint/booking_state,
    does NOT carry over verified flag, and NEVER resets verification lockout.
    """
    from app.database import get_appointment_by_ref
    from app.security import verification_lockout
    from app.tools import book_appointment, get_now_pkt

    d1 = (get_now_pkt() + timedelta(days=2)).strftime("%Y-%m-%d")
    d2 = (get_now_pkt() + timedelta(days=3)).strftime("%Y-%m-%d")
    booked = book_appointment(
        "Switch User",
        "03000000000",
        "test@example.com",
        "RAG Systems",
        d1,
        "13:00",
        db_path=temp_db,
    )
    ref = booked["data"]["reference_code"]
    client = FakeGroqClient([])
    agent = Agent(client=client)

    # 1. Switch from awaiting reference code -> Book Appointment
    sid1 = "sess-switch-ref"
    r_ask_ref = agent.handle_message(sid1, "I want to reschedule my appointment")
    assert "reference code" in r_ask_ref["reply"].lower()
    r_book1 = agent.handle_message(sid1, "I want to book an appointment")
    assert "what name should i put the booking under" in r_book1["reply"].lower()
    assert "reference code" not in r_book1["reply"].lower()
    assert agent.modify_flow.is_active(sid1) is False
    assert r_book1["ui_hint"] is None
    assert r_book1["booking_state"]["step"] == "name"

    # 2. Switch from awaiting verification -> Book Appointment
    sid2 = "sess-switch-verify"
    agent.handle_message(sid2, f"I want to cancel {ref}")
    r_book2 = agent.handle_message(sid2, "Book Appointment")
    assert "what name should i put the booking under" in r_book2["reply"].lower()
    assert agent.modify_flow.is_active(sid2) is False
    assert get_appointment_by_ref(ref, db_path=temp_db)["status"] == "booked"

    # 3. Switch from awaiting new date/time AND from pending yes/no confirm (reschedule & cancel)
    sid3 = "sess-switch-confirm"
    agent.handle_message(sid3, f"reschedule {ref}")
    agent.handle_message(sid3, "test@example.com")  # verified
    agent.handle_message(sid3, d2)
    r_sum = agent.handle_message(sid3, "14:00")
    assert "reply yes to confirm" in r_sum["reply"].lower()

    # Switching at pending_confirmation must NOT confirm reschedule in DB
    r_sw = agent.handle_message(sid3, "I want to book an appointment")
    assert "what name should i put the booking under" in r_sw["reply"].lower()
    apt_after = get_appointment_by_ref(ref, db_path=temp_db)
    assert apt_after["date"] == d1 and apt_after["time_slot"] == "13:00"
    assert agent.modify_flow.is_active(sid3) is False

    # Verified flag must NOT carry over when switching back to reschedule
    r_re_enter = agent.handle_message(sid3, "I want to reschedule my appointment")
    assert "reference code" in r_re_enter["reply"].lower()

    # Cancel pending confirmation -> switch to booking must NOT cancel in DB
    sid4 = "sess-switch-cancel-confirm"
    agent.handle_message(sid4, f"cancel {ref}")
    r_csum = agent.handle_message(sid4, "test@example.com")
    assert "reply yes to confirm" in r_csum["reply"].lower()
    r_cbook = agent.handle_message(sid4, "I want to book an appointment")
    assert "what name should i put the booking under" in r_cbook["reply"].lower()
    assert get_appointment_by_ref(ref, db_path=temp_db)["status"] == "booked"

    # 4. Lockout persists across flow switches
    sid5 = "sess-switch-lockout"
    verification_lockout.reset_session(sid5)
    agent.handle_message(sid5, f"reschedule {ref}")
    for _ in range(5):
        agent.handle_message(sid5, "wrong@example.com")
    assert verification_lockout.is_locked(sid5, "127.0.0.1")[0] is True
    # Switch to booking and back to reschedule -> STILL locked
    agent.handle_message(sid5, "I want to book an appointment")
    agent.handle_message(sid5, f"reschedule {ref}")
    r_still_locked = agent.handle_message(sid5, "test@example.com")
    assert verification_lockout.is_locked(sid5, "127.0.0.1")[0] is True
    assert "locked" in r_still_locked["reply"].lower() or "too many" in r_still_locked["reply"].lower() or "unable" in r_still_locked["reply"].lower()


def test_booking_idempotent_reentry_and_normal_modify_answers_not_mistaken_for_intent(temp_db):
    """Inside booking, repeated booking intent keeps fields; inside modify, normal answers stay in modify."""
    from app.tools import book_appointment, get_now_pkt

    d1 = (get_now_pkt() + timedelta(days=2)).strftime("%Y-%m-%d")
    d2 = (get_now_pkt() + timedelta(days=3)).strftime("%Y-%m-%d")
    b = book_appointment("Mod User", "03000000000", "test@example.com", "RAG Systems", d1, "13:00", db_path=temp_db)
    ref = b["data"]["reference_code"]

    agent = Agent(client=FakeGroqClient([]))
    sid = "sess-idempotent-and-normal"

    # Inside booking: repeating booking intent keeps name
    agent.handle_message(sid, "I want to book an appointment")
    agent.handle_message(sid, "Hina Tariq")
    r_rep = agent.handle_message(sid, "I'd like to book an appointment for RAG Systems.")
    assert agent.booking_flow.get_state_snapshot(sid).name == "Hina Tariq"
    assert agent.booking_flow.get_state_snapshot(sid).service == "RAG Systems"
    assert "which day works for you" in r_rep["reply"].lower()

    # Switch booking -> reschedule clears booking state
    r_mod = agent.handle_message(sid, "I want to reschedule my appointment")
    assert agent.booking_flow.is_active(sid) is False
    assert r_mod["booking_state"]["mode"] == "reschedule"
    assert r_mod["booking_state"]["step"] == "reference"
    assert r_mod["booking_state"].get("name") is None
    assert "reference code" in r_mod["reply"].lower()

    # Normal answers inside modify_flow (ref, email, date, time, yes) are NOT mistaken for new intent
    assert "phone" in agent.handle_message(sid, ref)["reply"].lower()
    assert "date" in agent.handle_message(sid, "test@example.com")["reply"].lower()
    assert "pick a time" in agent.handle_message(sid, d2)["reply"].lower()
    assert "reply yes to confirm" in agent.handle_message(sid, "14:00")["reply"].lower()
    r_done = agent.handle_message(sid, "yes")
    assert "rescheduled" in r_done["reply"].lower() or "2:00 pm" in r_done["reply"].lower()


def test_frontend_flow_switch_cleanup_contract():
    """Verify static/app.js removes older cards, resets Booking Summary, and marks clicked tab active."""
    app_js = Path("static/app.js").read_text(encoding="utf-8")
    assert "function prepareFlowSwitchUI(activeBtn)" in app_js
    assert 'btn.setAttribute("aria-pressed"' in app_js
    assert "updateBookingSummaryPanel(null)" in app_js
    assert ".inline-service-card, .inline-time-card" in app_js


@pytest.mark.parametrize(
    "raw,allow_bare,expected_status,expected_time",
    [
        ("1", True, "ok", "13:00"),
        ("8", True, "ok", "20:00"),
        ("11", True, "ok", "11:00"),
        ("12", True, "ok", "12:00"),
        ("14", True, "ok", "14:00"),
        ("20", True, "ok", "20:00"),
        ("9", True, "out_of_hours", "09:00"),
        ("10", True, "out_of_hours", "10:00"),
        ("0", True, "out_of_hours", "00:00"),
        ("21", True, "out_of_hours", "21:00"),
        ("25", True, "out_of_hours", "25:00"),
        ("1", False, "invalid", None),
        ("9 pm", True, "out_of_hours", "21:00"),
        ("10 am", True, "out_of_hours", "10:00"),
        ("1 am", True, "out_of_hours", "01:00"),
        ("12:30 PM", True, "not_whole_hour", None),
        ("4:15", True, "not_whole_hour", None),
        ("25:00", True, "invalid", None),
        ("abc", True, "invalid", None),
        ("4 p.m.", False, "ok", "16:00"),
        ("4pm", False, "ok", "16:00"),
        ("4 P M", False, "ok", "16:00"),
        ("four pm", False, "ok", "16:00"),
        ("4 baje", False, "ok", "16:00"),
        ("news load time is 4 pm", False, "ok", "16:00"),
        ("4 pm or 5 pm", False, "ambiguous_multiple", None),
    ],
)
def test_parse_time_shared_cases(raw, allow_bare, expected_status, expected_time):
    from app.validation import parse_time

    res = parse_time(raw, allow_bare_hour=allow_bare)
    assert res.status == expected_status
    assert res.time == expected_time


def test_booking_flow_bare_hours_stt_and_confirmation_strictness(temp_db):
    from app.database import get_db
    from app.tools import get_now_pkt

    d1 = (get_now_pkt() + timedelta(days=3)).strftime("%Y-%m-%d")
    client = FakeGroqClient([])
    agent = Agent(client=client)
    sid = "sess-time-polish"

    agent.handle_message(sid, "I want to book an appointment")
    agent.handle_message(sid, "Ali Raza")
    agent.handle_message(sid, "RAG Systems")
    r_date = agent.handle_message(sid, d1)
    assert "time" in r_date["reply"].lower()

    # Out-of-hours bare hour '9' stays on time step
    r_9 = agent.handle_message(sid, "9")
    assert "we're open 11:00 am to 9:00 pm pkt (last slot starts 8:00 pm)" in r_9["reply"].lower()
    assert agent.booking_flow.get_state_snapshot(sid).expected_field == "time"

    # Non-whole-hour '12:30 PM' stays on time step
    r_half = agent.handle_message(sid, "12:30 PM")
    assert "please choose a whole-hour slot between 11:00 am and 8:00 pm pkt" in r_half["reply"].lower()
    assert agent.booking_flow.get_state_snapshot(sid).expected_field == "time"

    # Multiple times rejected cleanly
    r_multi = agent.handle_message(sid, "4 pm or 5 pm")
    assert "multiple times" in r_multi["reply"].lower()
    assert agent.booking_flow.get_state_snapshot(sid).expected_field == "time"

    # Bare hour '1' -> 1:00 PM – 2:00 PM PKT echoed, advances to phone
    r_1 = agent.handle_message(sid, "1")
    assert "got it, 1:00 pm – 2:00 pm pkt." in r_1["reply"].lower()
    assert "phone" in r_1["reply"].lower()
    assert agent.booking_flow.get_state_snapshot(sid).time == "13:00"
    assert agent.booking_flow.get_state_snapshot(sid).expected_field == "phone"

    # Bare number at phone step must NOT be parsed as time
    r_bad_phone = agent.handle_message(sid, "8")
    assert agent.booking_flow.get_state_snapshot(sid).expected_field == "phone"
    assert "valid phone" in r_bad_phone["reply"].lower()

    agent.handle_message(sid, "03001234567")
    r_sum = agent.handle_message(sid, "ali@example.com")
    assert "1:00 pm – 2:00 pm pkt" in r_sum["reply"].lower()

    # Unclear confirmation inputs must NOT confirm
    for noisy in ("yeas", "yes maybe", "hmm"):
        r_noisy = agent.handle_message(sid, noisy)
        assert "please reply yes to confirm, or tell me what to change." in r_noisy["reply"].lower()
        assert agent.booking_flow.get_state_snapshot(sid).pending_confirmation is True

    # Exact allow-list 'yes' confirms once
    r_ok = agent.handle_message(sid, "yes")
    assert "confirmed" in r_ok["reply"].lower()
    with get_db(temp_db) as conn:
        count = conn.execute("SELECT COUNT(*) FROM appointments").fetchone()[0]
    assert count == 1


def test_booking_flow_stt_sentence_time_and_reschedule_bare_hour(temp_db):
    from app.tools import book_appointment, get_now_pkt

    d1 = (get_now_pkt() + timedelta(days=3)).strftime("%Y-%m-%d")
    d2 = (get_now_pkt() + timedelta(days=4)).strftime("%Y-%m-%d")
    client = FakeGroqClient([])
    agent = Agent(client=client)

    # 1) STT sentence at time step
    sid_b = "sess-stt-time"
    agent.handle_message(sid_b, "I want to book an appointment")
    agent.handle_message(sid_b, "Sara Khan")
    agent.handle_message(sid_b, "Agentic Workflows")
    agent.handle_message(sid_b, d1)
    r_stt = agent.handle_message(sid_b, "news load time is 4 pm")
    assert "got it, 4:00 pm – 5:00 pm pkt." in r_stt["reply"].lower()
    assert agent.booking_flow.get_state_snapshot(sid_b).time == "16:00"

    # 2) Reschedule bare hour + confirmation strictness
    b = book_appointment("Sara Khan", "03001234567", "sara@example.com", "Agentic Workflows", d1, "11:00", db_path=temp_db)
    ref = b["data"]["reference_code"]
    sid_r = "sess-resched-bare"
    agent.handle_message(sid_r, f"reschedule {ref}")
    agent.handle_message(sid_r, "sara@example.com")
    agent.handle_message(sid_r, d2)

    r_bad = agent.handle_message(sid_r, "9")
    assert "we're open 11:00 am to 9:00 pm pkt" in r_bad["reply"].lower()

    r_sum = agent.handle_message(sid_r, "4")
    assert "4:00 pm – 5:00 pm pkt" in r_sum["reply"].lower()

    r_yeas = agent.handle_message(sid_r, "yeas")
    assert "reply yes to confirm" in r_yeas["reply"].lower()

    r_yes = agent.handle_message(sid_r, "yes")
    assert "rescheduled" in r_yes["reply"].lower() or "4:00 pm – 5:00 pm pkt" in r_yes["reply"].lower()


def test_ambiguous_followup_hey_yes_which_does_not_show_slots_or_ask_name(temp_db):
    """'hey' -> 'yes' -> 'which' with no flow/service selected asks what the user wants to do, without showing slots or asking for a name."""
    client = FakeGroqClient([
        FakeCompletionResponse(content="Hello! How can I help you with your appointment today?"),
    ])
    agent = Agent(client=client)
    sid = "sess-hey-yes-which"

    r1 = agent.handle_message(sid, "hey")
    assert "how can i help" in r1["reply"].lower()
    assert len(client.recorded_calls) == 1

    r2 = agent.handle_message(sid, "yes")
    assert r2["escalated"] is False
    assert r2["tool_calls"] == []
    assert len(client.recorded_calls) == 1
    assert "book" in r2["reply"].lower()
    assert "check slots" in r2["reply"].lower()
    assert "reschedule" in r2["reply"].lower()
    assert "cancel" in r2["reply"].lower()
    assert "service" in r2["reply"].lower()
    assert "name" not in r2["reply"].lower()

    r3 = agent.handle_message(sid, "which")
    assert r3["escalated"] is False
    assert r3["tool_calls"] == []
    assert len(client.recorded_calls) == 1
    assert r3.get("slot_picker") is None
    assert "book" in r3["reply"].lower()
    assert "check slots" in r3["reply"].lower()
    assert "reschedule" in r3["reply"].lower()
    assert "cancel" in r3["reply"].lower()
    assert "service" in r3["reply"].lower()
    assert "name" not in r3["reply"].lower()
    assert "11:00" not in r3["reply"]


def test_no_flow_short_and_filler_inputs_return_clarify_and_preserve_closings(temp_db):
    """Short/filler inputs with no active flow return _NO_FLOW_CLARIFY_REPLY; thanks/no thank keep current behavior."""
    from app.agent import _NO_FLOW_CLARIFY_REPLY

    client = FakeGroqClient([
        FakeCompletionResponse(content="You're welcome! Let me know if you need anything else."),
        FakeCompletionResponse(content="No problem, goodbye!"),
    ])
    agent = Agent(client=client)

    for idx, text in enumerate(("ok", "no", "hmm", "acha", "haan", "yes", "k", "x", "??")):
        res = agent.handle_message(f"sess-noflow-{idx}", text)
        assert res["reply"] == _NO_FLOW_CLARIFY_REPLY
        assert res["tool_calls"] == []
        assert res["escalated"] is False
        assert "name" not in res["reply"].lower()
        assert "11:00" not in res["reply"]
    assert len(client.recorded_calls) == 0

    r_thanks = agent.handle_message("sess-thanks", "thanks")
    assert "welcome" in r_thanks["reply"].lower()
    assert len(client.recorded_calls) == 0

    r_no_thank = agent.handle_message("sess-no-thank", "no thank")
    assert r_no_thank["reply"] != _NO_FLOW_CLARIFY_REPLY
    assert len(client.recorded_calls) == 1


def test_mid_flow_interruptions_cancel_disambiguation_and_lockout_persistence(temp_db):
    """Mid-booking switches clear old state; plain 'cancel' abandons booking; confirm 'cancel' aborts; lockout persists."""
    from app.database import get_appointment_by_ref
    from app.security import verification_lockout
    from app.tools import book_appointment, get_now_pkt

    d1 = (get_now_pkt() + timedelta(days=4)).strftime("%Y-%m-%d")
    d2 = (get_now_pkt() + timedelta(days=5)).strftime("%Y-%m-%d")
    client = FakeGroqClient([])
    agent = Agent(client=client)

    # 1) Mid-booking switch to Reschedule, Check Slots, menu, start over
    for switch_msg, expected_sub in (
        ("Reschedule", "reference"),
        ("Check Slots", "date"),
        ("menu", "book"),
        ("start over", "canceled"),
    ):
        sid = f"sess-switch-{switch_msg}"
        agent.handle_message(sid, "Book Appointment")
        agent.handle_message(sid, "Test User")
        agent.handle_message(sid, "RAG Systems")
        r_sw = agent.handle_message(sid, switch_msg)
        assert expected_sub in r_sw["reply"].lower()
        bs = r_sw["booking_state"]
        assert bs.get("name") is None
        assert bs.get("service") is None

    # 2) Mid-booking plain "cancel" abandons booking without asking for reference code
    sid_cb = "sess-cancel-booking"
    agent.handle_message(sid_cb, "Book Appointment")
    agent.handle_message(sid_cb, "Test User")
    r_cb = agent.handle_message(sid_cb, "cancel")
    assert r_cb["reply"] == "Okay, I've stopped this booking. Anything else?"
    assert "reference" not in r_cb["reply"].lower()
    assert r_cb["booking_state"]["step"] == "idle"
    assert agent.booking_flow.is_active(sid_cb) is False
    assert agent.modify_flow.is_active(sid_cb) is False

    # 3) At reschedule confirmation, "cancel" aborts and DB row is unchanged; switching drops verified & keeps lockout
    b = book_appointment("Test User", "03000000000", "test@example.com", "RAG Systems", d1, "14:00", db_path=temp_db)
    ref = b["data"]["reference_code"]
    sid_mod = "sess-mod-cancel-confirm"
    agent.handle_message(sid_mod, f"Reschedule {ref}")
    agent.handle_message(sid_mod, "wrong@example.com")
    assert len(verification_lockout.session_failures.get(sid_mod, [])) == 1
    agent.handle_message(sid_mod, "test@example.com")
    assert agent.modify_flow.get_modify_state_dict(sid_mod)["step"] == "new_datetime"
    r_sum = agent.handle_message(sid_mod, f"{d2} 4:00 PM")
    assert "reply yes to confirm" in r_sum["reply"].lower()

    r_abort = agent.handle_message(sid_mod, "cancel")
    assert "unchanged" in r_abort["reply"].lower()
    row = get_appointment_by_ref(ref, db_path=temp_db)
    assert row["date"] == d1
    assert row["time_slot"] == "14:00"
    assert row["status"] == "booked"

    # Switching from verified modify_flow to book drops verified flag
    agent.handle_message(sid_mod, f"Reschedule {ref}")
    agent.handle_message(sid_mod, "test@example.com")
    assert agent.modify_flow.get_modify_state_dict(sid_mod)["step"] == "new_datetime"
    agent.handle_message(sid_mod, "Book Appointment")
    assert agent.modify_flow.is_active(sid_mod) is False
    assert agent.modify_flow._sessions[sid_mod][1].verified is False

    # Switching mid-verification preserves lockout failure counter
    sid_lock = "sess-mod-switch-lockout"
    agent.handle_message(sid_lock, f"Reschedule {ref}")
    agent.handle_message(sid_lock, "wrong1@example.com")
    agent.handle_message(sid_lock, "wrong2@example.com")
    assert len(verification_lockout.session_failures.get(sid_lock, [])) == 2
    agent.handle_message(sid_lock, "Book Appointment")
    assert agent.modify_flow.is_active(sid_lock) is False
    assert len(verification_lockout.session_failures.get(sid_lock, [])) == 2


def test_ref_normalization_and_intent_typos(temp_db):
    """Normalized lowercase/spaced/punctuated ref codes work; one-char-off does NOT; intent typos work; 'candle' does not."""
    from app.tools import book_appointment, get_now_pkt

    d1 = (get_now_pkt() + timedelta(days=4)).strftime("%Y-%m-%d")
    b = book_appointment("Test User", "03000000000", "test@example.com", "RAG Systems", d1, "14:00", db_path=temp_db)
    ref = b["data"]["reference_code"]
    spaced_lower_ref = "  " + ref.replace("-", "   ").lower() + "!!  "
    one_off_ref = ref[:-1] + ("0" if ref[-1] != "0" else "1")

    client = FakeGroqClient([FakeCompletionResponse(content="How can I help you?")])
    agent = Agent(client=client)

    # Spaced/lowercase/punctuated ref code works
    sid_ok = "sess-ref-norm"
    agent.handle_message(sid_ok, "I want to cancel my appointment")
    agent.handle_message(sid_ok, spaced_lower_ref)
    r_ver = agent.handle_message(sid_ok, "test@example.com")
    assert "reply yes to confirm" in r_ver["reply"].lower()

    # One-character-off ref code does NOT match
    sid_bad = "sess-ref-oneoff"
    agent.handle_message(sid_bad, "I want to cancel my appointment")
    agent.handle_message(sid_bad, one_off_ref)
    r_bad = agent.handle_message(sid_bad, "test@example.com")
    assert "couldn't verify" in r_bad["reply"].lower() or "match" in r_bad["reply"].lower()

    # Intent typos start the right flow; "candle" does not
    assert "reference" in agent.handle_message("sess-typo-1", "reshedule")["reply"].lower()
    assert "reference" in agent.handle_message("sess-typo-2", "cancle")["reply"].lower()
    r_book_typo = agent.handle_message("sess-typo-3", "appoinment")
    assert agent.booking_flow.is_active("sess-typo-3") is True
    assert agent.booking_flow.get_state_snapshot("sess-typo-3").name is None
    assert "name" in r_book_typo["reply"].lower()
    r_candle = agent.handle_message("sess-typo-neg", "candle")
    assert len(client.recorded_calls) == 1
    assert r_candle["reply"] == "How can I help you?"


def test_invalid_phone_and_email_5_attempt_cap_preserves_fields(temp_db):
    """5 consecutive invalid phones or emails stay on the same step, keep collected fields, and offer restart/human."""
    from app.tools import get_now_pkt

    d1 = (get_now_pkt() + timedelta(days=4)).strftime("%Y-%m-%d")
    agent = Agent(client=FakeGroqClient([]))

    # Phone 5-attempt cap
    sid_p = "sess-cap-phone"
    agent.handle_message(sid_p, "Book Appointment")
    agent.handle_message(sid_p, "Test User")
    agent.handle_message(sid_p, "RAG Systems")
    agent.handle_message(sid_p, d1)
    agent.handle_message(sid_p, "4:00 PM")

    for i in range(4):
        r = agent.handle_message(sid_p, f"1234{i}")
        assert agent.booking_flow.get_state_snapshot(sid_p).expected_field == "phone"
        assert "start over" not in r["reply"].lower()

    r5_p = agent.handle_message(sid_p, "99999")
    snap_p = agent.booking_flow.get_state_snapshot(sid_p)
    assert snap_p.expected_field == "phone"
    assert snap_p.name == "Test User"
    assert snap_p.service == "RAG Systems"
    assert snap_p.date == d1
    assert snap_p.time == "16:00"
    assert "start over" in r5_p["reply"].lower()
    assert "human" in r5_p["reply"].lower()

    # Email 5-attempt cap
    sid_e = "sess-cap-email"
    agent.handle_message(sid_e, "Book Appointment")
    agent.handle_message(sid_e, "Test User")
    agent.handle_message(sid_e, "RAG Systems")
    agent.handle_message(sid_e, d1)
    agent.handle_message(sid_e, "4:00 PM")
    agent.handle_message(sid_e, "03000000000")

    for i in range(4):
        r = agent.handle_message(sid_e, f"notanemail{i}")
        assert agent.booking_flow.get_state_snapshot(sid_e).expected_field == "email"
        assert "start over" not in r["reply"].lower()

    r5_e = agent.handle_message(sid_e, "stillbad")
    snap_e = agent.booking_flow.get_state_snapshot(sid_e)
    assert snap_e.expected_field == "email"
    assert snap_e.name == "Test User"
    assert snap_e.service == "RAG Systems"
    assert snap_e.date == d1
    assert snap_e.time == "16:00"
    assert snap_e.phone == "+923000000000"
    assert "start over" in r5_e["reply"].lower()
    assert "human" in r5_e["reply"].lower()


def test_recent_past_day_month_reports_past_not_next_year_window(temp_db):
    """Entering yesterday as '<day> <month>' returns past-date error instead of rolling to next year."""
    from app.tools import get_now_pkt

    yesterday = get_now_pkt().date() - timedelta(days=1)
    yesterday_dm = yesterday.strftime("%d %b").lstrip("0").lower()

    agent = Agent(client=FakeGroqClient([]))
    sid = "sess-past-dm"
    agent.handle_message(sid, "Book Appointment")
    agent.handle_message(sid, "RAG Systems")

    r_past = agent.handle_message(sid, yesterday_dm)
    assert "already passed" in r_past["reply"].lower()
    assert "40 days" not in r_past["reply"].lower()
    assert agent.booking_flow.get_state_snapshot(sid).expected_field == "date"


def test_email_typo_gmai_prompts_confirmation_before_summary(temp_db):
    """Entering user@gmai.com prompts 'Did you mean ...@gmail.com?' instead of going straight to final confirmation."""
    from app.tools import get_now_pkt

    d1 = (get_now_pkt() + timedelta(days=4)).strftime("%Y-%m-%d")
    agent = Agent(client=FakeGroqClient([]))
    sid = "sess-typo-gmai"

    agent.handle_message(sid, "Book Appointment")
    agent.handle_message(sid, "RAG Systems")
    agent.handle_message(sid, d1)
    agent.handle_message(sid, "4:00 PM")
    agent.handle_message(sid, "Test User")
    agent.handle_message(sid, "03000000000")

    r_typo = agent.handle_message(sid, "testuser@gmai.com")
    assert "did you mean @gmail.com" in r_typo["reply"].lower()
    snap = agent.booking_flow.get_state_snapshot(sid)
    assert snap.expected_field == "email"
    assert snap.pending_confirmation is False

    r_confirm_typo = agent.handle_message(sid, "yes")
    snap_after = agent.booking_flow.get_state_snapshot(sid)
    assert snap_after.email == "testuser@gmail.com"
    assert snap_after.pending_confirmation is True
    assert "testuser@gmail.com" in r_confirm_typo["reply"].lower()


def test_intent_typo_appoinemnt_not_saved_as_name_and_farooq_updates_name(temp_db):
    """'book my appoinemnt' must not set name='appoinemnt'; asking about name then replying 'farooq' sets name='farooq'."""
    agent = Agent(client=FakeGroqClient([]))
    sid = "sess-appoinemnt-name"

    r1 = agent.handle_message(sid, "book my appoinemnt")
    snap1 = agent.booking_flow.get_state_snapshot(sid)
    assert snap1.active is True
    assert snap1.name is None
    assert snap1.expected_field == "name"
    assert "name" in r1["reply"].lower()

    r2 = agent.handle_message(sid, "RAG Systems")
    snap2 = agent.booking_flow.get_state_snapshot(sid)
    assert snap2.service == "RAG Systems"
    assert snap2.expected_field == "name"
    assert "name" in r2["reply"].lower()

    # Mid-booking question about name followed by single-word name "farooq"
    r_ask = agent.handle_message(sid, "yo have my name ?")
    assert "name" in r_ask["reply"].lower()
    assert agent.booking_flow.get_state_snapshot(sid).expected_field == "name"

    r_name = agent.handle_message(sid, "farooq")
    snap3 = agent.booking_flow.get_state_snapshot(sid)
    assert snap3.name == "farooq"
    assert snap3.expected_field == "date"
    assert "which day works for you" in r_name["reply"].lower()


@pytest.mark.parametrize(
    "raw_email,expected_domain",
    [
        ("farooqdaniyal513@gmail.om", "gmail.com"),
        ("x@gmail.con", "gmail.com"),
        ("x@gmail.co", "gmail.com"),
        ("x@gmail.cm", "gmail.com"),
        ("x@gamil.com", "gmail.com"),
        ("x@gmial.com", "gmail.com"),
        ("x@gmai.com", "gmail.com"),
        ("x@yahoo.om", "yahoo.com"),
        ("x@yahoo.con", "yahoo.com"),
        ("x@hotmail.om", "hotmail.com"),
        ("x@outlook.om", "outlook.com"),
        ("X@GMAIL.OM", "gmail.com"),
    ],
)
def test_validate_email_tier_a_rejections(raw_email, expected_domain):
    """Tier A known provider typos (including uppercase) are rejected with the matching suggestion."""
    from app.validation import validate_email

    res = validate_email(raw_email)
    assert res.ok is False
    assert res.reason == "typo_tier_a"
    assert res.suggested_domain == expected_domain
    assert res.suggestion is not None and res.suggestion.endswith(f"@{expected_domain}")


def test_validate_email_accepted_and_structural_rejects():
    """Valid emails (including .co/.om and plus-addressing) pass with domain lowercased; malformed ones fail."""
    from app.validation import validate_email

    for ok_raw, expected_norm in [
        ("user@gmail.com", "user@gmail.com"),
        ("first.last+tag@gmail.com", "first.last+tag@gmail.com"),
        ("a@company.co", "a@company.co"),
        ("a@example.om", "a@example.om"),
        ("a@mail.company.co.uk", "a@mail.company.co.uk"),
        ("A@Gmail.COM", "A@gmail.com"),
        ("a@x.com,", "a@x.com"),
    ]:
        res = validate_email(ok_raw)
        assert res.ok is True, f"Expected {ok_raw} to be valid, got {res}"
        assert res.email_normalized == expected_norm

    for bad_raw in [
        "a@@b.com",
        "a b@x.com",
        "a..b@x.com",
        ".a@x.com",
        "a@x",
        "a@x.c",
        "a@-x.com",
        ("a" * 65) + "@x.com",
        "",
    ]:
        res = validate_email(bad_raw)
        assert res.ok is False, f"Expected {bad_raw!r} to be rejected"


def test_email_tier_a_pending_suggestion_yes_new_email_and_no_leak(temp_db, caplog):
    """Tier A reject -> 'yes' accepts suggestion; 'yes' with no pending suggestion is not an email; new email replaces suggestion; logs mask raw email."""
    import logging
    from app.tools import book_appointment, get_now_pkt

    d1 = (get_now_pkt() + timedelta(days=4)).strftime("%Y-%m-%d")
    agent = Agent(client=FakeGroqClient([]))
    sid = "sess-tier-a-flow"

    agent.handle_message(sid, "Book Appointment")
    agent.handle_message(sid, "Test User")
    agent.handle_message(sid, "RAG Systems")
    agent.handle_message(sid, d1)
    agent.handle_message(sid, "4:00 PM")
    agent.handle_message(sid, "03000000000")

    # 'yes' with NO pending suggestion is NOT treated as an email
    r_yes_empty = agent.handle_message(sid, "yes")
    assert agent.booking_flow.get_state_snapshot(sid).email is None
    assert agent.booking_flow.get_state_snapshot(sid).expected_field == "email"
    assert "please confirm" not in r_yes_empty["reply"].lower()

    # Tier A typo rejects with suggestion, keeps all fields, and 'yes' accepts suggested address
    with caplog.at_level(logging.INFO):
        r_typo = agent.handle_message(sid, "farooqdaniyal513@gmail.om")
        assert "invalid email address - did you mean @gmail.com?" in r_typo["reply"].lower()
        snap = agent.booking_flow.get_state_snapshot(sid)
        assert snap.expected_field == "email"
        assert snap.name == "Test User"
        assert snap.phone == "+923000000000"

        r_accept = agent.handle_message(sid, "yes")
        assert "farooqdaniyal513@gmail.com" in r_accept["reply"]
        assert "please confirm (yes/no)." in r_accept["reply"].lower()
        assert agent.booking_flow.get_state_snapshot(sid).email == "farooqdaniyal513@gmail.com"
        assert "farooqdaniyal513@gmail.om" not in caplog.text

    # New email replaces pending suggestion
    sid2 = "sess-tier-a-replace"
    agent.handle_message(sid2, "Book Appointment")
    agent.handle_message(sid2, "Test User")
    agent.handle_message(sid2, "RAG Systems")
    agent.handle_message(sid2, d1)
    agent.handle_message(sid2, "5:00 PM")
    agent.handle_message(sid2, "03000000000")
    agent.handle_message(sid2, "test@gmail.om")
    r_rep = agent.handle_message(sid2, "test@example.com")
    assert "test@example.com" in r_rep["reply"]
    assert "please confirm (yes/no)." in r_rep["reply"].lower()

    # Direct tool-layer call rejects Tier A typo domain
    tool_res = book_appointment(
        customer_name="Test User",
        customer_phone="03000000000",
        customer_email="farooqdaniyal513@gmail.om",
        service_type="RAG Systems",
        date=d1,
        time_slot="18:00",
        db_path=temp_db,
    )
    assert tool_res["success"] is False
    assert "did you mean @gmail.com" in tool_res["message"].lower()


def test_verify_flow_typo_or_malformed_email_does_not_count_toward_lockout(temp_db):
    """In modify/cancel verification, typo/malformed email gives hint without incrementing failure counter; wrong valid email increments it."""
    from app.security import verification_lockout
    from app.tools import book_appointment, get_now_pkt

    d1 = (get_now_pkt() + timedelta(days=4)).strftime("%Y-%m-%d")
    b = book_appointment("Test User", "03000000000", "test@example.com", "RAG Systems", d1, "14:00", db_path=temp_db)
    ref = b["data"]["reference_code"]

    agent = Agent(client=FakeGroqClient([]))
    sid = "sess-verify-typo-lockout"
    agent.handle_message(sid, f"Cancel appointment {ref}")

    r_typo = agent.handle_message(sid, "test@gmail.om")
    assert "did you mean @gmail.com" in r_typo["reply"].lower()
    assert len(verification_lockout.session_failures.get(sid, [])) == 0

    r_bad = agent.handle_message(sid, "bad@@example.com")
    assert "invalid email address" in r_bad["reply"].lower()
    assert len(verification_lockout.session_failures.get(sid, [])) == 0

    # Wrong but well-formed email increments failure counter and gives generic mismatch
    r_wrong = agent.handle_message(sid, "other@example.com")
    assert "do not match" in r_wrong["reply"].lower() or "couldn't verify" in r_wrong["reply"].lower()
    assert len(verification_lockout.session_failures.get(sid, [])) == 1


def test_time_step_date_changes_bare_numbers_and_combined_date_time(temp_db, monkeypatch):
    """At time step: explicit dates update date + fresh human-header picker; bare '1'/'2'/'11'/'4 pm' remain times; 'tomorrow 3 pm' sets both; bad date keeps old date."""
    from zoneinfo import ZoneInfo

    fixed_now = datetime(2026, 12, 31, 10, 0, tzinfo=ZoneInfo("Asia/Karachi"))
    monkeypatch.setattr("app.tools.get_now_pkt", lambda: fixed_now)
    monkeypatch.setattr("app.booking_flow.get_now_pkt", lambda: fixed_now)
    monkeypatch.setattr("app.validation.today_pkt", lambda: fixed_now.date())

    agent = Agent(client=FakeGroqClient([]))
    sid = "sess-time-date-change"
    agent.handle_message(sid, "Book Appointment")
    agent.handle_message(sid, "Test User")
    agent.handle_message(sid, "RAG Systems")
    agent.handle_message(sid, "2027-01-05")

    # Explicit date phrases at time step update state.date and return fresh human-format picker
    for phrase, expected_iso, expected_header in [
        ("1 jan", "2027-01-01", "Fri, 1 Jan 2027 · PKT"),
        ("1 January", "2027-01-01", "Fri, 1 Jan 2027 · PKT"),
        ("2 January", "2027-01-02", "Sat, 2 Jan 2027 · PKT"),
        ("tomorrow", "2027-01-01", "Fri, 1 Jan 2027 · PKT"),
        ("friday", "2027-01-01", "Fri, 1 Jan 2027 · PKT"),
    ]:
        r = agent.handle_message(sid, phrase)
        assert r["ui_hint"] == "time_choice"
        assert r["slot_picker"]["date"] == expected_iso
        assert r["slot_picker"]["header_display"] == expected_header
        assert r["booking_state"]["date"] == expected_iso
        assert agent.booking_flow.get_state_snapshot(sid).expected_field == "time"

    # Invalid/past/out-of-window date keeps previous valid date and time step
    r_past = agent.handle_message(sid, "2026-12-20")
    assert "already passed" in r_past["reply"].lower()
    assert agent.booking_flow.get_state_snapshot(sid).date == "2027-01-01"
    assert agent.booking_flow.get_state_snapshot(sid).expected_field == "time"

    r_far = agent.handle_message(sid, "2027-05-01")
    assert "40 days" in r_far["reply"].lower()
    assert agent.booking_flow.get_state_snapshot(sid).date == "2027-01-01"
    assert agent.booking_flow.get_state_snapshot(sid).expected_field == "time"

    # "tomorrow 3 pm" sets both; bad time keeps new date and re-prompts time
    r_bad_combo = agent.handle_message(sid, "2027-01-03 9:00 PM")
    assert "business hours" in r_bad_combo["reply"].lower()
    assert agent.booking_flow.get_state_snapshot(sid).date == "2027-01-03"
    assert agent.booking_flow.get_state_snapshot(sid).expected_field == "time"

    r_good_combo = agent.handle_message(sid, "tomorrow 3 pm")
    snap = agent.booking_flow.get_state_snapshot(sid)
    assert snap.date == "2027-01-01"
    assert snap.time == "15:00"
    assert snap.expected_field == "phone"

    # Bare "1", "2", "11" and "4 pm" are still parsed as times on the time step
    for bare_tok, expected_hhmm in [("1", "13:00"), ("2", "14:00"), ("11", "11:00"), ("4 pm", "16:00")]:
        sid_b = f"sess-bare-{bare_tok}"
        agent.handle_message(sid_b, "Book Appointment")
        agent.handle_message(sid_b, "Test User")
        agent.handle_message(sid_b, "RAG Systems")
        agent.handle_message(sid_b, "2027-01-05")
        agent.handle_message(sid_b, bare_tok)
        assert agent.booking_flow.get_state_snapshot(sid_b).time == expected_hhmm
        assert agent.booking_flow.get_state_snapshot(sid_b).date == "2027-01-05"


def test_frozen_clock_year_rollover_midnight_pkt_and_zero_slots_today(temp_db, monkeypatch):
    """Frozen clock at 31 Dec 22:23 PKT (crossing UTC midnight): '1 jan' -> next year; 'today' -> No slots left + date_options from tomorrow."""
    from zoneinfo import ZoneInfo

    # 2026-12-31 22:23 PKT == 2026-12-31 17:23 UTC; also test 2027-01-01 00:30 PKT (2026-12-31 19:30 UTC)
    pkt_night = datetime(2026, 12, 31, 22, 23, tzinfo=ZoneInfo("Asia/Karachi"))
    monkeypatch.setattr("app.tools.get_now_pkt", lambda: pkt_night)
    monkeypatch.setattr("app.booking_flow.get_now_pkt", lambda: pkt_night)
    monkeypatch.setattr("app.validation.today_pkt", lambda: pkt_night.date())

    agent = Agent(client=FakeGroqClient([]))
    sid = "sess-dec31-rollover"
    agent.handle_message(sid, "Book Appointment")
    agent.handle_message(sid, "Test User")
    agent.handle_message(sid, "RAG Systems")

    # Today (22:23 PKT) has 0 available slots -> No slots left + date_options starting tomorrow
    r_today = agent.handle_message(sid, "today")
    assert "no slots left" in r_today["reply"].lower()
    assert r_today["ui_hint"] == "date_choice"
    assert r_today["date_options"][0]["date"] == "2027-01-01"
    assert r_today["date_options"][0]["label"].startswith("Tomorrow")

    # "1 jan" rolls over to 2027-01-01 and returns time_choice picker
    r_jan1 = agent.handle_message(sid, "1 jan")
    assert r_jan1["ui_hint"] == "time_choice"
    assert r_jan1["slot_picker"]["date"] == "2027-01-01"
    assert r_jan1["slot_picker"]["header_display"] == "Fri, 1 Jan 2027 · PKT"

    # Midnight UTC vs PKT: 2026-12-31 20:00 UTC is 2027-01-01 01:00 PKT
    pkt_after_midnight = datetime(2027, 1, 1, 1, 0, tzinfo=ZoneInfo("Asia/Karachi"))
    monkeypatch.setattr("app.tools.get_now_pkt", lambda: pkt_after_midnight)
    monkeypatch.setattr("app.booking_flow.get_now_pkt", lambda: pkt_after_midnight)
    monkeypatch.setattr("app.validation.today_pkt", lambda: pkt_after_midnight.date())

    sid_mid = "sess-pkt-midnight"
    agent.handle_message(sid_mid, "Book Appointment")
    agent.handle_message(sid_mid, "Test User")
    agent.handle_message(sid_mid, "RAG Systems")
    r_mid = agent.handle_message(sid_mid, "today")
    assert r_mid["ui_hint"] == "time_choice"
    assert r_mid["slot_picker"]["date"] == "2027-01-01"


def test_fully_booked_date_options_single_range_query_and_none_in_window(temp_db, monkeypatch):
    """Fully booked date returns date_options excluding it, using a single SQLite range query; none-in-window suggests human."""
    from zoneinfo import ZoneInfo
    from app.database import create_appointment
    from app.tools import DAILY_SLOTS, BOOKING_WINDOW_DAYS, get_open_dates_in_window

    fixed_now = datetime(2026, 12, 31, 10, 0, tzinfo=ZoneInfo("Asia/Karachi"))
    monkeypatch.setattr("app.tools.get_now_pkt", lambda: fixed_now)
    monkeypatch.setattr("app.booking_flow.get_now_pkt", lambda: fixed_now)
    monkeypatch.setattr("app.validation.today_pkt", lambda: fixed_now.date())

    d1 = "2027-01-01"
    d2 = "2027-01-02"
    # Fully book d2 (2027-01-02)
    for slot in DAILY_SLOTS:
        create_appointment(
            customer_name="Filler",
            customer_phone="+923000000000",
            customer_email="test@example.com",
            service_type="RAG Systems",
            date=d2,
            time_slot=slot,
            db_path=temp_db,
        )

    # Assert get_open_dates_in_window uses ONE range query (not N+1 per day)
    from app import database as db_mod
    orig_get_db = db_mod.get_db
    query_count = 0

    class CountingConn:
        def __init__(self, inner):
            self._inner = inner

        def execute(self, *args, **kwargs):
            nonlocal query_count
            query_count += 1
            return self._inner.execute(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    from contextlib import contextmanager

    @contextmanager
    def counting_get_db(*args, **kwargs):
        with orig_get_db(*args, **kwargs) as conn:
            yield CountingConn(conn)

    monkeypatch.setattr("app.tools.get_db", counting_get_db)
    opts = get_open_dates_in_window(limit=5, db_path=temp_db, mark_next_available=True)
    assert query_count == 1
    assert d2 not in [o["date"] for o in opts]
    assert d1 in [o["date"] for o in opts]

    # Booking flow on fully booked d2 -> No slots left + date_options without d2
    agent = Agent(client=FakeGroqClient([]))
    sid = "sess-full-day"
    agent.handle_message(sid, "Book Appointment")
    agent.handle_message(sid, "Test User")
    agent.handle_message(sid, "RAG Systems")
    r_full = agent.handle_message(sid, d2)
    assert "no slots left" in r_full["reply"].lower()
    assert r_full["ui_hint"] == "date_choice"
    assert d2 not in [o["date"] for o in r_full["date_options"]]

    # None in window: book every day in window and verify plain human message, no empty options
    for offset in range(0, BOOKING_WINDOW_DAYS + 1):
        d_str = (fixed_now.date() + timedelta(days=offset)).strftime("%Y-%m-%d")
        if d_str == d2:
            continue
        for slot in DAILY_SLOTS:
            create_appointment(
                customer_name="Filler",
                customer_phone="+923000000000",
                customer_email="test@example.com",
                service_type="RAG Systems",
                date=d_str,
                time_slot=slot,
                db_path=temp_db,
            )

    sid_none = "sess-none-in-win"
    agent.handle_message(sid_none, "Book Appointment")
    agent.handle_message(sid_none, "Test User")
    agent.handle_message(sid_none, "RAG Systems")
    r_none = agent.handle_message(sid_none, d1)
    assert "human" in r_none["reply"].lower()
    assert r_none["date_options"] is None
    assert r_none["ui_hint"] is None


def test_stale_picker_rejection_and_reschedule_date_change(temp_db, monkeypatch):
    """Stale picker click with mismatching date is rejected with fresh picker; matching date works; reschedule new-time behaves the same."""
    from zoneinfo import ZoneInfo
    from app.tools import book_appointment

    fixed_now = datetime(2026, 12, 31, 10, 0, tzinfo=ZoneInfo("Asia/Karachi"))
    monkeypatch.setattr("app.tools.get_now_pkt", lambda: fixed_now)
    monkeypatch.setattr("app.booking_flow.get_now_pkt", lambda: fixed_now)
    monkeypatch.setattr("app.validation.today_pkt", lambda: fixed_now.date())

    agent = Agent(client=FakeGroqClient([]))
    sid = "sess-stale-picker"
    agent.handle_message(sid, "Book Appointment")
    agent.handle_message(sid, "Test User")
    agent.handle_message(sid, "RAG Systems")
    agent.handle_message(sid, "2027-01-02")

    # Stale picker click carrying old date 2027-01-01 when state.date is 2027-01-02
    r_stale = agent.handle_message(
        sid, "14:00", action="select_slot", date="2027-01-01", time_slot="14:00"
    )
    assert "earlier date" in r_stale["reply"].lower()
    assert r_stale["ui_hint"] == "time_choice"
    assert r_stale["slot_picker"]["date"] == "2027-01-02"
    assert agent.booking_flow.get_state_snapshot(sid).time is None

    # Matching date works
    r_match = agent.handle_message(
        sid, "14:00", action="select_slot", date="2027-01-02", time_slot="14:00"
    )
    assert agent.booking_flow.get_state_snapshot(sid).time == "14:00"
    assert agent.booking_flow.get_state_snapshot(sid).expected_field == "phone"

    # Reschedule new-time step: date change + stale picker rejection
    b = book_appointment("Test User", "03000000000", "test@example.com", "RAG Systems", "2027-01-05", "12:00", db_path=temp_db)
    ref = b["data"]["reference_code"]
    sid_r = "sess-resched-date-change"
    agent.handle_message(sid_r, f"Reschedule {ref}")
    agent.handle_message(sid_r, "test@example.com")
    r_r1 = agent.handle_message(sid_r, "2027-01-06")
    assert r_r1["ui_hint"] == "time_choice"
    assert r_r1["slot_picker"]["date"] == "2027-01-06"

    # Change date at reschedule new-time step
    r_r2 = agent.handle_message(sid_r, "7 jan")
    assert r_r2["ui_hint"] == "time_choice"
    assert r_r2["slot_picker"]["date"] == "2027-01-07"
    assert r_r2["slot_picker"]["header_display"] == "Thu, 7 Jan 2027 · PKT"

    # Stale picker click on reschedule
    r_r_stale = agent.handle_message(
        sid_r, "15:00", action="select_slot", date="2027-01-06", time_slot="15:00"
    )
    assert "earlier date" in r_r_stale["reply"].lower()
    assert r_r_stale["slot_picker"]["date"] == "2027-01-07"
