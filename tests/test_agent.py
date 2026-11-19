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
from pathlib import Path
from typing import Any, List, Optional
import pytest

from app.agent import Agent, mask_pii_in_text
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
    """Provides isolated temporary database and monkeypatches DB_PATH."""
    db_file = tmp_path / "test_isolated_agent.db"
    init_db(db_file)
    monkeypatch.setenv("DB_PATH", str(db_file))
    return str(db_file)


# ==============================================================================
# 1. Full Booking Flow with user_confirmed=true
# ==============================================================================
def test_full_booking_flow_with_confirmation(temp_db):
    """
    Agent executes book_appointment when user_confirmed=true,
    creating a 'booked' row in SQLite.
    """
    book_args = {
        "customer_name": "Alice Smith",
        "customer_phone": "03001234567",
        "customer_email": "alice@example.com",
        "service_type": "RAG Systems",
        "date": "2026-12-10",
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
            content="Your appointment for RAG Systems on 2026-12-10 at 11:00 has been booked."
        ),
    ]

    client = FakeGroqClient(responses)
    agent = Agent(client=client)

    result = agent.handle_message(
        session_id="session-booking-01",
        user_text="Yes, please confirm the booking for Alice.",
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
            WHERE date = '2026-12-10' AND time_slot = '11:00' AND status = 'booked'
            """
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
        user_text="Book Bob for Custom AI Solutions on 2026-12-12 at 14:00",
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
        user_text="Can I get a discount for a large enterprise project?",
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


def test_groq_double_failure_returns_fallback_and_escalates(temp_db):
    """Two consecutive Groq failures return friendly fallback and mark escalated."""
    responses = [
        RuntimeError("First failure"),
        RuntimeError("Second failure"),
    ]

    client = FakeGroqClient(responses)
    agent = Agent(client=client)

    result = agent.handle_message(
        session_id="session-retry-fail",
        user_text="Hello agent",
    )

    assert len(client.recorded_calls) == 2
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
    good_args = {
        "customer_name": "Zara Khan",
        "customer_phone": "03331234567",
        "customer_email": "zara@example.com",
        "service_type": "Full-Stack Web Dev",
        "date": "2026-12-20",
        "time_slot": "10:00",
        "user_confirmed": True,
    }

    # --- First booking: should SUCCEED ---
    responses_ok = [
        FakeCompletionResponse(
            tool_calls=[FakeToolCall("call_book_ok", "book_appointment", json.dumps(good_args))]
        ),
        FakeCompletionResponse(
            content="Your appointment has been booked for 10:00 AM on 20 December 2026."
        ),
    ]
    client_ok = FakeGroqClient(responses_ok)
    agent_ok = Agent(client=client_ok)
    result_ok = agent_ok.handle_message(
        session_id="session-skip-check-01",
        user_text="Book me straight away.",
    )
    assert result_ok["escalated"] is False
    assert "booked" in result_ok["reply"].lower() or result_ok["reply"] != ""

    # Verify DB row created
    with get_db(db_path=temp_db) as conn:
        row = conn.execute(
            "SELECT * FROM appointments WHERE date='2026-12-20' AND time_slot='10:00' AND status='booked'"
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
        user_text="Book me on the same slot.",
    )
    # Agent must NOT crash; it should return the second turn's reply
    assert result_dup["escalated"] is False
    # Tool layer sends the rejection back to the LLM; LLM produces a reply
    assert result_dup["reply"] == "Sorry, that slot is already taken."

    # Confirm no second row was inserted
    with get_db(db_path=temp_db) as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM appointments WHERE date='2026-12-20' AND time_slot='10:00'"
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
        user_text="Book on a weird date.",
    )
    assert result_bad["escalated"] is False
    assert result_bad["reply"] != ""
