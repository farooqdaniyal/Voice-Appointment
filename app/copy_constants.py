"""
Single Source of Truth for User-Facing Booking & Scheduling Copy.
Security messages (generic verification mismatch, lockout, _NO_FLOW_CLARIFY_REPLY)
remain in their respective modules.
"""

ASK_NAME_PROMPT = "What name should I put the booking under?"
ASK_SERVICE_PROMPT = "Which service do you need?"
ASK_DATE_PROMPT = "Which day works for you?"
CHANGE_DATE_PROMPT = "Which date works for you?"

NO_SLOTS_IN_WINDOW_PROMPT = (
    "No appointment slots are available in the next 40 days. "
    "Please contact our team directly to speak with a human."
)


def pick_time_prompt(human_date: str) -> str:
    return f"Pick a time on {human_date}."


def no_slots_left_prompt(human_date: str) -> str:
    return f"No slots left on {human_date}. These days are open:"


def slot_accepted_ask_phone_prompt(time_range: str) -> str:
    return f"Got it, {time_range}. What's your phone number?"


def booking_confirmed_reply(service: str, human_date: str, time_range: str, code: str) -> str:
    return f"Done. You're booked for {service} on {human_date}, {time_range}. Your code is {code}."
