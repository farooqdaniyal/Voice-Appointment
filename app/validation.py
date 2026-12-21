"""
Shared Pure Input Validators

Pure validation and normalization helpers with zero I/O and no imports
from app.notifications or app.tools.
"""

import re
from typing import Optional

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
