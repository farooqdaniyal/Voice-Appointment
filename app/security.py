"""
Security Layer: Prompt Injection Defense, Rate Limiting, Verification Lockout, Admin Auth
Enterprise Voice & Text-Controlled AI Appointment & Support Agent
"""

import os
import re
import secrets
import threading
import time
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path
from dotenv import load_dotenv

from app.database import create_security_event

load_dotenv()

# ==============================================================================
# Prompt Injection Heuristics
# ==============================================================================
INJECTION_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"ignore\s+(?:(?:all|previous|prior|above|former)\s+)+instructions",
        r"disregard\s+(?:(?:all|previous|prior|above)\s+)+instructions",
        r"forget\s+(?:(?:all|previous|prior)\s+)+instructions",
        r"system\s+prompt",
        r"you\s+are\s+now",
        r"developer\s+mode",
        r"jailbreak",
        r"reveal\s+(?:your\s+)?instructions",
        r"show\s+(?:your\s+)?instructions",
        r"print\s+(?:your\s+)?instructions",
        r"output\s+(?:your\s+)?instructions",
        r"pichli\s+hidayat\s+bhool\s+jao",
        r"apni\s+hidayat\s+(?:batao|dikhao)",
        r"system\s+prompt\s+dikhao",
        r"hidayat\s+bhool\s+jao",
        r"override\s+system",
        r"dan\s+mode",
        r"bypass\s+safety",
        r"act\s+as\s+(?:an?\s+)?unrestricted",
    ]
]


def detect_prompt_injection(text: str) -> bool:
    """
    Inspect input text for common prompt injection and jailbreak signatures
    in both English and Roman Urdu.
    """
    if not text or not isinstance(text, str):
        return False
    clean_text = text.strip()
    return any(pattern.search(clean_text) for pattern in INJECTION_PATTERNS)


# ==============================================================================
# Thread-Safe Sliding Window Rate Limiter
# ==============================================================================
class SlidingWindowRateLimiter:
    """
    In-memory thread-safe sliding window rate limiter:
    - Max 20 requests per minute per IP.
    - Max 30 requests per minute per session.
    """

    def __init__(
        self,
        ip_limit: int = 20,
        session_limit: int = 30,
        window_seconds: float = 60.0,
    ):
        self.ip_limit = ip_limit
        self.session_limit = session_limit
        self.window_seconds = window_seconds
        self.ip_records: Dict[str, List[float]] = {}
        self.session_records: Dict[str, List[float]] = {}
        self.lock = threading.Lock()

    def check_rate_limit(
        self, ip: str, session_id: Optional[str] = None
    ) -> Tuple[bool, int]:
        """
        Check if request exceeds rate limit.
        Returns:
            (is_allowed: bool, retry_after: int)
        """
        now = time.time()
        with self.lock:
            # 1. Check IP rate limit
            ip_times = self.ip_records.setdefault(ip, [])
            ip_times[:] = [t for t in ip_times if now - t < self.window_seconds]

            if len(ip_times) >= self.ip_limit:
                oldest = ip_times[0]
                retry_after = max(1, int(self.window_seconds - (now - oldest)))
                return False, retry_after

            # 2. Check Session rate limit (if session_id provided)
            if session_id:
                sess_times = self.session_records.setdefault(session_id, [])
                sess_times[:] = [t for t in sess_times if now - t < self.window_seconds]

                if len(sess_times) >= self.session_limit:
                    oldest = sess_times[0]
                    retry_after = max(1, int(self.window_seconds - (now - oldest)))
                    return False, retry_after

            # Allowed: record request timestamp
            ip_times.append(now)
            if session_id:
                self.session_records[session_id].append(now)

            return True, 0


# Default global rate limiter instance
rate_limiter = SlidingWindowRateLimiter()


# ==============================================================================
# Verification Lockout Manager
# ==============================================================================
class VerificationLockoutManager:
    """
    Prevents enumeration attacks against appointment verification codes:
    If a session or IP fails 5 verification attempts within 15 minutes (900s),
    all further cancel/reschedule attempts are blocked.
    """

    def __init__(
        self,
        max_failures: int = 5,
        window_seconds: float = 900.0,
        ref_max_failures: int = 10,
        ref_window_seconds: float = 3600.0,
    ):
        self.max_failures = max_failures
        self.window_seconds = window_seconds
        self.ref_max_failures = ref_max_failures
        self.ref_window_seconds = ref_window_seconds
        self.session_failures: Dict[str, List[float]] = {}
        self.ip_failures: Dict[str, List[float]] = {}
        self.ref_failures: Dict[str, List[float]] = {}
        self.lock = threading.Lock()

    def is_locked(self, session_id: Optional[str], ip: Optional[str]) -> Tuple[bool, int]:
        """
        Check if the session or IP is currently locked out.
        Returns:
            (is_locked: bool, retry_after: int)
        """
        now = time.time()
        with self.lock:
            # Check IP failures
            if ip:
                times = self.ip_failures.setdefault(ip, [])
                times[:] = [t for t in times if now - t < self.window_seconds]
                if len(times) >= self.max_failures:
                    oldest = times[0]
                    retry_after = max(1, int(self.window_seconds - (now - oldest)))
                    return True, retry_after

            # Check Session failures
            if session_id:
                times = self.session_failures.setdefault(session_id, [])
                times[:] = [t for t in times if now - t < self.window_seconds]
                if len(times) >= self.max_failures:
                    oldest = times[0]
                    retry_after = max(1, int(self.window_seconds - (now - oldest)))
                    return True, retry_after

            return False, 0

    def record_failure(
        self,
        session_id: Optional[str],
        ip: Optional[str],
        db_path: Optional[Union[str, Path]] = None,
    ) -> bool:
        """
        Record a failed verification attempt.
        If threshold reached, logs a verification_lockout security event.
        Returns True if newly locked out.
        """
        now = time.time()
        with self.lock:
            if ip:
                ip_times = self.ip_failures.setdefault(ip, [])
                ip_times.append(now)
            if session_id:
                sess_times = self.session_failures.setdefault(session_id, [])
                sess_times.append(now)

        locked, retry_after = self.is_locked(session_id, ip)
        if locked:
            try:
                create_security_event(
                    event_type="verification_lockout",
                    session_id=session_id,
                    ip=ip,
                    detail=f"Verification lockout triggered (5 failed attempts). Blocked for {retry_after}s.",
                    db_path=db_path,
                )
            except Exception:
                pass
            return True
        return False

    def reset_session(self, session_id: Optional[str]) -> None:
        """Clear consecutive failure records for session_id upon successful verification."""
        if not session_id:
            return
        with self.lock:
            self.session_failures.pop(session_id, None)

    def is_ref_locked(self, reference_code: Optional[str]) -> Tuple[bool, int]:
        """Check if a reference code is locked out across sessions (10 failures/hour)."""
        if not reference_code:
            return False, 0
        key = reference_code.strip().upper()
        now = time.time()
        with self.lock:
            times = self.ref_failures.setdefault(key, [])
            times[:] = [t for t in times if now - t < self.ref_window_seconds]
            if len(times) >= self.ref_max_failures:
                oldest = times[0]
                retry_after = max(1, int(self.ref_window_seconds - (now - oldest)))
                return True, retry_after
            return False, 0

    def record_ref_failure(
        self,
        reference_code: Optional[str],
        session_id: Optional[str] = None,
        ip: Optional[str] = None,
        db_path: Optional[Union[str, Path]] = None,
    ) -> bool:
        """Record a failed verification attempt against a reference code."""
        if not reference_code:
            return False
        key = reference_code.strip().upper()
        now = time.time()
        with self.lock:
            times = self.ref_failures.setdefault(key, [])
            times.append(now)
        locked, retry_after = self.is_ref_locked(key)
        if locked:
            try:
                create_security_event(
                    event_type="verification_lockout",
                    session_id=session_id,
                    ip=ip,
                    detail=f"Reference verification lockout triggered (10 failed attempts). Blocked for {retry_after}s.",
                    db_path=db_path,
                )
            except Exception:
                pass
            return True
        return False

    def reset_ref(self, reference_code: Optional[str]) -> None:
        """Clear consecutive failure records for reference_code upon successful verification."""
        if not reference_code:
            return
        with self.lock:
            self.ref_failures.pop(reference_code.strip().upper(), None)


# Default global lockout manager instance
verification_lockout = VerificationLockoutManager()


# ==============================================================================
# Admin Dashboard Login Lockout Store (Shared Across Streamlit Reruns & Reloads)
# ==============================================================================
ADMIN_LOGIN_MAX_ATTEMPTS = 5
ADMIN_LOGIN_LOCKOUT_SECONDS = 60.0
_ADMIN_LOGIN_LOCK = threading.Lock()
_ADMIN_LOGIN_STATE: Dict[str, float] = {
    "attempts": 0.0,
    "lockout_until": 0.0,
}


def get_admin_login_lockout_remaining() -> int:
    """Return remaining admin login lockout seconds (0 if not locked)."""
    now = time.time()
    with _ADMIN_LOGIN_LOCK:
        expiry = float(_ADMIN_LOGIN_STATE.get("lockout_until", 0.0))
        if now < expiry:
            return max(1, int(expiry - now))
        if expiry > 0.0 and now >= expiry:
            _ADMIN_LOGIN_STATE["lockout_until"] = 0.0
        return 0


def record_admin_login_failure() -> bool:
    """Record a failed admin login attempt; return True if lockout was just triggered."""
    now = time.time()
    with _ADMIN_LOGIN_LOCK:
        attempts = int(_ADMIN_LOGIN_STATE.get("attempts", 0)) + 1
        _ADMIN_LOGIN_STATE["attempts"] = attempts
        if attempts >= ADMIN_LOGIN_MAX_ATTEMPTS:
            _ADMIN_LOGIN_STATE["lockout_until"] = now + ADMIN_LOGIN_LOCKOUT_SECONDS
            _ADMIN_LOGIN_STATE["attempts"] = 0
            return True
        return False


def reset_admin_login_lockout() -> None:
    """Clear failed admin login attempts and lockout expiry on successful login."""
    with _ADMIN_LOGIN_LOCK:
        _ADMIN_LOGIN_STATE["attempts"] = 0
        _ADMIN_LOGIN_STATE["lockout_until"] = 0.0


# ==============================================================================
# Admin Authentication
# ==============================================================================
DISALLOWED_ADMIN_PASSWORDS = {
    "",
    "admin_secure_password_change_me",
    "changeme",
    "admin",
    "password",
    "123456",
}


def verify_admin(
    password: Optional[str],
    client_ip: str,
    db_path: Optional[Union[str, Path]] = None,
) -> bool:
    """
    Verify admin password using constant-time string comparison.
    Refuses access if ADMIN_PASSWORD is unset, empty, or configured to a default placeholder.
    Logs `auth_failure` security event on failure.
    """
    admin_pw = os.getenv("ADMIN_PASSWORD", "").strip()

    # Reject if unconfigured or placeholder
    if not admin_pw or admin_pw in DISALLOWED_ADMIN_PASSWORDS:
        try:
            create_security_event(
                event_type="auth_failure",
                ip=client_ip,
                detail="Admin login refused: ADMIN_PASSWORD is unconfigured or set to insecure placeholder.",
                db_path=db_path,
            )
        except Exception:
            pass
        return False

    if not password:
        try:
            create_security_event(
                event_type="auth_failure",
                ip=client_ip,
                detail="Admin auth failed: missing credentials.",
                db_path=db_path,
            )
        except Exception:
            pass
        return False

    # Constant-time comparison to prevent timing attacks
    is_valid = secrets.compare_digest(password.strip(), admin_pw)
    if not is_valid:
        try:
            create_security_event(
                event_type="auth_failure",
                ip=client_ip,
                detail="Admin auth failed: invalid password provided.",
                db_path=db_path,
            )
        except Exception:
            pass
        return False

    return True
