"""
Shared pytest configuration.
Forces outbound notification channels off by default for every test.
"""

import pytest


@pytest.fixture(autouse=True)
def _disable_outbound_notifications(monkeypatch):
    """Ensure no test or evaluation run can accidentally send real emails or webhooks."""
    monkeypatch.setenv("ENABLE_EMAIL_NOTIFICATIONS", "false")
    monkeypatch.setenv("ENABLE_WHATSAPP_NOTIFICATIONS", "false")
