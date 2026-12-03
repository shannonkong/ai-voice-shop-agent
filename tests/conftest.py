import sys
from pathlib import Path

# Let tests import each other's helpers (e.g. test_mcp_server uses test_search._p).
sys.path.insert(0, str(Path(__file__).parent))

import pytest


@pytest.fixture(autouse=True)
def _offline_guardrail(monkeypatch):
    """Tests never call the real ProofAgent Nano API (it has a monthly quota), even if .env has a key.
    Tests that exercise Nano pass their own mocked client."""
    monkeypatch.setenv("GUARDRAIL", "local")
    monkeypatch.delenv("PROMPT_SCREEN", raising=False)
    monkeypatch.delenv("NANO_ON_ERROR", raising=False)
