"""
Port-Auflösung in serve.py: fester Wunsch-Port aus config.yaml
(dashboard_port), Fallback auf freien Port nur wenn belegt.
"""
from __future__ import annotations

import socket

from src.view.serve import find_free_port, resolve_port


def test_resolve_port_uses_preferred_port_when_free():
    preferred = find_free_port()
    assert resolve_port(preferred_port=preferred) == preferred


def test_resolve_port_falls_back_when_preferred_is_busy():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as blocker:
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        busy_port = blocker.getsockname()[1]

        resolved = resolve_port(preferred_port=busy_port)
        assert resolved != busy_port

        # Der Fallback-Port muss tatsächlich bindbar sein.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", resolved))


def test_resolve_port_without_preference_returns_free_port():
    resolved = resolve_port(preferred_port=None)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", resolved))


def test_dashboard_port_configured():
    """config.yaml setzt dashboard_port, config.py exponiert DASHBOARD_PORT."""
    from src.config.config import DASHBOARD_PORT
    assert DASHBOARD_PORT == 8050
