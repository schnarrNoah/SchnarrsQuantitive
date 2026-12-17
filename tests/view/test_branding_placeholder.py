from __future__ import annotations

from src.view.theme import branding_placeholder


def test_branding_placeholder_shows_scs_wordmark():
    out = str(branding_placeholder())
    assert "SCS" in out
    assert "scs-placeholder" in out


def test_branding_placeholder_with_message():
    out = str(branding_placeholder(message="Strategie wählen"))
    assert "Strategie wählen" in out
