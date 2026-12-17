"""
serve.py — geteilte Boot-Runtime für alle Dashboard-Backends.

Port-Suche, Browser-Start und app.run existierten vorher je Version
(v1/v2/v3) als Kopie; neue Backends rufen nur noch serve() auf.
"""
from __future__ import annotations

import logging
import socket
import webbrowser
from pathlib import Path
from threading import Timer

_LAYOUT_PATH = Path(__file__).resolve().parent / "layout.html"


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def port_is_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def resolve_port(*, preferred_port: int | None = None) -> int:
    """Wunsch-Port wenn frei, sonst freier Zufallsport (nie ein Crash
    wegen »Port belegt« — z.B. wenn schon ein Dashboard läuft)."""
    if preferred_port is not None:
        if port_is_free(preferred_port):
            return preferred_port
        print(f"  Port {preferred_port} ist belegt — weiche auf freien Port aus.")
    return find_free_port()


def configured_dashboard_port() -> "int | None":
    """dashboard_port aus config.yaml — None wenn nicht gesetzt oder die
    Config nicht ladbar ist (z.B. Standalone-Nutzung des View-Moduls)."""
    try:
        from src.config.config import DASHBOARD_PORT
        return DASHBOARD_PORT
    except Exception:
        return None


def open_browser_later(*, url: str, delay: float = 1.0) -> None:
    Timer(delay, webbrowser.open, args=[url]).start()


def load_index_string(app) -> None:
    """Lädt src/view/layout.html als Dash-Index-String (best effort)."""
    try:
        app.index_string = _LAYOUT_PATH.read_text(encoding="utf-8")
    except FileNotFoundError:
        pass


def serve(
    app,
    *,
    label: str = "Dashboard",
    debug: bool = False,
    open_browser: bool = True,
    port: "int | None" = None,
) -> None:
    """Startet die Dash-App und öffnet den Browser. Port-Wahl:
    explizites port-Argument > dashboard_port aus config.yaml > freier
    Zufallsport; ein belegter Wunsch-Port fällt auf einen freien zurück."""
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    if port is None:
        port = configured_dashboard_port()
    port = resolve_port(preferred_port=port)
    url  = f"http://127.0.0.1:{port}"
    if open_browser:
        open_browser_later(url=url)
    print(f"  {label}  →  {url}\n")
    app.run(debug=debug, use_reloader=False, port=port)
