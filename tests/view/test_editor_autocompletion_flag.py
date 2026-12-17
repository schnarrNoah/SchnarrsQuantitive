"""TDD: v3-ace-editor muss Live-Autocompletion aktiviert haben, damit der
in completer.js registrierte Custom-Completer (Task 4) während des Tippens
triggert, nicht erst bei explizitem Ctrl+Space."""
from __future__ import annotations

from src.view.tabs.editor import editor_layout


def _find_by_id(component, target_id):
    """Sucht rekursiv nach einer Komponente mit gegebener id — robust
    gegen Verschachtelungs-Änderungen im Layout (z.B. Haelfte/Haelfte-
    Split), im Gegensatz zu hartcodierten children[i]-Pfaden."""
    if getattr(component, "id", None) == target_id:
        return component
    for child in getattr(component, "children", None) or []:
        if not hasattr(child, "id") and not hasattr(child, "children"):
            continue
        found = _find_by_id(child, target_id)
        if found is not None:
            return found
    return None


def test_ace_editor_has_live_autocompletion_enabled():
    layout = editor_layout()
    ace_editor = _find_by_id(layout, "v3-ace-editor")
    assert ace_editor is not None
    assert ace_editor.enableLiveAutocompletion is True
    assert ace_editor.enableBasicAutocompletion is True
    assert ace_editor.enableSnippets is True
