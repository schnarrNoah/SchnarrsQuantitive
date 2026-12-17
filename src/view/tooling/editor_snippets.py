"""
Handgepflegte Snippet-Liste für den Strategie-Editor — Boilerplate, die
sich nicht aus der L3-DSL introspektieren lässt (siehe completions.py für
die introspektierten Methoden). Bewusst klein und manuell erweitert, kein
API-Surface mit Drift-Risiko.
"""
from __future__ import annotations

EDITOR_SNIPPETS: "list[dict]" = [
    {
        "trigger": "params",
        "name": "PARAMS-Block",
        "body": (
            "PARAMS = {\n"
            "    \"${1:name}\": Param(${2:0.0}, low=${3:0.0}, high=${4:1.0}, step=${5:0.1}),\n"
            "}"
        ),
        "meta": "Snippet",
    },
    {
        "trigger": "entryrules",
        "name": "entry_rules()-Grundgerüst",
        "body": (
            "def entry_rules(self, lf):\n"
            "    asset = Asset()\n"
            "    strat = Signal(lf)\n"
            "\n"
            "    strat.long(\n"
            "        when=${1:setup},\n"
            "        sl=${2:asset.low},\n"
            "        tp_rrr=${3:2.0},\n"
            "    )\n"
            "    return strat"
        ),
        "meta": "Snippet",
    },
    {
        "trigger": "configurerisk",
        "name": "configure_risk()-Vorlage",
        "body": (
            "def configure_risk(self):\n"
            "    self.risk.${1:daily_loss_limit}(${2:0.03})"
        ),
        "meta": "Snippet",
    },
]
