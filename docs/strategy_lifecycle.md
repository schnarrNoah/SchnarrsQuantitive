# Strategie-Lifecycle

Eine Hypothese ist nichts anderes als der Vor-Code-Zustand einer Strategie.
Beide Konzepte laufen entlang derselben Kette — `gates.LIFECYCLE_STAGES` —
und werden in einer einzigen Ansicht dargestellt: dem LIFECYCLE-Tab
(`src/view/tabs/lifecycle.py`).

## Die Kette

```
idea → scanning → validated_signal → coded → candidate → validated → paper → deployed
                                                                          ↕
                                                                       retired
```

| Stufe | Bedeutung | Herkunft |
|---|---|---|
| `idea` | Hypothese angelegt, noch kein Scan konfiguriert | gespeichert (`board.json`, Karte existiert) |
| `scanning` | Blöcke im Scanner ausgewählt, noch kein PASS | abgeleitet: `scan_config.templates` nicht leer |
| `validated_signal` | ≥1 Scan mit PASS-Ergebnis | abgeleitet: `SignalRegistry` hat ≥1 `SignalCard` mit `status="PASS"` und passender `hypothesis_id` |
| `coded` | Strategie-Datei + `config.yaml`-Eintrag existieren, aber noch kein Backtest-Run | abgeleitet: `hypothesis_id` taucht in `config.yaml: active_strategies` auf |
| `candidate` … `deployed` | Strategie ist mindestens einmal gelaufen | abgeleitet: `STRATEGY_STATUSES`-Wert aus `meta.json` des letzten Runs |
| `retired` | Aufgegeben — Hypothese verworfen oder Strategie manuell zurückgezogen | gespeichert (`board.json: card.retired` bzw. `meta.json: status`) |

**Nur zwei Zustände werden tatsächlich persistiert:** der Startpunkt
(`idea`, implizit durch die Existenz einer Board-Karte ohne weiteren
Fortschritt) und das manuelle Terminal-Override `retired`. Alles dazwischen
wird bei jedem Render live abgeleitet — es gibt kein gespeichertes
`phase`-Feld mehr, das aus dem Tritt geraten könnte.

## Backtest-Live-Divergenz-Dokumentation

Vor dem Übergang `validated` → `paper` (spätestens vor `paper` → `deployed`)
hält eine kurze Notiz fest, was der Backtest nicht abbildet — z. B.
Fee-Annahmen vs. reale Fee-Stufe des Brokers/der Exchange, Slippage- und
Latenz-Annahmen, Grenzen des Fill-Modells (keine Teilausführung, kein
Market Impact), bekannte Datenlücken. Wo möglich quantitativ (geschätzter
Effekt auf Sharpe/Kosten), sonst als benannte Einschränkung.

Das ist eine Doku-Konvention, kein Pflichtfeld und kein Gate: sie ergänzt,
ändert aber nicht `recommend_promotion()`, das weiterhin rein
metrikbasiert entscheidet (siehe `src/view/gates.py`). Ziel ist, dass
Backtest-Annahmen vor der Kapitalfreigabe sichtbar sind statt erst im
Live-Vergleich aufzufallen.

## Die `hypothesis_id`-Brücke

Eine Hypothese-Karte in `signals/board.json` hat eine `id` (`card-<uuid8>`).
Sobald daraus eine Strategie gecodet wird, trägt genau diese ID die ganze
Kette weiter:

```
board.json card.id
  → config.yaml: active_strategies[i].hypothesis_id   (Schritt "coded")
  → AssetContext.hypothesis_id                          (Pipeline-Laufzeit)
  → StratView["hypothesis_id"]                          (data_prep.py)
  → meta.json: "hypothesis_id"                          (result_store.py)
  → SignalCard.hypothesis_id                            (bereits vorher, beim Scan)
```

`hypothesis_id` ist überall optional und defaultet auf `""` — bestehende
Strategien ohne Hypothesen-Ursprung laufen unverändert weiter, sie landen
im LIFECYCLE-Board einfach direkt in ihrer aktuellen `STRATEGY_STATUSES`-Spalte,
ohne Vor-Code-Historie.

## Wo welcher Code sitzt

- **`src/view/gates.py`** — alleinige Quelle für Reihenfolge und Bedeutung
  der Stufen: `LIFECYCLE_STAGES` (das Tupel) und `compute_lifecycle_stage()`
  (die reine Ableitungsfunktion; der Aufrufer lädt Registry/Config/Run-Status
  einmal pro Render und übergibt sie, damit keine I/O pro Karte anfällt).
  `STRATEGY_STATUSES` (`candidate`…`retired`) ist der gecodete Teilausschnitt
  derselben Kette — kein Doppel-Enum.
- **`src/view/chart_builder.py`** — `SIDEBAR_STATUS_COLORS`/
  `SIDEBAR_STATUS_SORT_RANK` sind die alleinige Quelle für Farbe und
  Sortierreihenfolge jeder Stufe. `gates.py` entscheidet nur *welche* Stufe
  zutrifft, nicht wie sie aussieht.
- **`src/view/tabs/lifecycle.py`** — `lifecycle_layout()` baut das Board:
  offene Hypothese-Karten (Stufen `idea`…`coded`, aus `board.json`) und
  bereits gelaufene Strategien (Stufen `candidate`…`retired`, aus `strats`)
  nebeneinander, gruppiert nach Stufe. `_code_strategy_from_card()`
  scaffoldet aus einer `validated_signal`-Karte eine Strategie-Datei +
  `config.yaml`-Eintrag. `_retire_card()` ist die einzige verbleibende
  manuelle Transition.
- **`src/research/signal_registry.py`** — `load_board()`/`save_board()`
  persistieren `board.json`. Migriert alte Boards (mit `phases`-Array,
  `card.phase`, `card.last_scan_passed` — Vorgänger-Schema vor diesem
  Modell) beim Laden automatisch: fremde Felder fallen weg, `retired`
  defaultet zu `False`.
- **`src/view/tabs/wallet.py`** — einzige Schreibstelle für
  `STRATEGY_STATUSES` (`set_strategy_status`, über die editierbare
  STATUS-Spalte bzw. den `paper↔deployed`-Auto-Flip via
  `recommend_promotion()`). `_retire_card()` in `lifecycle.py` schreibt
  bewusst nur `board.json`, nie `meta.json` — eine Hypothese-Karte, die den
  Retire-Button zeigt, hat per Konstruktion noch keinen echten Run.

## Was hier nicht (mehr) existiert

`gates.py::compute_gate_status(mode="research"/"dev")` und die
Konstante `_VALIDATED_PHASES` gab es vor diesem Modell — sie zählten
Board-Phasen bzw. `active: true`-Einträge für eine separate Gate-Leiste.
Beide hatten zu keinem Zeitpunkt einen Aufrufer in der UI und sind mit
diesem Modell ersatzlos entfernt; `compute_lifecycle_stage()` deckt denselben
Bedarf ab. `compute_gate_status(mode="portfolio")` bleibt (Wallet-Tabelle,
siehe `recommend_promotion()`).
