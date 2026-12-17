// src/view/assets/completer.js
/* completer.js — kontextsensitive Code-Vervollstaendigung fuer den
   Strategie-Editor (v3-ace-editor). Laedt die introspektierten L3-DSL-
   Methoden aus assets/generated/completions.json und filtert sie anhand
   des Typs vor dem Cursor: Konstruktor-Aufruf, getrackte lokale Variable,
   oder Rueckgabetyp der vorherigen Methode in der Kette. */
(function () {
    var COMPLETIONS_URL = "/assets/generated/completions.json";
    var KNOWN_CLASSES = ["Asset", "Session", "Sequence", "Signal", "RiskProfile", "Condition"];

    var byOwner = null;   // { "Asset": [entry, ...], ... } -- null = noch nicht geladen
    var snippetEntries = [];
    var dotTriggerAttached = false;

    /* Ace's eingebauter Live-Autocomplete-Trigger reagiert nur auf
       Identifier-Zeichen (Buchstaben/Zahlen/Unterstrich), nicht auf ".".
       Ohne diesen Listener oeffnet sich das Popup erst beim naechsten
       getippten Buchstaben nach dem Punkt, nicht direkt nach dem Punkt
       selbst. Haengt sich in die Command-Pipeline (nicht in Session-
       Change-Deltas -- deren Rohformat ist minifizierungs-/versions-
       abhaengig, waehrend "insertstring" als Befehlsname stabil ist),
       einmalig beim ersten getCompletions()-Aufruf an den dann bekannten
       editor (kein DOM-Zugriff noetig). */
    function attachDotTriggerOnce(editor) {
        if (dotTriggerAttached) return;
        dotTriggerAttached = true;
        editor.commands.on("afterExec", function (e) {
            if (e.command && e.command.name === "insertstring" && e.args === ".") {
                editor.execCommand("startAutocomplete");
            }
        });
    }

    function loadCompletions() {
        return fetch(COMPLETIONS_URL)
            .then(function (res) { return res.json(); })
            .then(function (data) {
                byOwner = {};
                (data.methods || []).forEach(function (entry) {
                    if (!byOwner[entry.owner_class]) byOwner[entry.owner_class] = [];
                    byOwner[entry.owner_class].push(entry);
                });
                snippetEntries = data.snippets || [];
            })
            .catch(function (err) {
                byOwner = {};
                snippetEntries = [];
                console.warn("completer.js: completions.json nicht ladbar", err);
            });
    }

    /* Zerlegt eine Kette wie "asset.is_above(x).remember_for(bars=1)" in
       Top-Level-Segmente ["asset", "is_above(x)", "remember_for(bars=1)"] --
       Klammertiefe wird respektiert, damit Punkte in Argumenten nicht
       faelschlich als Kettentrenner zaehlen. */
    function splitChain(expr) {
        var segments = [];
        var current = "";
        var depth = 0;
        for (var i = 0; i < expr.length; i++) {
            var ch = expr[i];
            if (ch === "(" || ch === "[") depth++;
            if (ch === ")" || ch === "]") depth--;
            if (ch === "." && depth === 0) {
                segments.push(current);
                current = "";
            } else {
                current += ch;
            }
        }
        segments.push(current);
        return segments;
    }

    /* Findet die zusammenhaengende Ausdruckskette unmittelbar vor dem
       Cursor, rueckwaerts gescannt: identifier-Zeichen und "." werden auf
       Klammertiefe 0 konsumiert, bei "(" / "[" wird in die Argumente
       hineingegangen (dort zaehlt jedes Zeichen), bei Whitespace/Operator
       auf Tiefe 0 (z.B. "&", "|", "=", ",") endet der Scan. Das isoliert
       bei "when = a.foo() & asset.breaks_above(x." nur noch
       "asset.breaks_above(x." -- ohne das faelschlich die gesamte Zeile
       inkl. des ersten &-verknuepften Clauses erfasst wird. */
    function extractChainBeforeCursor(lineToCursor) {
        var depth = 0;
        var start = lineToCursor.length;
        for (var i = lineToCursor.length - 1; i >= 0; i--) {
            var ch = lineToCursor[i];
            if (ch === ")" || ch === "]") { depth++; start = i; continue; }
            if (ch === "(" || ch === "[") {
                if (depth === 0) break;
                depth--; start = i; continue;
            }
            if (depth > 0) { start = i; continue; }
            if (/[A-Za-z0-9_.]/.test(ch)) { start = i; continue; }
            break;
        }
        return lineToCursor.slice(start).trim();
    }

    /* Baut eine {varName: ClassName}-Tabelle aus Zuweisungen wie
       "asset = Asset()" oder "ny = Session(\"ny\")" in den Zeilen
       oberhalb des Cursors. */
    function trackLocalVariables(session, row) {
        var vars = {};
        var assignPattern = new RegExp(
            "^\\s*([A-Za-z_][A-Za-z0-9_]*)\\s*=\\s*(" + KNOWN_CLASSES.join("|") + ")\\s*\\("
        );
        for (var r = 0; r < row; r++) {
            var m = session.getLine(r).match(assignPattern);
            if (m) vars[m[1]] = m[2];
        }
        return vars;
    }

    /* Loest den Empfaengertyp am Ende einer Kette auf: erstes Segment ->
       Basistyp (Konstruktor-Name oder getrackte Variable), jedes weitere
       Segment -> Rueckgabetyp der gleichnamigen Methode/Property im
       aktuellen Typ. Nicht auflösbar -> null (Fallback: keine Vorschlaege). */
    function resolveReceiverType(chainSegments, localVars) {
        if (!chainSegments.length) return null;
        var first = chainSegments[0].replace(/\(.*$/, "").trim();
        var currentType;
        if (KNOWN_CLASSES.indexOf(first) !== -1) {
            currentType = first;
        } else if (localVars[first]) {
            currentType = localVars[first];
        } else {
            return null;
        }
        for (var i = 1; i < chainSegments.length; i++) {
            var segmentName = chainSegments[i].replace(/\(.*$/, "").trim();
            var entries = byOwner[currentType] || [];
            var found = null;
            for (var j = 0; j < entries.length; j++) {
                if (entries[j].name === segmentName) { found = entries[j]; break; }
            }
            if (!found) return null;
            currentType = found.return_type;
        }
        return currentType;
    }

    function toAceCompletion(entry) {
        var isProperty = entry.kind === "property";
        return {
            caption: entry.name + (isProperty ? "" : entry.signature),
            value: entry.name + (isProperty ? "" : "()"),
            meta: entry.owner_class,
            docText: entry.doc,
            score: 1000,
        };
    }

    function toAceSnippet(entry) {
        /* caption = trigger, damit Ace's Prefix-Filter beim Tippen von
           z.B. "params" ueberhaupt matcht -- der Anzeigename steht als
           docText daneben. */
        return {
            caption: entry.trigger,
            snippet: entry.body,
            meta: entry.meta || "Snippet",
            docText: entry.name,
            score: 900,
        };
    }

    var dslCompleter = {
        getCompletions: function (editor, session, pos, prefix, callback) {
            attachDotTriggerOnce(editor);
            if (byOwner === null) {
                loadCompletions().then(function () { callback(null, []); });
                return;
            }
            var lineToCursor = session.getLine(pos.row).slice(0, pos.column);
            var chainText = extractChainBeforeCursor(lineToCursor);
            var segments = splitChain(chainText);

            if (segments.length <= 1) {
                /* Kein "." in der Kette -> Klassen-Namen + Snippets
                   anbieten. enableBasicAutocompletion laeuft parallel
                   fuer generische Python-Vervollstaendigung weiter. */
                var classSuggestions = KNOWN_CLASSES.map(function (name) {
                    /* snippet statt value: setzt Klammern + Tabstop
                       zwischen ihnen, konsistent mit Methoden-Vorschlaegen
                       (die immer "()" anhaengen). */
                    return { caption: name + "()", snippet: name + "(${1})", meta: "L3-Klasse", score: 800 };
                });
                callback(null, classSuggestions.concat(snippetEntries.map(toAceSnippet)));
                return;
            }

            var localVars = trackLocalVariables(session, pos.row);
            var receiverType = resolveReceiverType(segments.slice(0, -1), localVars);
            if (!receiverType || !byOwner[receiverType]) {
                callback(null, []);
                return;
            }
            callback(null, byOwner[receiverType].map(toAceCompletion));
        },
    };

    function registerWhenReady() {
        if (window.ace) {
            var langTools = window.ace.require("ace/ext/language_tools");
            langTools.addCompleter(dslCompleter);
            loadCompletions();
        } else {
            setTimeout(registerWhenReady, 100);
        }
    }

    registerWhenReady();
})();
