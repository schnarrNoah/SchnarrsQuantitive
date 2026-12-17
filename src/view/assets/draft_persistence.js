// src/view/assets/draft_persistence.js
/* draft_persistence.js — cached ungespeicherte Aenderungen im DEV-Editor
   im Browser (localStorage), damit sie beim Strategie-Wechsel nicht
   kommentarlos verloren gehen. editor_layout() baut den Editor bei jedem
   Sidebar-Klick neu auf und laedt dabei immer den Festplatten-Stand
   (siehe editor.py-Docstring) — ohne dieses Skript ueberschreibt das
   jeden ungespeicherten Tastatur-Stand.

   Rein client-seitig: liest den bereits vorhandenen "Geladen: <Datei>" /
   "✓ Gespeichert: <Datei>"-Status-Text (#v3-editor-status), keine Python-/
   Dash-Aenderung noetig. Beobachtet document.documentElement breit statt
   den Status-Span direkt (gleiches Muster wie chart_draw.js) — ein voller
   Layout-Rebuild von _render_main() koennte den Span als neuen DOM-Knoten
   ersetzen, ein direkt daran haengender Observer wuerde dann still tot. */
(function () {
    var DRAFT_PREFIX = "qp-editor-draft:";
    var STATUS_ID = "v3-editor-status";
    var EDITOR_ID = "v3-ace-editor";
    var BANNER_ID = "v3-editor-draft-banner";

    var currentFile = null;
    var pristineContent = "";
    var lastSeenStatusText = null;
    var debounceTimer = null;

    function getEditor() {
        var node = document.getElementById(EDITOR_ID);
        if (!node || !window.ace) return null;
        return window.ace.edit(node);
    }

    function draftKey(file) {
        return DRAFT_PREFIX + file;
    }

    function removeBanner() {
        var el = document.getElementById(BANNER_ID);
        if (el && el.parentNode) el.parentNode.removeChild(el);
    }

    function showBanner(editor, file) {
        removeBanner();
        /* Als absolut positioniertes Overlay in #v3-editor-area (position:
           relative, siehe editor.py) einfuegen -- NICHT als normales
           Flow-Element, das zusaetzliche Hoehe im calc(100vh - 100px)-
           Budget von editor_layout() verbrauchen wuerde. */
        var splitDom = document.getElementById("v3-editor-area");
        if (!splitDom) return;
        var banner = document.createElement("div");
        banner.id = BANNER_ID;
        banner.style.cssText = "position:absolute;top:0;left:0;right:0;z-index:10;" +
            "display:flex;align-items:center;gap:10px;" +
            "padding:6px 10px;font-size:12px;" +
            "background:#3a2f12;color:#e0b84b;border:1px solid #6b5420;";
        banner.textContent = "Ungespeicherter Entwurf geladen — ";
        var saveBtn = document.createElement("button");
        saveBtn.textContent = "Speichern";
        saveBtn.style.cssText = "cursor:pointer;background:none;" +
            "border:1px solid #6b5420;color:#e0b84b;padding:2px 8px;";
        saveBtn.onclick = function () {
            /* Klickt den echten Speichern-Button (v3-save-btn) statt die
               Speicher-Logik zu duplizieren -- Dash's eigener Click-
               Handler feuert normal, checkStatus() erkennt danach
               "✓ Gespeichert: ..." und raeumt Banner+Draft von selbst auf. */
            var realSaveBtn = document.getElementById("v3-save-btn");
            if (realSaveBtn) realSaveBtn.click();
        };
        var discardBtn = document.createElement("button");
        discardBtn.textContent = "Verwerfen";
        discardBtn.style.cssText = "cursor:pointer;background:none;" +
            "border:1px solid #6b5420;color:#e0b84b;padding:2px 8px;";
        discardBtn.onclick = function () {
            localStorage.removeItem(draftKey(file));
            editor.setValue(pristineContent, -1);
            removeBanner();
        };
        banner.appendChild(saveBtn);
        banner.appendChild(discardBtn);
        splitDom.appendChild(banner);
    }

    function attachChangeListener(editor, file) {
        if (editor._qpDraftHandler && editor.session.off) {
            editor.session.off("change", editor._qpDraftHandler);
        }
        var handler = function () {
            clearTimeout(debounceTimer);
            debounceTimer = setTimeout(function () {
                localStorage.setItem(draftKey(file), editor.getValue());
            }, 500);
        };
        editor._qpDraftHandler = handler;
        editor.session.on("change", handler);
    }

    /* Erzwingt einen sofortigen Zwischenspeicher-Schreibvorgang (statt auf
       das 500ms-Debounce zu warten), wenn der Tab/das Fenster den Fokus
       verliert oder geschlossen wird -- sonst koennten die letzten <500ms
       getippten Zeichen verloren gehen, falls der Browser sofort danach
       geschlossen wird. Schreibt nur in localStorage, nichts auf der
       Festplatte. */
    function flushDraft() {
        if (!currentFile) return;
        var editor = getEditor();
        if (!editor) return;
        clearTimeout(debounceTimer);
        localStorage.setItem(draftKey(currentFile), editor.getValue());
    }

    document.addEventListener("visibilitychange", function () {
        if (document.hidden) flushDraft();
    });
    window.addEventListener("pagehide", flushDraft);

    function handleFileLoaded(file) {
        var editor = getEditor();
        if (!editor) return;
        currentFile = file;
        pristineContent = editor.getValue();
        var draft = localStorage.getItem(draftKey(file));
        if (draft && draft !== pristineContent) {
            /* Zwei rAF-Frames abwarten (gleiches Muster wie chart_draw.js):
               laesst einen eventuell noch ausstehenden zweiten Dash-
               Value-Set (load_file()-Callback neben dem Layout-Rebuild,
               siehe editor.py-Docstring) zuerst durchlaufen, bevor der
               Entwurf angewendet wird -- sonst koennte er sofort wieder
               ueberschrieben werden. */
            requestAnimationFrame(function () {
                requestAnimationFrame(function () {
                    editor.setValue(draft, -1);
                    showBanner(editor, file);
                });
            });
        } else {
            removeBanner();
        }
        attachChangeListener(editor, file);
    }

    function handleSaved(file) {
        localStorage.removeItem(draftKey(file));
        removeBanner();
    }

    function checkStatus() {
        var statusEl = document.getElementById(STATUS_ID);
        var text = statusEl ? (statusEl.textContent || "") : "";
        if (text === lastSeenStatusText) return;
        lastSeenStatusText = text;

        var savedMatch = text.match(/^✓ Gespeichert: (.+)$/);
        if (savedMatch) {
            handleSaved(savedMatch[1]);
            return;
        }
        var loadedMatch = text.match(/^Geladen: (.+)$/);
        if (loadedMatch && loadedMatch[1] !== currentFile) {
            handleFileLoaded(loadedMatch[1]);
        }
    }

    var observer = new MutationObserver(checkStatus);
    observer.observe(document.documentElement, {
        childList: true, subtree: true, characterData: true,
    });
})();
