/* chart_draw.js — Plotly-Linien zeichnen sich von links nach rechts
   MutationObserver: reagiert sofort wenn Plotly neue path.js-line Elemente rendert.
   Kein Poll, kein Dash-Callback, kein Timing-Problem. */

(function () {
    function _animate(path) {
        try {
            if (path._animated) return;
            path._animated = true;

            var fill = window.getComputedStyle(path).fill;
            if (fill && fill !== 'none' && fill !== 'rgba(0, 0, 0, 0)') return;

            var len = path.getTotalLength();
            if (!len || len < 10) return;
            path.style.transition       = "none";
            path.style.strokeDasharray  = len + "px";
            path.style.strokeDashoffset = len + "px";
            /* Zwei rAF-Frames: erst Reflow abwarten, dann Transition starten */
            requestAnimationFrame(function () {
                requestAnimationFrame(function () {
                    path.style.transition       = "stroke-dashoffset 0.9s ease-out";
                    path.style.strokeDashoffset = "0px";
                });
            });
        } catch (e) {}
    }

    var observer = new MutationObserver(function (mutations) {
        for (var i = 0; i < mutations.length; i++) {
            var nodes = mutations[i].addedNodes;
            for (var j = 0; j < nodes.length; j++) {
                var node = nodes[j];
                if (node.nodeType !== 1) continue;
                /* Direkter Treffer */
                if (node.matches && node.matches("path.js-line")) {
                    _animate(node);
                } else if (node.querySelectorAll) {
                    /* Alle js-line Pfade innerhalb des neuen Subtrees */
                    var paths = node.querySelectorAll("path.js-line");
                    for (var k = 0; k < paths.length; k++) {
                        _animate(paths[k]);
                    }
                }
            }
        }
    });

    observer.observe(document.documentElement, { childList: true, subtree: true });
})();
