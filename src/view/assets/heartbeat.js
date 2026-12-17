(function () {
    var INTERVAL_MS  = 3000;
    var DOT_ID       = "connection-dot";
    var CLASS_ON     = "connection-dot connection-dot--on";
    var CLASS_OFF    = "connection-dot connection-dot--off";
    var TITLE_ON     = "Terminal verbunden";
    var TITLE_OFF    = "Terminal getrennt";

    function setStatus(online) {
        var el = document.getElementById(DOT_ID);
        if (!el) return;
        el.className = online ? CLASS_ON : CLASS_OFF;
        el.title     = online ? TITLE_ON : TITLE_OFF;
    }

    function check() {
        var ctrl = new AbortController();
        var timeout = setTimeout(function () { ctrl.abort(); }, 2000);
        fetch("/_ping", { signal: ctrl.signal })
            .then(function (r) { setStatus(r.ok); })
            .catch(function ()  { setStatus(false); })
            .finally(function () { clearTimeout(timeout); });
    }

    document.addEventListener("DOMContentLoaded", function () {
        check();
        setInterval(check, INTERVAL_MS);
    });
})();
