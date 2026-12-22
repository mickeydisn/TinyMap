/* TinyMap viewer: OpenSeadragon over a DZI pyramid, with landmark labels and a jump list.
 * Position lives in the URL hash as #x=<image px>&y=<image px>&z=<zoom relative to fit>. */
(function () {
  "use strict";

  // Labels fade in between these zoom factors (relative to the fit-to-screen view).
  var LABEL_FADE_IN = 1.6;
  var LABEL_FULL = 3.0;
  var JUMP_ZOOM = 4.0; // zoom used when jumping to a landmark
  var HASH_DELAY_MS = 300;

  var $ = function (id) { return document.getElementById(id); };

  function normalize(text) {
    return String(text).normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();
  }

  function clamp(v, lo, hi) { return Math.min(hi, Math.max(lo, v)); }

  function parseHash() {
    var out = {};
    location.hash.replace(/^#/, "").split("&").forEach(function (pair) {
      var kv = pair.split("=");
      if (kv.length === 2 && /^[xyz]$/.test(kv[0])) {
        var n = parseFloat(kv[1]);
        if (isFinite(n)) out[kv[0]] = n;
      }
    });
    return out.x !== undefined && out.y !== undefined ? out : null;
  }

  function fetchJSON(url) {
    return fetch(url, { cache: "no-cache" }).then(function (r) {
      if (!r.ok) throw new Error(url + " " + r.status);
      return r.json();
    });
  }

  fetchJSON("map.json").then(start).catch(function (err) {
    var p = document.createElement("p");
    p.className = "noscript";
    p.textContent = "Could not load the map (" + err.message + ").";
    document.body.appendChild(p);
  });

  function start(info) {
    document.documentElement.style.setProperty("--bg", info.background);
    document.title = (info.name || "TinyMap") + " · Paris";
    $("credits").textContent = info.credits;

    var viewer = OpenSeadragon({
      id: "viewer",
      prefixUrl: "",
      tileSources: "map.dzi",
      showNavigator: true, // top right (default): a BOTTOM_RIGHT navigator stalled rendering in headless Chrome
      navigatorSizeRatio: 0.2,
      navigatorMaintainSizeRatio: true,
      navigatorAutoFade: false,
      showNavigationControl: false,
      showZoomLevel: false,
      animationTime: 0.7,
      springStiffness: 6,
      zoomPerScroll: 1.4,
      zoomPerClick: 1.8,
      maxZoomPixelRatio: 3,
      minZoomImageRatio: 0.6,
      visibilityRatio: 0.6,
      constrainDuringPan: true,
      immediateRender: false,
      imageLoaderLimit: 8,
      gestureSettingsTouch: { pinchRotate: false },
      gestureSettingsMouse: { clickToZoom: false, dblClickToZoom: true }
    });

    var homeZoom = 1;
    var labels = [];
    var hashTimer = null;
    var lastHash = "";

    // Landmark labels, as overlays; their opacity follows the zoom.
    info.landmarks.forEach(function (lm) {
      var el = document.createElement("div");
      el.className = "label";
      el.textContent = lm.name;
      el.style.opacity = "0";
      labels.push({ data: lm, el: el, pt: null });
    });

    function tiled() { return viewer.world.getItemAt(0); }

    function relZoom() { return viewer.viewport.getZoom() / homeZoom; }

    function updateLabels() {
      var r = relZoom();
      var opacity = clamp((r - LABEL_FADE_IN) / (LABEL_FULL - LABEL_FADE_IN), 0, 1);
      labels.forEach(function (l) {
        l.el.style.opacity = String(opacity);
        l.el.style.visibility = opacity > 0 ? "visible" : "hidden";
      });
    }

    function writeHash() {
      if (!tiled()) return;
      var c = tiled().viewportToImageCoordinates(viewer.viewport.getCenter());
      var hash = "#x=" + Math.round(c.x) + "&y=" + Math.round(c.y) + "&z=" + relZoom().toPrecision(3);
      if (hash !== lastHash) {
        lastHash = hash;
        history.replaceState(null, "", hash);
      }
    }

    function scheduleHash() {
      clearTimeout(hashTimer);
      hashTimer = setTimeout(writeHash, HASH_DELAY_MS);
    }

    function applyHash(state, immediate) {
      if (!tiled()) return;
      var pt = tiled().imageToViewportCoordinates(new OpenSeadragon.Point(state.x, state.y));
      var z = state.z !== undefined ? clamp(state.z, 0.05, 1000) * homeZoom : viewer.viewport.getZoom();
      viewer.viewport.zoomTo(z, null, immediate);
      viewer.viewport.panTo(pt, immediate);
      viewer.viewport.applyConstraints();
    }

    function jumpTo(lm) {
      if (!tiled()) return;
      var pt = tiled().imageToViewportCoordinates(new OpenSeadragon.Point(lm.px, lm.py));
      viewer.viewport.zoomTo(Math.max(viewer.viewport.getZoom(), homeZoom * JUMP_ZOOM), null, false);
      viewer.viewport.panTo(pt, false);
      viewer.viewport.applyConstraints();
    }

    viewer.addHandler("open", function () {
      var item = tiled();
      homeZoom = viewer.viewport.getHomeZoom();
      labels.forEach(function (l) {
        l.pt = item.imageToViewportCoordinates(new OpenSeadragon.Point(l.data.px, l.data.py));
        viewer.addOverlay({ element: l.el, location: l.pt, placement: "CENTER" });
      });
      var state = parseHash();
      // Animated even on load: an immediate jump during "open" left the first frame blank.
      if (state) applyHash(state, false);
      updateLabels();
      writeHash();
    });

    viewer.addHandler("update-viewport", updateLabels);
    viewer.addHandler("animation-finish", function () { scheduleHash(); });
    viewer.addHandler("resize", function () { updateLabels(); scheduleHash(); });

    window.addEventListener("hashchange", function () {
      if (location.hash === lastHash) return;
      var state = parseHash();
      if (state) applyHash(state, false);
    });

    // Zoom buttons, home and full screen.
    $("zoom-in").addEventListener("click", function () { viewer.viewport.zoomBy(1.8); });
    $("zoom-out").addEventListener("click", function () { viewer.viewport.zoomBy(1 / 1.8); });
    $("home").addEventListener("click", function () { viewer.viewport.goHome(); });
    var fsButton = $("fullscreen");
    if (document.fullscreenEnabled) {
      fsButton.addEventListener("click", function () {
        if (document.fullscreenElement) document.exitFullscreen();
        else document.documentElement.requestFullscreen().catch(function () {});
      });
    } else {
      fsButton.hidden = true;
    }

    // Search and jump list.
    var input = $("search");
    var list = $("results");
    var matches = [];
    var active = -1;

    function render() {
      var q = normalize(input.value.trim());
      list.textContent = "";
      matches = [];
      active = -1;
      if (q) {
        matches = labels
          .map(function (l) { return l.data; })
          .filter(function (lm) { return normalize(lm.name).indexOf(q) !== -1; })
          .slice(0, 8);
      }
      matches.forEach(function (lm, i) {
        var li = document.createElement("li");
        var btn = document.createElement("button");
        btn.type = "button";
        btn.textContent = lm.name; // textContent: names are never parsed as HTML
        btn.addEventListener("mousedown", function (e) { e.preventDefault(); choose(i); });
        li.appendChild(btn);
        list.appendChild(li);
      });
      list.hidden = matches.length === 0;
    }

    function highlight(i) {
      var items = list.querySelectorAll("button");
      items.forEach(function (b, k) { b.classList.toggle("active", k === i); });
      active = i;
    }

    function choose(i) {
      if (i < 0 || i >= matches.length) return;
      jumpTo(matches[i]);
      input.value = matches[i].name;
      list.hidden = true;
      input.blur();
    }

    input.addEventListener("input", render);
    input.addEventListener("keydown", function (e) {
      if (e.key === "ArrowDown" && matches.length) {
        e.preventDefault();
        highlight((active + 1) % matches.length);
      } else if (e.key === "ArrowUp" && matches.length) {
        e.preventDefault();
        highlight((active - 1 + matches.length) % matches.length);
      } else if (e.key === "Enter") {
        choose(active >= 0 ? active : 0);
      } else if (e.key === "Escape") {
        input.value = "";
        render();
        input.blur();
      }
    });
    input.addEventListener("blur", function () { setTimeout(function () { list.hidden = true; }, 100); });
    input.addEventListener("focus", function () { if (matches.length) list.hidden = false; });
  }
})();
