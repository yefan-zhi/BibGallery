// Colour theme for every BibGallery page: "system" (default: follows the OS), "light" or "dark".
// The same file is copied to extension/theme.js for the extension pages.
//
// Load it as a plain (not defer / module) script in <head>, after the page's stylesheets: it sets
// html[data-theme] (light / dark) and html[data-theme-pref] before the first paint.
//
// Where the choice lives: localStorage "bg-theme" of each origin (the service's pages, the extension's pages,
// the static gallery files), and the service (GET / POST /api/ui-theme), which carries it across origins:
// the gallery's button saves it there, the other origins read it when a page opens or comes back into view.
//
// The colours:
// - gallery.css is written for both themes (CSS variables; html[data-theme="dark"] swaps them): left alone.
// - pdf.js's viewer.css has its own dark theme behind @media (prefers-color-scheme: dark): those blocks are
//   switched on or off to match the choice.
// - every other stylesheet (the other pages' own styles, snip.css, dropdown.js ...) gets a dark version
//   computed from its light colours: greys and pastels turn dark, dark text turns light, the reds and other
//   strong colours stay. A <style data-bg-native> or a sheet named in NATIVE is skipped.
(function () {
  if (window.bgTheme) return;
  var root = document.documentElement, KEY = "bg-theme", ORDER = ["system", "light", "dark"];
  var NATIVE = /\/gallery\.css(\?|$)/, PDFJS = /\/pdfjs\/web\/viewer\.css(\?|$)/;
  var mq = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
  var P = "system", applied = "", listeners = [];

  function valid(v) { return ORDER.indexOf(v) >= 0 ? v : "system"; }
  function readLocal() { try { return valid(localStorage.getItem(KEY) || "system"); } catch (e) { return "system"; } }
  function writeLocal(v) { try { if (v === "system") localStorage.removeItem(KEY); else localStorage.setItem(KEY, v); } catch (e) {} }
  function resolved() { return P === "system" ? (mq && mq.matches ? "dark" : "light") : P; }

  // ---------- colours
  function hsl(r, g, b) {
    r /= 255; g /= 255; b /= 255;
    var mx = Math.max(r, g, b), mn = Math.min(r, g, b), l = (mx + mn) / 2, h = 0, s = 0, d = mx - mn;
    if (d) {
      s = l > 0.5 ? d / (2 - mx - mn) : d / (mx + mn);
      h = mx === r ? (g - b) / d + (g < b ? 6 : 0) : mx === g ? (b - r) / d + 2 : (r - g) / d + 4;
      h /= 6;
    }
    return [h, s, l];
  }
  function rgb(h, s, l) {
    function f(p, q, t) {
      if (t < 0) t += 1; if (t > 1) t -= 1;
      return t < 1 / 6 ? p + (q - p) * 6 * t : t < 1 / 2 ? q : t < 2 / 3 ? p + (q - p) * (2 / 3 - t) * 6 : p;
    }
    if (!s) return [l * 255, l * 255, l * 255].map(Math.round);
    var q = l < 0.5 ? l * (1 + s) : l + s - l * s, p = 2 * l - q;
    return [f(p, q, h + 1 / 3), f(p, q, h), f(p, q, h - 1 / 3)].map(function (x) { return Math.round(x * 255); });
  }
  // kind: "text" (color, fill ...), "bg" (backgrounds), "line" (borders, outlines, variables), "shadow"
  function darkColor(r, g, b, a, kind) {
    if (kind === "shadow") return [0, 0, 0, Math.min(1, a * 1.8)];
    var c = hsl(r, g, b), h = c[0], s = c[1], l = c[2];
    var grey = s < 0.25 || (l > 0.85 && kind !== "text");  // pastels count as tinted greys
    if (kind === "text") {
      if (l >= 0.85) return null;                         // white text sits on a strong colour: keep
      if (s < 0.25) l = 0.93 - l * 0.7;                   // #111 -> light, #999 -> mid grey
      else l = Math.max(l, 0.64);                         // red / green / brown text: lighter, same hue
    } else if (kind === "bg") {
      if (!grey) return null;                             // red buttons, a red header: keep
      if (l < 0.35) return null;                          // already dark
      l = 0.11 + (1 - l) * 0.45; s = Math.min(s, 0.4);    // white -> #1f1d1c-ish, #f4f4f4 a shade lighter
    } else {
      if (!grey) return null;
      if (l < 0.35) l = 0.6 - l; else l = 0.16 + (1 - l) * 0.55;
      s = Math.min(s, 0.4);
    }
    var o = rgb(h, s, l);
    return [o[0], o[1], o[2], a];
  }
  function kindOf(prop) {
    if (prop.indexOf("--") === 0) return "line";
    if (/shadow/.test(prop)) return "shadow";
    if (/^background/.test(prop)) return "bg";
    if (/border|outline|column-rule/.test(prop)) return "line";
    if (/^(color|fill|stroke|caret-color|text-decoration-color|text-emphasis-color|-webkit-text-fill-color|accent-color|scrollbar-color)$/.test(prop)) return "text";
    return "";
  }
  var COLOR = /#([0-9a-f]{8}|[0-9a-f]{6}|[0-9a-f]{3,4})\b|rgba?\(\s*([\d.]+)[\s,]+([\d.]+)[\s,]+([\d.]+)(?:[\s,/]+([\d.]+%?))?\s*\)|\b(white|black)\b/gi;
  function mapValue(value, kind) {
    return value.replace(COLOR, function (m, hex, r, g, b, a, name) {
      var c;
      if (hex) {
        if (hex.length <= 4) hex = hex.split("").map(function (x) { return x + x; }).join("");
        c = [parseInt(hex.slice(0, 2), 16), parseInt(hex.slice(2, 4), 16), parseInt(hex.slice(4, 6), 16),
             hex.length === 8 ? parseInt(hex.slice(6, 8), 16) / 255 : 1];
      } else if (name) {
        c = name.toLowerCase() === "white" ? [255, 255, 255, 1] : [0, 0, 0, 1];
      } else {
        c = [+r, +g, +b, a == null ? 1 : /%$/.test(a) ? parseFloat(a) / 100 : +a];
      }
      var d = darkColor(c[0], c[1], c[2], c[3], kind);
      if (!d) return m;
      return d[3] >= 1 ? "rgb(" + d[0] + ", " + d[1] + ", " + d[2] + ")" : "rgba(" + d[0] + ", " + d[1] + ", " + d[2] + ", " + +d[3].toFixed(3) + ")";
    });
  }

  // ---------- stylesheets
  var saved = [];  // [style declaration, prop, light value, priority] for every changed value, to switch back
  function eachRule(list, fn) {
    for (var i = 0; i < list.length; i++) {
      fn(list[i]);
      if (list[i].cssRules) eachRule(list[i].cssRules, fn);
    }
  }
  function rulesOf(sheet) { try { return sheet.cssRules; } catch (e) { return null; } }  // cross-origin: skipped
  function prep(sheet) {
    if (sheet.__bgDone) return;
    var node = sheet.ownerNode, href = sheet.href || "";
    if ((node && node.hasAttribute && node.hasAttribute("data-bg-native")) || NATIVE.test(href)) { sheet.__bgDone = "native"; return; }
    var rules = rulesOf(sheet);
    if (!rules) return;
    sheet.__bgDone = PDFJS.test(href) ? "pdfjs" : "auto";
  }
  function paintSheet(sheet, dark) {
    prep(sheet);
    var mode = sheet.__bgDone, rules = rulesOf(sheet);
    if (!mode || mode === "native" || !rules) return;
    if (mode === "pdfjs") {
      // its own dark theme: on for dark, off for light, as the OS says for system
      eachRule(rules, function (r) {
        if (!r.media || !/prefers-color-scheme/.test(r.media.mediaText)) return;
        if (r.__bgMedia == null) r.__bgMedia = r.media.mediaText;
        var want = P === "system" ? r.__bgMedia : (/dark/.test(r.__bgMedia) === dark ? "all" : "not all");
        if (r.media.mediaText !== want) r.media.mediaText = want;
      });
      return;
    }
    if (!dark || sheet.__bgDark) return;
    sheet.__bgDark = true;
    eachRule(rules, function (r) {
      var st = r.style;
      if (!st) return;
      for (var i = 0; i < st.length; i++) {
        var prop = st[i], kind = kindOf(prop);
        if (!kind) continue;
        var v = st.getPropertyValue(prop);
        if (!v || /url\(/.test(v)) continue;
        var nv = mapValue(v, kind);
        if (nv !== v) { saved.push([st, prop, v, st.getPropertyPriority(prop), sheet]); st.setProperty(prop, nv, st.getPropertyPriority(prop)); }
      }
    });
  }
  function unpaint() {
    for (var i = saved.length - 1; i >= 0; i--) { var x = saved[i]; x[0].setProperty(x[1], x[2], x[3]); x[4].__bgDark = false; }
    saved = [];
  }
  function paintAll() {
    var dark = resolved() === "dark";
    if (!dark && saved.length) unpaint();
    for (var i = 0; i < document.styleSheets.length; i++) paintSheet(document.styleSheets[i], dark);
  }

  // ---------- apply
  // native form controls, scrollbars and the page's own background follow the theme
  var BASE = "html[data-theme=dark]{color-scheme:dark;background:#1a1917}html[data-theme=light]{color-scheme:light}";
  function apply() {
    root.dataset.themePref = P;
    root.dataset.theme = resolved();
    if (!document.getElementById("bg-theme-base")) {
      var st = document.createElement("style");
      st.id = "bg-theme-base"; st.setAttribute("data-bg-native", "");
      st.textContent = BASE;
      (document.head || root).appendChild(st);
    }
    paintAll();
    if (applied !== P + resolved()) {
      applied = P + resolved();
      listeners.forEach(function (fn) { try { fn(P, resolved()); } catch (e) {} });
    }
  }

  // stylesheets added later (dropdown.js, hidescroll.js, imgedit.css, the reader's own)
  function watch() {
    new MutationObserver(function (ms) {
      var again = false;
      ms.forEach(function (m) {
        m.addedNodes.forEach(function (n) {
          if (n.nodeName === "STYLE") again = true;
          else if (n.nodeName === "LINK" && /stylesheet/i.test(n.rel)) n.addEventListener("load", paintAll);
        });
      });
      if (again) paintAll();
    }).observe(root, { childList: true, subtree: true });
  }

  // ---------- the service's copy (shared by the service's pages, the extension's pages)
  var onService = location.protocol === "http:" && /^(127\.0\.0\.1|localhost)$/.test(location.hostname);
  function serviceBase(cb) {
    if (onService) return cb(location.origin);
    if (location.protocol === "chrome-extension:" && window.chrome && chrome.storage && chrome.storage.sync)
      return chrome.storage.sync.get({ server: "http://127.0.0.1:8765" }, function (o) { cb((o.server || "").replace(/\/+$/, "")); });
    cb(null);  // static gallery files (file://): this browser's own choice only
  }
  function pull() {
    serviceBase(function (base) {
      if (!base) return;
      fetch(base + "/api/ui-theme").then(function (r) { return r.ok ? r.json() : null; }).then(function (j) {
        if (!j) return;
        if (!j.theme) { if (P !== "system") push(); return; }  // nothing saved there yet: this page's choice
        var v = valid(j.theme);
        if (v !== P) { P = v; writeLocal(v); apply(); }
      }).catch(function () {});
    });
  }
  function push() {
    serviceBase(function (base) {
      if (!base) return;
      fetch(base + "/api/ui-theme", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ theme: P }) }).catch(function () {});
    });
  }

  P = readLocal();
  apply();
  watch();
  if (mq) { if (mq.addEventListener) mq.addEventListener("change", apply); else if (mq.addListener) mq.addListener(apply); }
  window.addEventListener("storage", function (e) { if (e.key === KEY) { P = readLocal(); apply(); } });
  document.addEventListener("visibilitychange", function () { if (!document.hidden) pull(); });
  document.addEventListener("DOMContentLoaded", apply);
  window.addEventListener("load", paintAll);
  pull();

  window.bgTheme = {
    pref: function () { return P; },
    theme: resolved,
    set: function (v) { P = valid(v); writeLocal(P); apply(); push(); },
    next: function () { return ORDER[(ORDER.indexOf(P) + 1) % ORDER.length]; },
    onChange: function (fn) { listeners.push(fn); fn(P, resolved()); },
  };
})();
