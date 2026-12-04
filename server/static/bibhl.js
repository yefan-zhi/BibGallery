// BibTeX syntax highlighting in the BibTeX boxes (gallery Edit, reader panel, New entry page).
// The textarea stays the real editor (caret, selection, undo, its own background / border / dark mode):
// its glyphs are made transparent and a <pre> with the same metrics, laid exactly over it, draws the
// coloured text. Plain text takes the textarea's own color; token colors are CSS variables
// (--bibhl-type, --bibhl-key, --bibhl-field, --bibhl-value, --bibhl-cmd, --bibhl-brace, --bibhl-num,
// --bibhl-punct, --bibhl-comment), with a light and a dark set picked from the box's background, so any
// theme works without changes here (html[data-theme="dark"|"light"] wins); a theme may also set the variables itself.
// Boxes are found by themselves (#m-bib, #bg-bib, #bib), also when a dialog adds one later.
(function () {
  if (window.__bgBibHL) return;
  window.__bgBibHL = true;
  var SEL = "textarea#m-bib, textarea#bg-bib, textarea#bib";

  var st = document.createElement("style");
  st.textContent =
    ".bibhl-wrap{position:relative}" +
    ".bibhl-wrap>textarea.bibhl-on{-webkit-text-fill-color:transparent}" +
    ".bibhl-pre{position:absolute;margin:0;pointer-events:none;overflow:hidden;box-sizing:border-box;" +
    "border-style:solid;border-color:transparent;background:transparent;white-space:pre-wrap;" +
    "overflow-wrap:break-word;word-break:normal;z-index:1}" +
    ".bibhl-pre{--bibhl-type:#a0306e;--bibhl-key:#1f5fa8;--bibhl-field:#7a4b00;--bibhl-value:#2f6b1f;" +
    "--bibhl-cmd:#8a3fb0;--bibhl-brace:#8a8a8a;--bibhl-num:#b0471a;--bibhl-punct:#8a8a8a;--bibhl-comment:#999}" +
    ".bibhl-pre.bibhl-dark{--bibhl-type:#f08bc0;--bibhl-key:#7cb8ff;--bibhl-field:#e6b866;--bibhl-value:#9fd28a;" +
    "--bibhl-cmd:#c9a2f0;--bibhl-brace:#8d8d8d;--bibhl-num:#f0a070;--bibhl-punct:#8d8d8d;--bibhl-comment:#7d7d7d}" +
    ".bibhl-pre .t{color:var(--bibhl-type);font-weight:600}.bibhl-pre .k{color:var(--bibhl-key)}" +
    ".bibhl-pre .f{color:var(--bibhl-field)}.bibhl-pre .v{color:var(--bibhl-value)}" +
    ".bibhl-pre .c{color:var(--bibhl-cmd)}.bibhl-pre .b{color:var(--bibhl-brace)}" +
    ".bibhl-pre .n{color:var(--bibhl-num)}.bibhl-pre .p{color:var(--bibhl-punct)}" +
    ".bibhl-pre .m{color:var(--bibhl-comment);font-style:italic}";
  (document.head || document.documentElement).appendChild(st);

  // ---- tokenizer: lenient, never fails on half-typed text; returns [[class, text], ...]
  function tokenize(s) {
    var out = [], i = 0, n = s.length;
    function push(c, t) { if (t) out.push([c, t]); }
    function ws() { var j = i; while (j < n && /\s/.test(s[j])) j++; push("", s.slice(i, j)); i = j; }
    function re(r) { r.lastIndex = i; var m = r.exec(s); return m ? m[0] : ""; }
    function balanced(open, close) {  // from s[i] === open to its match (or the end)
      var d = 0, j = i;
      for (; j < n; j++) {
        if (s[j] === "\\") { j++; continue; }
        if (s[j] === open) d++;
        else if (s[j] === close && --d === 0) { j++; break; }
      }
      var t = s.slice(i, j); i = j; return t;
    }
    function quoted() {
      var d = 0, j = i + 1;
      for (; j < n; j++) {
        if (s[j] === "\\") { j++; continue; }
        if (s[j] === "{") d++; else if (s[j] === "}") d--;
        else if (s[j] === '"' && d <= 0) { j++; break; }
      }
      var t = s.slice(i, j); i = j; return t;
    }
    function value(t) {  // a braced / quoted string: braces dim, \commands coloured
      var r = /\\(?:[A-Za-z]+|.)|[{}]|[^\\{}]+/g, m;
      while ((m = r.exec(t))) {
        var x = m[0];
        push(x[0] === "\\" ? "c" : (x === "{" || x === "}") ? "b" : "v", x);
      }
    }
    function parseValue() {
      for (;;) {
        ws(); if (i >= n) return;
        var c = s[i], t;
        if (c === "{") value(balanced("{", "}"));
        else if (c === '"') value(quoted());
        else if ((t = re(/\d+/y))) { push("n", t); i += t.length; }
        else if ((t = re(/[A-Za-z_][\w:.+\-]*/y))) { push("k", t); i += t.length; }  // @string macro
        else return;
        var save = i; ws();
        if (s[i] === "#") { push("p", "#"); i++; } else { out.length -= (i > save ? 1 : 0); i = save; return; }
      }
    }
    while (i < n) {
      var at = s.indexOf("@", i);
      if (at < 0) { push("m", s.slice(i)); break; }
      push("m", s.slice(i, at)); i = at;
      var ty = re(/@\s*[A-Za-z]+/y);
      if (!ty) { push("", "@"); i++; continue; }
      push("t", ty); i += ty.length;
      var kind = ty.replace(/[@\s]/g, "").toLowerCase();
      ws();
      if (s[i] !== "{" && s[i] !== "(") continue;
      var close = s[i] === "{" ? "}" : ")";
      if (kind === "comment") { push("m", balanced(s[i], close)); continue; }
      push("p", s[i]); i++;
      if (kind !== "string" && kind !== "preamble") {
        ws();
        var key = re(/[^,\s{}()"=#@]+/y);
        if (key) { push("k", key); i += key.length; }
      }
      while (i < n) {
        ws(); if (i >= n) break;
        var c = s[i];
        if (c === close) { push("p", c); i++; break; }
        if (c === "," || c === "=" || c === "#") { push("p", c); i++; if (c === "=") parseValue(); continue; }
        if (c === "@") break;  // the next entry, this one unclosed
        if (kind === "preamble" && (c === "{" || c === '"')) { parseValue(); continue; }
        var f = re(/[A-Za-z_][\w:.+\-\/]*/y);
        if (f) { push("f", f); i += f.length; continue; }
        if (c === "{") { value(balanced("{", "}")); continue; }
        push("", c); i++;
      }
    }
    return out;
  }

  function esc(t) { return t.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;"); }

  function bgDark(el) {  // the box's effective background is dark? (the page's own choice first)
    var th = document.documentElement.getAttribute("data-theme");
    if (th === "dark" || th === "light") return th === "dark";
    for (; el && el.nodeType === 1; el = el.parentElement) {
      var m = getComputedStyle(el).backgroundColor.match(/[\d.]+/g);
      if (m && (m.length < 4 || +m[3] > 0.5)) return (0.299 * m[0] + 0.587 * m[1] + 0.114 * m[2]) < 128;
    }
    return matchMedia("(prefers-color-scheme: dark)").matches;
  }

  var COPY = ["fontFamily", "fontSize", "fontWeight", "fontStyle", "fontStretch", "lineHeight", "letterSpacing",
    "wordSpacing", "tabSize", "textIndent", "textTransform", "fontVariantLigatures", "fontFeatureSettings",
    "paddingTop", "paddingLeft", "paddingBottom", "borderTopWidth", "borderRightWidth", "borderBottomWidth",
    "borderLeftWidth", "borderRadius"];
  var all = [];

  function attach(ta) {
    if (ta.__bibhl) return;
    ta.__bibhl = true;
    var wrap = document.createElement("div");
    wrap.className = "bibhl-wrap";
    ta.parentNode.insertBefore(wrap, ta);
    wrap.appendChild(ta);
    var pre = document.createElement("pre");
    pre.className = "bibhl-pre";
    pre.setAttribute("aria-hidden", "true");
    wrap.appendChild(pre);
    var proto = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value");

    function layout() {
      var cs = getComputedStyle(ta);
      COPY.forEach(function (p) { pre.style[p] = cs[p]; });
      var bl = parseFloat(cs.borderLeftWidth) || 0, br = parseFloat(cs.borderRightWidth) || 0;
      var sb = Math.max(0, ta.offsetWidth - ta.clientWidth - bl - br);  // a classic scrollbar's width
      pre.style.paddingRight = (parseFloat(cs.paddingRight) || 0) + sb + "px";
      pre.style.top = ta.offsetTop + "px"; pre.style.left = ta.offsetLeft + "px";
      pre.style.width = ta.offsetWidth + "px"; pre.style.height = ta.offsetHeight + "px";
      pre.scrollTop = ta.scrollTop; pre.scrollLeft = ta.scrollLeft;
    }
    function render() {
      var v = proto.get.call(ta);
      ta.classList.toggle("bibhl-on", v !== "");
      pre.style.color = getComputedStyle(ta).color;
      pre.classList.toggle("bibhl-dark", bgDark(ta));
      pre.innerHTML = tokenize(v).map(function (x) {
        return x[0] ? '<span class="' + x[0] + '">' + esc(x[1]) + "</span>" : esc(x[1]);
      }).join("") + " ";  // the space keeps a trailing empty line's height
      pre.scrollTop = ta.scrollTop; pre.scrollLeft = ta.scrollLeft;
    }
    // programmatic `ta.value = …` (DOI replace, refresh, the New entry page's builder) re-renders too
    Object.defineProperty(ta, "value", {
      configurable: true,
      get: function () { return proto.get.call(this); },
      set: function (v) { proto.set.call(this, v); render(); },
    });
    ta.addEventListener("input", render);
    ta.addEventListener("scroll", function () { pre.scrollTop = ta.scrollTop; pre.scrollLeft = ta.scrollLeft; });
    if (window.ResizeObserver) new ResizeObserver(layout).observe(ta);
    ta.__bibhlRefresh = function () { layout(); render(); };
    all.push(ta);
    layout(); render();
  }

  function scan(root) {
    if (root.matches && root.matches(SEL)) attach(root);
    if (root.querySelectorAll) root.querySelectorAll(SEL).forEach(attach);
  }
  function refreshAll() {
    all = all.filter(function (ta) { return ta.isConnected; });
    all.forEach(function (ta) { ta.__bibhlRefresh(); });
  }
  function start() {
    scan(document);
    new MutationObserver(function (ms) {
      ms.forEach(function (m) { m.addedNodes.forEach(function (n) { if (n.nodeType === 1) scan(n); }); });
    }).observe(document.body, { childList: true, subtree: true });
    // a theme switch (dark mode: an attribute / class on <html> or <body>, or the system setting)
    var mo = new MutationObserver(function () { requestAnimationFrame(refreshAll); setTimeout(refreshAll, 400); });
    mo.observe(document.documentElement, { attributes: true });
    mo.observe(document.body, { attributes: true });
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", function () { requestAnimationFrame(refreshAll); });
    window.addEventListener("resize", refreshAll);
    if (document.fonts) document.fonts.ready.then(refreshAll);
  }
  window.bibHighlightTokens = tokenize;  // for tests
  if (document.body) start(); else document.addEventListener("DOMContentLoaded", start);
})();
