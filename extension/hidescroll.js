// Scrollbars everywhere: thin, invisible until the pointer is over the box, and zero width.
// With overlay scrollbars (macOS default) they take no room anyway. With classic scrollbars
// ("always show", Windows) every vertical scroller keeps a stable gutter and gets that width back
// from its right padding (or, without enough padding, from a negative right margin), so its content
// is exactly as wide as it would be with no scrollbar. Text inputs and the page's own scrollbar only get
// the hidden style.
// The same file is copied to extension/hidescroll.js for the extension pages.
(function () {
  if (window.__bgHideScroll) return;
  window.__bgHideScroll = true;
  var css = "*{scrollbar-width:thin;scrollbar-color:transparent transparent}" +
    "*:hover{scrollbar-color:rgba(60,50,40,.28) transparent}" +
    "::-webkit-scrollbar-corner{background:transparent}";
  var st = document.createElement("style");
  st.textContent = css;
  (document.head || document.documentElement).appendChild(st);

  var W = -1;
  function width() {  // a thin scrollbar's width on this machine (0 = overlay scrollbars)
    if (W >= 0) return W;
    var d = document.createElement("div");
    d.style.cssText = "position:absolute;top:-999px;width:100px;height:50px;overflow-y:scroll;scrollbar-width:thin";
    document.body.appendChild(d);
    W = d.offsetWidth - d.clientWidth;
    d.remove();
    return W;
  }
  var SKIP = { TEXTAREA: 1, SELECT: 1, INPUT: 1, IFRAME: 1 };
  function fix(el) {
    if (el.__bgScroll || SKIP[el.tagName]) return;
    var cs = getComputedStyle(el);
    if (!/(auto|scroll)/.test(cs.overflowY) || cs.scrollbarWidth === "none") return;
    el.__bgScroll = true;
    var w = width();
    if (!w) return;
    var pr = parseFloat(cs.paddingRight) || 0, mr = parseFloat(cs.marginRight) || 0;
    el.style.scrollbarGutter = "stable";
    if (pr >= w) el.style.paddingRight = (pr - w) + "px";
    else { el.style.paddingRight = "0px"; el.style.marginRight = (mr - (w - pr)) + "px"; }
  }
  function scan(node) {
    if (!node || node.nodeType !== 1) return;
    fix(node);
    var all = node.getElementsByTagName("*");
    for (var i = 0; i < all.length; i++) fix(all[i]);
  }
  var pending = [], timer = 0;
  function flush() {
    timer = 0;
    var list = pending; pending = [];
    for (var i = 0; i < list.length; i++) if (list[i].isConnected) scan(list[i]);
  }
  function start() {
    // the page's own scrollbar (new-entry page, extension pages) only gets the hidden style: reserving a gutter
    // for it would leave a blank strip next to full-width bars (the extension popup's red header)
    scan(document.body);
    new MutationObserver(function (ms) {
      for (var i = 0; i < ms.length; i++) {
        var m = ms[i];
        if (m.type === "attributes") { pending.push(m.target); continue; }
        for (var j = 0; j < m.addedNodes.length; j++) if (m.addedNodes[j].nodeType === 1) pending.push(m.addedNodes[j]);
      }
      if (pending.length && !timer) timer = setTimeout(flush, 120);
    }).observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ["class"] });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
