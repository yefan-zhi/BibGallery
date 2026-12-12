// One dropdown look everywhere: the browser's own <select> menu and <datalist> suggestions look different
// from each other (and from page to page) and cannot be styled, so this draws the list itself.
// - Every <select> and <input list=…> on the page (also ones added later) is taken over automatically:
//   the element stays and keeps its value, and a pick fires the usual "change" (and "input") events, so the
//   page's own code does not change. A datalist's options are read each time the list opens (filled late is fine).
// - window.bgDropdown(el, items, pick, opts) for a list made by hand (the new-entry page's category / theme).
// Not taken over: pdf.js's own toolbar in the reader (#outerContainer), and anything with data-native.
// The same file is copied to extension/dropdown.js for the extension pages.
(function () {
  if (window.bgDropdown) return;
  var CHEVRON = "url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 12 8'%3E%3Cpath d='M1.5 1.75L6 6.25l4.5-4.5' fill='none' stroke='%238a857c' stroke-width='1.5' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E\")";
  var css =
    // the box: the page's own border / background, one chevron (doubled class: beats page rules like `.x select:focus`)
    ".bg-dd-on.bg-dd-on:is(select,input),.bg-dd-on.bg-dd-on:is(select,input):focus{-webkit-appearance:none;appearance:none;" +
    "padding-right:30px;background-image:" + CHEVRON + ";background-repeat:no-repeat;background-position:right 10px center;background-size:12px 8px}" +
    "select.bg-dd-on,input.bg-dd-on[readonly]{cursor:pointer}" +
    // the list
    ".bg-dd{position:absolute;z-index:2147483000;max-height:280px;overflow-y:auto;background:#fff;border:1px solid #bbb;border-radius:6px;" +
    "box-shadow:0 6px 18px rgba(0,0,0,.14);padding:4px 0;font:14px/1.35 -apple-system,\"Segoe UI\",system-ui,sans-serif;color:#111;text-align:left;box-sizing:border-box}" +
    ".bg-dd[hidden]{display:none}" +
    ".bg-dd div{display:flex;gap:12px;padding:5px 10px;cursor:pointer;white-space:nowrap}" +
    ".bg-dd div .lb{flex:1;overflow:hidden;text-overflow:ellipsis}" +
    ".bg-dd div .st{flex:none;width:1em;margin-right:-6px;color:#c08a00}" +
    ".bg-dd div .n{color:#999;font-size:12px}" +
    ".bg-dd div.cur .lb{font-weight:700}" +
    ".bg-dd div.act{background:#fbe9ea}" +
    ".bg-dd div.add{color:#D0121B;border-top:1px solid #eee;margin-top:4px;padding-top:7px}" +
    ".bg-dd div.none{color:#999;cursor:default}";
  var st = document.createElement("style");
  st.textContent = css;
  (document.head || document.documentElement).appendChild(st);

  function esc(s) { return String(s == null ? "" : s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }

  // items() -> [{value, label?, note?, add?, star?}]; pick(item) is called with the chosen one. star: a ★ on the
  // left (a <select>'s option with data-star); when any item has one, every row keeps the slot so labels line up.
  // opts.typed: a text box (the list narrows to what is typed, and opens on focus); opts.none: text when nothing matches.
  window.bgDropdown = function (el, items, pick, opts) {
    opts = opts || {};
    var typed = !!opts.typed, isSelect = el.tagName === "SELECT";
    el.classList.add("bg-dd-on");
    var dd = document.createElement("div");
    dd.className = "bg-dd"; dd.hidden = true;
    var filter = false, act = -1, list = [];
    function render() {
      var q = filter ? el.value.trim().toLowerCase() : "";
      list = items().filter(function (it) { return it.add || !q || String(it.value).toLowerCase().indexOf(q) >= 0 || String(it.label || "").toLowerCase().indexOf(q) >= 0; });
      act = Math.max(-1, Math.min(act, list.length - 1));
      var stars = list.some(function (it) { return it.star; });
      dd.innerHTML = list.map(function (it, i) {
        return '<div data-i="' + i + '" class="' + (it.add ? "add" : "") + (!it.add && it.value === el.value ? " cur" : "") + (i === act ? " act" : "") + '">'
          + (stars ? '<span class="st">' + (it.star ? "★" : "") + "</span>" : "")
          + '<span class="lb">' + esc(it.label != null ? it.label : it.value) + "</span>" + (it.note ? '<span class="n">' + esc(it.note) + "</span>" : "") + "</div>";
      }).join("") || '<div class="none">' + esc(opts.none || "No match") + "</div>";
    }
    function place() {
      var r = el.getBoundingClientRect();
      dd.style.left = r.left + scrollX + "px"; dd.style.top = r.bottom + scrollY + 3 + "px"; dd.style.minWidth = r.width + "px";
    }
    function open() {
      if (!dd.hidden) return;
      if (!dd.isConnected) document.body.appendChild(dd);
      filter = false; act = -1; render(); place();
      dd.hidden = false;
      var cur = dd.querySelector(".cur"); if (cur) cur.scrollIntoView({ block: "nearest" });
    }
    function close() { dd.hidden = true; }
    function choose(it) { close(); pick(it); }
    el.addEventListener("mousedown", function (e) {
      if (el.disabled) return;
      if (isSelect) { e.preventDefault(); el.focus(); dd.hidden ? open() : close(); return; }  // never the browser's menu
      // a click on the focused box opens it again; one that cannot be typed in also closes it
      if (document.activeElement === el) { if (dd.hidden) open(); else if (!typed) close(); }
    });
    if (!isSelect) el.addEventListener("focus", open);
    el.addEventListener("blur", close);
    if (typed) el.addEventListener("input", function () { if (dd.hidden) open(); filter = true; act = -1; render(); });
    dd.addEventListener("mousedown", function (e) {
      e.preventDefault();  // keep the focus in the box
      var row = e.target.closest("[data-i]");
      if (row) choose(list[+row.dataset.i]);
    });
    el.addEventListener("keydown", function (e) {
      var k = e.key;
      if (k === "ArrowDown" || k === "ArrowUp") {
        e.preventDefault(); if (dd.hidden) open();
        act = (act + (k === "ArrowDown" ? 1 : list.length - 1)) % Math.max(list.length, 1); render();
        var a = dd.querySelector(".act"); if (a) a.scrollIntoView({ block: "nearest" });
      } else if ((k === "Enter" || (k === " " && isSelect)) && !dd.hidden && list[act]) { e.preventDefault(); choose(list[act]); }
      else if ((k === "Enter" || k === " ") && isSelect && dd.hidden) { e.preventDefault(); open(); }
      else if (k === "Escape" && !dd.hidden) { e.preventDefault(); e.stopPropagation(); close(); }
    });
    // the page scrolls under an open list: close it (the list itself may scroll)
    addEventListener("scroll", function (e) { if (!dd.hidden && !dd.contains(e.target)) close(); }, true);
    addEventListener("resize", close);
    return { open: open, close: close };
  };

  function fire(el) {
    el.dispatchEvent(new Event("input", { bubbles: true }));
    el.dispatchEvent(new Event("change", { bubbles: true }));
  }
  function takeOver(el) {
    if (el.__bgdd || el.closest("#outerContainer, [data-native]")) return;
    el.__bgdd = true;
    if (el.tagName === "SELECT") {
      window.bgDropdown(el, function () {
        return Array.prototype.map.call(el.options, function (o) {
          return { value: o.value, label: o.text, note: o.dataset.note || "", disabled: o.disabled, star: o.dataset.star != null };
        }).filter(function (it) { return !it.disabled; });
      }, function (it) { if (el.value !== it.value) { el.value = it.value; fire(el); } });
    } else {  // <input list=…>: its datalist, read when the list opens
      var id = el.getAttribute("list");
      el.removeAttribute("list");  // no browser suggestions on top
      var dl = function () { return (el.parentNode && el.parentNode.querySelector("datalist#" + CSS.escape(id))) || document.getElementById(id); };
      window.bgDropdown(el, function () {
        var d = dl();
        return d ? Array.prototype.map.call(d.options, function (o) {
          return { value: o.value, note: o.label && o.label !== o.value ? o.label : "" };
        }) : [];
      }, function (it) { el.value = it.value; fire(el); }, { typed: true, none: "No match: a new one" });
    }
  }
  function scan(root) {
    if (!root || !root.querySelectorAll) return;
    if (root.matches && root.matches("select, input[list]")) takeOver(root);
    Array.prototype.forEach.call(root.querySelectorAll("select, input[list]"), takeOver);
  }
  function start() {
    scan(document.body);
    new MutationObserver(function (ms) {
      ms.forEach(function (m) { Array.prototype.forEach.call(m.addedNodes, function (n) { if (n.nodeType === 1) scan(n); }); });
    }).observe(document.body, { childList: true, subtree: true });
  }
  if (document.body) start(); else document.addEventListener("DOMContentLoaded", start);
})();
