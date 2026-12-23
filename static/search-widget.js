/*
 * dotslasha course search: a command palette over GET /api/search.
 *
 * Served at https://courses.dotslasha.in/search-widget.js (stable path) and
 * as a hashed asset on the hub. Self-contained: the palette lives in a shadow
 * root with its own styles, so a host page's CSS can't break it and it can't
 * break the host page.
 *
 * Embed it on any page:
 *
 *   <script src="https://courses.dotslasha.in/search-widget.js" defer
 *           data-course="gpu"></script>
 *
 * Options, all optional, as data-* attributes on the <script> tag:
 *
 *   data-endpoint   search URL. Default: /api/search on the script's origin,
 *                   with credentials: 'include' (the SSO session cookie).
 *   data-course     course ID to filter by when the palette opens.
 *   data-signin     sign-in URL; "{url}" becomes the current page, encoded.
 *                   Default https://login.dotslasha.in/?rd={url}. A 401 body
 *                   with a "signin_url" field wins.
 *   data-slash      "false" to leave the "/" key to the host page.
 *   data-launcher   "true" to add a floating "Search" button.
 *   data-k          results per query (default 12).
 *
 * Opening it:
 *   - Ctrl-K or Cmd-K anywhere, or "/" outside a text field.
 *   - A click on any element with [data-search-open] (its data-q, if any,
 *     becomes the query).
 *   - window.dotslashaSearch.open("query"), .close(), .toggle().
 *
 * Elements with [data-mod-key] get "⌘K" on Apple platforms and "Ctrl K"
 * elsewhere. While the palette is open <html> carries data-dss-open.
 *
 * API contract: GET <endpoint>?q=<text>&k=<int>[&course=<id>][&kind=<kind>]
 *   200 {"query", "results": [{id, course, course_name, course_mark, kind,
 *        title, section, url, snippet, score}]}
 *   401 when the reader isn't signed in.
 */
(() => {
  "use strict";
  if (window.dotslashaSearch) return;

  // Filled in by the build (cmd/build/widget.go) from content/hub/courses.yaml.
  const COURSES = /*@COURSES@*/[];
  const KINDS = ["lesson", "chapter", "lab", "project", "exercise", "section"];
  const EXAMPLES = [
    "how does a warp scheduler hide latency",
    "paged KV cache and prefix sharing",
    "why is my matmul memory-bound",
    "PPO clipped objective",
    "virtual memory and page tables",
    "CTC loss alignment",
  ];
  const STOP = new Set("a an and are as at be by do does for from how i in is it of on or the to what when where which why with".split(" "));
  const DEBOUNCE_MS = 200;
  const TIMEOUT_MS = 10000;
  const MIN_CHARS = 2;
  const RECENT_KEY = "dss.recent";

  const script = document.currentScript;
  const opt = (name, fallback) => {
    const v = script && script.dataset ? script.dataset[name] : undefined;
    return v === undefined || v === "" ? fallback : v;
  };
  const scriptOrigin = (() => {
    try {
      return new URL(script.src, location.href).origin;
    } catch {
      return location.origin;
    }
  })();
  const ENDPOINT = opt("endpoint", scriptOrigin + "/api/search");
  const SIGNIN = opt("signin", "https://login.dotslasha.in/?rd={url}");
  const K = Math.min(Math.max(parseInt(opt("k", "12"), 10) || 12, 1), 50);
  const SLASH = opt("slash", "true") !== "false";
  const LAUNCHER = opt("launcher", "false") === "true";
  const APPLE = /Mac|iPhone|iPad|iPod/.test(navigator.platform || navigator.userAgent || "");
  const MOD = APPLE ? "⌘" : "Ctrl";

  const STYLES = `
:host { all: initial; }
:host {
  --dss-paper: #0b0d0c; --dss-raise: #111413; --dss-sunk: #070908;
  --dss-ink: #e3e6df; --dss-ink-2: #b9bfb6; --dss-muted: #8f978d;
  --dss-line: #1f2421; --dss-line-2: #2f3732;
  --dss-accent: #45e39b; --dss-accent-ink: #45e39b; --dss-accent-line: #2a8f62;
  --dss-wash: rgba(69,227,155,.08); --dss-wash-2: rgba(69,227,155,.18);
  --dss-on-accent: #03130b; --dss-error: #ff8a7a;
  --dss-backdrop: rgba(3,5,4,.66);
  --dss-shadow: 0 30px 80px -20px rgba(0,0,0,.8);
  --dss-mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  --dss-sans: "Archivo", ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
}
:host([data-theme="light"]) {
  --dss-paper: #f3f3ee; --dss-raise: #fafaf7; --dss-sunk: #e9e9e2;
  --dss-ink: #121513; --dss-ink-2: #303632; --dss-muted: #586059;
  --dss-line: #d9d9cf; --dss-line-2: #bfc1b5;
  --dss-accent: #0f8a55; --dss-accent-ink: #08703f; --dss-accent-line: #0f8a55;
  --dss-wash: rgba(15,138,85,.07); --dss-wash-2: rgba(15,138,85,.16);
  --dss-on-accent: #fff; --dss-error: #b3261e;
  --dss-backdrop: rgba(18,21,19,.35);
  --dss-shadow: 0 30px 80px -24px rgba(18,21,19,.4);
}
*, *::before, *::after { box-sizing: border-box; }
[hidden] { display: none !important; }
button, input, select { font: inherit; color: inherit; }
:focus-visible { outline: 2px solid var(--dss-accent); outline-offset: 1px; }
kbd {
  display: inline-block; min-width: 1.7em; padding: 0 5px;
  border: 1px solid var(--dss-line-2); border-bottom-width: 2px; background: var(--dss-sunk);
  color: var(--dss-ink-2); font: 500 11px/1.6 var(--dss-mono); text-align: center; white-space: nowrap;
}
dialog {
  width: min(760px, calc(100vw - 24px)); max-width: none;
  max-height: min(680px, calc(100vh - 12vh - 24px));
  margin: 10vh auto auto; padding: 0;
  display: flex; flex-direction: column;
  border: 1px solid var(--dss-line-2); border-top: 2px solid var(--dss-accent);
  background: var(--dss-paper); color: var(--dss-ink);
  box-shadow: var(--dss-shadow);
  font: 400 14px/1.5 var(--dss-sans);
  overflow: hidden;
}
dialog:not([open]) { display: none; }
dialog::backdrop { background: var(--dss-backdrop); -webkit-backdrop-filter: blur(2px); backdrop-filter: blur(2px); }
dialog[open] { animation: dss-in .14s cubic-bezier(.2,.7,.2,1); }
@keyframes dss-in { from { opacity: 0; transform: translateY(-6px); } }
.top { display: flex; align-items: center; gap: 10px; padding: 0 12px 0 16px; border-bottom: 1px solid var(--dss-line-2); }
.prompt { color: var(--dss-accent-ink); font: 700 16px var(--dss-mono); }
input[type="search"] {
  flex: 1; min-width: 0; height: 54px; border: 0; outline: 0; background: transparent;
  color: var(--dss-ink); font: 400 16px var(--dss-mono);
  -webkit-appearance: none; appearance: none;
}
input[type="search"]::placeholder { color: var(--dss-muted); opacity: 1; }
input[type="search"]::-webkit-search-cancel-button { display: none; }
.spin { width: 14px; height: 14px; border: 2px solid var(--dss-line-2); border-top-color: var(--dss-accent); border-radius: 50%; animation: dss-spin .7s linear infinite; }
@keyframes dss-spin { to { transform: rotate(360deg); } }
.close { padding: 0; border: 0; background: none; cursor: pointer; }
.filters { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 14px; padding: 8px 16px; border-bottom: 1px solid var(--dss-line); background: var(--dss-raise); font: 400 12px var(--dss-mono); }
.filters label { display: inline-flex; align-items: center; gap: 6px; color: var(--dss-muted); }
select {
  max-width: 230px; height: 26px; padding: 0 22px 0 8px;
  border: 1px solid var(--dss-line-2); background: var(--dss-paper); color: var(--dss-ink);
  font: 400 12px var(--dss-mono); cursor: pointer;
  -webkit-appearance: none; appearance: none;
  background-image: linear-gradient(45deg, transparent 50%, var(--dss-muted) 50%), linear-gradient(135deg, var(--dss-muted) 50%, transparent 50%);
  background-position: calc(100% - 11px) 11px, calc(100% - 7px) 11px; background-size: 4px 4px; background-repeat: no-repeat;
}
.kind-filter { display: inline-flex; flex-wrap: wrap; align-items: center; gap: 4px 6px; }
.kinds { display: flex; flex-wrap: wrap; gap: 4px; }
.kinds-label { color: var(--dss-muted); margin-right: 2px; align-self: center; }
.chip {
  padding: 1px 7px; border: 1px solid var(--dss-line-2); background: transparent; color: var(--dss-ink-2);
  font: 400 11.5px/1.6 var(--dss-mono); cursor: pointer;
}
.chip:hover { border-color: var(--dss-accent-line); color: var(--dss-ink); }
.chip[aria-checked="true"] { border-color: var(--dss-accent); background: var(--dss-accent); color: var(--dss-on-accent); }
.body { flex: 1; min-height: 120px; overflow-y: auto; overscroll-behavior: contain; scrollbar-width: thin; scrollbar-color: var(--dss-line-2) transparent; }
ul { list-style: none; margin: 0; padding: 0; }
.group-label {
  position: sticky; top: 0; z-index: 1;
  display: flex; align-items: center; gap: 8px;
  padding: 6px 16px; border-bottom: 1px solid var(--dss-line);
  background: var(--dss-raise); color: var(--dss-muted);
  font: 400 11.5px var(--dss-mono); letter-spacing: .02em;
}
.mark { padding: 0 5px; border: 1px solid var(--dss-accent-line); background: var(--dss-wash); color: var(--dss-accent-ink); font: 600 11px/1.6 var(--dss-mono); }
[role="option"] { border-bottom: 1px solid var(--dss-line); border-left: 2px solid transparent; }
[role="option"] a { display: grid; gap: 3px; padding: 10px 16px 11px 14px; color: inherit; text-decoration: none; }
[role="option"][aria-selected="true"] { background: var(--dss-wash); border-left-color: var(--dss-accent); }
.row1 { display: flex; align-items: baseline; gap: 8px; min-width: 0; }
.kind { flex: none; padding: 0 5px; border: 1px solid var(--dss-line-2); color: var(--dss-muted); font: 400 10.5px/1.6 var(--dss-mono); text-transform: lowercase; }
.title { min-width: 0; overflow: hidden; color: var(--dss-ink); font: 600 14.5px/1.35 var(--dss-sans); text-overflow: ellipsis; white-space: nowrap; }
[aria-selected="true"] .title { color: var(--dss-accent-ink); }
.section { flex: none; max-width: 40%; overflow: hidden; color: var(--dss-muted); font: 400 12px var(--dss-mono); text-overflow: ellipsis; white-space: nowrap; }
.section::before { content: "› "; }
.snippet { color: var(--dss-ink-2); font-size: 13.5px; line-height: 1.5; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
mark { background: var(--dss-wash-2); color: var(--dss-ink); box-shadow: inset 0 -1px 0 var(--dss-accent-line); padding: 0 1px; }
.where { overflow: hidden; color: var(--dss-muted); font: 400 11px var(--dss-mono); text-overflow: ellipsis; white-space: nowrap; }
.state { padding: 22px 18px; color: var(--dss-ink-2); font-size: 14px; }
.state h2 { margin: 0 0 6px; color: var(--dss-ink); font: 600 14px var(--dss-mono); }
.state p { margin: 0 0 12px; max-width: 60ch; }
.state.error h2 { color: var(--dss-error); }
.state-label { margin: 0 0 8px; color: var(--dss-muted); font: 400 11px var(--dss-mono); letter-spacing: .1em; text-transform: uppercase; }
.state ul { display: grid; gap: 2px; margin-bottom: 16px; }
.state li button {
  width: 100%; padding: 6px 10px; border: 0; border-left: 2px solid transparent; background: none;
  color: var(--dss-ink-2); font: 400 13px var(--dss-mono); text-align: left; cursor: pointer;
}
.state li button::before { content: "? "; color: var(--dss-accent-ink); }
.state li button:hover, .state li button:focus-visible { border-left-color: var(--dss-accent); background: var(--dss-wash); color: var(--dss-ink); outline: none; }
.btn {
  display: inline-flex; align-items: center; gap: 6px; padding: 6px 12px;
  border: 1px solid var(--dss-accent); background: var(--dss-accent); color: var(--dss-on-accent);
  font: 600 13px var(--dss-mono); text-decoration: none; cursor: pointer;
}
.btn.ghost { background: transparent; color: var(--dss-accent-ink); }
.foot { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 16px; padding: 8px 16px; border-top: 1px solid var(--dss-line-2); background: var(--dss-raise); color: var(--dss-muted); font: 400 11.5px var(--dss-mono); }
.foot .count { margin-left: auto; }
.sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); clip-path: inset(50%); white-space: nowrap; }
.launcher {
  position: fixed; right: 18px; bottom: 18px; z-index: 2147483000;
  display: inline-flex; align-items: center; gap: 8px; padding: 8px 12px;
  border: 1px solid var(--dss-line-2); border-left: 3px solid var(--dss-accent);
  background: var(--dss-paper); color: var(--dss-ink); box-shadow: var(--dss-shadow);
  font: 500 13px var(--dss-mono); cursor: pointer;
}
@media (max-width: 640px) {
  dialog { width: 100vw; max-height: 100%; height: 100%; margin: 0; border-left: 0; border-right: 0; }
  .foot .keys { display: none; }
  .section { display: none; }
  select { max-width: 160px; }
}
@media (prefers-reduced-motion: reduce) {
  dialog[open] { animation: none; }
  .spin { animation-duration: 2s; }
}
@media (forced-colors: active) {
  [role="option"][aria-selected="true"] { outline: 2px solid Highlight; }
  .chip[aria-checked="true"] { outline: 2px solid Highlight; }
}
`;

  // ---------- small helpers ----------

  function h(tag, attrs, ...kids) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === false || v === null || v === undefined) continue;
      if (k === "class") el.className = v;
      else if (k === "text") el.textContent = v;
      else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v === true ? "" : String(v));
    }
    for (const kid of kids.flat()) if (kid !== null && kid !== undefined && kid !== false) el.append(kid);
    return el;
  }

  function terms(q) {
    const words = (q.toLowerCase().match(/[\p{L}\p{N}][\p{L}\p{N}_+#.-]*/gu) || [])
      .map((w) => w.replace(/[.-]+$/, ""))
      .filter((w) => w.length >= 2 && !STOP.has(w));
    return [...new Set(words)].sort((a, b) => b.length - a.length);
  }

  function termRegex(q) {
    const t = terms(q);
    if (!t.length) return null;
    return new RegExp("(" + t.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|") + ")", "giu");
  }

  // Text with the query terms wrapped in <mark>, built from text nodes only.
  function highlight(text, re) {
    const frag = document.createDocumentFragment();
    if (!re) {
      frag.append(text);
      return frag;
    }
    let last = 0;
    re.lastIndex = 0;
    for (const m of text.matchAll(re)) {
      if (m.index > last) frag.append(text.slice(last, m.index));
      frag.append(h("mark", { text: m[0] }));
      last = m.index + m[0].length;
    }
    if (last < text.length) frag.append(text.slice(last));
    return frag;
  }

  function safeURL(u) {
    try {
      const url = new URL(u, ENDPOINT);
      return url.protocol === "https:" || url.protocol === "http:" ? url.href : null;
    } catch {
      return null;
    }
  }

  function signinURL(given) {
    const tpl = typeof given === "string" && /^https:\/\//i.test(given) ? given : SIGNIN;
    return tpl.split("{url}").join(encodeURIComponent(location.href));
  }

  function recent() {
    try {
      const v = JSON.parse(localStorage.getItem(RECENT_KEY) || "[]");
      return Array.isArray(v) ? v.filter((s) => typeof s === "string").slice(0, 5) : [];
    } catch {
      return [];
    }
  }

  function remember(q) {
    q = q.trim();
    if (q.length < MIN_CHARS) return;
    try {
      localStorage.setItem(RECENT_KEY, JSON.stringify([q, ...recent().filter((s) => s !== q)].slice(0, 5)));
    } catch {
      // Storage blocked: no history.
    }
  }

  function typing(el) {
    while (el && el.shadowRoot && el.shadowRoot.activeElement) el = el.shadowRoot.activeElement;
    return !!el && (el.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(el.tagName));
  }

  // ---------- the palette ----------

  let host, root, dialog, input, spin, select, kindBtns, body, list, stateBox, status, countEl;
  let state = { q: "", course: opt("course", ""), kind: "" };
  if (state.course && !COURSES.some((c) => c.id === state.course)) state.course = "";
  let results = [];
  let active = -1;
  let timer = 0;
  let inflight = null;
  let seq = 0;
  let lastFocus = null;
  const cache = new Map();

  function build() {
    if (host) return;
    host = h("div", { id: "dotslasha-search", "data-dotslasha-search": "" });
    host.style.cssText = "position:relative;z-index:2147483000";
    root = host.attachShadow({ mode: "open" });
    try {
      const sheet = new CSSStyleSheet();
      sheet.replaceSync(STYLES);
      root.adoptedStyleSheets = [sheet];
    } catch {
      root.append(h("style", { text: STYLES }));
    }

    input = h("input", {
      type: "search", id: "q", role: "combobox", "aria-expanded": "false", "aria-controls": "results",
      "aria-autocomplete": "list", "aria-label": "Search every course", placeholder: "Search lessons, chapters, labs…",
      autocomplete: "off", autocapitalize: "off", spellcheck: "false", enterkeyhint: "search",
      oninput: () => schedule(), onkeydown: onKey,
    });
    spin = h("span", { class: "spin", hidden: true, "aria-hidden": "true" });
    const close = h("button", { type: "button", class: "close", "aria-label": "Close search", onclick: () => closePalette() }, h("kbd", { text: "esc" }));

    select = h("select", { "aria-label": "Course", onchange: () => { state.course = select.value; run(); } },
      h("option", { value: "", text: "All courses" }),
      COURSES.map((c) => h("option", { value: c.id, text: `${c.mark} · ${c.name}` })));
    select.value = state.course;

    const kindChoices = ["", ...KINDS];
    kindBtns = kindChoices.map((k) => h("button", {
      type: "button", class: "chip", role: "radio", "aria-checked": String(k === state.kind), "data-kind": k,
      tabindex: k === state.kind ? "0" : "-1", text: k || "any",
      onclick: () => setKind(k, true),
    }));
    const kinds = h("div", { class: "kinds", role: "radiogroup", "aria-label": "Kind", onkeydown: onKindKey }, kindBtns);

    list = h("ul", { id: "results", role: "listbox", "aria-label": "Results" });
    stateBox = h("div", { class: "state" });
    status = h("div", { class: "sr", role: "status", "aria-live": "polite" });
    countEl = h("span", { class: "count" });
    body = h("div", { class: "body" }, list, stateBox);

    dialog = h("dialog", { "aria-label": "Search every course", onclose: onClosed, onclick: (e) => { if (e.target === dialog) closePalette(); } },
      h("div", { class: "top" }, h("span", { class: "prompt", "aria-hidden": "true", text: "?" }), input, spin, close),
      h("div", { class: "filters" },
        h("label", {}, "course", select),
        h("span", { class: "kind-filter" }, h("span", { class: "kinds-label", "aria-hidden": "true", text: "kind" }), kinds)),
      body,
      h("div", { class: "foot" },
        h("span", { class: "keys" }, h("kbd", { text: "↑" }), " ", h("kbd", { text: "↓" }), " move"),
        h("span", { class: "keys" }, h("kbd", { text: "↵" }), " open"),
        h("span", { class: "keys" }, h("kbd", { text: `${MOD} ↵` }), " new tab"),
        countEl),
      status);
    root.append(dialog);
    if (LAUNCHER) {
      root.append(h("button", { type: "button", class: "launcher", onclick: () => openPalette() }, "Search ", h("kbd", { text: `${MOD} K` })));
    }
    document.body.append(host);
    syncTheme();
    new MutationObserver(syncTheme).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "class"] });
    window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", syncTheme);
  }

  function syncTheme() {
    if (!host) return;
    const t = document.documentElement.getAttribute("data-theme");
    const theme = t === "light" || t === "dark" ? t : window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
    host.setAttribute("data-theme", theme);
  }

  function isOpen() {
    return !!dialog && dialog.open;
  }

  function openPalette(q) {
    build();
    if (!isOpen()) {
      lastFocus = document.activeElement;
      dialog.showModal();
      document.documentElement.setAttribute("data-dss-open", "");
    }
    if (typeof q === "string") input.value = q;
    input.focus();
    input.select();
    run();
  }

  function closePalette() {
    if (isOpen()) dialog.close();
  }

  function onClosed() {
    document.documentElement.removeAttribute("data-dss-open");
    clearTimeout(timer);
    timer = 0;
    seq++;
    if (inflight) inflight.abort();
    inflight = null;
    spin.hidden = true;
    if (lastFocus && document.contains(lastFocus) && typeof lastFocus.focus === "function") lastFocus.focus();
    lastFocus = null;
  }

  function setKind(k, focus) {
    state.kind = k;
    for (const b of kindBtns) {
      const on = b.dataset.kind === k;
      b.setAttribute("aria-checked", String(on));
      b.tabIndex = on ? 0 : -1;
      if (on && focus) b.focus();
    }
    run();
  }

  function onKindKey(e) {
    const i = kindBtns.findIndex((b) => b.dataset.kind === state.kind);
    let j = -1;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") j = (i + 1) % kindBtns.length;
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp") j = (i - 1 + kindBtns.length) % kindBtns.length;
    else if (e.key === "Home") j = 0;
    else if (e.key === "End") j = kindBtns.length - 1;
    if (j < 0) return;
    e.preventDefault();
    setKind(kindBtns[j].dataset.kind, true);
  }

  // ---------- querying ----------

  function schedule() {
    clearTimeout(timer);
    timer = 0;
    const q = input.value.trim();
    if (q.length < MIN_CHARS) {
      run();
      return;
    }
    timer = setTimeout(run, DEBOUNCE_MS);
  }

  function keyFor(q) {
    return JSON.stringify([q, K, state.course, state.kind]);
  }

  async function run() {
    clearTimeout(timer);
    timer = 0;
    const q = input.value.trim();
    state.q = q;
    if (inflight) inflight.abort();
    inflight = null;
    const mine = ++seq;
    if (q.length < MIN_CHARS) {
      spin.hidden = true;
      showEmpty();
      return;
    }
    const key = keyFor(q);
    if (cache.has(key)) {
      spin.hidden = true;
      showResults(q, cache.get(key));
      return;
    }
    const url = new URL(ENDPOINT, location.href);
    url.searchParams.set("q", q);
    url.searchParams.set("k", String(K));
    if (state.course) url.searchParams.set("course", state.course);
    if (state.kind) url.searchParams.set("kind", state.kind);

    const ctl = new AbortController();
    inflight = ctl;
    const killer = setTimeout(() => ctl.abort("timeout"), TIMEOUT_MS);
    spin.hidden = false;
    try {
      const res = await fetch(url.href, {
        credentials: "include",
        signal: ctl.signal,
        redirect: "manual",
        headers: { Accept: "application/json" },
      });
      if (mine !== seq) return;
      if (res.type === "opaqueredirect" || res.status === 401) {
        let body = null;
        try {
          body = await res.json();
        } catch {
          // A 401 without a JSON body.
        }
        if (mine !== seq) return;
        showSignin(body && body.signin_url);
        return;
      }
      if (!res.ok) throw Object.assign(new Error(`The search service answered ${res.status}.`), { status: res.status });
      const data = await res.json();
      if (mine !== seq) return;
      if (!data || !Array.isArray(data.results)) throw new Error("The search service sent an unexpected answer.");
      const rows = data.results.filter((r) => r && typeof r === "object" && typeof r.title === "string" && safeURL(r.url));
      cache.set(key, rows);
      if (cache.size > 40) cache.delete(cache.keys().next().value);
      showResults(q, rows);
    } catch (err) {
      if (mine !== seq) return; // aborted by a newer query
      const timedOut = ctl.signal.aborted;
      showError(timedOut ? "The search service took too long to answer." : err && err.status ? err.message : "Couldn't reach the search service.");
    } finally {
      clearTimeout(killer);
      if (mine === seq) {
        spin.hidden = true;
        inflight = null;
      }
    }
  }

  // ---------- rendering ----------

  function clearList() {
    list.replaceChildren();
    results = [];
    active = -1;
    input.setAttribute("aria-expanded", "false");
    input.removeAttribute("aria-activedescendant");
  }

  function setState(kind, ...kids) {
    clearList();
    stateBox.className = "state" + (kind ? " " + kind : "");
    stateBox.replaceChildren(...kids);
    stateBox.hidden = false;
  }

  function suggestions(label, items) {
    if (!items.length) return [];
    return [
      h("p", { class: "state-label", text: label }),
      h("ul", {}, items.map((q) => h("li", {}, h("button", { type: "button", text: q, onclick: () => { input.value = q; input.focus(); run(); } })))),
    ];
  }

  function showEmpty() {
    countEl.textContent = "";
    status.textContent = "";
    const scope = state.course ? COURSES.find((c) => c.id === state.course) : null;
    setState("",
      h("h2", { text: scope ? `Search ${scope.name}` : "Search every course" }),
      h("p", { text: "Ask in plain words. Search matches meaning, not just keywords, across lessons, chapters, labs, and exercises." }),
      ...suggestions("Recent", recent()),
      ...suggestions("Try", EXAMPLES));
  }

  function showSignin(given) {
    countEl.textContent = "";
    status.textContent = "Sign in to search.";
    setState("signin",
      h("h2", { text: "Sign in to search" }),
      h("p", { text: "Reading is open to everyone, but search runs on your dotslasha.in account. Sign in, and you'll come back to this page." }),
      h("a", { class: "btn", href: signinURL(given) }, "Sign in ", h("span", { "aria-hidden": "true", text: "→" })));
  }

  function showError(msg) {
    countEl.textContent = "";
    status.textContent = "Search is unavailable.";
    setState("error",
      h("h2", { text: "Search is unavailable" }),
      h("p", { text: `${msg} Try again in a moment; every course is still browsable from the index.` }),
      h("button", { type: "button", class: "btn ghost", text: "Retry", onclick: () => { cache.delete(keyFor(state.q)); run(); input.focus(); } }));
  }

  function showResults(q, rows) {
    if (!rows.length) {
      const scoped = state.course || state.kind;
      setState("",
        h("h2", { text: `No results for “${q}”` }),
        h("p", { text: scoped ? "Try clearing the course or kind filter, or use different words." : "Try different words, or a broader question." }),
        scoped ? h("button", { type: "button", class: "btn ghost", text: "Clear filters", onclick: () => { state.course = ""; select.value = ""; setKind("", false); input.focus(); } }) : null);
      countEl.textContent = "0 results";
      status.textContent = "No results.";
      return;
    }
    stateBox.hidden = true;
    stateBox.replaceChildren();
    const re = termRegex(q);
    // Group by course in order of each course's best result.
    const groups = new Map();
    for (const r of rows) {
      const g = String(r.course || r.course_name || "other");
      if (!groups.has(g)) groups.set(g, []);
      groups.get(g).push(r);
    }
    results = [];
    const frag = document.createDocumentFragment();
    let gi = 0;
    for (const [g, items] of groups) {
      const first = items[0];
      const known = COURSES.find((c) => c.id === g) || {};
      const mark = first.course_mark || known.mark || "";
      const name = first.course_name || known.name || g;
      const gid = `g${gi++}`;
      const opts = items.map((r) => {
        const i = results.length;
        results.push(r);
        let where = "";
        try {
          const u = new URL(safeURL(r.url));
          where = u.host + u.pathname.replace(/\/$/, "");
        } catch {
          // Not shown.
        }
        const kind = KINDS.includes(r.kind) ? r.kind : String(r.kind || "");
        return h("li", { role: "option", id: `opt-${i}`, "aria-selected": "false", "data-i": i,
          onmousemove: () => setActive(i, false) },
          h("a", { href: safeURL(r.url), tabindex: "-1", onclick: (e) => { remember(q); if (e.metaKey || e.ctrlKey || e.shiftKey || e.button !== 0) return; closePalette(); } },
            h("span", { class: "row1" },
              kind ? h("span", { class: "kind", text: kind }) : null,
              h("span", { class: "title" }, highlight(r.title, re)),
              r.section ? h("span", { class: "section", text: String(r.section) }) : null),
            r.snippet ? h("span", { class: "snippet" }, highlight(String(r.snippet), re)) : null,
            where ? h("span", { class: "where", text: where }) : null));
      });
      frag.append(h("li", { role: "presentation" },
        h("div", { class: "group-label", id: gid, "aria-hidden": "false" }, mark ? h("span", { class: "mark", text: mark }) : null, name),
        h("ul", { role: "group", "aria-labelledby": gid }, opts)));
    }
    list.replaceChildren(frag);
    input.setAttribute("aria-expanded", "true");
    countEl.textContent = `${rows.length} result${rows.length === 1 ? "" : "s"} · ${groups.size} course${groups.size === 1 ? "" : "s"}`;
    status.textContent = `${rows.length} result${rows.length === 1 ? "" : "s"}.`;
    body.scrollTop = 0;
    setActive(0, false);
  }

  function setActive(i, scroll) {
    if (!results.length) return;
    i = (i + results.length) % results.length;
    if (i === active) return;
    const prev = root.getElementById(`opt-${active}`);
    if (prev) prev.setAttribute("aria-selected", "false");
    active = i;
    const el = root.getElementById(`opt-${i}`);
    if (!el) return;
    el.setAttribute("aria-selected", "true");
    input.setAttribute("aria-activedescendant", el.id);
    if (scroll) {
      el.scrollIntoView({ block: "nearest" });
      // Keep the sticky course label from covering the first row of a group.
      const label = el.parentElement.previousElementSibling;
      if (label && el === el.parentElement.firstElementChild) label.scrollIntoView({ block: "nearest" });
    }
  }

  function openResult(i, newTab) {
    const r = results[i];
    const href = r && safeURL(r.url);
    if (!href) return;
    remember(state.q);
    if (newTab) {
      window.open(href, "_blank", "noopener");
    } else {
      closePalette();
      location.href = href;
    }
  }

  function onKey(e) {
    const down = e.key === "ArrowDown" || (e.ctrlKey && e.key === "n");
    const up = e.key === "ArrowUp" || (e.ctrlKey && e.key === "p");
    if (down || up) {
      if (!results.length) return;
      e.preventDefault();
      setActive(active + (down ? 1 : -1), true);
    } else if (e.key === "Enter") {
      e.preventDefault();
      if (e.isComposing) return;
      // Run a pending query first, so Enter right after typing doesn't open a
      // stale result.
      if (timer) {
        run();
        return;
      }
      if (active >= 0) openResult(active, e.metaKey || e.ctrlKey);
    } else if (e.key === "Home" && e.altKey) {
      setActive(0, true);
    }
  }

  // ---------- global wiring ----------

  document.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && !e.altKey && !e.shiftKey && (e.key === "k" || e.key === "K")) {
      e.preventDefault();
      if (isOpen()) closePalette();
      else openPalette();
      return;
    }
    if (SLASH && e.key === "/" && !e.metaKey && !e.ctrlKey && !e.altKey && !isOpen() && !typing(document.activeElement)) {
      e.preventDefault();
      openPalette();
    }
  });

  document.addEventListener("click", (e) => {
    const t = e.target.closest && e.target.closest("[data-search-open]");
    if (!t) return;
    e.preventDefault();
    openPalette(t.dataset.q !== undefined ? t.dataset.q : undefined);
  });

  function labelKeys() {
    for (const el of document.querySelectorAll("[data-mod-key]")) el.textContent = APPLE ? "⌘K" : "Ctrl K";
    for (const el of document.querySelectorAll("[data-search-open][aria-keyshortcuts]")) {
      el.setAttribute("aria-keyshortcuts", APPLE ? "Meta+K /" : "Control+K /");
    }
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", () => { labelKeys(); if (LAUNCHER) build(); });
  else {
    labelKeys();
    if (LAUNCHER) build();
  }

  window.dotslashaSearch = {
    open: (q) => openPalette(q),
    close: () => closePalette(),
    toggle: () => (isOpen() ? closePalette() : openPalette()),
  };
})();
