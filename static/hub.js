// Hub page behaviour:
//
// 1. Progress. A course entry that opts in with data-progress-url gets the
//    signed-in reader's progress: a count and bar on the entry, a fill on the
//    course's block in the stack diagram ([data-station] [data-ring]), and a
//    "done/total" count in the table of contents. The first course that is
//    started but not finished gets the "you are here" tag (its pulse is CSS and
//    stops under reduced motion). The request is a simple cross-origin GET with
//    credentials and no custom headers, so the browser sends no preflight. Any
//    failure leaves the page unchanged.
// 2. The table of contents: scroll spy (aria-current="location") and, on
//    narrow screens, the drawer behind the "Index" button.
// 3. Keyboard: j and k move between course entries, t flips the theme. The
//    search palette ("/", Ctrl-K, Cmd-K) lives in search-widget.js.
// 4. The Dark and Light buttons in the top bar (ui/theme.js does the work).
(() => {
  "use strict";
  const TIMEOUT_MS = 5000;

  // ---------- progress ----------

  function summary(data) {
    if (!data || typeof data !== "object") return null;
    const { done, total, last } = data;
    if (!Number.isInteger(done) || !Number.isInteger(total) || done < 0 || total <= 0 || done > total) return null;
    const title = last && typeof last.title === "string" ? last.title.trim() : "";
    return { done, total, title };
  }

  function render(out, s) {
    const line = document.createElement("span");
    line.className = "hub-progress-count";
    line.textContent = `${s.done} of ${s.total} done`;
    const track = document.createElement("div");
    track.className = "progress-track";
    const fill = document.createElement("div");
    fill.className = "progress-fill";
    fill.style.width = `${Math.round((s.done / s.total) * 100)}%`;
    track.append(fill);
    out.replaceChildren(line, track);
    if (s.title) {
      const last = document.createElement("span");
      last.className = "hub-progress-last";
      last.textContent = `Last: ${s.title}`;
      out.append(last);
    }
  }

  function mark(card, s) {
    const id = card.dataset.course;
    if (!id) return;
    const count = document.querySelector(`[data-toc-course="${CSS.escape(id)}"] [data-toc-count]`);
    if (count) {
      count.textContent = `${s.done}/${s.total}`;
      count.classList.add("is-progress");
    }
    const station = document.querySelector(`[data-station="${CSS.escape(id)}"]`);
    if (!station) return;
    const bar = station.querySelector("[data-ring]");
    if (bar) bar.style.width = `${((s.done / s.total) * 100).toFixed(1)}%`;
    station.classList.toggle("is-complete", s.done === s.total);
    station.setAttribute("data-progress", `${s.done}/${s.total}`);
    const label = station.getAttribute("aria-label") || "";
    station.setAttribute("aria-label", `${label.replace(/; \d+ of \d+ done$/, "")}; ${s.done} of ${s.total} done`);
    return { station, started: s.done > 0 && s.done < s.total };
  }

  async function load(card) {
    const out = card.querySelector("[data-progress-out]");
    const url = card.dataset.progressUrl;
    if (!out || !url) return;
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), TIMEOUT_MS);
    try {
      // redirect: "follow" is the default; an Authelia redirect ends in a
      // CORS failure or a non-JSON page, and both land in the catch below.
      const res = await fetch(url, { credentials: "include", signal: ctl.signal });
      if (res.status !== 200) return;
      const s = summary(await res.json());
      if (!s) return;
      render(out, s);
      return mark(card, s);
    } catch {
      // Network error, CORS error, timeout, or bad JSON: leave the card as is.
    } finally {
      clearTimeout(timer);
    }
  }

  Promise.all([...document.querySelectorAll("[data-progress-url]")].map((card) => load(card))).then((all) => {
    const here = all.find((r) => r && r.started);
    if (here) here.station.classList.add("is-here");
  });

  // ---------- table of contents: drawer ----------

  const toc = document.getElementById("toc");
  const toggle = document.querySelector("[data-toc-toggle]");
  const scrim = document.querySelector("[data-toc-scrim]");
  const narrow = window.matchMedia("(max-width: 960px)");

  function setDrawer(open, focus) {
    if (!toc || !toggle) return;
    document.body.classList.toggle("toc-open", open);
    toggle.setAttribute("aria-expanded", String(open));
    if (scrim) scrim.hidden = !open;
    if (open && focus) {
      const first = toc.querySelector('[aria-current="location"]') || toc.querySelector("a");
      if (first) first.focus();
    } else if (!open && focus) {
      toggle.focus();
    }
  }
  if (toggle) toggle.addEventListener("click", () => setDrawer(!document.body.classList.contains("toc-open"), true));
  if (scrim) scrim.addEventListener("click", () => setDrawer(false, false));
  if (toc) {
    toc.addEventListener("click", (e) => {
      if (narrow.matches && e.target.closest("a")) setDrawer(false, false);
    });
    toc.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && document.body.classList.contains("toc-open")) {
        e.stopPropagation();
        setDrawer(false, true);
      }
    });
  }
  narrow.addEventListener("change", () => setDrawer(false, false));

  // ---------- table of contents: scroll spy ----------

  const links = new Map();
  for (const a of document.querySelectorAll("[data-spy]")) links.set(a.dataset.spy, a);
  const targets = [...document.querySelectorAll("[data-spy-target]")].filter((el) => links.has(el.id));
  let current = null;

  function spy() {
    // The last target whose top is above a line a third of the way down the
    // viewport. Courses win over their stage when both qualify.
    const line = window.innerHeight * 0.33;
    let best = targets[0];
    for (const el of targets) {
      if (el.getBoundingClientRect().top <= line) best = el;
    }
    if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 4) best = targets[targets.length - 1];
    if (!best || best === current) return;
    current = best;
    for (const a of links.values()) a.removeAttribute("aria-current");
    const a = links.get(best.id);
    a.setAttribute("aria-current", "location");
    // Mark the stage too, so the branch stays lit while a course is current.
    const branch = a.closest(".tree-branch");
    if (branch && branch.firstElementChild !== a) branch.firstElementChild.setAttribute("aria-current", "location");
    if (toc && !narrow.matches) {
      const r = a.getBoundingClientRect();
      const t = toc.getBoundingClientRect();
      if (r.top < t.top + 40 || r.bottom > t.bottom - 40) a.scrollIntoView({ block: "nearest" });
    }
  }
  if (targets.length) {
    let queued = false;
    window.addEventListener("scroll", () => {
      if (queued) return;
      queued = true;
      requestAnimationFrame(() => {
        queued = false;
        spy();
      });
    }, { passive: true });
    window.addEventListener("resize", spy, { passive: true });
    spy();
  }

  // ---------- theme buttons ----------

  function syncTheme() {
    const theme = window.ifkashTheme ? window.ifkashTheme.current() : document.documentElement.dataset.theme;
    for (const b of document.querySelectorAll("[data-theme-set]")) b.setAttribute("aria-pressed", String(b.dataset.themeSet === theme));
  }
  document.addEventListener("click", (e) => {
    const b = e.target.closest("[data-theme-set]");
    if (b && window.ifkashTheme && window.ifkashTheme.current() !== b.dataset.themeSet) window.ifkashTheme.toggle();
  });
  document.addEventListener("ifkash:themechange", syncTheme);
  syncTheme();

  // ---------- keyboard ----------

  const entries = [...document.querySelectorAll("[data-entry-link]")];

  function typing(el) {
    return el && (el.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(el.tagName));
  }

  document.addEventListener("keydown", (e) => {
    if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey || typing(document.activeElement)) return;
    if (document.querySelector("[data-dss-open]")) return; // the search palette is open
    if (e.key === "t") {
      if (window.ifkashTheme) window.ifkashTheme.toggle();
      return;
    }
    if ((e.key === "j" || e.key === "k") && entries.length) {
      e.preventDefault();
      let i = entries.indexOf(document.activeElement);
      if (i === -1) {
        // Start from the first entry below the top of the viewport.
        i = entries.findIndex((a) => a.closest(".entry").getBoundingClientRect().bottom > 80);
        i = e.key === "j" ? Math.max(i, 0) : Math.max(i - 1, 0);
      } else {
        i = e.key === "j" ? Math.min(i + 1, entries.length - 1) : Math.max(i - 1, 0);
      }
      const a = entries[i];
      a.focus({ preventScroll: true });
      const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      a.closest(".entry").scrollIntoView({ block: "center", behavior: reduce ? "auto" : "smooth" });
    }
  });
})();
