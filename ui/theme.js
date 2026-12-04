/*
 * Theme boot and toggle. Load it as a blocking <script> in <head>, before the
 * stylesheets, so the palette is set before first paint.
 *
 * Which theme applies, in order:
 *   1. The reader's stored choice ("light" or "dark"), if any.
 *   2. The course default, if the course is dark-first (see below).
 *   3. The system setting (prefers-color-scheme).
 * A click on any element with [data-theme-toggle] flips the theme and stores
 * the choice. Storage can be blocked (private windows, strict settings); the
 * toggle then still works for the visit.
 *
 * Options (all optional)
 *
 *   data-theme-key       on the <script> tag. Storage key. Default
 *                        "ifkash.theme". Use it when an app already stores its
 *                        theme, for example "ml.theme".
 *
 *   data-default-theme   on the <script> tag OR on <html>. "dark" makes the
 *                        course dark-first: with no stored choice the page is
 *                        dark and the system light setting is IGNORED. "light"
 *                        (or absent) is the normal light-first behaviour that
 *                        follows the system. The <html> attribute wins if both
 *                        are present. Example:
 *
 *                          <html lang="en" data-default-theme="dark">
 *                          <script src="/theme.js" data-theme-key="gpu.theme"></script>
 *
 * theme-color meta: after the theme is set, every <meta name="theme-color">
 * (with or without a media attribute) gets the computed --paper colour of the
 * active theme, so the browser chrome always matches the page. If the
 * stylesheet has not loaded yet the tag is left alone and is updated on
 * DOMContentLoaded and on window load. Keep a static theme-color in the HTML
 * as the first-paint fallback; for a dark-first course make it the dark paper.
 *
 * Events and API
 *
 *   document event "ifkash:themechange", detail { theme: "light" | "dark" },
 *   fires after every change (use it to re-theme Monaco, canvases, plots).
 *
 *   window.ifkashTheme = {
 *     current()        -> "light" | "dark"
 *     toggle()         flips and stores
 *     defaultTheme     "light" | "dark" (the course default)
 *     paper()          -> the current computed --paper string, or ""
 *   }
 */
(function () {
  var script = document.currentScript;
  var root = document.documentElement;
  var key = (script && script.getAttribute("data-theme-key")) || "ifkash.theme";
  var declared =
    root.getAttribute("data-default-theme") ||
    (script && script.getAttribute("data-default-theme")) ||
    "light";
  var defaultTheme = declared === "dark" ? "dark" : "light";
  var media = window.matchMedia("(prefers-color-scheme: dark)");
  var stored = null;
  var last = null;

  try {
    var value = localStorage.getItem(key);
    if (value === "light" || value === "dark") stored = value;
  } catch (e) {
    // Storage is unavailable. The course default or the system decides.
  }

  function current() {
    if (stored) return stored;
    if (defaultTheme === "dark") return "dark";
    return media.matches ? "dark" : "light";
  }

  function paper() {
    try {
      return getComputedStyle(root).getPropertyValue("--paper").trim();
    } catch (e) {
      return "";
    }
  }

  function syncMeta() {
    var color = paper();
    if (!color) return;
    var metas = document.querySelectorAll('meta[name="theme-color"]');
    for (var i = 0; i < metas.length; i++) metas[i].setAttribute("content", color);
  }

  function apply() {
    var theme = current();
    root.setAttribute("data-theme", theme);
    root.style.colorScheme = theme;
    syncMeta();
    var label = "Switch to " + (theme === "dark" ? "light" : "dark") + " theme";
    var toggles = document.querySelectorAll("[data-theme-toggle]");
    for (var i = 0; i < toggles.length; i++) {
      toggles[i].setAttribute("aria-label", label);
      toggles[i].setAttribute("title", label);
    }
    if (theme !== last) {
      last = theme;
      try {
        document.dispatchEvent(new CustomEvent("ifkash:themechange", { detail: { theme: theme } }));
      } catch (e) {
        // Old browsers without CustomEvent: nothing listens anyway.
      }
    }
  }

  function toggle() {
    stored = current() === "dark" ? "light" : "dark";
    try {
      localStorage.setItem(key, stored);
    } catch (e) {
      // Keep the choice for this visit only.
    }
    apply();
  }

  apply();
  if (media.addEventListener) {
    media.addEventListener("change", function () {
      if (stored === null && defaultTheme !== "dark") apply();
    });
  }
  document.addEventListener("DOMContentLoaded", apply);
  window.addEventListener("load", syncMeta);
  document.addEventListener("click", function (event) {
    var target = event.target;
    if (target && target.closest && target.closest("[data-theme-toggle]")) toggle();
  });

  window.ifkashTheme = { current: current, toggle: toggle, defaultTheme: defaultTheme, paper: paper };
})();
