/**
 * Monaco themes that match the code slab in components.css.
 *
 * The colours are NOT hard-coded. They are read from the page's CSS variables
 * (--code-*, --hl-*) at runtime, so one implementation serves every course
 * and follows the course's theme/course.css, light or dark. The NASA Manual
 * values in `defaultSlab` are only the fallback for a missing variable and
 * for non-browser environments.
 *
 * Usage:
 *
 *   import * as monaco from "monaco-editor/editor/editor.api";
 *   import { defineSlabThemes, watchSlabTheme } from "../ui/monaco-theme";
 *
 *   // When the editor mounts: read the variables and register both themes.
 *   const THEMES = defineSlabThemes(monaco.editor);
 *   // THEMES.light and THEMES.dark are the theme names to pass to Monaco.
 *
 *   // Once, so a theme switch re-reads the variables and re-applies the theme:
 *   const stop = watchSlabTheme(monaco.editor, THEMES);
 *
 * Both calls re-read the variables each time they run, so calling
 * defineSlabThemes() again (for example in an effect keyed on the page theme)
 * also works. Monaco repaints when a theme is redefined while it is active.
 */

/** The subset of monaco.editor that this module calls. */
export interface MonacoThemeHost {
  defineTheme(
    name: string,
    data: {
      base: "vs" | "vs-dark" | "hc-black" | "hc-light";
      inherit: boolean;
      rules: { token: string; foreground?: string; fontStyle?: string }[];
      colors: Record<string, string>;
    },
  ): void;
  setTheme?(name: string): void;
}

export interface Slab {
  background: string;
  activeLine: string;
  ink: string;
  line: string;
  muted: string;
  gutter: string;
  selection: string;
  cursor: string;
  keyword: string;
  string: string;
  number: string;
  comment: string;
  title: string;
  type: string;
  punct: string;
  error: string;
  ok: string;
  brackets: string[];
}

/** NASA Manual (kit default) fallbacks, light page. */
export const defaultSlab: Slab = {
  background: "#0f1a33",
  activeLine: "#141f3a",
  ink: "#eaf0fb",
  line: "#323c53",
  muted: "#93a4c6",
  gutter: "#93a4c6",
  selection: "#26416f",
  cursor: "#ff7a66",
  keyword: "#ff7a66",
  string: "#8fe0c0",
  number: "#ffcf66",
  comment: "#93a4c6",
  title: "#7fb0ff",
  type: "#c0a8ff",
  punct: "#cdd8ee",
  error: "#ff9d92",
  ok: "#8fe0c0",
  brackets: ["#ff7a66", "#7fb0ff", "#c0a8ff", "#ffcf66", "#8fe0c0", "#c0a8ff"],
};

/** Resolve any CSS colour (var(), color-mix(), oklab ...) to "#rrggbb". */
function resolveColor(expr: string, probe: HTMLElement, ctx: CanvasRenderingContext2D | null): string | null {
  if (!expr) return null;
  probe.style.color = "";
  probe.style.color = expr;
  const computed = getComputedStyle(probe).color;
  if (!computed || !ctx) return null;
  ctx.clearRect(0, 0, 1, 1);
  ctx.fillStyle = "#000";
  ctx.fillStyle = computed;
  ctx.fillRect(0, 0, 1, 1);
  const [r, g, b] = ctx.getImageData(0, 0, 1, 1).data;
  const hex = (n: number) => n.toString(16).padStart(2, "0");
  return `#${hex(r)}${hex(g)}${hex(b)}`;
}

/**
 * Reads --code-* and --hl-* from `el` (default <html>) and returns a Slab.
 * Missing or unparseable variables fall back to `defaultSlab`. Safe to call
 * on the server: it returns the defaults.
 */
export function readSlab(el: HTMLElement | undefined = typeof document === "undefined" ? undefined : document.documentElement): Slab {
  if (!el || typeof getComputedStyle === "undefined") return defaultSlab;
  const probe = document.createElement("span");
  probe.style.display = "none";
  el.appendChild(probe);
  let ctx: CanvasRenderingContext2D | null = null;
  try {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 1;
    ctx = canvas.getContext("2d", { willReadFrequently: true });
  } catch {
    ctx = null;
  }
  const cs = getComputedStyle(el);
  const get = (name: string, fallback: string) => {
    const raw = cs.getPropertyValue(name).trim();
    return resolveColor(raw ? `var(${name})` : "", probe, ctx) ?? fallback;
  };
  const d = defaultSlab;
  const slab: Slab = {
    background: get("--code-bg", d.background),
    activeLine: get("--code-active-line", d.activeLine),
    ink: get("--code-ink", d.ink),
    line: get("--code-line", d.line),
    muted: get("--code-muted", d.muted),
    gutter: get("--code-gutter", d.gutter),
    selection: get("--code-selection", d.selection),
    cursor: get("--hl-keyword", d.cursor),
    keyword: get("--hl-keyword", d.keyword),
    string: get("--hl-string", d.string),
    number: get("--hl-number", d.number),
    comment: get("--hl-comment", d.comment),
    title: get("--hl-title", d.title),
    type: get("--hl-type", d.type),
    punct: get("--hl-punct", d.punct),
    error: get("--code-error", d.error),
    ok: get("--code-ok", d.ok),
    brackets: [],
  };
  slab.brackets = [slab.keyword, slab.title, slab.type, slab.number, slab.string, get("--hl-attr", slab.type)];
  probe.remove();
  return slab;
}

const strip = (hex: string) => hex.replace("#", "");

function rules(s: Slab) {
  return [
    { token: "", foreground: strip(s.ink) },
    { token: "keyword", foreground: strip(s.keyword) },
    { token: "string", foreground: strip(s.string) },
    { token: "string.escape", foreground: strip(s.number) },
    { token: "comment", foreground: strip(s.comment), fontStyle: "italic" },
    { token: "number", foreground: strip(s.number) },
    { token: "type", foreground: strip(s.type) },
    { token: "type.identifier", foreground: strip(s.type) },
    { token: "delimiter", foreground: strip(s.punct) },
    { token: "identifier", foreground: strip(s.ink) },
    { token: "predefined", foreground: strip(s.title) },
  ];
}

function colors(s: Slab) {
  return {
    "editor.background": s.background,
    "editor.foreground": s.ink,
    "editorCursor.foreground": s.cursor,
    "editor.lineHighlightBackground": s.activeLine,
    "editor.lineHighlightBorder": "#00000000",
    "editor.selectionBackground": s.selection,
    "editor.inactiveSelectionBackground": `${s.selection}99`,
    "editor.selectionHighlightBackground": `${s.selection}80`,
    "editor.wordHighlightBackground": `${s.selection}66`,
    "editor.findMatchBackground": `${s.number}66`,
    "editor.findMatchHighlightBackground": `${s.number}33`,
    "editorLineNumber.foreground": s.gutter,
    "editorLineNumber.activeForeground": s.muted,
    "editorIndentGuide.background1": s.line,
    "editorIndentGuide.activeBackground1": s.gutter,
    "editorWhitespace.foreground": s.line,
    "editorBracketMatch.background": `${s.selection}80`,
    "editorBracketMatch.border": s.muted,
    "editorBracketHighlight.foreground1": s.brackets[0],
    "editorBracketHighlight.foreground2": s.brackets[1],
    "editorBracketHighlight.foreground3": s.brackets[2],
    "editorBracketHighlight.foreground4": s.brackets[3],
    "editorBracketHighlight.foreground5": s.brackets[4],
    "editorBracketHighlight.foreground6": s.brackets[5],
    "editorBracketHighlight.unexpectedBracket.foreground": s.error,
    "editorBracketPairGuide.background1": `${s.brackets[0]}55`,
    "editorBracketPairGuide.background2": `${s.brackets[1]}55`,
    "editorBracketPairGuide.background3": `${s.brackets[2]}55`,
    "editorBracketPairGuide.activeBackground1": s.brackets[0],
    "editorBracketPairGuide.activeBackground2": s.brackets[1],
    "editorBracketPairGuide.activeBackground3": s.brackets[2],
    "editorGutter.background": s.background,
    "editorWidget.background": s.activeLine,
    "editorWidget.border": s.line,
    "editorSuggestWidget.background": s.activeLine,
    "editorSuggestWidget.border": s.line,
    "editorSuggestWidget.selectedBackground": s.selection,
    "scrollbarSlider.background": `${s.gutter}55`,
    "scrollbarSlider.hoverBackground": `${s.gutter}88`,
    "scrollbarSlider.activeBackground": `${s.gutter}aa`,
  };
}

/**
 * Registers the two slab themes from the page's CSS variables and returns
 * their names. Call it when the editor mounts and again when the page theme
 * changes (or let watchSlabTheme do that).
 *
 * The slab tokens are theme-aware, so both names get the palette of the
 * CURRENT page theme; "slab-light" and "slab-dark" stay as two names so that
 * existing apps that pick a name per theme keep working.
 *
 * @param editor `monaco.editor`, or any object with a compatible defineTheme.
 * @param names Theme names to register. Defaults to "slab-light" and "slab-dark".
 * @param el Element to read the variables from. Defaults to <html>.
 */
export function defineSlabThemes(
  editor: MonacoThemeHost,
  names: { light: string; dark: string } = { light: "slab-light", dark: "slab-dark" },
  el?: HTMLElement,
) {
  const slab = el ? readSlab(el) : readSlab();
  for (const name of [names.light, names.dark]) {
    editor.defineTheme(name, { base: "vs-dark", inherit: true, rules: rules(slab), colors: colors(slab) });
  }
  return names;
}

/**
 * Re-reads the CSS variables and redefines the themes whenever the page theme
 * changes: the "ifkash:themechange" event from theme.js, or a change to the
 * data-theme / class attribute on <html>. If `editor.setTheme` exists, the
 * active theme is re-applied so open editors repaint. Returns a function that
 * stops watching.
 *
 * @param current Optional: the Monaco theme name to re-apply. Defaults to
 *   names.dark when <html data-theme="dark">, else names.light.
 */
export function watchSlabTheme(
  editor: MonacoThemeHost,
  names: { light: string; dark: string } = { light: "slab-light", dark: "slab-dark" },
  current?: () => string,
): () => void {
  if (typeof document === "undefined") return () => {};
  const refresh = () => {
    defineSlabThemes(editor, names);
    if (editor.setTheme) {
      const dark = document.documentElement.getAttribute("data-theme") === "dark";
      editor.setTheme(current ? current() : dark ? names.dark : names.light);
    }
  };
  document.addEventListener("ifkash:themechange", refresh);
  const observer = new MutationObserver(refresh);
  observer.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "class"] });
  return () => {
    document.removeEventListener("ifkash:themechange", refresh);
    observer.disconnect();
  };
}
