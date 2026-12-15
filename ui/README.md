# Course design system

This directory is the single source of truth for the look of every ifkash.dev
course site: papers.dotslasha.in, courses.dotslasha.in, and the five course apps
(ml, rl, speech, learn-gpu, and learn-inference). Since the 2026-12 redesign
it is a structure-and-defaults kit: components, type rules and the NASA Manual
default palette (white sheet, NASA blue, worm-red accent). Every course's own
look is a separate file that loads after the kit. See "Kit and course
identity" below.

## Kit and course identity

The kit is structure and defaults. A course's identity (palette, fonts, radius,
kicker style, heading weight) is one file in the course repo,
`frontend/src/theme/course.css`, which is a copy of
`redesign/tokens/<course>.css`. It lives outside `src/ui/`, so `sync-ui.sh`
never overwrites it. Import it LAST:

```css
@import "./ui/tokens.css";
@import "./ui/type.css";
@import "./ui/components.css";
@import "./ui/shell.css";      /* if the app still uses parts of it */
@import "./theme/course.css";  /* this course's palette, fonts, radius */
```

Static sites (arm64, tpu, learn-rocm, rl-stats) put the same file next to their
stylesheet and load it last. The course file is generated; edit its inputs, not
the file.

A course file may set any of these, and the kit has a fallback for each:

| Variable | Used by | Kit fallback |
|---|---|---|
| `--sans`, `--serif`, `--mono` | body, headings, code | system stacks in `type.css` |
| `--font-body`, `--font-display`, `--font-mono`, `--font-label` | the course file points `--sans`, `--serif`, `--mono` at these; `--font-label` styles kickers | n/a (label falls back to `--sans`) |
| `--prose-size`, `--measure` | `.prose` size and width | 16px, 740px |
| `--prose-leading` | `.prose` line height | `--prose-line` (1.8) |
| `--h1-size` | `.prose h1` | `clamp(35px, 3.6vw, 51px)` |
| `--heading-weight`, `--heading-tracking` | headings | 500, -0.035em |
| `--radius`, `--radius-sm` | every card, button, code block, input, search dialog (`--radius`); small chips, `kbd`, toolbar buttons, progress tracks (`--radius-sm`). Chips are `--radius` times 100, so 0 is square and 10px is a pill | per-component values |

### Kicker style

`.kicker` is mono uppercase by default. Add one class to `<html>` or `<body>`
to change every `.kicker` on the page:

| Class | Look |
|---|---|
| `kicker-prompt` | mono, muted, prefixed with `$ ` in the accent |
| `kicker-tag` | tinted pill, `--accent-soft` background and `--accent-ink` text |
| `kicker-smallcaps` | all small caps, letter-spaced, muted |
| `kicker-rule` | bold ink text with a 3px `--accent` bar above |
| `kicker-mono` | the default uppercase mono, spelled out |

Example: `<body class="kicker-rule">`.

### Dark-first courses

`theme.js` is light-first by default (follows the OS until the reader picks).
A dark-first course ignores the OS light setting: with no stored choice it is
dark. Opt in with `data-default-theme="dark"` on `<html>` (preferred) or on the
`<script>` tag:

```html
<html lang="en" data-default-theme="dark">
<head>
  <meta name="theme-color" content="#0a1226">  <!-- the dark --paper: first-paint fallback -->
  <script src="/theme.js" data-theme-key="gpu.theme"></script>
```

- Resolution order: stored `"light"`/`"dark"` choice, then the course default,
  then (light-first only) the OS setting. A dark-first course also ignores OS
  changes while there is no stored choice.
- `data-theme-key` is the storage key, default `ifkash.theme`.
- After every change `theme.js` writes the computed `--paper` into every
  `<meta name="theme-color">`, with or without a `media` attribute. Keep a
  static value in the HTML only as the first-paint fallback.
- It dispatches `document` event `ifkash:themechange` with
  `detail.theme`, and exposes `window.ifkashTheme.current()`, `.toggle()`,
  `.defaultTheme` and `.paper()`.
- Apps with their own theme hook (a React `useTheme`) must apply the same
  rule: no stored choice means the course default. Their `data-theme`
  attribute still drives `tokens.css`, so set it before first paint.

### Monaco

`monaco-theme.ts` reads `--code-*` and `--hl-*` from the page at runtime, so
the editor follows the course file with no hex of its own:

```ts
import { defineSlabThemes, watchSlabTheme } from "../ui/monaco-theme";
const THEMES = defineSlabThemes(monaco.editor);       // on mount: read vars, register
const stop = watchSlabTheme(monaco.editor, THEMES);   // re-read on theme change
```

`readSlab()` returns the resolved palette if an app builds its own theme (for
example the "paper" theme in `lib/editorPrefs.ts`). Call `defineSlabThemes`
again after a theme change if you do not use `watchSlabTheme`.

## Files

- `tokens.css`: the default (NASA Manual) palette for light and dark themes,
  plot series, code-slab and syntax colours, `--radius`, and compatibility
  aliases for the two course-app families.
- `type.css`: system font stacks, 16px reading prose with a 740px measure,
  serif headings, the `.kicker` label with its five variants, and `.meta`.
- `components.css`: buttons, chips, the hero, module cards, lesson anatomy,
  callouts, code blocks, sidebar rows, progress tracks, lesson navigation, the
  table of contents, and the `/` search dialog.
- `theme.js`: a blocking theme boot script and a toggle that stores the choice. Supports dark-first courses.
- `monaco-theme.ts`: Monaco editor themes built from the page's CSS variables.
- `SHELL.md`: which shell files stay shared and which are per course.

## Tokens

The palette keeps arm64's original names. Components read only these variables, so dark
mode is one re-declaration of the same names.

| Token | Role |
|---|---|
| `--paper`, `--surface`, `--surface-muted` | Page, raised panel, and sunken surfaces |
| `--ink`, `--muted` | Body text and secondary text |
| `--forest`, `--forest-soft` | Links, active states, progress, and their tint. The name is historical (it was green): in the default palette it is NASA blue |
| `--accent`, `--accent-ink`, `--accent-soft` | Callout bar, kicker text, and warm tint |
| `--line`, `--strong-line` | Hairline borders |
| `--error`, `--error-soft` | Failed checks and warnings |
| `--code-*`, `--hl-*` | The code slab and its syntax colours, dark in both themes |
| `--code-ok`, `--code-error` | Pass and fail text on the slab  |
| `--slab-ok`, `--slab-bad` | Compatibility names for `--code-ok` and `--code-error`. Apps can delete their own definitions |
| `--hl-c` | The third maths colour. It is `--series-2` in both themes. Don't redefine it |
| `--series-1` to `--series-6`, `--demo` | Plot and figure colours |

With no `data-theme` attribute on `<html>`, the page follows the system
setting. `data-theme="light"` or `data-theme="dark"` pins a theme.

The aliases block maps the course apps' own names onto the palette. Family A
(ml, rl, and speech) uses `--canvas`, `--chrome`, `--sunk`, `--raise`, `--rule`,
`--ink-2` to `--ink-4`, `--good`, and `--bad`. Family B (learn-gpu and
learn-inference) uses `--well`, `--card`, `--tint`, `--fg` to `--fg-faint`,
`--ok`, and `--syn-*`. Neither family's `--accent` is aliased, because both apps
use it for interactive colour. Map the app's Tailwind accent colour to
`--forest` in its `index.css`.

## Light code slab for print

The code slab is dark in both themes. To draw it as a light panel with
matching syntax colours, add `class="code-light"` or `data-code="light"` to
any container, such as the `.book` root. Under `@media print` the kit applies
the same palette to the whole page, so a print stylesheet needs no `--code-*`
or `--hl-*` overrides of its own. The panel stays light even when the page
theme is dark.

## Table of contents label

The "On this page" label is `.toc-label`. It was `.toc-title` in earlier
versions. Apps use `.toc-title` for their own purposes, so the kit no longer
defines it. Rename any use of the kit's label when you sync.

## Layers

`type.css` and `components.css` put their rules in the `base` and
`components` cascade layers. In a Tailwind 4 app, a utility class on the same
element still wins. On a plain page, declare the layer order first:

```css
@layer base, components;
```

## Sync the design system into a course repo

The course apps vendor a copy of this directory. To change the design, edit the
files here, then copy them into each course repo:

1. In a worktree of the course repo, run the sync script from this repo:

   ```bash
   SITES_DIR/scripts/sync-ui.sh COURSE_DIR
   ```

   Replace the following:

   - `SITES_DIR`: your checkout of `weights-and-wires/sites`.
   - `COURSE_DIR`: the course repo worktree.

   The script writes the files to `frontend/src/ui/` with a "generated, do not
   edit" header and prints a diff stat.

1. Run `npm run build` in the course repo's `frontend/` directory, and then
   open a pull request.

Don't edit the copies in `frontend/src/ui/`. The next sync overwrites them.
