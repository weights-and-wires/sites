package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// The CSP is font-src 'self', so every face is self-hosted: Bricolage
// Grotesque for display, Inter for body text, Newsreader italic for accents,
// and JetBrains Mono for code. The woff2 files come from the
// @fontsource-variable packages (npm ci), get a
// content hash in their name like every other asset, and are served from
// /assets/fonts/. The @font-face rules go at the top of the site stylesheet.

const (
	unicodeLatin    = "U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+0304,U+0308,U+0329,U+2000-206F,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD"
	unicodeLatinExt = "U+0100-02BA,U+02BD-02C5,U+02C7-02CC,U+02CE-02D7,U+02DD-02FF,U+0304,U+0308,U+0329,U+1D00-1DBF,U+1E00-1E9F,U+1EF2-1EFF,U+2020,U+20A0-20AB,U+20AD-20C0,U+2113,U+2C60-2C7F,U+A720-A7FF"
)

var fontFaces = []struct {
	family, pkg, file, style, weights, ranges string
	body                                      bool
}{
	{"Inter", "inter", "inter-latin-wght-normal", "normal", "100 900", unicodeLatin, true},
	{"Inter", "inter", "inter-latin-ext-wght-normal", "normal", "100 900", unicodeLatinExt, false},
	{"Inter", "inter", "inter-latin-wght-italic", "italic", "100 900", unicodeLatin, false},
	{"Bricolage Grotesque", "bricolage-grotesque", "bricolage-grotesque-latin-opsz-normal", "normal", "200 800", unicodeLatin, false},
	{"Bricolage Grotesque", "bricolage-grotesque", "bricolage-grotesque-latin-ext-opsz-normal", "normal", "200 800", unicodeLatinExt, false},
	{"Newsreader", "newsreader", "newsreader-latin-opsz-italic", "italic", "200 800", unicodeLatin, false},
	{"JetBrains Mono", "jetbrains-mono", "jetbrains-mono-latin-wght-normal", "normal", "100 800", unicodeLatin, false},
	{"JetBrains Mono", "jetbrains-mono", "jetbrains-mono-latin-ext-wght-normal", "normal", "100 800", unicodeLatinExt, false},
	{"JetBrains Mono", "jetbrains-mono", "jetbrains-mono-latin-wght-italic", "italic", "100 800", unicodeLatin, false},
}

// fonts returns the @font-face CSS, the hashed files to write (keyed by their
// path under assets/), and the hashed path of the body face for the preload.
func (b *builder) fonts() (css string, files map[string][]byte, body string, err error) {
	files = map[string][]byte{}
	var out strings.Builder
	for _, ff := range fontFaces {
		src := filepath.Join(b.root, "node_modules/@fontsource-variable", ff.pkg, "files", ff.file+".woff2")
		data, err := os.ReadFile(src)
		if err != nil {
			return "", nil, "", fmt.Errorf("font %s (run npm ci): %w", ff.file, err)
		}
		name := "fonts/" + hashed(ff.file, ".woff2", data)
		files[name] = data
		if ff.body {
			body = name
		}
		fmt.Fprintf(&out, "@font-face{font-family:%q;font-style:%s;font-weight:%s;font-display:swap;src:url(/assets/%s) format(\"woff2\");unicode-range:%s}\n", ff.family, ff.style, ff.weights, name, ff.ranges)
	}
	return out.String(), files, body, nil
}
