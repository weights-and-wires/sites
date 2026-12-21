package main

import (
	"fmt"
	"html/template"
	"strconv"
	"strings"
)

// The brand marks: a stack of paper sheets for the papers site and a flight
// of terraces for the courses site, both little isometric solids. In the page
// they take the theme's paints through CSS classes; the favicon is a separate
// file, so it carries its own fixed colours (the Daylight paints).

// brandBoxes returns the solids of a site's mark.
func brandBoxes(site string) []isoBox {
	if site == "courses" {
		var out []isoBox
		for i, p := range []string{"slate", "teal", "gold", "coral"} {
			out = append(out, isoBox{X: 0, Y: float64(3-i) * 0.875, Z: 0, W: 2, D: 0.875, H: 0.5 * float64(i+1), Paint: p})
		}
		return out
	}
	out := []isoBox{{X: 0.125, Y: 0.125, Z: 0, W: 1.5, D: 1.125, H: 2, Paint: "ink"}}
	for i := 0; i < 4; i++ {
		p := "blue"
		if i%2 == 1 {
			p = "blue2"
		}
		out = append(out, isoBox{X: 0, Y: 0, Z: float64(i) * 0.5, W: 1.75, D: 1.375, H: 0.375, Paint: p})
	}
	out = append(out, isoBox{X: 1.125, Y: 1.25, Z: 1.5, W: 0.375, D: 0.5, H: 0.375, Paint: "coral"})
	return out
}

// brandMark is the inline mark for the top bar.
func brandMark(site string) template.HTML {
	boxes := brandBoxes(site)
	e := newExtent()
	for _, b := range boxes {
		e.addBox(b)
	}
	var s strings.Builder
	fmt.Fprintf(&s, `<svg class="brand-mark" viewBox="%s %s %s %s" aria-hidden="true" focusable="false">`, num(e.x0-1), num(e.y0-1), num(e.x1-e.x0+2), num(e.y1-e.y0+2))
	for _, b := range isoSort(boxes) {
		s.WriteString(b.svg())
	}
	s.WriteString(`</svg>`)
	return template.HTML(s.String())
}

// Daylight paints, for the favicon.
var daylight = map[string]string{
	"slate": "#6d8794", "teal": "#2f8f83", "gold": "#eeb23c", "coral": "#e2603f",
	"ink": "#2b444c", "blue": "#2f4fa8", "blue2": "#6f8fdc",
}

const (
	daylightSun   = "#fff6de"
	daylightShade = "#1c3c56"
)

// mixHex returns a mixed with b, t of the way to b.
func mixHex(a, b string, t float64) string {
	ch := func(s string, i int) float64 {
		v, _ := strconv.ParseUint(s[1+2*i:3+2*i], 16, 8)
		return float64(v)
	}
	out := "#"
	for i := 0; i < 3; i++ {
		out += fmt.Sprintf("%02x", int(ch(a, i)*(1-t)+ch(b, i)*t+0.5))
	}
	return out
}

// faviconSVG is the standalone favicon for a site.
func faviconSVG(site string) []byte {
	boxes := isoSort(brandBoxes(site))
	e := newExtent()
	for _, b := range boxes {
		e.addBox(b)
	}
	// A square viewBox, centred on the mark.
	w, h := e.x1-e.x0, e.y1-e.y0
	side := max(w, h) + 4
	cx, cy := (e.x0+e.x1)/2, (e.y0+e.y1)/2
	var s strings.Builder
	fmt.Fprintf(&s, `<svg xmlns="http://www.w3.org/2000/svg" viewBox="%s %s %s %s">`, num(cx-side/2), num(cy-side/2), num(side), num(side))
	for _, b := range boxes {
		c := daylight[b.Paint]
		top, right, left := b.faces()
		top2, left2 := mixHex(c, daylightSun, 0.22), mixHex(c, daylightShade, 0.28)
		for _, f := range [][2]string{{top, top2}, {right, c}, {left, left2}} {
			fmt.Fprintf(&s, `<path d="%s" fill="%s" stroke="%s" stroke-width=".5" stroke-linejoin="round"/>`, f[0], f[1], f[1])
		}
	}
	s.WriteString(`</svg>`)
	return []byte(s.String())
}
