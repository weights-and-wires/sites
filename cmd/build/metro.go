package main

import (
	"fmt"
	"html"
	"html/template"
	"strings"
)

// The hub roadmap is one SVG transit map, generated here from courses.yaml.
// Each stage is a line (colour --series-1..4). Each course is a station with
// its name and lesson count, linking to the course. Every segment is
// horizontal or a 45 degree elbow.
//
// Layout: lines are packed into rows, two to a row at most. The second line of
// a row leaves the end of the first one by a 45 degree elbow and runs one
// track lower, so a short line (a stage with one course) shares a row with its
// neighbour instead of spending a row of its own. Labels always sit above their
// stations: the lower line starts where the upper one has ended, so nothing
// collides. A key (line names and the progress ring) fills any free space at the
// right of the first row, or goes under the map when it doesn't fit.

const (
	mapWidth   = 1200.0
	mapPadX    = 60.0  // left edge of the first line
	mapRight   = 70.0  // right padding after the last station
	stGap      = 150.0 // between stations of one line
	badgeToSt  = 78.0  // line badge centre to the first station
	elbow      = 50.0  // dx and dy of the 45 degree connector
	trackDrop  = elbow // the lower track sits one elbow below the upper one
	lineWeight = 10.0
	labelChars = 17 // wrap station names at this many characters
	lineH      = 17.0
	countH     = 17.0
	stationR   = 12.0
	labelLift  = 30.0 // station centre to the bottom of its label
)

// seg is one straight piece of a line, kept so a test can check the angles.
type seg struct{ X1, Y1, X2, Y2 float64 }

type mapStation struct {
	Course CourseView
	X, Y   float64
}

type mapLine struct {
	Stage    StageView
	Index    int // 0-based line number, picks the --series-N colour
	Row      int
	Track    int // 0 upper, 1 lower
	BadgeX   float64
	Y        float64
	StartX   float64 // where the path starts (an elbow joins here for Track 1)
	EndX     float64
	Stations []mapStation
	Segs     []seg
}

// metroLayout places lines and stations. It returns the lines, the bottom of
// each row, and the map height.
func metroLayout(stages []StageView) ([]mapLine, []float64, float64) {
	var lines []mapLine
	var used []int        // lines in each row
	var lastEnd []float64 // right end of the last line placed in each row
	// Phase 1: rows, tracks and X positions.
	for _, st := range stages {
		if len(st.Courses) == 0 {
			continue
		}
		span := badgeToSt + float64(len(st.Courses)-1)*stGap + 32
		l := mapLine{Stage: st, Index: st.Line - 1}
		if n := len(used); n > 0 && used[n-1] == 1 && lastEnd[n-1]+elbow+span+mapRight <= mapWidth {
			l.Row, l.Track = n-1, 1
			l.StartX = lastEnd[n-1]
			l.BadgeX = l.StartX + elbow + 26
			used[n-1] = 2
		} else {
			l.Row = len(used)
			l.StartX, l.BadgeX = mapPadX, mapPadX+14
			used = append(used, 1)
			lastEnd = append(lastEnd, 0)
		}
		for i, c := range st.Courses {
			l.Stations = append(l.Stations, mapStation{Course: c, X: l.BadgeX + badgeToSt + float64(i)*stGap})
		}
		l.EndX = l.Stations[len(l.Stations)-1].X + 32
		lastEnd[l.Row] = l.EndX
		lines = append(lines, l)
	}
	// Phase 2: Y. Each row is a label zone, the upper track, and (when two
	// lines share the row) the lower track one elbow below.
	rowUpper := make([]float64, len(used))
	rowBottom := make([]float64, len(used))
	cursor := 0.0
	for r := range used {
		rowUpper[r] = cursor + labelZone(lines, r)
		rowBottom[r] = rowUpper[r] + 22
		if used[r] == 2 {
			rowBottom[r] += trackDrop
		}
		cursor = rowBottom[r] + 24
	}
	for i := range lines {
		l := &lines[i]
		base := rowUpper[l.Row]
		l.Y = base
		if l.Track == 1 {
			l.Y = base + trackDrop
			l.Segs = []seg{{l.StartX, base, l.StartX + elbow, l.Y}, {l.StartX + elbow, l.Y, l.EndX, l.Y}}
		} else {
			l.Segs = []seg{{l.StartX, l.Y, l.EndX, l.Y}}
		}
		for j := range l.Stations {
			l.Stations[j].Y = l.Y
		}
	}
	return lines, rowBottom, rowBottom[len(rowBottom)-1]
}

// labelZone is the height a row needs above its upper track for the tallest label.
func labelZone(lines []mapLine, row int) float64 {
	maxLines := 1
	for _, l := range lines {
		if l.Row != row {
			continue
		}
		for _, s := range l.Stations {
			if n := len(wrapName(s.Course.Name)); n > maxLines {
				maxLines = n
			}
		}
	}
	return labelLift + float64(maxLines)*lineH + countH + 8
}

// wrapName breaks a name into lines of at most labelChars characters.
func wrapName(name string) []string {
	var out []string
	cur := ""
	for _, w := range strings.Fields(name) {
		switch {
		case cur == "":
			cur = w
		case len(cur)+1+len(w) <= labelChars:
			cur += " " + w
		default:
			out = append(out, cur)
			cur = w
		}
	}
	if cur != "" {
		out = append(out, cur)
	}
	return out
}

func unitCount(c CourseView) string {
	if c.Count == 0 {
		return ""
	}
	unit := c.Unit
	if unit == "" {
		unit = "lessons"
	}
	if c.Count == 1 {
		unit = strings.TrimSuffix(unit, "s")
	}
	return fmt.Sprintf("%d %s", c.Count, unit)
}

func f(v float64) string { return fmt.Sprintf("%.1f", v) }

// metroMap renders the SVG for the hub roadmap.
func metroMap(stages []StageView) template.HTML {
	lines, rowBottom, h := metroLayout(stages)
	if len(lines) == 0 {
		return ""
	}
	// Key placement: right of the first row if it fits, else under the map.
	keyW, keyRowH := 400.0, 31.0
	keyH := float64(len(lines))*keyRowH + 30
	keyX, keyY := 0.0, 0.0
	firstRowEnd := 0.0
	for _, l := range lines {
		if l.Row == 0 && l.EndX > firstRowEnd {
			firstRowEnd = l.EndX
		}
	}
	if firstRowEnd+60+keyW <= mapWidth-mapRight+20 && keyH <= rowBottom[0] {
		keyX, keyY = mapWidth-mapRight-keyW+20, 0
	} else {
		keyX, keyY = mapPadX, h+30
		h = keyY + keyH
	}

	var b strings.Builder
	fmt.Fprintf(&b, `<svg class="metro-svg" viewBox="0 0 %s %s" role="group" aria-label="Course map: %d lines, one per stage, and %d stations, one per course" focusable="false">`, f(mapWidth), f(h+20), len(lines), countStations(lines))

	// Lines first, so stations sit on top.
	for _, l := range lines {
		for _, s := range l.Segs {
			fmt.Fprintf(&b, `<path class="metro-line line-%d" d="M%s %sL%s %s"/>`, l.Index+1, f(s.X1), f(s.Y1), f(s.X2), f(s.Y2))
		}
	}
	for _, l := range lines {
		fmt.Fprintf(&b, `<g class="metro-badge line-%d" aria-hidden="true"><circle cx="%s" cy="%s" r="15"/><text x="%s" y="%s">%s</text></g>`, l.Index+1, f(l.BadgeX), f(l.Y), f(l.BadgeX), f(l.Y+5), html.EscapeString(l.Stage.Number))
	}
	for _, l := range lines {
		for _, s := range l.Stations {
			c := s.Course
			lbl := wrapName(c.Name)
			count := unitCount(c)
			aria := c.Name
			if count != "" {
				aria += ", " + count
			}
			prog := ""
			if c.ProgressURL() != "" {
				prog = " has-progress"
			}
			fmt.Fprintf(&b, `<a class="station line-%d%s" href="%s" data-station="%s" aria-label="%s" transform="translate(%s %s)">`, l.Index+1, prog, html.EscapeString(c.URL), html.EscapeString(c.ID), html.EscapeString(aria), f(s.X), f(s.Y))
			// Hit area covers the label and the dot, so the whole station is a target.
			top := -(labelLift + float64(len(lbl))*lineH + countH + 8)
			fmt.Fprintf(&b, `<rect class="st-hit" x="%s" y="%s" width="%s" height="%s"/>`, f(-stGap/2+4), f(top), f(stGap-8), f(-top+stationR+10))
			b.WriteString(`<circle class="st-halo" r="14"/>`)
			fmt.Fprintf(&b, `<circle class="st-dot" r="%s"/>`, f(stationR))
			if prog != "" {
				b.WriteString(`<circle class="st-track" r="7.5" pathLength="100"/><circle class="st-ring" r="7.5" pathLength="100" stroke-dasharray="0 100" transform="rotate(-90)" data-ring/>`)
			}
			// Name lines then the count, stacked upward from the station.
			ty := -(labelLift + countH) - float64(len(lbl)-1)*lineH
			b.WriteString(`<text class="st-name" text-anchor="middle">`)
			for i, ln := range lbl {
				fmt.Fprintf(&b, `<tspan x="0" y="%s">%s</tspan>`, f(ty+float64(i)*lineH), html.EscapeString(ln))
			}
			b.WriteString(`</text>`)
			if count != "" {
				fmt.Fprintf(&b, `<text class="st-count" text-anchor="middle" x="0" y="%s">%s</text>`, f(-labelLift), html.EscapeString(count))
			}
			b.WriteString(`</a>`)
		}
	}

	// Key.
	fmt.Fprintf(&b, `<g class="metro-key" transform="translate(%s %s)">`, f(keyX), f(keyY))
	for i, l := range lines {
		yy := float64(i) * keyRowH
		fmt.Fprintf(&b, `<path class="metro-line line-%d" d="M0 %sL34 %s"/>`, l.Index+1, f(yy+8), f(yy+8))
		fmt.Fprintf(&b, `<text class="key-name" x="48" y="%s">%s %s</text>`, f(yy+11), html.EscapeString(l.Stage.Number), html.EscapeString(l.Stage.Label))
		if l.Stage.Note != "" {
			fmt.Fprintf(&b, `<text class="key-note" x="48" y="%s">%s</text>`, f(yy+26), html.EscapeString(l.Stage.Note))
		}
	}
	ky := float64(len(lines))*keyRowH + 8
	fmt.Fprintf(&b, `<g transform="translate(17 %s)"><circle class="st-dot" r="%s"/><circle class="st-track" r="7.5" pathLength="100"/><circle class="st-ring" r="7.5" pathLength="100" stroke-dasharray="60 100" transform="rotate(-90)"/></g>`, f(ky), f(stationR))
	fmt.Fprintf(&b, `<text class="key-note" x="48" y="%s">The ring fills as you finish lessons. Sign in to see it.</text>`, f(ky+4))
	b.WriteString(`</g></svg>`)
	return template.HTML(b.String())
}

func countStations(lines []mapLine) int {
	n := 0
	for _, l := range lines {
		n += len(l.Stations)
	}
	return n
}
