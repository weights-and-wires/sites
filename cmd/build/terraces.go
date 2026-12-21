package main

import (
	"fmt"
	"html/template"
	"strings"
)

// The hub roadmap is a picture of four terraces climbing from a silicon slab
// to the highest terrace, one terrace per stage in courses.yaml. Each course
// is a tower standing on its stage's terrace. A tower's height is its lesson
// count (a band every ten lessons), it carries the course mark on its front
// face, and it links to the course. The learning order is a trail along the
// front of each terrace and a stair up to the next one. The trail zigzags,
// like a switchback path: left to right on the first terrace, right to left
// on the second, and so on, and every tower's label starts with its number in
// the order. The picture is generated at build time from the same data as the
// course list, with the shared projection (iso.go).

const (
	terrPitch = 3.5 // between towers along a terrace
	terrSlots = 4   // towers a terrace has room for
	terrEnd   = 1.5 // margin at each end, for the stair
	terrLen   = terrEnd*2 + terrSlots*terrPitch
	terrDepth = 4.75 // back to front; towers at the back, labels and trail in front
	terrRise  = 1.0  // each terrace is this much higher than the one before
	terrBase  = 1.0  // height of the first terrace
	towerSize = 1.5
	towerBack = 0.5 // from the back edge of the terrace to a tower
	stairRun  = 1.25
	stairStep = 5 // steps in a stair
	trailW    = 0.5
)

// stagePaints colour the towers of each stage in order; the terraces are
// stone, and the first one is the chip.
var (
	stagePaints   = []string{"slate", "teal", "gold", "coral"}
	terracePaints = []string{"chip", "stone", "stone2", "stone3"}
)

// towerHeight is proportional to the lesson count, plus a floor so a short
// course is still a block you can see.
func towerHeight(lessons int) float64 {
	return float64(int((0.4+float64(lessons)*0.04)*8+0.5)) / 8
}

// terrace is one stage laid out in the model.
type terrace struct {
	Stage     StageView
	Index     int
	Y0, Top   float64
	Dir       float64 // +1: the trail runs toward +x, -1: toward -x
	Towers    []tower
	EntryX    float64 // centre of the stair that arrives here, or the start
	ExitX     float64 // centre of the stair that leaves
	LaneY     float64 // centre line of the trail
	HasStair  bool
	ExitStair bool
}

type tower struct {
	Course CourseView
	Box    isoBox
}

// layoutTerraces places stages and courses. Stages with no courses are skipped.
func layoutTerraces(stages []StageView) []terrace {
	var out []terrace
	for _, st := range stages {
		if len(st.Courses) == 0 {
			continue
		}
		i := len(out)
		t := terrace{Stage: st, Index: i, Y0: -float64(i) * terrDepth, Top: terrBase + float64(i)*terrRise, Dir: 1}
		if i%2 == 1 {
			t.Dir = -1
		}
		t.LaneY = t.Y0 + terrDepth - 0.5
		left, right := terrEnd/2+0.25, terrLen-terrEnd/2-0.25
		if t.Dir > 0 {
			t.EntryX, t.ExitX = left, right
		} else {
			t.EntryX, t.ExitX = right, left
		}
		for s, c := range st.Courses {
			if s >= terrSlots {
				break
			}
			cx := terrEnd + (float64(s)+0.5)*terrPitch
			if t.Dir < 0 {
				cx = terrLen - cx
			}
			h := towerHeight(c.Count)
			t.Towers = append(t.Towers, tower{Course: c, Box: isoBox{
				X: cx - towerSize/2, Y: t.Y0 + towerBack, Z: t.Top, W: towerSize, D: towerSize, H: h,
				Paint: stagePaints[min(st.Line-1, len(stagePaints)-1)], Class: "tower",
				Decals: towerDecals(c, cx, t.Y0+towerBack, t.Top, h),
			}})
		}
		out = append(out, t)
	}
	for i := range out {
		out[i].ExitStair = i < len(out)-1
		out[i].HasStair = i > 0
	}
	return out
}

// towerDecals paints the storey bands and the mark plaque on a tower.
func towerDecals(c CourseView, cx, y, z, h float64) []isoDecal {
	var ds []isoDecal
	// One band for every ten lessons, on both faces.
	for k := 1; k <= c.Count/10; k++ {
		v := z + 0.4 + float64(k)*0.4
		if v > z+h-0.05 {
			break
		}
		ds = append(ds,
			isoDecal{Face: 'x', U0: y, U1: y + towerSize, V0: v - 0.03125, V1: v + 0.03125, Class: "band"},
			isoDecal{Face: 'y', U0: cx - towerSize/2, U1: cx + towerSize/2, V0: v - 0.03125, V1: v + 0.03125, Class: "band"},
		)
	}
	// The plaque the mark is painted on, on the right-hand face.
	ds = append(ds, isoDecal{Face: 'x', U0: y + 0.1875, U1: y + towerSize - 0.1875, V0: z + 0.0625 + min(0.125, h/8), V1: z + 0.0625 + min(0.125, h/8) + 0.4375, Class: "plaque"})
	return ds
}

// terraceBox is the slab for one stage with its trail painted on top.
func terraceBox(t terrace) isoBox {
	b := isoBox{X: 0, Y: t.Y0, Z: 0, W: terrLen, D: terrDepth, H: t.Top, Paint: terracePaints[min(t.Index, len(terracePaints)-1)], Class: "terrace"}
	// Strata on the two visible faces.
	for _, v := range []float64{t.Top - 0.375, t.Top - 0.6875} {
		if v < 0.0625 {
			continue
		}
		b.Decals = append(b.Decals,
			isoDecal{Face: 'y', U0: 0, U1: terrLen, V0: v, V1: v + 0.0625, Class: "strata"},
			isoDecal{Face: 'x', U0: t.Y0, U1: t.Y0 + terrDepth, V0: v, V1: v + 0.0625, Class: "strata"})
	}
	// The trail: along the front, then back along the exit end to the stair.
	x0, x1 := t.EntryX, t.ExitX
	if x0 > x1 {
		x0, x1 = x1, x0
	}
	front := t.LaneY
	b.Decals = append(b.Decals, isoDecal{Face: 't', U0: x0 - trailW/2, U1: x1 + trailW/2, V0: front - trailW/2, V1: front + trailW/2, Class: "trail"})
	if t.ExitStair {
		b.Decals = append(b.Decals, isoDecal{Face: 't', U0: t.ExitX - trailW/2, U1: t.ExitX + trailW/2, V0: t.Y0 + stairRun, V1: front, Class: "trail"})
	}
	return b
}

// stairBoxes is the stair that leaves terrace t for the next one, against the
// back edge of t, at the end the trail reaches.
func stairBoxes(t terrace) []isoBox {
	var out []isoBox
	rise := terrRise / stairStep
	for k := 0; k < stairStep; k++ {
		out = append(out, isoBox{
			X: t.ExitX - 0.5, Y: t.Y0 + stairRun - float64(k+1)*(stairRun/stairStep), Z: t.Top,
			W: 1.0, D: stairRun / stairStep, H: float64(k+1) * rise, Paint: "trail", Class: "stair",
		})
	}
	return out
}

// pinBoxes are the chip's pins along its two visible edges.
func pinBoxes(t terrace) []isoBox {
	var out []isoBox
	for x := 0.625; x < terrLen-0.5; x += 0.75 {
		out = append(out, isoBox{X: x, Y: t.Y0 + terrDepth, Z: 0.25, W: 0.3125, D: 0.1875, H: 0.25, Paint: "pin"})
	}
	for y := t.Y0 + 0.625; y < t.Y0+terrDepth-0.4; y += 0.75 {
		out = append(out, isoBox{X: terrLen, Y: y, Z: 0.25, W: 0.1875, D: 0.3125, H: 0.25, Paint: "pin"})
	}
	return out
}

type terraceUnit struct {
	box    isoBox
	render func() string
}

// terraceScene draws the roadmap. With full set it is the labelled, linked
// roadmap; without, a decorative copy for narrow screens.
func terraceScene(stages []StageView, full bool) template.HTML {
	ts := layoutTerraces(stages)
	if len(ts) == 0 {
		return ""
	}
	var units []terraceUnit
	plain := func(b isoBox) { units = append(units, terraceUnit{b, b.svg}) }
	e := newExtent()
	var labels strings.Builder

	for _, t := range ts {
		plain(terraceBox(t))
		if t.ExitStair {
			for _, b := range stairBoxes(t) {
				plain(b)
			}
		}
		if t.Index == 0 {
			for _, b := range pinBoxes(t) {
				plain(b)
			}
		}
		for _, tw := range t.Towers {
			tw := tw
			t := t
			units = append(units, terraceUnit{tw.Box, func() string { return towerSVG(t, tw, full) }})
		}
		if t.Index == len(ts)-1 {
			// A flag where the trail ends.
			last := t.Towers[len(t.Towers)-1].Box
			fx := last.X + towerSize/2 + t.Dir*(towerSize/2+0.75)
			plain(isoBox{X: fx - 0.0625, Y: t.LaneY - 0.0625, Z: t.Top, W: 0.125, D: 0.125, H: 1.5, Paint: "ink"})
			plain(isoBox{X: fx + 0.0625, Y: t.LaneY - 0.0625, Z: t.Top + 1.0, W: 0.5, D: 0.0625, H: 0.4375, Paint: "coral", Class: "flag"})
		}
	}
	// Rubble at the foot of the first terrace: this is the quarry.
	for _, r := range [][4]float64{{2.0, 0.6, 0.5, 0.375}, {2.7, 0.3, 0.375, 0.25}, {5.5, 0.5, 0.625, 0.5}} {
		plain(isoBox{X: r[0], Y: ts[0].Y0 + terrDepth + 0.75 + r[1], Z: 0, W: r[2], D: r[2], H: r[3], Paint: "rubble"})
	}

	boxes := make([]isoBox, len(units))
	for i, u := range units {
		boxes[i] = u.box
		boxes[i].Ref = i
	}
	for _, b := range boxes {
		e.addBox(b)
	}
	var body strings.Builder
	for _, b := range isoSort(boxes) {
		body.WriteString(units[b.Ref].render())
	}
	if full {
		for _, t := range ts {
			s, ext := stageLabel(t)
			labels.WriteString(s)
			e.add(isoPt{ext.x0, ext.y0})
			e.add(isoPt{ext.x1, ext.y1})
		}
	}
	pad := 8.0
	vb := fmt.Sprintf("%s %s %s %s", num(e.x0-pad), num(e.y0-pad), num(e.x1-e.x0+2*pad), num(e.y1-e.y0+2*pad))
	if !full {
		return template.HTML(fmt.Sprintf(`<svg class="terraces terraces-mini" viewBox="%s" aria-hidden="true" focusable="false">%s</svg>`, vb, body.String()))
	}
	n := 0
	for _, t := range ts {
		n += len(t.Towers)
	}
	return template.HTML(fmt.Sprintf(`<svg class="terraces" viewBox="%s" role="group" aria-label="Course roadmap: %d terraces, one per stage, and %d towers, one per course" focusable="false">%s<g class="stage-labels">%s</g></svg>`,
		vb, len(ts), n, body.String(), labels.String()))
}

// towerSVG draws one tower. In the full picture it is a link with a flat
// label under it; in the decorative picture it is only the block.
func towerSVG(t terrace, tw tower, full bool) string {
	c, b := tw.Course, tw.Box
	var s strings.Builder
	front := isoProj(b.x1(), b.y1(), t.Top)
	if !full {
		s.WriteString(`<g class="station">` + b.svg())
		s.WriteString(plaqueText(b, c.Mark) + `</g>`)
		return s.String()
	}
	count := unitCount(c)
	aria := c.Name
	if count != "" {
		aria += ", " + count
	}
	prog := ""
	if c.ProgressURL() != "" {
		prog = " has-progress"
	}
	fmt.Fprintf(&s, `<a class="station stage-%d%s" href="%s" data-station="%s" aria-label="%s">`, t.Stage.Line, prog, escape(c.URL), escape(c.ID), escape(aria))
	s.WriteString(`<path class="shadow" d="` + isoShadow(b, t.Top, bounds{x0: 0.25, x1: terrLen - 0.25, y0: t.Y0 + 0.25, y1: t.Y0 + terrDepth - 0.25}) + `"/>`)
	s.WriteString(b.svg())
	s.WriteString(plaqueText(b, c.Mark))

	// Flat label: name lines, then "04 · 26 lessons", on a plaque under the tower.
	const lineH, charW = 14.0, 6.2
	lines := wrapText(c.Name, 18)
	meta := c.Number
	if count != "" {
		meta += " · " + count
	}
	width := float64(len([]rune(meta))) * 6.95
	for _, l := range lines {
		width = max(width, float64(len([]rune(l)))*charW)
	}
	w := width + 18
	rows := len(lines) + 1
	h := float64(rows)*lineH + 10
	if c.ProgressURL() != "" {
		h += 9
	}
	x := front[0] - w/2
	y := front[1] + 12
	fmt.Fprintf(&s, `<g class="st-label" transform="translate(%s %s)"><rect class="st-plate" width="%s" height="%s"/>`, num(x), num(y), num(w), num(h))
	s.WriteString(`<text class="st-name" text-anchor="middle">`)
	for i, l := range lines {
		fmt.Fprintf(&s, `<tspan x="%s" y="%s">%s</tspan>`, num(w/2), num(15+float64(i)*lineH), escape(l))
	}
	s.WriteString(`</text>`)
	fmt.Fprintf(&s, `<text class="st-count" text-anchor="middle" x="%s" y="%s">%s</text>`, num(w/2), num(15+float64(len(lines))*lineH), escape(meta))
	if c.ProgressURL() != "" {
		py := h - 6
		fmt.Fprintf(&s, `<path class="st-track" d="M8 %[1]s H%[2]s" pathLength="100"/><path class="st-ring" d="M8 %[1]s H%[2]s" pathLength="100" stroke-dasharray="0 100" data-ring/>`, num(py), num(w-8))
	}
	s.WriteString(`</g>`)
	// Hit areas: the tower and its label, so the whole station is a target.
	fmt.Fprintf(&s, `<path class="st-halo" d="%s"/><path class="hit" d="%s"/><rect class="hit" transform="translate(%s %s)" width="%s" height="%s"/>`, b.outline(), b.outline(), num(x), num(y), num(w), num(h))
	s.WriteString(`</a>`)
	return s.String()
}

// plaqueText paints the course mark on the tower's plaque.
func plaqueText(b isoBox, mark string) string {
	var plaque *isoDecal
	for i := range b.Decals {
		if b.Decals[i].Class == "plaque" {
			plaque = &b.Decals[i]
		}
	}
	if plaque == nil {
		return ""
	}
	// Centre of the plaque on the +x face; text-anchor middle keeps it centred.
	return isoText('x', b.x1(), (plaque.U0+plaque.U1)/2, plaque.V0+0.15, "paint mark", mark)
}

// stageLabel is the flat label for a terrace, to the left of its front corner,
// where the staircase leaves the page empty.
func stageLabel(t terrace) (string, extent) {
	c := isoProj(0, t.Y0+terrDepth, t.Top)
	note := wrapText(t.Stage.Note, 26)
	w := 200.0
	h := 30.0 + float64(len(note))*17
	x, y := c[0]-w-18, c[1]-h+4
	var s strings.Builder
	fmt.Fprintf(&s, `<g class="stage-label stage-%d" transform="translate(%s %s)"><text class="stage-name" x="%s" y="22" text-anchor="end">%s</text>`, t.Stage.Line, num(x), num(y), num(w), escape(t.Stage.Number+"  "+t.Stage.Label))
	for i, l := range note {
		fmt.Fprintf(&s, `<text class="stage-note" x="%s" y="%s" text-anchor="end">%s</text>`, num(w), num(42+float64(i)*17), escape(l))
	}
	s.WriteString(`</g>`)
	return s.String(), extent{x, y, x + w, y + h}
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

// courseBlock is the small extruded mark on a course row: one block in the
// course's stage colour with the mark on its front face.
func courseBlock(c CourseView, line int) template.HTML {
	h := 0.875
	b := isoBox{X: 0, Y: 0, Z: 0, W: 1.25, D: 1.25, H: h, Paint: stagePaints[min(max(line, 1), len(stagePaints))-1], Class: "tower",
		Decals: []isoDecal{{Face: 'x', U0: 0.125, U1: 1.125, V0: 0.1875, V1: 0.6875, Class: "plaque"}}}
	e := newExtent()
	e.addBox(b)
	vb := fmt.Sprintf("%s %s %s %s", num(e.x0-1), num(e.y0-1), num(e.x1-e.x0+2), num(e.y1-e.y0+2))
	text := isoText('x', b.x1(), 0.625, 0.3125, "paint mark", c.Mark)
	return template.HTML(fmt.Sprintf(`<svg class="mark-block" viewBox="%s" aria-hidden="true" focusable="false">%s%s</svg>`, vb, b.svg(), text))
}
