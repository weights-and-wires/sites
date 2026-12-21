package main

import (
	"fmt"
	"html/template"
	"sort"
	"strings"
)

// The papers home page opens on a reading room drawn from the reading paths:
// each path is a stack of paper sheets, one sheet per paper in it, so a long
// path is a tall stack. The scene is built here at build time from the real
// paths, with the shared isometric projection (iso.go). Each stack links to
// its path. The same stack, alone, is the small motif on every path card.

const (
	sheetW     = 1.5
	sheetD     = 1.125
	sheetPitch = 0.125   // 4 px per sheet
	sheetThick = 0.09375 // 3 px of paper, 1 px of dark gap
	floorTop   = 0.375
	rugTop     = floorTop + 0.0625
)

// sheetNudge shifts each sheet a little so a stack looks squared up by hand.
var sheetNudge = [...][2]float64{{0, 0}, {0.0625, -0.0625}, {-0.0625, 0}, {0.0625, 0.0625}, {0, -0.0625}, {-0.0625, 0.0625}}

// stackBoxes returns the boxes of one stack standing with its back corner at
// (x, y) on a surface at height z: a dark core that shows as the gap between
// sheets, one sheet per paper, and a coral bookmark on the top sheet.
func stackBoxes(x, y, z float64, papers []PaperLink) []isoBox {
	n := len(papers)
	boxes := []isoBox{{X: x + 0.125, Y: y + 0.125, Z: z, W: sheetW - 0.25, D: sheetD - 0.25, H: float64(n) * sheetPitch, Paint: "ink", Class: "core"}}
	for i, p := range papers {
		nudge := sheetNudge[(i*5+len(p.ID))%len(sheetNudge)]
		paint := "paper"
		if i%2 == 1 {
			paint = "paper2"
		}
		cls := ""
		if p.Stub {
			cls = "is-stub"
		}
		boxes = append(boxes, isoBox{
			X: x + nudge[0], Y: y + nudge[1], Z: z + float64(i)*sheetPitch,
			W: sheetW, D: sheetD, H: sheetThick, Paint: paint, Class: cls,
			Attr: fmt.Sprintf(`data-sheet="%s"`, escape(p.ID)),
		})
	}
	top := z + float64(n-1)*sheetPitch
	boxes = append(boxes, isoBox{X: x + 0.875, Y: y + sheetD - 0.0625, Z: top, W: 0.25, D: 0.3125, H: sheetThick, Paint: "coral", Class: "marker"})
	return boxes
}

// stackBounds is the box that encloses a stack, for sorting and hit areas.
func stackBounds(x, y, z float64, n int) isoBox {
	return isoBox{X: x - 0.0625, Y: y - 0.0625, Z: z, W: sheetW + 0.125, D: sheetD + 0.375, H: float64(n) * sheetPitch}
}

func paperIDs(p PathView) string {
	ids := make([]string, len(p.Papers))
	for i, q := range p.Papers {
		ids[i] = q.ID
	}
	return strings.Join(ids, " ")
}

func papersCount(n int) string {
	if n == 1 {
		return "1 paper"
	}
	return fmt.Sprintf("%d papers", n)
}

// stackMotif is the small stack for a path card or a path page. It is
// decorative: the card or page already names the path.
func stackMotif(p PathView) template.HTML {
	n := len(p.Papers)
	boxes := stackBoxes(0, 0, 0, p.Papers)
	e := newExtent()
	for _, b := range boxes {
		e.addBox(b)
	}
	// Room for the floor shadow on the left and a pixel of stroke.
	pad := 4.0
	vb := fmt.Sprintf("%s %s %s %s", num(e.x0-pad-30), num(e.y0-pad), num(e.x1-e.x0+2*pad+30), num(e.y1-e.y0+2*pad+6))
	var s strings.Builder
	// Drawn a little larger than in the room, so a stack's height still
	// tells you how many papers it holds.
	const scale = 1.1
	fmt.Fprintf(&s, `<svg class="stack-motif" viewBox="%s" width="%s" height="%s" aria-hidden="true" focusable="false" data-papers="%d">`, vb, num((e.x1-e.x0+2*pad+30)*scale), num((e.y1-e.y0+2*pad+6)*scale), n)
	s.WriteString(`<path class="shadow" d="` + isoShadow(stackBounds(0, 0, 0, n), 0, bounds{x0: -0.75, x1: 4, y0: -0.25, y1: 4}) + `"/>`)
	for _, b := range boxes {
		s.WriteString(b.svg())
	}
	s.WriteString(`</svg>`)
	return template.HTML(s.String())
}

// room sizes, in model units.
const (
	roomW = 9.5
	roomD = 5.5
	wallH = 3.25
	wallT = 0.25
)

type unit struct {
	box    isoBox // what the sorter sees
	render func() string
}

// bookPaints cycle across the painted spines on the shelf.
var bookPaints = []string{"sp1", "sp2", "sp3", "sp4", "sp5", "sp6"}

func shelfDecals() []isoDecal {
	var ds []isoDecal
	for _, row := range []float64{1.0, 1.875} {
		ds = append(ds, isoDecal{Face: 'y', U0: 1.0, U1: 6.75, V0: row - 0.0625, V1: row, Class: "shelf"})
		x := 1.0
		for i := 0; x < 6.5; i++ {
			w := 0.1875 + 0.0625*float64((i*3+int(row*8))%3)
			h := 0.5 + 0.125*float64((i*5+int(row*8))%4)
			if x+w > 6.75 {
				break
			}
			ds = append(ds, isoDecal{Face: 'y', U0: x, U1: x + w, V0: row, V1: row + h, Class: bookPaints[(i*2+int(row*4))%len(bookPaints)]})
			x += w + 0.03125
		}
	}
	return ds
}

// readingRoom is the hero picture: a corner of a room, a rug, a lamp or two,
// and one stack of sheets per reading path.
func readingRoom(paths []PathView) template.HTML {
	var units []unit
	add := func(b isoBox) {
		units = append(units, unit{box: b, render: b.svg})
	}

	// Floor and rug. The lamp pools are flat patches painted on the floor.
	floor := isoBox{X: 0, Y: 0, Z: 0, W: roomW, D: roomD, H: floorTop, Paint: "floor"}
	for _, l := range lampSpots {
		floor.Decals = append(floor.Decals, isoDecal{Face: 't', U0: max(0, l[0]-1.25), U1: min(roomW, l[0]+1.25), V0: max(wallT, l[1]-1.0), V1: min(roomD, l[1]+1.25), Class: "pool"})
	}
	add(floor)
	add(isoBox{X: 0.625, Y: 0.5, Z: floorTop, W: roomW - 1.125, D: roomD - 0.875, H: rugTop - floorTop, Paint: "rug", Class: "rug"})

	// Walls: the +x face of one and the +y face of the other face into the room.
	add(isoBox{X: 0, Y: wallT, Z: floorTop, W: wallT, D: roomD - wallT, H: wallH, Paint: "wall", Decals: []isoDecal{
		{Face: 'x', U0: 1.5, U1: 3.75, V0: 1.375, V1: 3.0, Class: "frame"},
		{Face: 'x', U0: 1.625, U1: 3.625, V0: 1.5, V1: 2.875, Class: "glass"},
		{Face: 'x', U0: 2.5, U1: 2.5625, V0: 1.5, V1: 2.875, Class: "frame"},
	}})
	add(isoBox{X: 0, Y: 0, Z: floorTop, W: roomW, D: wallT, H: wallH, Paint: "wall", Decals: append(shelfDecals(),
		isoDecal{Face: 'y', U0: 7.25, U1: 8.75, V0: 1.375, V1: 2.75, Class: "frame"},
		isoDecal{Face: 'y', U0: 7.375, U1: 8.625, V0: 1.5, V1: 2.625, Class: "poster"},
	)})

	// Stacks in a grid, longest path nearest the back wall so it never hides the others.
	slots := stackSlots(paths)
	for i, p := range paths {
		x, y := slots[i][0], slots[i][1]
		sb := stackBounds(x, y, rugTop, len(p.Papers))
		sb.Ref = i
		pp := p
		units = append(units, unit{box: sb, render: func() string { return stackAnchor(pp, x, y, rugTop) }})
	}

	// Lamps and a few books standing on the floor.
	for _, l := range lampSpots {
		lx, ly := l[0], l[1]
		pole := isoBox{X: lx - 0.0625, Y: ly - 0.0625, Z: floorTop, W: 0.125, D: 0.125, H: 1.875, Paint: "ink"}
		base := isoBox{X: lx - 0.25, Y: ly - 0.25, Z: floorTop, W: 0.5, D: 0.5, H: 0.0625, Paint: "ink"}
		shade := isoBox{X: lx - 0.3125, Y: ly - 0.3125, Z: floorTop + 1.875, W: 0.625, D: 0.625, H: 0.3125, Paint: "gold", Class: "lamp"}
		whole := isoBox{X: lx - 0.3125, Y: ly - 0.3125, Z: floorTop, W: 0.625, D: 0.625, H: 2.1875}
		units = append(units, unit{box: whole, render: func() string {
			return `<g class="lamp-unit">` + base.svg() + pole.svg() + shade.svg() + `</g>`
		}})
	}
	for i := 0; i < 4; i++ {
		h := []float64{0.875, 1.125, 0.75, 1.0}[i]
		b := isoBox{X: 8.5 + float64(i)*0.25, Y: 4.5, Z: floorTop, W: 0.1875, D: 0.75, H: h, Paint: bookPaints[(i*2+1)%len(bookPaints)]}
		add(b)
	}

	// Sort, then draw.
	boxes := make([]isoBox, len(units))
	for i, u := range units {
		boxes[i] = u.box
		boxes[i].Ref = i
	}
	e := newExtent()
	for _, b := range boxes {
		e.addBox(b)
	}
	var s strings.Builder
	var labels strings.Builder
	var css strings.Builder
	for _, b := range isoSort(boxes) {
		s.WriteString(units[b.Ref].render())
	}
	// Labels go last so no stack covers them.
	for i, p := range paths {
		x, y := slots[i][0], slots[i][1]
		lab, ext := stackLabel(p, x, y, rugTop)
		labels.WriteString(lab)
		e.add(isoPt{ext.x0, ext.y0})
		e.add(isoPt{ext.x1, ext.y1})
		fmt.Fprintf(&css, `.reading-room:has(#st-%[1]s:is(:hover,:focus-visible)) #lb-%[1]s{opacity:1}`, p.ID)
	}
	pad := 6.0
	vb := fmt.Sprintf("%s %s %s %s", num(e.x0-pad), num(e.y0-pad), num(e.x1-e.x0+2*pad), num(e.y1-e.y0+2*pad))
	return template.HTML(fmt.Sprintf(`<svg class="reading-room" viewBox="%s" role="group" aria-label="Reading room: %d reading paths, each a stack with one sheet per paper" focusable="false"><style>%s</style>%s<g class="stack-labels" aria-hidden="true">%s</g></svg>`,
		vb, len(paths), css.String(), s.String(), labels.String()))
}

// stackSlots gives each path a place on the rug. The tallest stacks go to the
// back row so they never hide a shorter one.
func stackSlots(paths []PathView) [][2]float64 {
	order := make([]int, len(paths))
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool { return len(paths[order[a]].Papers) > len(paths[order[b]].Papers) })
	out := make([][2]float64, len(paths))
	for rank, i := range order {
		out[i] = [2]float64{1.0 + float64(rank%3)*3.0, 1.0 + float64(rank/3)*2.75}
	}
	return out
}

// lampSpots are the floor positions of the reading lamps.
var lampSpots = [][2]float64{{8.875, 1.0}, {0.75, 4.625}}

// stackAnchor is one stack as a link to its path.
func stackAnchor(p PathView, x, y, z float64) string {
	n := len(p.Papers)
	boxes := stackBoxes(x, y, z, p.Papers)
	sb := stackBounds(x, y, z, n)
	var s strings.Builder
	fmt.Fprintf(&s, `<a class="stack" id="st-%s" href="/paths/%s/" aria-label="%s, %s" data-path-papers="%s">`,
		escape(p.ID), escape(p.ID), escape(p.Title), papersCount(n), escape(paperIDs(p)))
	s.WriteString(`<path class="shadow" d="` + isoShadow(sb, z, bounds{x0: 0.625, x1: roomW - 0.5, y0: 0.5, y1: roomD - 0.375}) + `"/>`)
	for _, b := range boxes {
		s.WriteString(b.svg())
	}
	topZ := z + float64(n-1)*sheetPitch + sheetThick
	s.WriteString(isoText('t', x+0.1875, y+0.8125, topZ, "paint", fmt.Sprint(n)))
	fmt.Fprintf(&s, `<path class="hit" d="%s"/>`, sb.outline())
	s.WriteString(`</a>`)
	return s.String()
}

// stackLabel is the flat label shown above a stack on hover or focus: the
// path title and its paper count. It returns the markup and its screen extent.
func stackLabel(p PathView, x, y, z float64) (string, extent) {
	const lineH, charW = 16.0, 7.0
	lines := wrapText(p.Title, 24)
	if len(lines) > 3 {
		lines = append(lines[:2:2], lines[2]+"…")
	}
	count := papersCount(len(p.Papers))
	width := float64(len(count))
	for _, l := range lines {
		width = max(width, float64(len([]rune(l))))
	}
	w := width*charW + 20
	h := float64(len(lines)+1)*lineH + 14
	top := stackBounds(x, y, z, len(p.Papers))
	c := isoProj(top.X+top.W/2, top.Y+top.D/2, top.z1())
	cx, cy := c[0], c[1]-18-h // label sits above the top face, with a gap for the tab
	var s strings.Builder
	fmt.Fprintf(&s, `<g class="stack-label" id="lb-%s" transform="translate(%s %s)"><rect x="0" y="0" width="%s" height="%s"/>`, escape(p.ID), num(cx-w/2), num(cy), num(w), num(h))
	for i, l := range lines {
		fmt.Fprintf(&s, `<text x="10" y="%s">%s</text>`, num(20+float64(i)*lineH), escape(l))
	}
	fmt.Fprintf(&s, `<text class="count" x="10" y="%s">%s</text></g>`, num(20+float64(len(lines))*lineH), escape(count))
	return s.String(), extent{cx - w/2, cy, cx + w/2, cy + h}
}
