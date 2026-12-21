package main

import (
	"fmt"
	"html"
	"math"
	"sort"
	"strconv"
	"strings"
)

// Isometric projection shared by the generated pictures (the reading room on
// the papers site, the terraces on the courses hub). It is the same 2:1
// dimetric projection the ifkash.dev Isometric theme uses:
//
//	sx = (x - y) * 32
//	sy = (x + y) * 16 - z * 32
//
// x runs right and down the screen, y runs left and down, z runs up. The
// viewer looks along (1, 1, 1), so a box shows three faces: its top, its +x
// face (right on screen) and its +y face (left on screen). Light comes from
// the upper right. The faces are painted in CSS from one paint per box: the
// top mixes in the sun, the +x face is the paint, and the +y face mixes in
// the shade (see the .iso rules in static/course.css). Coordinates that are
// multiples of 1/8 land on whole pixels.

const isoTile = 32.0

type isoPt [2]float64

// isoProj returns the screen position of a point in the model.
func isoProj(x, y, z float64) isoPt {
	return isoPt{(x - y) * isoTile, (x+y)*isoTile/2 - z*isoTile}
}

// num formats a coordinate: two decimals at most, no trailing zeros, no -0.
func num(v float64) string {
	v = math.Round(v*100) / 100
	if v == 0 {
		return "0"
	}
	return strconv.FormatFloat(v, 'f', -1, 64)
}

// isoPoly is an SVG path for a closed polygon.
func isoPoly(pts ...isoPt) string {
	var b strings.Builder
	for i, p := range pts {
		if i == 0 {
			b.WriteByte('M')
		} else {
			b.WriteByte('L')
		}
		b.WriteString(num(p[0]))
		b.WriteByte(' ')
		b.WriteString(num(p[1]))
	}
	b.WriteByte('Z')
	return b.String()
}

// isoBox is an axis-aligned block. Paint names an --iso-* colour (without the
// prefix), Class is added to the group.
type isoBox struct {
	X, Y, Z, W, D, H float64
	Paint, Class     string
	Attr             string // extra attributes for the group, e.g. data-sheet="dqn"
	Ref              int    // caller's index, to find a payload after sorting
	Decals           []isoDecal
}

// isoDecal is a flat rectangle painted on one face of a box. On the side
// faces U runs along the face (y on the +x face, x on the +y face) and V is
// height (absolute z). On the top, U is x and V is y.
type isoDecal struct {
	Face           byte // 'x', 'y' or 't'
	U0, V0, U1, V1 float64
	Class          string
}

func (b isoBox) x1() float64 { return b.X + b.W }
func (b isoBox) y1() float64 { return b.Y + b.D }
func (b isoBox) z1() float64 { return b.Z + b.H }

// faces returns the paths of the top, the +x face and the +y face.
func (b isoBox) faces() (top, right, left string) {
	x0, x1, y0, y1, z0, z1 := b.X, b.x1(), b.Y, b.y1(), b.Z, b.z1()
	top = isoPoly(isoProj(x0, y0, z1), isoProj(x1, y0, z1), isoProj(x1, y1, z1), isoProj(x0, y1, z1))
	right = isoPoly(isoProj(x1, y0, z1), isoProj(x1, y1, z1), isoProj(x1, y1, z0), isoProj(x1, y0, z0))
	left = isoPoly(isoProj(x0, y1, z1), isoProj(x1, y1, z1), isoProj(x1, y1, z0), isoProj(x0, y1, z0))
	return
}

func (b isoBox) decalPath(d isoDecal) string {
	switch d.Face {
	case 'x':
		x := b.x1()
		return isoPoly(isoProj(x, d.U0, d.V1), isoProj(x, d.U1, d.V1), isoProj(x, d.U1, d.V0), isoProj(x, d.U0, d.V0))
	case 'y':
		y := b.y1()
		return isoPoly(isoProj(d.U0, y, d.V1), isoProj(d.U1, y, d.V1), isoProj(d.U1, y, d.V0), isoProj(d.U0, y, d.V0))
	}
	z := b.z1()
	return isoPoly(isoProj(d.U0, d.V0, z), isoProj(d.U1, d.V0, z), isoProj(d.U1, d.V1, z), isoProj(d.U0, d.V1, z))
}

// svg renders the box as a group of three faces and its decals.
func (b isoBox) svg() string {
	top, right, left := b.faces()
	var s strings.Builder
	attr := ""
	if b.Attr != "" {
		attr = " " + b.Attr
	}
	fmt.Fprintf(&s, `<g class="iso c-%s%s"%s><path class="t" d="%s"/><path class="r" d="%s"/><path class="l" d="%s"/>`, b.Paint, classSuffix(b.Class), attr, top, right, left)
	for _, d := range b.Decals {
		fmt.Fprintf(&s, `<path class="d %s f-%c" d="%s"/>`, d.Class, d.Face, b.decalPath(d))
	}
	s.WriteString(`</g>`)
	return s.String()
}

func escape(s string) string { return html.EscapeString(s) }

func classSuffix(c string) string {
	if c == "" {
		return ""
	}
	return " " + c
}

// isoText places text on a face so it lies flat in the model: face is 'x',
// 'y' or 't', and (x, y, z) is the left end of the baseline in the model.
// size is in screen pixels.
func isoText(face byte, x, y, z float64, class, text string) string {
	o := isoProj(x, y, z)
	var m string
	switch face {
	case 'x':
		m = "1 -.5 0 1"
	case 'y':
		m = "1 .5 0 1"
	default:
		m = "1 .5 -1 .5"
	}
	return fmt.Sprintf(`<text class="%s" transform="matrix(%s %s %s)">%s</text>`, class, m, num(o[0]), num(o[1]), escape(text))
}

type bounds struct{ x0, x1, y0, y1, z0, z1 float64 }

func (b isoBox) bounds() bounds { return bounds{b.X, b.x1(), b.Y, b.y1(), b.Z, b.z1()} }

// screenOverlap: two boxes can hide each other only when their screen
// hexagons overlap, which is tested on the three edge directions of the
// hexagon (x - y, z - y and x - z).
func screenOverlap(a, b bounds) bool {
	ranges := func(p bounds) [3][2]float64 {
		return [3][2]float64{{p.x0 - p.y1, p.x1 - p.y0}, {p.z0 - p.y1, p.z1 - p.y0}, {p.x0 - p.z1, p.x1 - p.z0}}
	}
	ra, rb := ranges(a), ranges(b)
	for i := range ra {
		if !(ra[i][0] < rb[i][1]-1e-9 && rb[i][0] < ra[i][1]-1e-9) {
			return false
		}
	}
	return true
}

// behind: a is behind b when a separating plane puts a on the far side.
func behind(a, b bounds) bool {
	return a.x1 <= b.x0+1e-9 || a.y1 <= b.y0+1e-9 || a.z1 <= b.z0+1e-9
}

// isoSort orders boxes back to front. It builds "a before b" edges for every
// pair that can overlap on screen and sorts them topologically; the earlier
// box wins a tie, so the authoring order is kept where nothing decides.
func isoSort(list []isoBox) []isoBox {
	n := len(list)
	bs := make([]bounds, n)
	for i, b := range list {
		bs[i] = b.bounds()
	}
	out := make([][]int, n)
	indeg := make([]int, n)
	for i := 0; i < n; i++ {
		for j := i + 1; j < n; j++ {
			if !screenOverlap(bs[i], bs[j]) {
				continue
			}
			ij, ji := behind(bs[i], bs[j]), behind(bs[j], bs[i])
			if ij && !ji {
				out[i] = append(out[i], j)
				indeg[j]++
			} else if ji && !ij {
				out[j] = append(out[j], i)
				indeg[i]++
			}
		}
	}
	done := make([]bool, n)
	order := make([]isoBox, 0, n)
	for len(order) < n {
		pick := -1
		for i := 0; i < n; i++ {
			if !done[i] && indeg[i] == 0 {
				pick = i
				break
			}
		}
		if pick < 0 { // a cycle: fall back to the first one left
			for i := 0; i < n; i++ {
				if !done[i] {
					pick = i
					break
				}
			}
		}
		done[pick] = true
		order = append(order, list[pick])
		for _, j := range out[pick] {
			indeg[j]--
		}
	}
	return order
}

// shadowFall is how far a shadow runs along (-x, +y) per unit of height.
const shadowFall = 0.28

// isoShadow is the cast shadow of a box on the ground plane z = ground: the
// hull of its footprint and the footprint shifted toward -x and +y. Points
// are clamped into clip so a shadow never leaves the slab it falls on.
func isoShadow(b isoBox, ground float64, clip bounds) string {
	k := (b.z1() - ground) * shadowFall
	cl := func(x, y float64) isoPt {
		return isoProj(math.Min(clip.x1, math.Max(clip.x0, x)), math.Min(clip.y1, math.Max(clip.y0, y)), ground)
	}
	var pts []isoPt
	for _, c := range [][2]float64{{b.X, b.Y}, {b.x1(), b.Y}, {b.x1(), b.y1()}, {b.X, b.y1()}} {
		pts = append(pts, cl(c[0], c[1]), cl(c[0]-k, c[1]+k))
	}
	return isoPoly(hull(pts)...)
}

// hull is the convex hull of the points (Andrew's monotone chain).
func hull(pts []isoPt) []isoPt {
	p := append([]isoPt(nil), pts...)
	sort.Slice(p, func(i, j int) bool {
		if p[i][0] != p[j][0] {
			return p[i][0] < p[j][0]
		}
		return p[i][1] < p[j][1]
	})
	cross := func(o, a, b isoPt) float64 { return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0]) }
	var lower, upper []isoPt
	for _, q := range p {
		for len(lower) >= 2 && cross(lower[len(lower)-2], lower[len(lower)-1], q) <= 0 {
			lower = lower[:len(lower)-1]
		}
		lower = append(lower, q)
	}
	for i := len(p) - 1; i >= 0; i-- {
		q := p[i]
		for len(upper) >= 2 && cross(upper[len(upper)-2], upper[len(upper)-1], q) <= 0 {
			upper = upper[:len(upper)-1]
		}
		upper = append(upper, q)
	}
	return append(lower[:len(lower)-1], upper[:len(upper)-1]...)
}

// outline is the hexagon a box covers on screen, for hit areas and cropping.
func (b isoBox) outline() string {
	x0, x1, y0, y1, z0, z1 := b.X, b.x1(), b.Y, b.y1(), b.Z, b.z1()
	return isoPoly(isoProj(x0, y0, z1), isoProj(x1, y0, z1), isoProj(x1, y0, z0), isoProj(x1, y1, z0), isoProj(x0, y1, z0), isoProj(x0, y1, z1))
}

// extent grows a bounding rectangle over a screen point.
type extent struct{ x0, y0, x1, y1 float64 }

func newExtent() extent { return extent{math.Inf(1), math.Inf(1), math.Inf(-1), math.Inf(-1)} }

func (e *extent) add(p isoPt) {
	e.x0, e.y0 = math.Min(e.x0, p[0]), math.Min(e.y0, p[1])
	e.x1, e.y1 = math.Max(e.x1, p[0]), math.Max(e.y1, p[1])
}

// addBox grows the extent over every visible corner of the box.
func (e *extent) addBox(b isoBox) {
	for _, z := range []float64{b.Z, b.z1()} {
		for _, c := range [][2]float64{{b.X, b.Y}, {b.x1(), b.Y}, {b.x1(), b.y1()}, {b.X, b.y1()}} {
			e.add(isoProj(c[0], c[1], z))
		}
	}
}

// wrapText breaks text into lines of at most max characters, on spaces.
func wrapText(text string, max int) []string {
	var out []string
	cur := ""
	for _, w := range strings.Fields(text) {
		switch {
		case cur == "":
			cur = w
		case len([]rune(cur))+1+len([]rune(w)) <= max:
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
