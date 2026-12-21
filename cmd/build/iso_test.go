package main

import (
	"strings"
	"testing"
)

func TestIsoProjection(t *testing.T) {
	cases := []struct {
		x, y, z, sx, sy float64
	}{
		{0, 0, 0, 0, 0},
		{1, 0, 0, 32, 16},  // +x runs right and down
		{0, 1, 0, -32, 16}, // +y runs left and down
		{0, 0, 1, 0, -32},  // +z runs straight up
		{2, 2, 0, 0, 64},   // the diagonal is straight down
		{1.5, 0.5, 0.25, 32, 24},
	}
	for _, c := range cases {
		got := isoProj(c.x, c.y, c.z)
		if got[0] != c.sx || got[1] != c.sy {
			t.Errorf("isoProj(%v,%v,%v) = %v, want (%v,%v)", c.x, c.y, c.z, got, c.sx, c.sy)
		}
	}
}

func TestIsoBoxFacesShareEdges(t *testing.T) {
	b := isoBox{X: 1, Y: 1, Z: 0, W: 2, D: 1, H: 1, Paint: "coral"}
	top, right, left := b.faces()
	// The front vertical edge (x1, y1) belongs to both side faces.
	front := isoProj(3, 2, 1)
	edge := num(front[0]) + " " + num(front[1])
	for name, d := range map[string]string{"top": top, "right": right, "left": left} {
		if !strings.Contains(d, edge) {
			t.Errorf("%s face %q lacks the front corner %q", name, d, edge)
		}
	}
	svg := b.svg()
	if strings.Count(svg, "<path") != 3 || !strings.Contains(svg, "c-coral") {
		t.Errorf("unexpected svg: %s", svg)
	}
}

func TestIsoSortDrawsFrontBoxesLast(t *testing.T) {
	back := isoBox{X: 0, Y: 0, Z: 0.25, W: 1, D: 1, H: 2, Paint: "a"}
	front := isoBox{X: 1, Y: 1, Z: 0.25, W: 1, D: 1, H: 2, Paint: "b"}
	floor := isoBox{X: -1, Y: -1, W: 4, D: 4, H: 0.25, Paint: "c"}
	got := isoSort([]isoBox{front, back, floor})
	var order []string
	for _, b := range got {
		order = append(order, b.Paint)
	}
	if strings.Join(order, "") != "cab" {
		t.Errorf("order = %v, want floor, back, front", order)
	}
}

func TestIsoShadowStaysInsideClip(t *testing.T) {
	b := isoBox{X: 1, Y: 1, W: 1, D: 1, H: 3}
	d := isoShadow(b, 0, bounds{x0: 0, x1: 4, y0: 0, y1: 4})
	if !strings.HasPrefix(d, "M") || !strings.HasSuffix(d, "Z") || strings.Contains(d, "NaN") {
		t.Errorf("bad shadow path %q", d)
	}
}
