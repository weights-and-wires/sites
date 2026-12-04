package main

import (
	"math"
	"strings"
	"testing"

	"github.com/weights-and-wires/sites/internal/content"
)

func testStages(t *testing.T) []StageView {
	t.Helper()
	b := &builder{root: "../..", out: t.TempDir(), offline: true, built: "test"}
	hub, err := content.LoadHub("../../content/hub/courses.yaml")
	if err != nil {
		t.Fatal(err)
	}
	return b.hubView(hub, nil).Stages
}

func TestMetroSegmentsAreHorizontalOrFortyFiveDegrees(t *testing.T) {
	lines, _, _ := metroLayout(testStages(t))
	if len(lines) == 0 {
		t.Fatal("no lines")
	}
	for _, l := range lines {
		for _, s := range l.Segs {
			dx, dy := math.Abs(s.X2-s.X1), math.Abs(s.Y2-s.Y1)
			if dy != 0 && dx != dy {
				t.Errorf("line %d has a segment that is neither horizontal nor 45 degrees: %+v", l.Index+1, s)
			}
		}
	}
}

func TestMetroMapHasOneLinkedStationPerCourse(t *testing.T) {
	stages := testStages(t)
	svg := string(metroMap(stages))
	want := 0
	for _, st := range stages {
		for _, c := range st.Courses {
			want++
			if !strings.Contains(svg, `href="`+c.URL+`"`) || !strings.Contains(svg, `data-station="`+c.ID+`"`) {
				t.Errorf("map lacks a station for %s", c.ID)
			}
		}
	}
	if got := strings.Count(svg, `class="station `); got != want {
		t.Errorf("stations = %d, want %d", got, want)
	}
	for _, bad := range []string{"NaN", "Inf"} {
		if strings.Contains(svg, bad) {
			t.Errorf("map contains %s", bad)
		}
	}
}

func TestMetroShortLinesShareARow(t *testing.T) {
	lines, rows, _ := metroLayout(testStages(t))
	if len(rows) >= len(lines) {
		t.Errorf("%d rows for %d lines: short lines should share rows", len(rows), len(lines))
	}
}

func TestHubServesSelfHostedFonts(t *testing.T) {
	html, assets := renderHub(t)
	if assets.FontBody == "" || !strings.Contains(html, `rel="preload" href="/assets/`+assets.FontBody+`" as="font" type="font/woff2" crossorigin`) {
		t.Errorf("hub page doesn't preload the body face (%q)", assets.FontBody)
	}
	if strings.Contains(html, "fonts.googleapis.com") || strings.Contains(html, "fonts.gstatic.com") {
		t.Error("fonts must be self-hosted")
	}
}
