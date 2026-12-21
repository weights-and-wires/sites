package main

import (
	"regexp"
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

func TestTerracesHaveOneLinkedTowerPerCourse(t *testing.T) {
	stages := testStages(t)
	svg := string(terraceScene(stages, true))
	want := 0
	for _, st := range stages {
		for _, c := range st.Courses {
			want++
			if !strings.Contains(svg, `href="`+c.URL+`"`) || !strings.Contains(svg, `data-station="`+c.ID+`"`) {
				t.Errorf("roadmap lacks a tower for %s", c.ID)
			}
			if !strings.Contains(svg, `aria-label="`+c.Name) {
				t.Errorf("tower for %s has no accessible name", c.ID)
			}
		}
	}
	if got := strings.Count(svg, `class="station `); got != want {
		t.Errorf("towers = %d, want %d", got, want)
	}
	if got := strings.Count(svg, `class="stage-label `); got != len(stages) {
		t.Errorf("stage labels = %d, want %d", got, len(stages))
	}
	for _, bad := range []string{"NaN", "Inf"} {
		if strings.Contains(svg, bad) {
			t.Errorf("roadmap contains %s", bad)
		}
	}
}

func TestTerraceTowerHeightFollowsLessonCount(t *testing.T) {
	if !(towerHeight(6) < towerHeight(26) && towerHeight(26) < towerHeight(69)) {
		t.Errorf("heights are not increasing: %v %v %v", towerHeight(6), towerHeight(26), towerHeight(69))
	}
	for _, tr := range layoutTerraces(testStages(t)) {
		for _, tw := range tr.Towers {
			if got, want := tw.Box.H, towerHeight(tw.Course.Count); got != want {
				t.Errorf("%s: height %v, want %v", tw.Course.ID, got, want)
			}
		}
	}
}

func TestTerracesClimbAndTrailZigzags(t *testing.T) {
	ts := layoutTerraces(testStages(t))
	if len(ts) != 4 {
		t.Fatalf("terraces = %d, want one per stage (4)", len(ts))
	}
	for i := 1; i < len(ts); i++ {
		if ts[i].Top <= ts[i-1].Top {
			t.Errorf("terrace %d is not higher than %d", i, i-1)
		}
		// The stair leaves where the trail on the lower terrace ends and
		// arrives where the next one starts.
		if ts[i].EntryX != ts[i-1].ExitX {
			t.Errorf("terrace %d starts at x=%v but the stair leaves terrace %d at x=%v", i, ts[i].EntryX, i-1, ts[i-1].ExitX)
		}
	}
	// Towers on a terrace follow the learning order along the trail.
	for _, tr := range ts {
		for i := 1; i < len(tr.Towers); i++ {
			if (tr.Towers[i].Box.X-tr.Towers[i-1].Box.X)*tr.Dir <= 0 {
				t.Errorf("terrace %d: towers are not in trail order", tr.Index)
			}
			if tr.Towers[i].Course.Number <= tr.Towers[i-1].Course.Number {
				t.Errorf("terrace %d: course numbers out of order", tr.Index)
			}
		}
	}
}

func TestTerracesKeepProgressHooks(t *testing.T) {
	svg := string(terraceScene(testStages(t), true))
	// hub.js fills [data-ring] inside [data-station], with pathLength 100.
	if got := strings.Count(svg, "data-ring"); got != 5 {
		t.Errorf("progress rings = %d, want 5 (the courses with progress: true)", got)
	}
	if !regexp.MustCompile(`pathLength="100" stroke-dasharray="0 100" data-ring`).MatchString(svg) {
		t.Error("progress ring lacks pathLength and stroke-dasharray")
	}
}

func TestTerraceMiniIsDecorative(t *testing.T) {
	svg := string(terraceScene(testStages(t), false))
	if !strings.Contains(svg, `aria-hidden="true"`) || strings.Contains(svg, "<a ") || strings.Contains(svg, "href=") {
		t.Error("the small picture must be hidden from assistive tech and contain no links")
	}
}

func TestCourseBlockHasMark(t *testing.T) {
	svg := string(courseBlock(CourseView{Course: content.Course{Mark: "CPU"}}, 1))
	if !strings.Contains(svg, ">CPU<") || strings.Contains(svg, "NaN") {
		t.Errorf("unexpected block: %s", svg)
	}
}

func TestStackHasOneSheetPerPaper(t *testing.T) {
	p := PathView{Path: content.Path{ID: "x", Title: "X"}, Papers: []PaperLink{{ID: "a"}, {ID: "b"}, {ID: "c", Stub: true}}}
	svg := string(stackMotif(p))
	if got := strings.Count(svg, `data-sheet=`); got != 3 {
		t.Errorf("sheets = %d, want 3", got)
	}
	room := string(readingRoom([]PathView{p}))
	if !strings.Contains(room, `href="/paths/x/"`) || !strings.Contains(room, `aria-label="X, 3 papers"`) {
		t.Errorf("room lacks the link or its accessible name")
	}
	if strings.Contains(room, "NaN") {
		t.Error("room contains NaN")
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
