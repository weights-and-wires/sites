package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/weights-and-wires/sites/internal/content"
)

// renderHub builds the courses site's assets and hub page from the repo's
// real templates and courses.yaml, offline, and returns the page and assets.
func renderHub(t *testing.T) (string, Assets) {
	t.Helper()
	b := &builder{root: "../..", out: t.TempDir(), offline: true, built: "test"}
	hub, err := content.LoadHub(filepath.Join(b.root, "content/hub/courses.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	assets, err := b.writeAssets("courses", false)
	if err != nil {
		t.Fatal(err)
	}
	page := Page{Site: sites[1], Assets: assets, Title: "Courses", Built: "test", Hub: b.hubView(hub, nil)}
	if err := b.page("courses", "index.html", "hub.html", page); err != nil {
		t.Fatal(err)
	}
	html, err := os.ReadFile(filepath.Join(b.out, "courses/index.html"))
	if err != nil {
		t.Fatal(err)
	}
	return string(html), assets
}

func TestHubRendersProgressOnlyForOptedInCourses(t *testing.T) {
	html, assets := renderHub(t)
	want := []string{"ml", "rl", "speech", "gpu", "qwen"}
	for _, id := range want {
		attr := `data-progress-url="https://` + id + `.dotslasha.in/api/progress/summary"`
		if !strings.Contains(html, attr) {
			t.Errorf("hub page lacks %s", attr)
		}
	}
	if got := strings.Count(html, "data-progress-url="); got != len(want) {
		t.Errorf("data-progress-url appears %d times, want %d", got, len(want))
	}
	if got := strings.Count(html, `data-progress-out aria-live="polite"`); got != len(want) {
		t.Errorf("progress placeholders = %d, want %d", got, len(want))
	}
	for _, id := range []string{"os", "cpu", "tpu", "arm64"} {
		if strings.Contains(html, "https://"+id+".dotslasha.in/api/progress") {
			t.Errorf("course %s must not render a progress URL", id)
		}
	}
	if assets.HubJS == "" || !strings.Contains(html, `<script src="/assets/`+assets.HubJS+`" defer></script>`) {
		t.Errorf("hub page doesn't load hub.js (%q)", assets.HubJS)
	}
}

func TestHubScriptLoadsOnlyOnHub(t *testing.T) {
	b := &builder{root: "../..", out: t.TempDir()}
	a, err := b.writeAssets("papers", false)
	if err != nil {
		t.Skipf("papers assets need npm ci: %v", err)
	}
	if a.HubJS != "" {
		t.Error("papers site must not get hub.js")
	}
}

func TestHubListsEveryCourseInTocStackAndIndex(t *testing.T) {
	html, _ := renderHub(t)
	hub, err := content.LoadHub("../../content/hub/courses.yaml")
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range hub.Courses {
		for _, want := range []string{
			`href="#course-` + c.ID + `"`,              // table of contents
			`data-station="` + c.ID + `"`,              // stack diagram block
			`id="course-` + c.ID + `"`,                 // index entry
			`<a href="` + c.URL + `" data-entry-link>`, // entry link
		} {
			if !strings.Contains(html, want) {
				t.Errorf("hub lacks %s", want)
			}
		}
	}
	for _, st := range hub.Stages {
		if !strings.Contains(html, `id="stage-`+st.ID+`"`) {
			t.Errorf("hub lacks the %s stage section", st.ID)
		}
	}
	if !strings.Contains(html, "data-search-open") {
		t.Error("hub has no search trigger")
	}
}

func TestSearchWidgetIsServedAtAStablePath(t *testing.T) {
	b := &builder{root: "../..", out: t.TempDir(), offline: true, built: "test"}
	a, err := b.writeAssets("courses", false)
	if err != nil {
		t.Fatal(err)
	}
	stable, err := os.ReadFile(filepath.Join(b.out, "courses/search-widget.js"))
	if err != nil {
		t.Fatal(err)
	}
	hashedCopy, err := os.ReadFile(filepath.Join(b.out, "courses/assets", a.SearchJS))
	if err != nil {
		t.Fatal(err)
	}
	if string(stable) != string(hashedCopy) {
		t.Error("the stable and hashed widgets differ")
	}
	js := string(stable)
	if strings.Contains(js, widgetCourses) {
		t.Error("the course list placeholder was not filled in")
	}
	for _, want := range []string{`{"id":"gpu","mark":"GPU","name":"GPU programming"}`, `credentials: "include"`, `/api/search`} {
		if !strings.Contains(js, want) {
			t.Errorf("widget lacks %s", want)
		}
	}
	css, err := os.ReadFile(filepath.Join(b.out, "courses/assets", a.CSS))
	if err != nil {
		t.Fatal(err)
	}
	// The hub bundle is hub.css alone: no shared kit, no papers theme.
	for _, bad := range []string{"site-papers", "--forest"} {
		if strings.Contains(string(css), bad) {
			t.Errorf("courses CSS contains %q from the shared kit or the papers theme", bad)
		}
	}
}

func TestHubPathsExist(t *testing.T) {
	hub, err := content.LoadHub("../../content/hub/courses.yaml")
	if err != nil {
		t.Fatal(err)
	}
	paths, err := content.LoadPaths("../../content/paths")
	if err != nil {
		t.Fatal(err)
	}
	ids := map[string]bool{}
	for _, p := range paths {
		ids[p.ID] = true
	}
	for _, c := range hub.Courses {
		for _, id := range c.Paths {
			if !ids[id] {
				t.Errorf("course %s lists reading path %q, which is not in content/paths", c.ID, id)
			}
		}
	}
}
