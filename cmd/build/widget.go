package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/weights-and-wires/sites/internal/content"
)

// widgetCourses is the placeholder in static/search-widget.js that the build
// replaces with the course list, so the widget's course filter needs no
// extra request (and no CORS when a course site embeds it).
const widgetCourses = "/*@COURSES@*/[]"

// searchWidget returns static/search-widget.js with the hub's courses filled
// in as [{id, mark, name}] in hub order.
func (b *builder) searchWidget() ([]byte, error) {
	src, err := os.ReadFile(filepath.Join(b.root, "static/search-widget.js"))
	if err != nil {
		return nil, err
	}
	if bytes.Count(src, []byte(widgetCourses)) != 1 {
		return nil, fmt.Errorf("static/search-widget.js: want exactly one %s placeholder", widgetCourses)
	}
	hub, err := content.LoadHub(filepath.Join(b.root, "content/hub/courses.yaml"))
	if err != nil {
		return nil, err
	}
	type course struct {
		ID   string `json:"id"`
		Mark string `json:"mark"`
		Name string `json:"name"`
	}
	list := make([]course, 0, len(hub.Courses))
	for _, c := range hub.Courses {
		list = append(list, course{c.ID, c.Mark, c.Name})
	}
	data, err := json.Marshal(list)
	if err != nil {
		return nil, err
	}
	return bytes.Replace(src, []byte(widgetCourses), data, 1), nil
}
