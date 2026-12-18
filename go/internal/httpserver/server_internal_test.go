package httpserver

import (
	"net/http"
	"testing"
)

func TestRound4(t *testing.T) {
	cases := []struct {
		in   float32
		want float64
	}{
		{0.12344, 0.1234},
		{0.12346, 0.1235},
		{1, 1},
		{0, 0},
		// Negative values must round to the NEAREST step, not truncate toward
		// zero (the old int64(x+0.5) trick returned -1.2345 here).
		{-1.23456, -1.2346},
		{-0.00004, 0},
	}
	for _, tc := range cases {
		if got := round4(tc.in); got != tc.want {
			t.Errorf("round4(%v) = %v, want %v", tc.in, got, tc.want)
		}
	}
}

// Every server timeout must be set: with only ReadHeaderTimeout a client could
// hold a connection open forever by trickling its body.
func TestHTTPServerTimeoutsSet(t *testing.T) {
	srv := (&Server{}).newHTTPServer("127.0.0.1:0")
	if srv.ReadHeaderTimeout <= 0 || srv.ReadTimeout <= 0 ||
		srv.WriteTimeout <= 0 || srv.IdleTimeout <= 0 {
		t.Fatalf("timeouts: header=%v read=%v write=%v idle=%v",
			srv.ReadHeaderTimeout, srv.ReadTimeout, srv.WriteTimeout, srv.IdleTimeout)
	}
}

func TestAuthorizedConstantTimeCompare(t *testing.T) {
	s := &Server{token: "sekrit"}
	for hdr, want := range map[string]bool{
		"Bearer sekrit": true, "Bearer sekri": false, "Bearer sekritX": false,
		"": false, "sekrit": false,
	} {
		r := newReq(hdr)
		if got := s.authorized(r); got != want {
			t.Errorf("Authorization %q: got %v want %v", hdr, got, want)
		}
	}
}

func newReq(auth string) *http.Request {
	r, _ := http.NewRequest("GET", "http://127.0.0.1/memories", nil)
	if auth != "" {
		r.Header.Set("Authorization", auth)
	}
	return r
}
