package maintenance

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// The key must equal Python's state_path_for byte for byte, so Python and Go
// tickers on one store share a single state file. Expected values computed
// with ai_houkai.maintenance.state.state_path_for (store path /tmp/store,
// which does not exist, so realpath is lexical).
func TestStatePathForMatchesPython(t *testing.T) {
	if _, err := os.Lstat("/tmp/store"); err == nil {
		t.Skip("/tmp/store exists; realpath may differ from the recorded value")
	}
	for _, c := range []struct{ state, coll, want string }{
		{"/tmp/x/m.state.json", "coll", "/tmp/x/m.state.3b255b78e81f.json"},
		{"/tmp/x/m.state.json", "other", "/tmp/x/m.state.4c227d9f1588.json"},
		{"/tmp/x/noext", "coll", "/tmp/x/noext.3b255b78e81f.json"},
	} {
		if got := StatePathFor(c.state, "/tmp/store", c.coll); got != c.want {
			t.Errorf("StatePathFor(%q, coll=%q) = %q, want %q", c.state, c.coll, got, c.want)
		}
	}
	if got := StatePathFor("", "/tmp/store", "coll"); got != "" {
		t.Errorf("empty state path = %q, want empty", got)
	}
	if got := StatePathFor("/tmp/x/s.json", "", "coll"); got != "/tmp/x/s.json" {
		t.Errorf("no store path = %q", got)
	}
}

func TestStatePathForResolvesSymlinks(t *testing.T) {
	dir := t.TempDir()
	real := filepath.Join(dir, "real")
	os.Mkdir(real, 0o700)
	link := filepath.Join(dir, "link")
	if err := os.Symlink(real, link); err != nil {
		t.Skip(err)
	}
	a := StatePathFor("/s/state.json", filepath.Join(real, "store"), "c")
	b := StatePathFor("/s/state.json", filepath.Join(link, "store"), "c")
	if a != b {
		t.Fatalf("symlinked store path keyed differently: %q vs %q", a, b)
	}
}

// Two collections on one store must not share run history: a tick of one
// used to stamp last_decay_at for the other, which then never decayed.
func TestTwoCollectionsDoNotShareState(t *testing.T) {
	ctx := context.Background()
	base := filepath.Join(t.TempDir(), "maintenance_state.json")
	pa := StatePathFor(base, "/data/store", "coll_a")
	pb := StatePathFor(base, "/data/store", "coll_b")
	if pa == pb {
		t.Fatalf("both collections use %q", pa)
	}
	cfg := Config{DecayRate: 0.1, MinScore: 0.05, DecayEvery: 86_400}
	if res := Tick(ctx, newStore(t), nil, cfg, pa, 1000); res.Err != nil || !res.RanDecay {
		t.Fatalf("tick a: %+v", res)
	}
	if res := Tick(ctx, newStore(t), nil, cfg, pb, 1001); res.Err != nil || !res.RanDecay {
		t.Fatalf("tick of collection b suppressed by a's run history: %+v", res)
	}
	if LoadState(pb).LastDecayAt != 1001 || LoadState(pa).LastDecayAt != 1000 {
		t.Fatalf("states: a=%+v b=%+v", LoadState(pa), LoadState(pb))
	}
	// Lock files follow the state file.
	if !strings.HasSuffix(pa, ".json") {
		t.Fatalf("unexpected suffix: %q", pa)
	}
}
