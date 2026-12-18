package vector

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestCosineSim(t *testing.T) {
	cases := []struct {
		name string
		a, b []float32
		want float32
	}{
		{"identical", []float32{1, 0, 0}, []float32{1, 0, 0}, 1.0},
		{"orthogonal", []float32{1, 0, 0}, []float32{0, 1, 0}, 0.0},
		{"opposite", []float32{1, 0, 0}, []float32{-1, 0, 0}, -1.0},
		{"length-mismatch", []float32{1, 0}, []float32{1, 0, 0}, 0.0},
		{"zero-vec", []float32{0, 0, 0}, []float32{1, 0, 0}, 0.0},
	}
	for _, c := range cases {
		got := CosineSim(c.a, c.b)
		if math.Abs(float64(got-c.want)) > 1e-5 {
			t.Errorf("%s: got %.4f, want %.4f", c.name, got, c.want)
		}
	}
}

func TestChromemRoundTrip(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "store")
	dim := 3

	b, err := NewChromem(path, "test", dim)
	if err != nil {
		t.Fatalf("NewChromem: %v", err)
	}
	defer b.Close()

	ctx := context.Background()
	items := []Item{
		{
			ID:        "a",
			Content:   "first",
			Embedding: []float32{1, 0, 0},
			Metadata:  map[string]string{"k": "v"},
		},
		{
			ID:        "b",
			Content:   "second",
			Embedding: []float32{0, 1, 0},
			Metadata:  map[string]string{"k": "w"},
		},
	}
	if err := b.Add(ctx, items); err != nil {
		t.Fatalf("Add: %v", err)
	}

	n, err := b.Count(ctx)
	if err != nil || n != 2 {
		t.Fatalf("Count: got n=%d err=%v, want 2", n, err)
	}

	// Query closer to "a" should rank a first.
	hits, err := b.Query(ctx, []float32{0.9, 0.1, 0}, 2)
	if err != nil {
		t.Fatalf("Query: %v", err)
	}
	if len(hits) == 0 || hits[0].ID != "a" {
		t.Errorf("expected first hit to be 'a', got %+v", hits)
	}

	all, err := b.All(ctx)
	if err != nil || len(all) != 2 {
		t.Fatalf("All: len=%d err=%v, want 2", len(all), err)
	}

	got, err := b.Get(ctx, []string{"a", "missing"})
	if err != nil {
		t.Fatalf("Get: %v", err)
	}
	if len(got) != 1 || got[0].ID != "a" {
		t.Errorf("Get should silently skip missing IDs, got %+v", got)
	}

	if err := b.UpdateMetadata(ctx, "a", map[string]string{"k": "vv"}); err != nil {
		t.Fatalf("UpdateMetadata: %v", err)
	}
	got, _ = b.Get(ctx, []string{"a"})
	if got[0].Metadata["k"] != "vv" {
		t.Errorf("metadata not updated: %+v", got[0].Metadata)
	}

	if err := b.Delete(ctx, []string{"a"}); err != nil {
		t.Fatalf("Delete: %v", err)
	}
	n, _ = b.Count(ctx)
	if n != 1 {
		t.Errorf("after delete: got n=%d, want 1", n)
	}
}

func TestCollectionManagement(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "store")
	ctx := context.Background()

	b, err := NewChromem(path, "main", 3)
	if err != nil {
		t.Fatalf("NewChromem: %v", err)
	}
	defer b.Close()

	if err := b.Add(ctx, []Item{
		{ID: "a", Content: "alpha", Embedding: []float32{1, 0, 0}, Metadata: map[string]string{"k": "v"}},
		{ID: "b", Content: "beta", Embedding: []float32{0, 1, 0}, Metadata: map[string]string{}},
	}); err != nil {
		t.Fatalf("Add: %v", err)
	}

	if !b.HasCollection("main") {
		t.Error("main collection should exist")
	}
	if counts := b.ListCollections(); counts["main"] != 2 {
		t.Errorf("ListCollections = %v", counts)
	}

	if err := b.CreateCollection("extra"); err != nil {
		t.Fatalf("CreateCollection: %v", err)
	}
	if !b.HasCollection("extra") {
		t.Error("extra collection missing after create")
	}

	copied, err := b.CopyCollection(ctx, "main", "dst")
	if err != nil {
		t.Fatalf("CopyCollection: %v", err)
	}
	if copied != 2 {
		t.Errorf("copied = %d, want 2", copied)
	}
	if counts := b.ListCollections(); counts["dst"] != 2 {
		t.Errorf("dst count = %d, want 2", counts["dst"])
	}

	// Copy preserves content, metadata, and embeddings.
	dstBackend, err := NewChromem(path, "dst", 3)
	if err != nil {
		t.Fatalf("open dst: %v", err)
	}
	items, err := dstBackend.Get(ctx, []string{"a"})
	if err != nil || len(items) != 1 {
		t.Fatalf("Get from dst: %v (%d items)", err, len(items))
	}
	if items[0].Content != "alpha" || items[0].Metadata["k"] != "v" || len(items[0].Embedding) == 0 {
		t.Errorf("copied item mismatch: %+v", items[0])
	}

	if err := b.DeleteCollection("extra"); err != nil {
		t.Fatalf("DeleteCollection: %v", err)
	}
	if b.HasCollection("extra") {
		t.Error("extra collection still present after delete")
	}

	// Copying a missing collection errors.
	if _, err := b.CopyCollection(ctx, "nope", "x"); err == nil {
		t.Error("expected error for missing src collection")
	}
}

// A zero dim is a misconfiguration (embed_dim = 0 in config.toml, which
// toml.Unmarshal happily merges over the default), but it must surface as an
// empty result or an error — not as a panic that takes the server down. Both
// content-scan helpers build a probe vector and write to probe[0].
func TestContentScansSurviveAZeroDim(t *testing.T) {
	b, err := NewChromem(t.TempDir(), "zero_dim", 0)
	if err != nil {
		t.Fatalf("NewChromem: %v", err)
	}
	if err := b.Add(context.Background(), []Item{
		{ID: "a", Content: "hello world", Embedding: []float32{1}},
	}); err != nil {
		t.Fatalf("Add: %v", err)
	}

	if _, err := b.SearchDocuments(context.Background(), "hello", 5); err != nil {
		t.Errorf("SearchDocuments: unexpected error %v", err)
	}
	if _, err := b.SearchMetadata(context.Background(),
		map[string]string{"type": "semantic"}, 5); err != nil {
		t.Errorf("SearchMetadata: unexpected error %v", err)
	}
}

func item(id, text string) Item {
	return Item{ID: id, Content: text, Embedding: []float32{1, 0, 0},
		Metadata: map[string]string{"k": text}}
}

// Two backends on one directory model two processes: each must see the
// other's writes instead of overwriting them from a stale in-memory copy.
func TestBackendsShareStoreAcrossInstances(t *testing.T) {
	path := filepath.Join(t.TempDir(), "store")
	ctx := context.Background()
	a, err := NewChromem(path, "c", 3)
	if err != nil {
		t.Fatal(err)
	}
	if err := a.Add(ctx, []Item{item("x", "x"), item("z", "old")}); err != nil {
		t.Fatal(err)
	}
	b, err := NewChromem(path, "c", 3)
	if err != nil {
		t.Fatal(err)
	}
	if err := b.Delete(ctx, []string{"x"}); err != nil {
		t.Fatal(err)
	}
	if err := b.Add(ctx, []Item{item("z", "new")}); err != nil {
		t.Fatal(err)
	}
	// A patches metadata of z — must land on b's version, and must not
	// resurrect x.
	if err := a.UpdateMetadata(ctx, "z", map[string]string{"touched": "1"}); err != nil {
		t.Fatal(err)
	}
	if err := a.UpdateMetadata(ctx, "x", map[string]string{"touched": "1"}); err == nil {
		t.Fatal("UpdateMetadata of a row deleted by another instance succeeded")
	}
	c, err := NewChromem(path, "c", 3)
	if err != nil {
		t.Fatal(err)
	}
	got, _ := c.Get(ctx, []string{"x", "z"})
	if len(got) != 1 || got[0].ID != "z" || got[0].Content != "new" || got[0].Metadata["touched"] != "1" {
		t.Fatalf("on disk: %+v", got)
	}
	if n, _ := a.Count(ctx); n != 1 {
		t.Fatalf("a count = %d, want 1", n)
	}
}

func TestCancelledContextWritesError(t *testing.T) {
	path := filepath.Join(t.TempDir(), "store")
	b, err := NewChromem(path, "c", 3)
	if err != nil {
		t.Fatal(err)
	}
	bg := context.Background()
	if err := b.Add(bg, []Item{item("a", "a")}); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(bg)
	cancel()
	if err := b.Add(ctx, []Item{item("b", "b")}); err == nil {
		t.Fatal("Add with cancelled ctx returned nil")
	}
	if err := b.UpdateMetadata(ctx, "a", map[string]string{"k": "v2"}); err == nil {
		t.Fatal("UpdateMetadata with cancelled ctx returned nil")
	}
	if err := b.Delete(ctx, []string{"a"}); err == nil {
		t.Fatal("Delete with cancelled ctx returned nil")
	}
	if n, _ := b.Count(bg); n != 1 {
		t.Fatalf("count = %d, want 1", n)
	}
}

// One truncated document file used to make the whole store unopenable.
func TestTruncatedDocumentIsQuarantined(t *testing.T) {
	path := filepath.Join(t.TempDir(), "store")
	ctx := context.Background()
	b, err := NewChromem(path, "c", 3)
	if err != nil {
		t.Fatal(err)
	}
	if err := b.Add(ctx, []Item{item("good", "good"), item("bad", "bad")}); err != nil {
		t.Fatal(err)
	}
	colDir := filepath.Join(path, hash2hex("c"))
	badFile := filepath.Join(colDir, hash2hex("bad")+".gob")
	raw, err := os.ReadFile(badFile)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(badFile, raw[:len(raw)/2], 0o600); err != nil {
		t.Fatal(err)
	}
	r, err := NewChromem(path, "c", 3)
	if err != nil {
		t.Fatalf("store with one truncated document did not open: %v", err)
	}
	got, _ := r.Get(ctx, []string{"good", "bad"})
	if len(got) != 1 || got[0].ID != "good" {
		t.Fatalf("got %+v", got)
	}
	if _, err := os.Stat(filepath.Join(colDir, quarantineDir, hash2hex("bad")+".gob")); err != nil {
		t.Fatalf("truncated file not quarantined: %v", err)
	}
}

// A corrupt metadata file of our own collection is regenerated.
func TestCorruptCollectionMetadataRegenerated(t *testing.T) {
	path := filepath.Join(t.TempDir(), "store")
	ctx := context.Background()
	b, _ := NewChromem(path, "c", 3)
	if err := b.Add(ctx, []Item{item("good", "good")}); err != nil {
		t.Fatal(err)
	}
	meta := filepath.Join(path, hash2hex("c"), chromemMetadataFile)
	if err := os.WriteFile(meta, []byte{0x01}, 0o600); err != nil {
		t.Fatal(err)
	}
	r, err := NewChromem(path, "c", 3)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	if n, _ := r.Count(ctx); n != 1 {
		t.Fatalf("count = %d", n)
	}
}

// Concurrent writers on separate instances must not lose each other's rows.
func TestConcurrentInstancesNoLostWrites(t *testing.T) {
	path := filepath.Join(t.TempDir(), "store")
	ctx := context.Background()
	a, _ := NewChromem(path, "c", 3)
	b, _ := NewChromem(path, "c", 3)
	done := make(chan error, 2)
	for w, be := range []*ChromemBackend{a, b} {
		go func(w int, be *ChromemBackend) {
			for i := 0; i < 50; i++ {
				id := string(rune('a'+w)) + "-" + string(rune('0'+i/10)) + string(rune('0'+i%10))
				if err := be.Add(ctx, []Item{item(id, id)}); err != nil {
					done <- err
					return
				}
			}
			done <- nil
		}(w, be)
	}
	for i := 0; i < 2; i++ {
		if err := <-done; err != nil {
			t.Fatal(err)
		}
	}
	c, _ := NewChromem(path, "c", 3)
	if n, _ := c.Count(ctx); n != 100 {
		t.Fatalf("count = %d, want 100", n)
	}
	if n, _ := a.Count(ctx); n != 100 {
		t.Fatalf("a sees %d, want 100", n)
	}
}
