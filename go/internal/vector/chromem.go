package vector

import (
	"context"
	"fmt"
	"log"
	"math"
	"os"
	"path/filepath"
	"sync"

	"github.com/google/uuid"

	chromem "github.com/philippgille/chromem-go"
)

// ChromemBackend wraps philippgille/chromem-go.
//
// chromem-go loads the whole store into memory once and rewrites one document
// file per write from that in-memory copy. Several processes routinely share a
// store (one MCP server per Claude Code session, ai-houkai-serve, the
// maintenance daemon), so a process writing from a stale copy would resurrect
// rows another process deleted and revert its edits. Every operation therefore
// runs under a cross-process lock on the store directory (see storelock_*.go),
// and every write stamps a fresh generation token into genFile; an operation
// that finds a token other than the one this process last loaded or wrote
// reloads the store from disk first.
type ChromemBackend struct {
	path string
	name string
	dim  int

	// mu serialises this backend's operations in-process and guards the
	// fields below (the flock adds the cross-process exclusion).
	mu         sync.Mutex
	db         *chromem.DB
	collection *chromem.Collection
	gen        string // generation token the in-memory copy corresponds to
	stale      bool   // in-memory copy may disagree with disk: reload next op
	// justCreated: the last load created the collection (a write).
	justCreated bool
}

const (
	storeLockFile = ".houkai-store.lock"
	storeGenFile  = ".houkai-store.gen"
	quarantineDir = "quarantine"
)

func NewChromem(path, collection string, dim int) (*ChromemBackend, error) {
	if err := os.MkdirAll(path, 0o700); err != nil {
		return nil, fmt.Errorf("chromem open %s: %w", path, err)
	}
	b := &ChromemBackend{path: path, name: collection, dim: dim}
	b.mu.Lock()
	defer b.mu.Unlock()
	release, err := lockStoreDir(filepath.Join(path, storeLockFile))
	if err != nil {
		return nil, fmt.Errorf("chromem open %s: %w", path, err)
	}
	defer release()
	gen := b.readGen()
	if err := b.load(); err != nil {
		return nil, err
	}
	b.gen = gen
	if b.created() {
		// A new collection's metadata file was just written: tell other
		// processes so their ListCollections / reloads see it.
		b.bumpGen(nil)
	}
	return b, nil
}

// load (re)opens the persistent DB from disk and resolves the collection.
// Caller holds mu and the store lock.
func (b *ChromemBackend) load() error {
	db, err := openPersistentDB(b.path, b.name)
	if err != nil {
		return fmt.Errorf("chromem open %s: %w", b.path, err)
	}
	_, existed := db.ListCollections()[b.name]
	// Use a no-op embedding function — we always supply pre-computed vectors.
	col, err := db.GetOrCreateCollection(b.name, map[string]string{}, noopEmbedFn)
	if err != nil {
		return fmt.Errorf("chromem collection: %w", err)
	}
	b.db, b.collection, b.justCreated = db, col, !existed
	return nil
}

// created reports (and clears) whether the last load had to create the
// collection.
func (b *ChromemBackend) created() bool {
	c := b.justCreated
	b.justCreated = false
	return c
}

func (b *ChromemBackend) readGen() string {
	raw, err := os.ReadFile(filepath.Join(b.path, storeGenFile))
	if err != nil {
		return ""
	}
	return string(raw)
}

// bumpGen stamps a fresh generation token after a write. If the write failed
// (opErr != nil) the in-memory copy may disagree with disk — chromem-go
// updates its map before persisting — so this process forgets its token and
// reloads on its next operation. Caller holds mu and the store lock.
func (b *ChromemBackend) bumpGen(opErr error) {
	tok := uuid.NewString()
	if err := os.WriteFile(filepath.Join(b.path, storeGenFile), []byte(tok), 0o600); err != nil {
		log.Printf("ai-houkai vector: cannot write store generation (other processes "+
			"sharing %s will not see this write until their next reload): %v", b.path, err)
		b.stale = true
		return
	}
	b.gen = tok
	if opErr != nil {
		b.stale = true
	}
}

// begin takes the in-process mutex and the cross-process store lock and
// reloads the DB if another process (or a failed write) changed the store
// since this process last loaded it. The returned func releases both; write
// operations pass their error to it so the generation is bumped.
func (b *ChromemBackend) begin() (end func(write bool, opErr error), err error) {
	b.mu.Lock()
	release, err := lockStoreDir(filepath.Join(b.path, storeLockFile))
	if err != nil {
		b.mu.Unlock()
		return nil, fmt.Errorf("chromem store lock: %w", err)
	}
	finish := func(write bool, opErr error) {
		if write {
			b.bumpGen(opErr)
		}
		release()
		b.mu.Unlock()
	}
	if gen := b.readGen(); b.stale || gen != b.gen {
		if err := b.load(); err != nil {
			finish(false, nil)
			return nil, err
		}
		b.gen, b.stale = gen, false
		if b.created() {
			b.bumpGen(nil)
		}
	}
	return finish, nil
}

// beginRead is begin for operations that do not write.
func (b *ChromemBackend) beginRead() (func(), error) {
	end, err := b.begin()
	if err != nil {
		return nil, err
	}
	return func() { end(false, nil) }, nil
}

// beginWrite is begin for writes: a cancelled context fails up front, before
// anything changes. chromem-go's AddDocuments returns nil WITHOUT writing when
// its context is already cancelled, so letting the call through would report
// success for a write that never happened.
func (b *ChromemBackend) beginWrite(ctx context.Context) (func(error), error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	end, err := b.begin()
	if err != nil {
		return nil, err
	}
	return func(opErr error) { end(true, opErr) }, nil
}

// noopEmbedFn is used when all embeddings are supplied by the caller.
var noopEmbedFn chromem.EmbeddingFunc = func(ctx context.Context, text string) ([]float32, error) {
	return nil, fmt.Errorf("no embedding function configured; provide pre-computed vectors")
}

func toDocs(items []Item) []chromem.Document {
	docs := make([]chromem.Document, len(items))
	for i, it := range items {
		docs[i] = chromem.Document{
			ID:        it.ID,
			Content:   it.Content,
			Embedding: it.Embedding,
			Metadata:  it.Metadata,
		}
	}
	return docs
}

func resultsToItems(results []chromem.Result) []Item {
	items := make([]Item, len(results))
	for i, r := range results {
		items[i] = Item{ID: r.ID, Content: r.Content,
			Embedding: r.Embedding, Metadata: r.Metadata}
	}
	return items
}

func (b *ChromemBackend) Add(ctx context.Context, items []Item) (err error) {
	end, err := b.beginWrite(ctx)
	if err != nil {
		return err
	}
	defer func() { end(err) }()
	// The context was live when the write started; detach it so a
	// cancellation arriving mid-batch cannot make chromem-go silently skip
	// the remaining documents and still report success.
	return b.collection.AddDocuments(context.WithoutCancel(ctx), toDocs(items), 1)
}

// SearchDocuments returns items whose document text contains substr, using
// chromem-go's $contains predicate so the scan stays inside the store.
//
// QueryWithOptions needs an embedding to rank by, so this uses a zero query and
// relies on WhereDocument to do the selecting — ordering is irrelevant here
// because the caller only wants candidate ids to merge into a pool it scores
// itself.
func (b *ChromemBackend) SearchDocuments(ctx context.Context, substr string, limit int) ([]Item, error) {
	end, err := b.beginRead()
	if err != nil {
		return nil, err
	}
	defer end()
	n := b.collection.Count()
	if n == 0 || substr == "" || limit <= 0 || b.dim == 0 {
		return nil, nil
	}
	if limit > n {
		limit = n
	}
	probe := make([]float32, b.dim)
	probe[0] = 1
	results, err := b.collection.QueryWithOptions(ctx, chromem.QueryOptions{
		QueryEmbedding: probe,
		NResults:       limit,
		WhereDocument:  map[string]string{"$contains": substr},
	})
	if err != nil {
		// chromem-go returns nil, nil for a filter matching nothing, so an
		// error here is genuine (bad probe dimension, unsupported operator)
		// and must reach the caller instead of masquerading as "no match".
		return nil, err
	}
	return resultsToItems(results), nil
}

// SearchMetadata returns items whose metadata matches every pair in where.
//
// Same shape as SearchDocuments: QueryWithOptions needs an embedding to rank
// by, so this uses a fixed probe vector and lets Where do the selecting —
// ordering is irrelevant because the caller re-sorts what it gets.
func (b *ChromemBackend) SearchMetadata(ctx context.Context, where map[string]string,
	limit int) ([]Item, error) {
	end, err := b.beginRead()
	if err != nil {
		return nil, err
	}
	defer end()
	n := b.collection.Count()
	if n == 0 || len(where) == 0 || b.dim == 0 {
		return nil, nil
	}
	if limit <= 0 || limit > n {
		limit = n
	}
	probe := make([]float32, b.dim)
	probe[0] = 1
	results, err := b.collection.QueryWithOptions(ctx, chromem.QueryOptions{
		QueryEmbedding: probe,
		NResults:       limit,
		Where:          where,
	})
	if err != nil {
		// A no-match filter is nil, nil in chromem-go — an error is genuine.
		return nil, err
	}
	return resultsToItems(results), nil
}

func (b *ChromemBackend) Query(ctx context.Context, embedding []float32, k int) ([]Hit, error) {
	end, err := b.beginRead()
	if err != nil {
		return nil, err
	}
	defer end()
	// chromem-go errors out if k > Count(). Clamp to whichever is smaller.
	n := b.collection.Count()
	if n == 0 {
		return nil, nil
	}
	if k > n {
		k = n
	}
	results, err := b.collection.QueryEmbedding(ctx, embedding, k, nil, nil)
	if err != nil {
		return nil, err
	}
	hits := make([]Hit, len(results))
	for i, it := range resultsToItems(results) {
		hits[i] = Hit{Item: it, Similarity: results[i].Similarity}
	}
	return hits, nil
}

func (b *ChromemBackend) Get(ctx context.Context, ids []string) ([]Item, error) {
	end, err := b.beginRead()
	if err != nil {
		return nil, err
	}
	defer end()
	out := make([]Item, 0, len(ids))
	for _, id := range ids {
		doc, err := b.collection.GetByID(ctx, id)
		if err != nil {
			continue // skip missing
		}
		out = append(out, Item{
			ID:        doc.ID,
			Content:   doc.Content,
			Embedding: doc.Embedding,
			Metadata:  doc.Metadata,
		})
	}
	return out, nil
}

func (b *ChromemBackend) All(ctx context.Context) ([]Item, error) {
	end, err := b.beginRead()
	if err != nil {
		return nil, err
	}
	defer end()
	return b.allOf(ctx, b.collection)
}

// allOf retrieves every document of col via a zero-vector query. Caller holds
// the lock.
func (b *ChromemBackend) allOf(ctx context.Context, col *chromem.Collection) ([]Item, error) {
	n := col.Count()
	if n == 0 {
		return nil, nil
	}
	zeroVec := make([]float32, b.dim)
	results, err := col.QueryEmbedding(ctx, zeroVec, n, nil, nil)
	if err != nil {
		return nil, err
	}
	return resultsToItems(results), nil
}

func (b *ChromemBackend) UpdateMetadata(ctx context.Context, id string, meta map[string]string) (err error) {
	end, err := b.beginWrite(ctx)
	if err != nil {
		return err
	}
	defer func() { end(err) }()
	// The read happens under the same lock as the write, against a copy just
	// refreshed from disk, so the patch lands on the current document — not
	// on a stale one another process has since edited or deleted.
	doc, err := b.collection.GetByID(ctx, id)
	if err != nil {
		return fmt.Errorf("UpdateMetadata get %s: %w", id, err)
	}
	for k, v := range meta {
		doc.Metadata[k] = v
	}
	// AddDocuments upserts on id, so no Delete first — a Delete+Add pair left
	// a window where a crash (or a failed Add) lost the document entirely,
	// and this path runs on every recall touch.
	return b.collection.AddDocuments(context.WithoutCancel(ctx), []chromem.Document{doc}, 1)
}

func (b *ChromemBackend) Delete(ctx context.Context, ids []string) (err error) {
	end, err := b.beginWrite(ctx)
	if err != nil {
		return err
	}
	defer func() { end(err) }()
	return b.collection.Delete(ctx, nil, nil, ids...)
}

func (b *ChromemBackend) Count(_ context.Context) (int, error) {
	end, err := b.beginRead()
	if err != nil {
		return 0, err
	}
	defer end()
	return b.collection.Count(), nil
}

func (b *ChromemBackend) Close() error {
	return nil // chromem-go PersistentDB flushes on each write
}

// ListCollections returns every collection name with its document count.
func (b *ChromemBackend) ListCollections() map[string]int {
	out := map[string]int{}
	end, err := b.beginRead()
	if err != nil {
		log.Printf("ai-houkai vector: ListCollections: %v (serving in-memory copy)", err)
		b.mu.Lock()
		defer b.mu.Unlock()
	} else {
		defer end()
	}
	for name, col := range b.db.ListCollections() {
		out[name] = col.Count()
	}
	return out
}

// HasCollection reports whether a collection exists.
func (b *ChromemBackend) HasCollection(name string) bool {
	_, ok := b.ListCollections()[name]
	return ok
}

// CreateCollection creates an empty collection.
func (b *ChromemBackend) CreateCollection(name string) (err error) {
	end, err := b.beginWrite(context.Background())
	if err != nil {
		return err
	}
	defer func() { end(err) }()
	_, err = b.db.CreateCollection(name, map[string]string{}, noopEmbedFn)
	return err
}

// DeleteCollection removes a collection and every document in it.
func (b *ChromemBackend) DeleteCollection(name string) (err error) {
	end, err := b.beginWrite(context.Background())
	if err != nil {
		return err
	}
	defer func() { end(err) }()
	return b.db.DeleteCollection(name)
}

// CopyCollection copies all documents (embeddings included — no
// re-embedding) from src to dst. dst is created if missing; existing dst
// ids are overwritten. Returns the number of copied documents.
func (b *ChromemBackend) CopyCollection(ctx context.Context, src, dst string) (n int, err error) {
	end, err := b.beginWrite(ctx)
	if err != nil {
		return 0, err
	}
	defer func() { end(err) }()
	srcCol := b.db.GetCollection(src, noopEmbedFn)
	if srcCol == nil {
		return 0, fmt.Errorf("collection %q not found", src)
	}
	items, err := b.allOf(ctx, srcCol)
	if err != nil || len(items) == 0 {
		return 0, err
	}
	dstCol, err := b.db.GetOrCreateCollection(dst, map[string]string{}, noopEmbedFn)
	if err != nil {
		return 0, err
	}
	// AddDocuments upserts, so existing dst ids are overwritten.
	if err := dstCol.AddDocuments(context.WithoutCancel(ctx), toDocs(items), 1); err != nil {
		return 0, err
	}
	return len(items), nil
}

// CosineSim returns the cosine similarity of two vectors (0 when lengths
// differ or either vector is all-zero). Shared by the memory and reflect
// packages.
func CosineSim(a, b []float32) float32 {
	if len(a) != len(b) {
		return 0
	}
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return float32(dot / (math.Sqrt(na) * math.Sqrt(nb)))
}
