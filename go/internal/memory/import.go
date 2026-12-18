// Portable import from gzipped JSONL .ahkai files. See export.go for format.
package memory

import (
	"compress/gzip"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"reflect"

	"github.com/google/uuid"
	"github.com/nexusriot/ai-houkai/internal/vector"
)

// ImportConflictPolicy controls what happens when an imported memory's
// id already exists in the destination store.
type ImportConflictPolicy string

const (
	ImportSkip        ImportConflictPolicy = "skip"
	ImportOverwrite   ImportConflictPolicy = "overwrite"
	ImportRename      ImportConflictPolicy = "rename"
	ImportErrorPolicy ImportConflictPolicy = "error"
)

// ImportOpts customises an import.
type ImportOpts struct {
	OnConflict        ImportConflictPolicy
	RegenerateVectors bool
	DryRun            bool
}

// ImportSummary is the result of MemoryStore.Import.
type ImportSummary struct {
	Imported           int              `json:"imported"`
	Skipped            int              `json:"skipped"`
	Overwritten        int              `json:"overwritten"`
	Renamed            int              `json:"renamed"`
	Errors             []ImportRowError `json:"errors,omitempty"`
	VectorsRegenerated bool             `json:"vectors_regenerated"`
}

// ImportRowError is one (id, message) pair from an import.
type ImportRowError struct {
	ID  string `json:"id"`
	Msg string `json:"msg"`
}

// ImportConflictError is returned when OnConflict=error and at least one id collided.
type ImportConflictError struct {
	Collisions [][2]string // (id, existing_text_preview)
}

func (e *ImportConflictError) Error() string {
	return fmt.Sprintf("%d id collision(s) on import", len(e.Collisions))
}

// Import loads memories from an .ahkai file.
func (s *MemoryStore) Import(ctx context.Context, path string, opts ImportOpts) (ImportSummary, error) {
	if opts.OnConflict == "" {
		opts.OnConflict = ImportSkip
	}
	var summary ImportSummary
	if err := validateChoice(string(opts.OnConflict), ImportPolicies, "on_conflict"); err != nil {
		return summary, err
	}

	f, err := os.Open(path)
	if err != nil {
		return summary, err
	}
	defer f.Close()
	s.recordCall("import")
	gr, err := gzip.NewReader(f)
	if err != nil {
		return summary, fmt.Errorf("%s: not gzipped (%w)", path, err)
	}
	defer gr.Close()
	dec := json.NewDecoder(gr)

	var header ExportHeader
	if err := dec.Decode(&header); err != nil {
		return summary, fmt.Errorf("%s: bad header: %w", path, err)
	}
	if header.Format != "ai-houkai/export" {
		return summary, fmt.Errorf("%s: missing/bad format header", path)
	}
	if header.Version > 1 {
		return summary, fmt.Errorf("%s: version %d > reader version 1", path, header.Version)
	}

	srcModel := ""
	srcDim := 0
	if header.Source != nil {
		if v, ok := header.Source["embedding_model"].(string); ok {
			srcModel = v
		}
		if v, ok := header.Source["embedding_dim"].(float64); ok {
			srcDim = int(v)
		}
	}
	modelMismatch := srcModel != "" && s.cfg.EmbeddingModel != "" && srcModel != s.cfg.EmbeddingModel
	if modelMismatch && !opts.RegenerateVectors {
		return summary, fmt.Errorf(
			"embedding model mismatch (file: %q, store: %q) — pass RegenerateVectors=true",
			srcModel, s.cfg.EmbeddingModel,
		)
	}
	summary.VectorsRegenerated = modelMismatch
	useVectors := !modelMismatch && srcDim > 0

	// Decode before writing so the error policy can check every collision,
	// including repeated IDs inside the archive, without a partial import.
	var rows []map[string]any
	for {
		var row map[string]any
		if err := dec.Decode(&row); err != nil {
			if err == io.EOF {
				break
			}
			if opts.OnConflict == ImportErrorPolicy {
				return summary, fmt.Errorf("%s: bad import row: %w", path, err)
			}
			summary.Errors = append(summary.Errors, ImportRowError{ID: "?", Msg: err.Error()})
			break
		}
		rows = append(rows, row)
	}
	if opts.OnConflict == ImportErrorPolicy {
		seen := map[string]bool{}
		var collisions [][2]string
		for _, row := range rows {
			id, _ := row["id"].(string)
			if id == "" {
				meta, _ := row["meta"].(map[string]any)
				id, _ = meta["id"].(string)
			}
			if id == "" {
				continue
			}
			existing, err := s.GetByID(ctx, id)
			if err == nil {
				preview := existing.Text
				if len(preview) > 80 {
					preview = preview[:80]
				}
				collisions = append(collisions, [2]string{id, preview})
			} else if !errors.Is(err, ErrNotFound) {
				return summary, err
			} else if seen[id] {
				collisions = append(collisions, [2]string{id, "(duplicate id within import file)"})
			}
			seen[id] = true
		}
		if len(collisions) > 0 {
			return summary, &ImportConflictError{Collisions: collisions}
		}
	}

	restore := s.AsActor("import")
	defer restore()

	var collisions [][2]string
	renames := map[string]string{}
	var writtenIDs []string
	for _, row := range rows {
		if err := s.importOne(ctx, row, opts, useVectors, &summary, &collisions, renames, &writtenIDs); err != nil {
			id, _ := row["id"].(string)
			summary.Errors = append(summary.Errors, ImportRowError{ID: id, Msg: err.Error()})
		}
	}

	// A renamed row changes its id, but the rest of the file still references
	// the old one — which now resolves to the pre-existing memory that caused
	// the collision. Left alone, every such link (and superseded_by) silently
	// points at an unrelated row, so re-point them at the rename target.
	if len(renames) > 0 && !opts.DryRun {
		if err := s.remapImportedRefs(ctx, writtenIDs, renames); err != nil {
			summary.Errors = append(summary.Errors, ImportRowError{ID: "?", Msg: err.Error()})
		}
	}

	if opts.OnConflict == ImportErrorPolicy && len(collisions) > 0 {
		return summary, &ImportConflictError{Collisions: collisions}
	}
	return summary, nil
}

// remapImportedRefs re-points this import's links/superseded_by across
// renamed rows. Journaled as edits so state reconstruction sees the corrected
// graph, not the pre-remap ids the import entries recorded.
func (s *MemoryStore) remapImportedRefs(ctx context.Context, writtenIDs []string, renames map[string]string) error {
	for _, mid := range writtenIDs {
		mem, err := s.GetByID(ctx, mid)
		if err != nil {
			continue
		}
		before := mem.ToDict()
		changed := false
		for i, l := range mem.Links {
			if to, ok := renames[l.To]; ok {
				mem.Links[i].To = to
				changed = true
			}
		}
		if to, ok := renames[mem.SupersededBy]; ok {
			mem.SupersededBy = to
			changed = true
		}
		if !changed {
			continue
		}
		if err := s.UpdateMemory(ctx, mem, false); err != nil {
			return err
		}
		s.journalEntry("edit", mem.ID, before, mem.ToDict(),
			map[string]any{"import_remap": true})
	}
	return nil
}

func (s *MemoryStore) importOne(
	ctx context.Context,
	row map[string]any,
	opts ImportOpts,
	useVectors bool,
	summary *ImportSummary,
	collisions *[][2]string,
	renames map[string]string,
	writtenIDs *[]string,
) error {
	// `meta` carries the full ToDict() snapshot; row.id / row.text override.
	meta, _ := row["meta"].(map[string]any)
	if meta == nil {
		meta = map[string]any{}
	}
	if id, ok := row["id"].(string); ok && id != "" {
		meta["id"] = id
	}
	if txt, ok := row["text"].(string); ok && txt != "" {
		meta["text"] = txt
	}
	mem := MemoryFromDict(meta)
	if mem.ID == "" {
		return fmt.Errorf("missing id")
	}

	var vec []float32
	if useVectors {
		if raw, ok := row["vector"].([]any); ok {
			vec = make([]float32, len(raw))
			for i, x := range raw {
				if f, ok := x.(float64); ok {
					vec[i] = float32(f)
				}
			}
		}
	}

	existing, err := s.GetByID(ctx, mem.ID)
	hasExisting := err == nil
	if hasExisting {
		switch opts.OnConflict {
		case ImportSkip:
			summary.Skipped++
			return nil
		case ImportErrorPolicy:
			preview := existing.Text
			if len(preview) > 80 {
				preview = preview[:80]
			}
			*collisions = append(*collisions, [2]string{mem.ID, preview})
			summary.Skipped++
			return nil
		case ImportRename:
			oldID := mem.ID
			mem.ID = uuid.NewString()
			renames[oldID] = mem.ID
			if !opts.DryRun {
				if err := s.addImported(ctx, mem, vec); err != nil {
					return err
				}
				*writtenIDs = append(*writtenIDs, mem.ID)
			}
			summary.Renamed++
			return nil
		case ImportOverwrite:
			if !opts.DryRun {
				// Backend.Add upserts; embed/validate before replacing the row.
				if err := s.addImported(ctx, mem, vec); err != nil {
					return err
				}
				*writtenIDs = append(*writtenIDs, mem.ID)
			}
			summary.Overwritten++
			return nil
		}
	}

	if !opts.DryRun {
		if err := s.addImported(ctx, mem, vec); err != nil {
			return err
		}
		*writtenIDs = append(*writtenIDs, mem.ID)
	}
	summary.Imported++
	return nil
}

func (s *MemoryStore) addImported(ctx context.Context, mem Memory, vec []float32) error {
	// Record whether the FILE's vector was used before any re-embed, so the
	// journal reflects reality (a re-embedded row is not "preserved").
	vectorsPreserved := len(vec) > 0
	if len(vec) == 0 {
		// Re-embed from text.
		vecs, err := s.embedder.Embed(ctx, []string{mem.Text})
		if err != nil {
			return fmt.Errorf("embed: %w", err)
		}
		if len(vecs) != 1 {
			return fmt.Errorf("embed: expected one vector, got %d", len(vecs))
		}
		vec = vecs[0]
	}
	if len(vec) == 0 {
		return fmt.Errorf("empty import vector")
	}
	if dim := s.embedder.Dim(); dim > 0 && len(vec) != dim {
		return fmt.Errorf("import vector dimension %d does not match embedder dimension %d", len(vec), dim)
	}
	for _, v := range vec {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return fmt.Errorf("import vector must contain finite numbers")
		}
	}
	if mem.Links == nil {
		mem.Links = []Link{}
	}
	if mem.Tags == nil {
		mem.Tags = []string{}
	}
	if err := s.backend.Add(ctx, []vector.Item{{
		ID:        mem.ID,
		Content:   mem.Text,
		Embedding: vec,
		Metadata:  MemoryToMetadata(mem),
	}}); err != nil {
		return err
	}
	s.journalEntry("import", mem.ID, nil, mem.ToDict(), map[string]any{
		"vectors_preserved": vectorsPreserved,
	})
	return nil
}

// Undo reverses a single journal entry where possible. Returns true on success.
func (s *MemoryStore) Undo(ctx context.Context, e JournalEntry) (bool, error) {
	if s.journal == nil || e.Scope != s.journal.Scope {
		return false, nil
	}
	switch e.Op {
	case "remember":
		ok, err := s.Forget(ctx, e.ID)
		if err != nil || !ok {
			return ok, err
		}
		s.journalEntry("undo", e.ID, nil, nil, map[string]any{"of": e.TS, "of_op": e.Op})
		return true, nil

	case "forget":
		if e.Before == nil {
			return false, nil
		}
		if _, err := s.GetByID(ctx, e.ID); err == nil {
			// Already exists — refuse to clobber.
			return false, nil
		}
		mem := MemoryFromDict(e.Before)
		vecs, err := s.embedder.Embed(ctx, []string{mem.Text})
		if err != nil {
			return false, err
		}
		if err := s.backend.Add(ctx, []vector.Item{{
			ID:        mem.ID,
			Content:   mem.Text,
			Embedding: vecs[0],
			Metadata:  MemoryToMetadata(mem),
		}}); err != nil {
			return false, err
		}
		// Trash deletes through Forget, so undoing that entry brings the row
		// back — and a trash entry for a live memory is a recovery point that
		// recovers nothing, while making TrashRestore a no-op on the newer row.
		// Drop it; a plain forget has nothing to drop.
		if _, err := s.TrashPurge(mem.ID); err != nil {
			return false, err
		}
		s.journalEntry("undo", mem.ID, nil, mem.ToDict(), map[string]any{"of": e.TS, "of_op": e.Op})
		return true, nil

	case "edit":
		if e.Before == nil || e.After == nil {
			return false, nil
		}
		current, err := s.GetByID(ctx, e.ID)
		if err != nil {
			return false, nil // memory has since been forgotten
		}
		// Compare persisted representations: metadata rounds floating-point
		// fields, and a journal round-trip changes JSON numeric types.
		currentState := MemoryToMetadata(current)
		afterState := MemoryToMetadata(MemoryFromDict(e.After))
		for _, key := range []string{"last_accessed", "access_count"} {
			delete(currentState, key)
			delete(afterState, key)
		}
		if !reflect.DeepEqual(currentState, afterState) {
			return false, nil
		}
		restored := MemoryFromDict(e.Before)
		// Always re-embed: the edit may have changed the text, and
		// re-embedding unchanged text is harmless (matches Python).
		if err := s.UpdateMemory(ctx, restored, true); err != nil {
			return false, err
		}
		s.journalEntry("undo", e.ID, current.ToDict(), restored.ToDict(),
			map[string]any{"of": e.TS, "of_op": e.Op})
		return true, nil

	case "supersede":
		// Only reverse THIS supersede: if the memory has since been restored
		// and superseded by something else, Restore would undo that newer,
		// unrelated supersede instead.
		newID, _ := e.Meta["new_id"].(string)
		if newID == "" && e.After != nil {
			newID, _ = e.After["superseded_by"].(string)
		}
		cur, err := s.GetByID(ctx, e.ID)
		if err != nil || newID == "" || cur.SupersededBy != newID {
			return false, nil
		}
		ok, err := s.Restore(ctx, e.ID)
		if err != nil || !ok {
			return false, err
		}
		s.journalEntry("undo", e.ID, nil, nil, map[string]any{"of": e.TS, "of_op": e.Op})
		return true, nil

	case "restore":
		sid, _ := e.Meta["superseder_id"].(string)
		if sid == "" {
			return false, nil
		}
		if _, err := s.GetByID(ctx, sid); err != nil {
			return false, nil
		}
		if err := s.Supersede(ctx, e.ID, sid); err != nil {
			return false, err
		}
		s.journalEntry("undo", e.ID, nil, nil, map[string]any{"of": e.TS, "of_op": e.Op})
		return true, nil

	case "link":
		src, _ := e.Meta["src_id"].(string)
		dst, _ := e.Meta["dst_id"].(string)
		rel, _ := e.Meta["rel"].(string)
		if src == "" {
			src = e.ID
		}
		removed, err := s.unlinkRaw(ctx, src, dst, rel)
		if err != nil || len(removed) == 0 {
			return false, err
		}
		s.journalEntry("undo", e.ID, nil, nil, map[string]any{"of": e.TS, "of_op": e.Op})
		return true, nil

	case "unlink":
		src, _ := e.Meta["src_id"].(string)
		dst, _ := e.Meta["dst_id"].(string)
		if src == "" {
			src = e.ID
		}
		// A rel="" unlink may have removed several differently-typed edges;
		// meta["removed_rels"] records them. Entries written before that
		// field existed fall back to the single rel.
		var rels []string
		if raw, ok := e.Meta["removed_rels"].([]any); ok {
			for _, r := range raw {
				if s, ok := r.(string); ok {
					rels = append(rels, s)
				}
			}
		}
		if len(rels) == 0 {
			rel, _ := e.Meta["rel"].(string)
			if rel == "" {
				rel = RelRelated
			}
			rels = []string{rel}
		}
		addedAny := false
		for _, r := range rels {
			added, err := s.linkRaw(ctx, src, dst, r)
			if err != nil {
				if errors.Is(err, ErrNotFound) {
					return false, nil // an endpoint has since been forgotten
				}
				return false, err
			}
			if added {
				addedAny = true
			}
		}
		if !addedAny {
			return false, nil
		}
		s.journalEntry("undo", e.ID, nil, nil, map[string]any{"of": e.TS, "of_op": e.Op})
		return true, nil
	}
	// reflect / decay / import / export / undo themselves are not undoable.
	return false, nil
}
