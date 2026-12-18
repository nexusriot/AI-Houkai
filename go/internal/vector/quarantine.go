package vector

import (
	"compress/gzip"
	"crypto/sha256"
	"encoding/gob"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"strings"
	"time"

	chromem "github.com/philippgille/chromem-go"
)

// chromem-go's on-disk layout (v0.7.0 persistence.go): one subdirectory per
// collection named hash2hex(collection name), holding 00000000.gob (the
// collection name + metadata) and one <hash2hex(doc id)>.gob per document,
// each a single gob value, optionally gzip-compressed. Subdirectories inside
// a collection directory, and directories holding neither metadata nor
// documents, are skipped by its loader — which is what lets a quarantine/
// folder sit beside the files it was taken from.
const chromemMetadataFile = "00000000.gob"

type chromemCollectionMeta struct {
	Name     string
	Metadata map[string]string
}

// openPersistentDB opens the chromem store at path. chromem-go refuses to
// open the WHOLE store when any single file fails to decode (a document file
// truncated by a crash mid-write is enough), so on failure the undecodable
// files are moved into quarantine/ folders and the open is retried once.
func openPersistentDB(path, collection string) (*chromem.DB, error) {
	db, err := chromem.NewPersistentDB(path, false)
	if err == nil {
		return db, nil
	}
	moved, qerr := quarantineCorrupt(path, collection)
	if qerr != nil {
		log.Printf("ai-houkai vector: quarantine scan of %s failed: %v", path, qerr)
	}
	if moved == 0 {
		return nil, err
	}
	log.Printf("ai-houkai vector: WARNING: %d unreadable file(s) in %s moved to quarantine/ "+
		"(original open error: %v)", moved, path, err)
	return chromem.NewPersistentDB(path, false)
}

// decodeChromemFile decodes one persisted chromem value the way chromem-go
// reads it: gzip if the gzip magic is present, then a single gob value.
func decodeChromemFile(fp string, into any) error {
	f, err := os.Open(fp)
	if err != nil {
		return err
	}
	defer f.Close()
	magic := make([]byte, 2)
	if _, err := io.ReadFull(f, magic); err != nil {
		return err
	}
	if _, err := f.Seek(0, io.SeekStart); err != nil {
		return err
	}
	var r io.Reader = f
	if magic[0] == 0x1f && magic[1] == 0x8b {
		gz, err := gzip.NewReader(f)
		if err != nil {
			return err
		}
		defer gz.Close()
		r = gz
	}
	return gob.NewDecoder(r).Decode(into)
}

// quarantineCorrupt moves every chromem file under path that fails to decode
// into a quarantine/ folder and returns how many it moved. A corrupt metadata
// file of the backend's own collection is regenerated (its directory name is
// the hash of that name, so the name is known); any other collection whose
// metadata is unreadable is moved aside whole, since chromem-go cannot load a
// collection without its name.
func quarantineCorrupt(path, collection string) (int, error) {
	entries, err := os.ReadDir(path)
	if err != nil {
		return 0, err
	}
	moved := 0
	var errs []error
	for _, e := range entries {
		if !e.IsDir() || e.Name() == quarantineDir {
			continue
		}
		colDir := filepath.Join(path, e.Name())
		files, err := os.ReadDir(colDir)
		if err != nil {
			errs = append(errs, err)
			continue
		}
		for _, f := range files {
			name := f.Name()
			if f.IsDir() || !strings.HasSuffix(name, ".gob") {
				continue
			}
			fp := filepath.Join(colDir, name)
			if name == chromemMetadataFile {
				var meta chromemCollectionMeta
				if decodeChromemFile(fp, &meta) == nil && meta.Name != "" {
					continue
				}
				if e.Name() == chromemDirName(collection) {
					if err := moveToQuarantine(fp, colDir); err != nil {
						errs = append(errs, err)
						continue
					}
					moved++
					if err := writeCollectionMeta(fp, collection); err != nil {
						errs = append(errs, err)
					}
					continue
				}
				if err := moveToQuarantine(colDir, path); err != nil {
					errs = append(errs, err)
				} else {
					moved++
				}
				break
			}
			var doc chromem.Document
			if err := decodeChromemFile(fp, &doc); err == nil && doc.ID != "" {
				continue
			}
			if err := moveToQuarantine(fp, colDir); err != nil {
				errs = append(errs, err)
				continue
			}
			moved++
		}
	}
	return moved, errors.Join(errs...)
}

// chromemDirName mirrors chromem-go's hash2hex: the first 4 bytes of the
// SHA-256 of name, hex-encoded.
func chromemDirName(name string) string { return hash2hex(name) }

func writeCollectionMeta(fp, collection string) error {
	tmp := fp + ".tmp"
	f, err := os.OpenFile(tmp, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600)
	if err != nil {
		return err
	}
	if err := gob.NewEncoder(f).Encode(chromemCollectionMeta{
		Name: collection, Metadata: map[string]string{}}); err != nil {
		f.Close()
		return err
	}
	if err := f.Sync(); err != nil {
		f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	return os.Rename(tmp, fp)
}

// moveToQuarantine moves src (a file or a directory) into
// <parent>/quarantine/, never overwriting an earlier quarantined copy.
func moveToQuarantine(src, parent string) error {
	qdir := filepath.Join(parent, quarantineDir)
	if err := os.MkdirAll(qdir, 0o700); err != nil {
		return err
	}
	dst := filepath.Join(qdir, filepath.Base(src))
	if _, err := os.Lstat(dst); err == nil {
		dst = fmt.Sprintf("%s.%d", dst, time.Now().UnixNano())
	}
	log.Printf("ai-houkai vector: quarantining unreadable %s -> %s", src, dst)
	return os.Rename(src, dst)
}

func hash2hex(name string) string {
	h := sha256.Sum256([]byte(name))
	return hex.EncodeToString(h[:4])
}
