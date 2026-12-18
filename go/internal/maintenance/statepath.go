package maintenance

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
)

// StatePathFor derives the per-store state file from the configured
// statePath, mirroring Python's ai_houkai.maintenance.state.state_path_for
// exactly so Python and Go tickers on one store share one state file.
//
// Run history belongs to one collection in one store: a single shared file
// let whichever ticker ran first stamp last_decay_at/last_purge_at for every
// other collection, which then never got decay, TTL purge or trash
// retention. key = sha256("<realpath(expanduser(storePath))>\n<collection>")
// hex[:12]; the file becomes <dir>/<stem>.<key><suffix or .json>. The lock
// file is derived from the state path, so it follows.
func StatePathFor(statePath, storePath, collection string) string {
	if statePath == "" {
		return statePath
	}
	p := expandUser(statePath)
	if storePath == "" || collection == "" {
		return p
	}
	ident := realPath(expandUser(storePath)) + "\n" + collection
	sum := sha256.Sum256([]byte(ident))
	key := hex.EncodeToString(sum[:])[:12]
	dir, name := filepath.Split(p)
	stem, suffix := pySplitSuffix(name)
	if suffix == "" {
		suffix = ".json"
	}
	return dir + stem + "." + key + suffix
}

// pySplitSuffix splits a file name like pathlib's PurePath.stem/.suffix: a
// leading dot does not start a suffix (".state" has none), and neither does
// a trailing dot.
func pySplitSuffix(name string) (stem, suffix string) {
	i := strings.LastIndex(name, ".")
	if i <= 0 || i == len(name)-1 || strings.TrimLeft(name[:i], ".") == "" {
		return name, ""
	}
	return name[:i], name[i:]
}

func expandUser(p string) string {
	if p == "~" || strings.HasPrefix(p, "~/") {
		if home, err := os.UserHomeDir(); err == nil {
			return filepath.Join(home, strings.TrimPrefix(p, "~"))
		}
	}
	return p
}

// realPath mirrors Python's os.path.realpath (non-strict): absolute, with
// symlinks resolved for the longest existing prefix and the remainder joined
// on lexically.
func realPath(p string) string {
	abs, err := filepath.Abs(p)
	if err != nil {
		return p
	}
	rest := ""
	cur := abs
	for {
		if resolved, err := filepath.EvalSymlinks(cur); err == nil {
			if rest == "" {
				return resolved
			}
			return filepath.Join(resolved, rest)
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			return abs
		}
		if rest == "" {
			rest = filepath.Base(cur)
		} else {
			rest = filepath.Join(filepath.Base(cur), rest)
		}
		cur = parent
	}
}
