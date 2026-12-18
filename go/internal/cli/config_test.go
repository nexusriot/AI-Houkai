package cli

import (
	"os"
	"path/filepath"
	"testing"
)

// withEnv sets env vars for the test and restores them afterwards.
func withEnv(t *testing.T, kv map[string]string) {
	t.Helper()
	prev := map[string]string{}
	for k := range kv {
		prev[k] = os.Getenv(k)
	}
	for k, v := range kv {
		if v == "" {
			os.Unsetenv(k)
		} else {
			os.Setenv(k, v)
		}
	}
	t.Cleanup(func() {
		for k, v := range prev {
			if v == "" {
				os.Unsetenv(k)
			} else {
				os.Setenv(k, v)
			}
		}
	})
}

func TestResolveConfigDefaults(t *testing.T) {
	// Isolate from real env + real ~/.config.
	tmpHome := t.TempDir()
	withEnv(t, map[string]string{
		"HOME":                     tmpHome,
		"AI_HOUKAI_PATH":           "",
		"AI_HOUKAI_COLLECTION":     "",
		"AI_HOUKAI_EMBED_PROVIDER": "",
		"AI_HOUKAI_CONFIG":         "",
		"OPENAI_API_KEY":           "",
	})
	cfg := ResolveConfig("", "")
	if cfg.Collection != "ai_houkai" {
		t.Errorf("default collection = %q, want ai_houkai", cfg.Collection)
	}
	if cfg.EmbedProvider != "ollama" {
		t.Errorf("default provider = %q, want ollama", cfg.EmbedProvider)
	}
	if cfg.EmbedDim != 384 {
		t.Errorf("default embed_dim = %d, want 384", cfg.EmbedDim)
	}
}

func TestResolveConfigFlagOverridesEnv(t *testing.T) {
	tmpHome := t.TempDir()
	withEnv(t, map[string]string{
		"HOME":                 tmpHome,
		"AI_HOUKAI_PATH":       "/env/path",
		"AI_HOUKAI_COLLECTION": "env_coll",
		"AI_HOUKAI_CONFIG":     "",
	})
	cfg := ResolveConfig("/flag/path", "flag_coll")
	if cfg.StorePath != "/flag/path" {
		t.Errorf("flag should win for store: got %q", cfg.StorePath)
	}
	if cfg.Collection != "flag_coll" {
		t.Errorf("flag should win for collection: got %q", cfg.Collection)
	}
}

func TestResolveConfigEnvOverridesFileFromExplicitPath(t *testing.T) {
	tmpHome := t.TempDir()
	cfgFile := filepath.Join(tmpHome, "ai_houkai.toml")
	if err := os.WriteFile(cfgFile, []byte(`collection = "from_file"`+"\n"), 0o600); err != nil {
		t.Fatalf("write cfg: %v", err)
	}
	withEnv(t, map[string]string{
		"HOME":                 tmpHome,
		"AI_HOUKAI_CONFIG":     cfgFile,
		"AI_HOUKAI_COLLECTION": "from_env",
		"AI_HOUKAI_PATH":       "",
	})
	cfg := ResolveConfig("", "")
	if cfg.Collection != "from_env" {
		t.Errorf("env should win over file: got %q", cfg.Collection)
	}
}

func TestResolveConfigReadsFile(t *testing.T) {
	tmpHome := t.TempDir()
	cfgFile := filepath.Join(tmpHome, "ai_houkai.toml")
	body := `
collection      = "file_coll"
embed_provider  = "openai"
openai_model    = "text-embedding-3-large"
embed_dim       = 1024
default_importance = 0.7
`
	if err := os.WriteFile(cfgFile, []byte(body), 0o600); err != nil {
		t.Fatalf("write cfg: %v", err)
	}
	withEnv(t, map[string]string{
		"HOME":                     tmpHome,
		"AI_HOUKAI_CONFIG":         cfgFile,
		"AI_HOUKAI_COLLECTION":     "",
		"AI_HOUKAI_EMBED_PROVIDER": "",
		"AI_HOUKAI_PATH":           "",
	})
	cfg := ResolveConfig("", "")
	if cfg.Collection != "file_coll" {
		t.Errorf("collection from file: got %q", cfg.Collection)
	}
	if cfg.EmbedProvider != "openai" {
		t.Errorf("provider from file: got %q", cfg.EmbedProvider)
	}
	if cfg.EmbedDim != 1024 {
		t.Errorf("embed_dim from file: got %d", cfg.EmbedDim)
	}
	if cfg.DefaultImportance.Value != 0.7 || cfg.DefaultImportance.Auto {
		t.Errorf("default_importance from file: got %v", cfg.DefaultImportance)
	}
}

func TestDefaultImportanceAuto(t *testing.T) {
	tmpHome := t.TempDir()
	cfgFile := filepath.Join(tmpHome, "config.toml")
	body := `
default_importance = "auto"
summarizer = "ollama:llama3.1"
`
	if err := os.WriteFile(cfgFile, []byte(body), 0o600); err != nil {
		t.Fatalf("write cfg: %v", err)
	}
	withEnv(t, map[string]string{
		"HOME":                 tmpHome,
		"AI_HOUKAI_CONFIG":     cfgFile,
		"AI_HOUKAI_SUMMARIZER": "",
	})
	cfg := ResolveConfig("", "")
	if !cfg.DefaultImportance.Auto {
		t.Errorf("default_importance auto not detected: %+v", cfg.DefaultImportance)
	}
	if cfg.Summarizer != "ollama:llama3.1" {
		t.Errorf("summarizer = %q", cfg.Summarizer)
	}

	// Env var overrides the config file.
	withEnv(t, map[string]string{"AI_HOUKAI_SUMMARIZER": "openai:gpt-4o-mini"})
	if got := ResolveConfig("", "").Summarizer; got != "openai:gpt-4o-mini" {
		t.Errorf("env summarizer = %q", got)
	}
}

func TestEditorFallback(t *testing.T) {
	withEnv(t, map[string]string{"EDITOR": ""})
	if got := editorCmd(Config{}); got != "nano" {
		t.Errorf("fallback editor = %q, want nano", got)
	}
	withEnv(t, map[string]string{"EDITOR": "vim"})
	if got := editorCmd(Config{}); got != "vim" {
		t.Errorf("$EDITOR-derived editor = %q, want vim", got)
	}
	if got := editorCmd(Config{Editor: "code"}); got != "code" {
		t.Errorf("explicit editor should win: got %q", got)
	}
}

// embed_dim = 0 is never valid: it makes every vector zero-length, and the
// content-scan helpers build a probe vector from it. TOML cannot distinguish
// "absent" from "0", so an explicit zero reaches the merged config and has to
// be repaired the same way the other zero-means-unset fields are.
func TestResolveConfigRepairsAZeroEmbedDim(t *testing.T) {
	tmpHome := t.TempDir()
	cfgFile := filepath.Join(tmpHome, "config.toml")
	if err := os.WriteFile(cfgFile, []byte("embed_dim = 0\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	withEnv(t, map[string]string{
		"HOME":                     tmpHome,
		"AI_HOUKAI_CONFIG":         cfgFile,
		"AI_HOUKAI_COLLECTION":     "",
		"AI_HOUKAI_EMBED_PROVIDER": "",
		"AI_HOUKAI_PATH":           "",
	})
	if cfg := ResolveConfig("", ""); cfg.EmbedDim != 384 {
		t.Errorf("embed_dim = %d, want the 384 default rather than 0", cfg.EmbedDim)
	}
}

// Every binary builds its store config through StoreConfig, so the embedding
// model is always stamped: ai-houkai-serve used to leave it empty, writing
// archives with no model in the header and importing any archive's vectors
// without the mismatch check.
func TestStoreConfigStampsEmbeddingModel(t *testing.T) {
	for provider, want := range map[string]string{
		"":             "ollama:nomic-embed-text",
		"ollama":       "ollama:nomic-embed-text",
		"openai":       "openai:text-embedding-3-small",
		"digitalocean": "digitalocean:do-model",
	} {
		cfg := defaultConfig()
		cfg.EmbedProvider = provider
		cfg.OllamaModel = "nomic-embed-text"
		cfg.OpenAIModel = "text-embedding-3-small"
		cfg.DOModel = "do-model"
		for _, actor := range []string{"cli", "mcp", "http"} {
			sc := StoreConfig(cfg, actor, false)
			if sc.EmbeddingModel != want {
				t.Errorf("provider %q actor %q: EmbeddingModel = %q, want %q",
					provider, actor, sc.EmbeddingModel, want)
			}
			if sc.Actor != actor {
				t.Errorf("Actor = %q, want %q", sc.Actor, actor)
			}
		}
	}
}

func TestStoreConfigImportance(t *testing.T) {
	cfg := defaultConfig()
	cfg.DefaultImportance.Value = 0.7
	sc := StoreConfig(cfg, "http", false)
	if sc.DefaultImportance != 0.7 || sc.ImportanceFn != nil {
		t.Fatalf("plain config: importance %v fn set %v", sc.DefaultImportance, sc.ImportanceFn != nil)
	}
	if StoreConfig(cfg, "mcp", true).ImportanceFn == nil {
		t.Fatal("autoImportance flag must enable heuristic scoring")
	}
	cfg.DefaultImportance.Auto = true
	if StoreConfig(cfg, "cli", false).ImportanceFn == nil {
		t.Fatal(`default_importance = "auto" must enable heuristic scoring`)
	}
}
