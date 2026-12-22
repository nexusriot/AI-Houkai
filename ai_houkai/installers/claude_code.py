"""
Claude Code installer for the AI-Houkai MCP server.

Registers `ai-houkai-mcp` with the Claude Code CLI so it launches the memory
MCP server automatically. Claude Code reads MCP servers from `~/.claude.json`
(user scope) or a project-level `.mcp.json` — NOT from settings.json, which
has no `mcpServers` key. The installer therefore prefers the supported
interface (`claude mcp add --scope user`), falling back to editing the
config file directly when the `claude` CLI is not on PATH.

Library use:

    from ai_houkai.installers import ClaudeCodeInstaller

    inst = ClaudeCodeInstaller(memory_path="~/.ai_houkai/.chroma")
    inst.install()                # register (CLI or ~/.claude.json)
    inst.install(scope="project") # register in ./.mcp.json
    inst.print_config()           # preview the JSON block
    inst.verify()                 # smoke-test the server + CLI
    print(inst.claudemd_snippet())

CLI use (also exposed as the `ai-houkai-install-claude-code` console script):

    python -m ai_houkai.installers.claude_code --install
    python -m ai_houkai.installers.claude_code --install --project
    python -m ai_houkai.installers.claude_code --hooks          # save sessions automatically
    python -m ai_houkai.installers.claude_code --remove-hooks
    python -m ai_houkai.installers.claude_code --verify
    python -m ai_houkai.installers.claude_code --claudemd
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Optional

from ai_houkai.installers.common import (
    DEFAULT_MEMORY_PATH,
    HOOK_SCRIPT,
    MEMORY_GUIDE,
    MEMORY_GUIDE_HOOKS,
    SERVER_NAME,
    add_profile_option,
    load_json,
    merge_server_block,
    profile_env,
    resolve_hook_command,
    resolve_mcp_command,
    verify_server,
    write_json,
)


DEFAULT_CONFIG_PATH  = os.path.expanduser("~/.claude.json")
PROJECT_CONFIG_PATH  = ".mcp.json"
DEFAULT_COLLECTION   = "claude_code"
# Hooks, unlike MCP servers, do live in settings.json.
DEFAULT_SETTINGS_PATH = os.path.expanduser("~/.claude/settings.json")
PROJECT_SETTINGS_PATH = os.path.join(".claude", "settings.json")
# Claude Code event → (ai-houkai-hook event, seconds before it is killed)
HOOK_EVENTS = {
    "Stop":         ("stop", 10),
    "SessionEnd":   ("session-end", 10),
    "PreCompact":   ("pre-compact", 30),
    "SessionStart": ("session-start", 5),
}

# DEFAULT_MEMORY_PATH and SERVER_NAME are re-exported from common — the store
# path and server name are shared by every client, not Claude-Code-specific.
__all__ = [
    "CLAUDEMD_SNIPPET",
    "ClaudeCodeInstaller",
    "DEFAULT_COLLECTION",
    "DEFAULT_CONFIG_PATH",
    "DEFAULT_MEMORY_PATH",
    "PROJECT_CONFIG_PATH",
    "SERVER_NAME",
]


# The CLAUDE.md wrapper around the client-agnostic guide in common.py.
# Keeping the body shared is what stopped the three installers' copies
# drifting apart (this one had already lost the `edit` rows).
CLAUDEMD_SNIPPET = f"## Memory (AI-Houkai MCP)\n\n{MEMORY_GUIDE}"
CLAUDEMD_HOOKS_SNIPPET = f"## Memory (AI-Houkai MCP)\n\n{MEMORY_GUIDE_HOOKS}"


def _is_ours(entry: object) -> bool:
    return isinstance(entry, dict) and HOOK_SCRIPT in str(entry.get("command", ""))


def _without_our_hooks(settings: dict, path: str) -> dict:
    """*settings* minus every entry that runs our hook, and minus any list or
    object that held nothing else. Raises ValueError on a shape we do not
    know, rather than rewriting a file we do not understand."""
    hooks = settings.get("hooks")
    if hooks is None:
        return dict(settings)
    if not isinstance(hooks, dict) or not all(isinstance(g, list) for g in hooks.values()):
        raise ValueError(f"{path}: \"hooks\" does not have the expected layout — "
                         f"fix it, then re-run")
    kept: dict = {}
    for event, groups in hooks.items():
        out = []
        for group in groups:
            entries = group.get("hooks") if isinstance(group, dict) else None
            if isinstance(entries, list) and any(map(_is_ours, entries)):
                entries = [e for e in entries if not _is_ours(e)]
                if not entries:
                    continue
                group = {**group, "hooks": entries}
            out.append(group)
        if out or not groups:
            kept[event] = out
    result = {k: v for k, v in settings.items() if k != "hooks"}
    if kept or not hooks:
        result = {k: (kept if k == "hooks" else v) for k, v in settings.items()}
    return result


@dataclass
class ClaudeCodeInstaller:
    """Register the AI-Houkai MCP server with Claude Code."""

    memory_path: str = DEFAULT_MEMORY_PATH
    collection:  str = DEFAULT_COLLECTION
    # Direct-write fallback target for scope="user" (used when the `claude`
    # CLI is not on PATH). Claude Code's user-scope MCP servers live in
    # ~/.claude.json — settings.json has no mcpServers key.
    config_path: str = DEFAULT_CONFIG_PATH
    server_name: str = SERVER_NAME
    extra_env:   dict = field(default_factory=dict)
    settings_path: str = DEFAULT_SETTINGS_PATH   # where the hooks go

    @property
    def mcp_command(self) -> str:
        return resolve_mcp_command()

    def build_env(self) -> dict:
        return {
            "AI_HOUKAI_PATH":       self.memory_path,
            "AI_HOUKAI_COLLECTION": self.collection,
            **self.extra_env,
        }

    def build_mcp_block(self) -> dict:
        return {
            "type":    "stdio",
            "command": self.mcp_command,
            "args":    [],
            "env":     self.build_env(),
        }

    def build_settings_block(self) -> dict:
        return {"mcpServers": {self.server_name: self.build_mcp_block()}}

    def install(
        self,
        *,
        scope: str = "user",
        overwrite_unparseable: bool = False,
    ) -> str:
        """Register the MCP server with Claude Code. Returns a description of
        what was written (a command line or a config file path).

        Prefers `claude mcp add --scope …` (the supported interface, robust
        to config-layout changes); falls back to editing the config file
        directly when the `claude` CLI is not on PATH: ~/.claude.json for
        scope="user", ./.mcp.json for scope="project".
        """
        if scope not in ("user", "project"):
            raise ValueError(f"scope must be 'user' or 'project', got {scope!r}")
        if shutil.which("claude"):
            return self._install_via_cli(scope)
        return self._install_direct(
            scope, overwrite_unparseable=overwrite_unparseable)

    def _install_via_cli(self, scope: str) -> str:
        """Register through `claude mcp add`. Re-adds if already present."""
        # `claude mcp add` refuses to overwrite an existing entry — remove
        # first so install() is idempotent. Failure (not registered) is fine.
        subprocess.run(
            ["claude", "mcp", "remove", "--scope", scope, self.server_name],
            capture_output=True, text=True, timeout=15,
        )
        # The server name MUST precede the --env options: `-e/--env <env...>`
        # is variadic and would swallow a following bare name, leaving
        # `commandOrUrl` missing and the add failing with rc=1.
        cmd = ["claude", "mcp", "add", "--scope", scope, self.server_name]
        for key, value in self.build_env().items():
            cmd += ["--env", f"{key}={value}"]
        cmd += ["--", self.mcp_command]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if result.returncode != 0:
            raise RuntimeError(
                f"`claude mcp add` failed (rc={result.returncode}): "
                f"{result.stderr.strip() or result.stdout.strip()}"
            )
        return f"claude mcp add --scope {scope} {self.server_name}"

    def _install_direct(self, scope: str, *, overwrite_unparseable: bool) -> str:
        """Merge the server block into the config file Claude Code reads."""
        path = self.config_path if scope == "user" else PROJECT_CONFIG_PATH
        return merge_server_block(
            path, "mcpServers", self.server_name, self.build_mcp_block(),
            overwrite_unparseable=overwrite_unparseable,
        )

    def build_hooks_block(self) -> dict:
        """The ``hooks`` object for settings.json."""
        env = " ".join([
            f"AI_HOUKAI_PATH={shlex.quote(os.path.expanduser(self.memory_path))}",
            f"AI_HOUKAI_COLLECTION={shlex.quote(self.collection)}"])
        script = shlex.quote(resolve_hook_command())
        return {event: [{"hooks": [{
            "type": "command", "timeout": timeout,
            "command": f"{env} {script} --event {name} --harness claude-code",
        }]}] for event, (name, timeout) in HOOK_EVENTS.items()}

    def install_hooks(self) -> str:
        """Save and offer memory on Claude Code's lifecycle events, without the
        model having to decide to. Replaces an earlier install and leaves every
        other hook alone. Returns the file written."""
        settings = _without_our_hooks(load_json(self.settings_path), self.settings_path)
        hooks = dict(settings.get("hooks") or {})
        for event, groups in self.build_hooks_block().items():
            hooks[event] = [*hooks.get(event, []), *groups]
        return write_json(self.settings_path, {**settings, "hooks": hooks})

    def remove_hooks(self) -> bool:
        """Undo :meth:`install_hooks`; False when there was nothing to remove."""
        before = load_json(self.settings_path)
        after = _without_our_hooks(before, self.settings_path)
        if after == before:
            return False
        write_json(self.settings_path, after)
        return True

    def _verify_hooks(self, stream) -> None:
        try:
            found = load_json(self.settings_path).get("hooks") or {}
        except ValueError as exc:
            print(f"  warn {exc}", file=stream)
            return
        ours = [e for e in HOOK_EVENTS if HOOK_SCRIPT in json.dumps(found.get(e, []))]
        if not ours:
            print("  info hooks not installed (optional): --hooks", file=stream)
            return
        missing = [e for e in HOOK_EVENTS if e not in ours]
        print(f"  {'warn' if missing else 'ok  '} hooks registered in "
              f"{self.settings_path}: {', '.join(ours)}"
              + (f" (missing {', '.join(missing)})" if missing else ""), file=stream)
        command = resolve_hook_command()
        if os.path.isabs(command) or shutil.which(command):
            print(f"  ok   {HOOK_SCRIPT} found", file=stream)
        else:
            print(f"  warn {HOOK_SCRIPT} is not on PATH", file=stream)

    def print_config(self, *, stream=sys.stdout) -> None:
        print("\nRegister with the Claude Code CLI (preferred):\n", file=stream)
        print(f"    claude mcp add --scope user {self.server_name} "
              f"--env AI_HOUKAI_PATH={self.memory_path} "
              f"--env AI_HOUKAI_COLLECTION={self.collection} "
              f"-- {self.mcp_command}\n", file=stream)
        print(f"Or paste this into the `mcpServers` block of {self.config_path} "
              f"(user scope)\nor a project's .mcp.json:\n", file=stream)
        print(json.dumps(self.build_settings_block(), indent=2), file=stream)

    def verify(self, *, stream=sys.stdout) -> bool:
        """Smoke-test: console script present, server module importable, and
        the *target* store (memory_path/collection) reachable. Returns True
        on success."""
        ok = verify_server(
            memory_path=self.memory_path,
            collection=self.collection,
            stream=stream,
        )

        if shutil.which("claude"):
            try:
                result = subprocess.run(
                    ["claude", "mcp", "list"],
                    capture_output=True, text=True, timeout=15,
                )
                if self.server_name in result.stdout:
                    print("  ok   registered in `claude mcp list`", file=stream)
                else:
                    print("  warn not yet in `claude mcp list` — run install first",
                          file=stream)
            except Exception:
                pass
        else:
            print("  warn `claude` CLI not on PATH", file=stream)
        self._verify_hooks(stream)
        return ok

    @staticmethod
    def claudemd_snippet() -> str:
        return CLAUDEMD_SNIPPET


def _main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="ai-houkai-install-claude-code",
        description="Register the AI-Houkai MCP server with Claude Code.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--install", action="store_true",
                    help="Register the MCP server (claude mcp add, or the "
                         "config file directly if the CLI is missing)")
    ap.add_argument("--project", action="store_true",
                    help="Register at project scope (./.mcp.json) instead of user")
    ap.add_argument("--memory-path", default=DEFAULT_MEMORY_PATH, metavar="PATH",
                    help=f"ChromaDB directory (default: {DEFAULT_MEMORY_PATH})")
    ap.add_argument("--collection", default=DEFAULT_COLLECTION,
                    help=f"Collection name (default: {DEFAULT_COLLECTION})")
    ap.add_argument("--config", default=DEFAULT_CONFIG_PATH,
                    help="Path to the user-scope config for the direct-write "
                         f"fallback (default: {DEFAULT_CONFIG_PATH})")
    ap.add_argument("--hooks", action="store_true",
                    help="Save session checkpoints and show remembered context at "
                         "session start, through Claude Code hooks")
    ap.add_argument("--remove-hooks", action="store_true",
                    help="Remove those hooks and nothing else")
    ap.add_argument("--settings", default=None, metavar="PATH",
                    help="settings.json for the hooks (default: "
                         f"{DEFAULT_SETTINGS_PATH}, or ./{PROJECT_SETTINGS_PATH} "
                         "with --project)")
    add_profile_option(ap)
    ap.add_argument("--verify", action="store_true",
                    help="Smoke-test the MCP server")
    ap.add_argument("--claudemd", action="store_true",
                    help="Print a CLAUDE.md memory-usage snippet")
    args = ap.parse_args(argv)

    scope = "project" if args.project else "user"
    inst = ClaudeCodeInstaller(
        memory_path=args.memory_path,
        collection=args.collection,
        config_path=args.config,
        extra_env=profile_env(args.profile),
        settings_path=args.settings or (PROJECT_SETTINGS_PATH if args.project
                                        else DEFAULT_SETTINGS_PATH),
    )

    print("\nAI-Houkai · Claude Code installer")
    print(f"  Scope       : {scope}")
    print(f"  Memory path : {inst.memory_path}")
    print(f"  MCP command : {inst.mcp_command}\n")
    if args.hooks and args.remove_hooks:
        print("  err  choose one of --hooks and --remove-hooks")
        return 1

    if args.verify:
        ok = inst.verify()
        if not ok:
            return 1

    if args.claudemd:
        print("\n── CLAUDE.md snippet ─────────────────────────────────────\n")
        print(CLAUDEMD_HOOKS_SNIPPET if args.hooks else inst.claudemd_snippet())
        print("\n──────────────────────────────────────────────────────────\n")

    if args.hooks or args.remove_hooks:
        try:
            if args.remove_hooks:
                removed = inst.remove_hooks()
                print("  hooks removed from " + inst.settings_path if removed
                      else "  no AI-Houkai hooks in " + inst.settings_path)
            else:
                print(f"  hooks written: {inst.install_hooks()}")
                print("  takes effect in the next Claude Code session\n")
        except ValueError as exc:
            print(f"  err  {exc}")
            return 1

    if args.install:
        try:
            written = inst.install(scope=scope)
        except (RuntimeError, ValueError) as exc:
            print(f"  err  {exc}")
            return 1
        print(f"  registered via: {written}")
        print("  verify:  claude mcp list\n")
    elif not (args.verify or args.claudemd or args.hooks or args.remove_hooks):
        inst.print_config()
        print("  Run with --install to register this automatically.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
