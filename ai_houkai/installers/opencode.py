"""
OpenCode installer for the AI-Houkai MCP server.

Registers `ai-houkai-mcp` in OpenCode's config so the agent gains a persistent
memory. OpenCode (sst/opencode) uses its own `mcp` schema — distinct from the
`mcpServers` block used by Claude/Cursor: each server is an entry under `mcp`
with `type: "local"`, a `command` *array*, an `environment` object, and an
`enabled` flag.

    ~/.config/opencode/opencode.json   global (all projects)
    <project>/opencode.json            project-scoped

Library use:

    from ai_houkai.installers import OpenCodeInstaller

    inst = OpenCodeInstaller(memory_path="~/.ai_houkai/.chroma")
    inst.install()                # patch ~/.config/opencode/opencode.json
    inst.print_config()           # preview the JSON block
    inst.verify()                 # smoke-test the server
    print(inst.agents_snippet())  # AGENTS.md content

CLI use (also exposed as the `ai-houkai-install-opencode` console script):

    python -m ai_houkai.installers.opencode --install
    python -m ai_houkai.installers.opencode --project       # ./opencode.json
    python -m ai_houkai.installers.opencode --hooks         # save sessions automatically
    python -m ai_houkai.installers.opencode --remove-hooks
    python -m ai_houkai.installers.opencode --verify
    python -m ai_houkai.installers.opencode --agents

Everything that is not OpenCode-specific — the merge-and-write install, the
preview, verify, and the argparse front end — lives in
:class:`ai_houkai.installers.common.JSONConfigInstaller`.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import ClassVar, Optional

from ai_houkai.installers.common import (
    DEFAULT_MEMORY_PATH,
    MEMORY_GUIDE,
    MEMORY_GUIDE_HOOKS,
    SERVER_NAME,
    JSONConfigInstaller,
    report_hook_command,
    resolve_hook_command,
    warn_unsupported_ingest,
)

GLOBAL_CONFIG_PATH  = os.path.expanduser("~/.config/opencode/opencode.json")
PROJECT_CONFIG_PATH = "opencode.json"
DEFAULT_COLLECTION  = "opencode"
CONFIG_SCHEMA_URL   = "https://opencode.ai/config.json"
# OpenCode has no hooks file: it loads every module in its plugin directory.
GLOBAL_HOOKS_PATH   = os.path.expanduser("~/.config/opencode/plugins/ai-houkai.js")
PROJECT_HOOKS_PATH  = os.path.join(".opencode", "plugins", "ai-houkai.js")
PLUGIN_MARKER       = "// ai-houkai plugin v"

# Re-exported from common so `from ai_houkai.installers.opencode import
# DEFAULT_MEMORY_PATH` keeps working; the values are shared across clients.
__all__ = [
    "CONFIG_SCHEMA_URL",
    "AGENTS_SNIPPET",
    "DEFAULT_COLLECTION",
    "DEFAULT_MEMORY_PATH",
    "GLOBAL_CONFIG_PATH",
    "OpenCodeInstaller",
    "PROJECT_CONFIG_PATH",
    "SERVER_NAME",
]


# OpenCode reads project/global instructions from AGENTS.md.
AGENTS_SNIPPET = f"## Memory (AI-Houkai MCP)\n\n{MEMORY_GUIDE}"
AGENTS_HOOKS_SNIPPET = f"## Memory (AI-Houkai MCP)\n\n{MEMORY_GUIDE_HOOKS}"


@dataclass
class OpenCodeInstaller(JSONConfigInstaller):
    """Register the AI-Houkai MCP server with OpenCode."""

    client_name:         ClassVar[str] = "OpenCode"
    slug:                ClassVar[str] = "opencode"
    config_key:          ClassVar[str] = "mcp"
    default_collection:  ClassVar[str] = DEFAULT_COLLECTION
    global_config_path:  ClassVar[str] = GLOBAL_CONFIG_PATH
    project_config_path: ClassVar[str] = PROJECT_CONFIG_PATH
    global_hooks_path:   ClassVar[str] = GLOBAL_HOOKS_PATH
    project_hooks_path:  ClassVar[str] = PROJECT_HOOKS_PATH
    preview_hint:        ClassVar[str] = (
        "Then restart OpenCode — '{server_name}' tools become available "
        "to the agent.")
    installed_hint:      ClassVar[str] = "Restart OpenCode to load the memory tools."
    snippet_flag:        ClassVar[str] = "agents"
    snippet_help:        ClassVar[str] = "Print an AGENTS.md memory-usage snippet"
    snippet_heading:     ClassVar[str] = "AGENTS.md snippet"
    snippet:             ClassVar[str] = AGENTS_SNIPPET
    hooks_snippet:       ClassVar[str] = AGENTS_HOOKS_SNIPPET

    def config_defaults(self) -> dict:
        return {"$schema": CONFIG_SCHEMA_URL}

    def build_mcp_block(self) -> dict:
        return {
            "type":        "local",
            "command":     [self.mcp_command],
            "enabled":     True,
            "environment": self.build_env(),
        }

    def build_plugin(self) -> str:
        """The plugin module, pointed at this store."""
        source = resources.files("ai_houkai.data").joinpath(
            "opencode_plugin.js").read_text("utf-8")
        # JSON is also a JavaScript literal, so any path is quoted correctly.
        config = json.dumps({"command": resolve_hook_command(),
                             "store": os.path.expanduser(self.memory_path),
                             "collection": self.collection})
        return re.sub(r"/\*config\*/.*?/\*end\*/", lambda _: config, source, count=1)

    def _installed_plugin(self) -> str | None:
        """What is in our place, or None; ValueError when it is not ours."""
        try:
            text = Path(self.hooks_path).read_text("utf-8")
        except FileNotFoundError:
            return None
        if not text.startswith(PLUGIN_MARKER):
            raise ValueError(f"{self.hooks_path} was not written by this installer — "
                             "move it, then re-run")
        return text

    def install_hooks(self) -> str:
        self._installed_plugin()
        path = Path(self.hooks_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # The suffix keeps OpenCode, which watches the directory, from loading it.
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(self.build_plugin(), "utf-8")
        os.replace(tmp, path)
        return self.hooks_path

    def remove_hooks(self) -> bool:
        if self._installed_plugin() is None:
            return False
        os.unlink(self.hooks_path)
        return True

    def _verify_hooks(self, stream) -> None:
        try:
            text = self._installed_plugin()
        except ValueError as exc:
            print(f"  warn {exc}", file=stream)
            return
        if text is None:
            print("  info hooks not installed (optional): --hooks", file=stream)
            return
        if text == self.build_plugin():
            print(f"  ok   plugin installed: {self.hooks_path}", file=stream)
        else:
            print(f"  warn {self.hooks_path} is from another version or for another "
                  "store — rerun --hooks", file=stream)
        report_hook_command(stream)
        warn_unsupported_ingest(self.client_name, stream)

    @staticmethod
    def agents_snippet() -> str:
        return AGENTS_SNIPPET


def _main(argv: Optional[list] = None) -> int:
    return OpenCodeInstaller.main(argv)


if __name__ == "__main__":
    raise SystemExit(_main())
