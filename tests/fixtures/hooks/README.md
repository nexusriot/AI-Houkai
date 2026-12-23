# Hook payloads, and what is known about each host

What `ai_houkai/hooks/harness.py` and `ai_houkai/data/opencode_plugin.js` rely
on. **Confirmed** means seen in the running host, **read** means taken from the
code the host ships, **not checked** means neither.

## `opencode/`: captured from OpenCode 2.2.5

Recorded on Linux by a plugin that wrote down everything it was given, with a
stub model behind it. Paths are replaced, and long texts and tool lists are cut.

| Assumption | Result |
|---|---|
| A user prompt arrives through `chat.message` | **Revised.** That is OpenCode 1. Version 2 has a session hook, `prompt`, with `prompt.text` |
| A turn ends with `session.idle` | **Revised.** Version 2 sends `session.execution.succeeded`, `.failed` or `.interrupted`, without a location |
| `session.deleted` names the session | Confirmed: `data.sessionID` |
| Compaction can be hooked | Confirmed: session hook `compaction`, with a `system` list |
| Text can be put before the model | Confirmed: what the `context` hook adds to `system` reaches the request |
| A plugin is `export default {id, setup}` in `plugins/` | Confirmed. An extra `server` key is ignored |
| Closing OpenCode ends the session | **Revised.** Only deleting it does, so the plugin also saves when it is unloaded |
| Interrupted and failed turns, and subagent sessions | Not checked: event names and `parentID` are read from the shipped code |
| OpenCode 1 | Not checked against a host: written from the types in `@opencode-ai/plugin` 1.4.3 |

## `cursor/`: written by hand from the code of Cursor 3.32.25

Field names and their order come from the hook runner in the editor and in
`cursor-agent` 2026.11.22. The values are made up. No hook has been run by a
signed-in Cursor yet.

| Assumption | Result |
|---|---|
| `~/.cursor/hooks.json` and `<project>/.cursor/hooks.json`, entries listed directly under the event | Read |
| `timeout` per entry, in seconds | Read; 60 when absent |
| `conversation_id` is in every payload, `workspace_roots` instead of `cwd` | Read |
| `beforeSubmitPrompt` blocks only on `"continue": false` | Read |
| `sessionStart` may answer `additional_context` | Read; dropped above 10,000 characters |
| `preCompact` exists | Read; it can only show a message |
| `sessionEnd` is final | **Revised.** It fires when a chat is closed, and a chat can be reopened, so its message count is kept |
| Which modes run no hooks | Not checked |
