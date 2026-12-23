// ai-houkai plugin v1 — written by `ai-houkai-install-opencode --hooks`.
// Rerun that command to update it, `--remove-hooks` to remove it.
//
// Tells `ai-houkai-hook` when a prompt is sent, a turn ends, a session is
// compacted or a session goes away, and puts remembered context in front of
// the model. It decides nothing itself, and never throws: a memory plugin must
// not break a session.
import { spawn } from "node:child_process";

const CONFIG = /*config*/{"command": "ai-houkai-hook", "store": "", "collection": "opencode"}/*end*/;
const TIMEOUT_MS = 5000;

function hook(event, payload) {
  return new Promise((resolve) => {
    let timer;
    const done = (answer) => {
      clearTimeout(timer);
      resolve(answer);
    };
    try {
      const args = ["--harness", "opencode", "--event", event, "--collection", CONFIG.collection];
      if (CONFIG.store) args.push("--store", CONFIG.store);
      // Detached, so that a save already under way outlives OpenCode.
      const child = spawn(CONFIG.command, args, {
        stdio: ["pipe", "pipe", "ignore"], detached: true, windowsHide: true,
      });
      timer = setTimeout(() => {
        child.kill();
        done({});
      }, TIMEOUT_MS);
      let out = "";
      child.on("error", () => done({}));
      child.stdin.on("error", () => {});
      child.stdout.on("data", (chunk) => { out += chunk; });
      child.on("close", () => {
        try {
          done(JSON.parse(out) || {});
        } catch {
          done({});
        }
      });
      child.stdin.end(JSON.stringify(payload));
    } catch {
      done({});
    }
  });
}

// `isChild(id)` says whether a session belongs to a subagent, whose prompts
// come from the model and not from the user.
function tracker(cwd, isChild) {
  const sessions = new Map();
  const session = (id) => {
    let s = sessions.get(id);
    if (!s) {
      s = { unsaved: false, queue: Promise.resolve(), wakeup: undefined };
      s.child = Promise.resolve().then(() => isChild(id)).catch(() => false);
      sessions.set(id, s);
    }
    return s;
  };
  // One at a time and in order: a turn must not end before its prompt counts.
  const send = (id, event, extra) => {
    const s = session(id);
    s.queue = s.queue.then(async () => ((await s.child)
      ? {} : hook(event, { session_id: id, cwd, ...extra }))).catch(() => ({}));
    return s.queue;
  };
  const end = (id) => {
    const s = sessions.get(id);
    if (!s || !s.unsaved) return Promise.resolve();
    s.unsaved = false;
    return send(id, "session-end");
  };
  return {
    prompt(id, text) {
      if (!id || typeof text !== "string" || !text.trim()) return;
      session(id).unsaved = true;
      send(id, "prompt", { prompt: text });
    },
    // Events of every project reach every instance: act on our sessions only.
    stop(id) {
      if (sessions.has(id)) send(id, "stop");
    },
    async deleted(id) {
      await end(id);
      sessions.delete(id);
    },
    compact(id) {
      return id ? send(id, "pre-compact") : Promise.resolve({});
    },
    // Asked for once a session: text that changed between turns would defeat
    // the provider's prompt cache.
    async wakeup(id) {
      if (!id) return "";
      const s = session(id);
      s.wakeup = s.wakeup || send(id, "session-start");
      const { context } = await s.wakeup;
      return typeof context === "string" ? context : "";
    },
    // OpenCode is closing, which is not the end of a session but may be the
    // last we hear of it.
    close: () => Promise.all([...sessions.keys()].map(end)),
  };
}

// OpenCode 2
async function setup(ctx) {
  try {
    const t = tracker(ctx.location.directory, async (id) =>
      Boolean((await ctx.session.get({ sessionID: id }))?.parentID));
    const on = async (name, fn) => {
      try {
        await ctx.session.hook(name, async (e) => {
          try {
            await fn(e);
          } catch {}
        });
      } catch {}
    };
    await on("prompt", (e) => t.prompt(e.sessionID, e.prompt?.text));
    await on("context", async (e) => {
      const text = await t.wakeup(e.sessionID);
      if (text) e.system.push({ type: "text", text });
    });
    await on("compaction", async (e) => {
      const { context } = await t.compact(e.sessionID);
      if (context) e.system.push({ type: "text", text: context });
    });
    (async () => {
      try {
        for await (const e of ctx.event.subscribe({ types: [
          "session.execution.succeeded", "session.execution.failed",
          "session.execution.interrupted", "session.deleted"] })) {
          const id = e.data?.sessionID;
          if (e.type === "session.deleted") t.deleted(id);
          else t.stop(id);
        }
      } catch {}
    })();
    return async () => {
      await t.close();
    };
  } catch {
    return undefined;
  }
}

// OpenCode 1
async function server({ client, directory }) {
  const t = tracker(directory, async (id) =>
    Boolean((await client.session.get({ path: { id } }))?.data?.parentID));
  const safe = (fn) => async (input, output) => {
    try {
      await fn(input, output);
    } catch {}
  };
  return {
    "chat.message": safe((input, output) => t.prompt(input.sessionID, output.parts
      .filter((p) => p.type === "text" && !p.synthetic).map((p) => p.text).join("\n"))),
    "experimental.chat.system.transform": safe(async (input, output) => {
      const text = await t.wakeup(input.sessionID);
      if (text) output.system.push(text);
    }),
    "experimental.session.compacting": safe(async (input, output) => {
      const { context } = await t.compact(input.sessionID);
      if (context) output.context.push(context);
    }),
    event: safe(async ({ event }) => {
      if (event.type === "session.idle") t.stop(event.properties.sessionID);
      else if (event.type === "session.deleted") await t.deleted(event.properties.info.id);
    }),
  };
}

export default { id: "ai-houkai", setup, server };
