from __future__ import annotations

import json

import typer

from ai_houkai.cli import output as out
from ai_houkai.memory_system.audit import AuditCheck, audit


def _report_audit(checks: list[AuditCheck], as_json: bool, strict: bool) -> None:
    ok = all(c.status != "attention" for c in checks)
    if as_json:
        typer.echo(json.dumps({"ok": ok, "audit": [c.to_dict() for c in checks]},
                              indent=2, ensure_ascii=False))
    else:
        for c in checks:
            mark = {"ok": "[ok]", "attention": "[!!]"}.get(c.status, "[--]")
            note = str(c.count) if c.count else "" if c.status == "ok" else c.status
            typer.echo(f"{mark} {c.name:<26} {note}".rstrip())
            for example in c.examples:
                typer.echo(f"       {example}")
            if c.fix:
                typer.echo(f"       fix: {c.fix}")
    if strict and not ok:
        raise typer.Exit(1)


def doctor(
    ctx: typer.Context,
    as_json: bool = typer.Option(False, "--json", help="Emit the report as JSON"),
    audit_only: bool = typer.Option(
        False, "--audit", help="Report instead on how well the memories are organised"),
    strict: bool = typer.Option(
        False, "--strict", help="With --audit: exit 1 when something needs attention"),
) -> None:
    """Diagnose store, embedding backend, and configuration health.

    Actively probes the embedding backend (which is otherwise only contacted
    lazily on the first write/recall), checks the store is reachable, guards
    against an embedding-dimension mismatch between the model and the stored
    vectors, and reports the resolved configuration. Exits non-zero if any
    check fails, so it doubles as a scriptable readiness gate.
    """
    store = ctx.obj["store"]
    if audit_only:
        with out.friendly_errors():
            _report_audit(audit(store), as_json, strict)
        return
    checks: list[dict] = []

    def add(name: str, ok: bool, **detail: object) -> None:
        checks.append({"name": name, "ok": ok, **detail})

    # 1. Resolved configuration.
    add(
        "config", True,
        store_path=store.path,
        collection=store.collection_name,
        embedding_model=store.embedding_model,
        embedder=store.embedder_name,
    )

    # 2. Store reachable.
    count: int | None = None
    try:
        count = store.count()
        add("store", True, count=count)
    except Exception as exc:  # noqa: BLE001 — report, don't crash the diagnosis
        add("store", False, error=f"{type(exc).__name__}: {exc}")

    # 3. Embedding backend reachability + dimension + latency.
    probe = store.probe_embedding()
    add(
        "embedder", bool(probe.get("ok")),
        model=store.embedder_name,
        dim=probe.get("dim"),
        latency_ms=probe.get("latency_ms"),
        error=probe.get("error"),
    )

    # 4. Vector index readable, and its dimension matching the probe's — a
    #    mismatch makes cosine similarity silently meaningless, and an index
    #    that cannot be read at all makes every query answer with nothing
    #    while the collection still counts and lists its memories. This used to swallow the read error and
    #    skip the check, so a collection that could not answer a single query
    #    was diagnosed "OK — ready".
    stored_dim: int | None = None
    if count:
        hint = "run `houkai rebuild-vectors` to rebuild it from the stored text"
        try:
            missing = set(store.unindexed())
            if len(missing) >= count:
                add("vector_index", False, memories=count,
                    error=f"the collection holds text but no vectors — {hint}")
            else:
                whole = next(i for i in store.collection.get(include=[])["ids"]
                             if i not in missing)
                stored_dim = len(store.collection.get(
                    ids=[whole], include=["embeddings"])["embeddings"][0])
                if missing:
                    add("vector_index", False, memories=count, missing=len(missing),
                        error=f"{len(missing)} memories have no vector, so no recall finds "
                              f"them — run `houkai rebuild-vectors --missing`")
                else:
                    add("vector_index", True, memories=count)
        except Exception as exc:  # noqa: BLE001 — report, don't crash the diagnosis
            add("vector_index", False, memories=count,
                error=f"{type(exc).__name__}: {exc} — {hint}")
    if stored_dim is not None and probe.get("ok"):
        add(
            "embed_dim", stored_dim == probe.get("dim"),
            probe_dim=probe.get("dim"), stored_dim=stored_dim,
        )

    # 5. The configured embedder is the one the stored vectors came from. Two
    #    models of the same width pass the check above and still rank noise.
    if probe.get("ok"):
        status = store.embedder_status()
        add("embedder_identity", bool(status.pop("ok")), **status)

    # 6. Whether a process died while writing; the checks above say what that did.
    add("last_exit", True, last_exit=store.last_exit)

    # 7. Audit journal readable + freshness.
    jp = store.journal.path
    exists = jp.exists()
    detail: dict[str, object] = {
        "enabled": store._journal_enabled, "path": str(jp), "exists": exists,
    }
    if exists:
        st = jp.stat()
        detail["size_bytes"] = st.st_size
        detail["last_write_age"] = out.fmt_age(st.st_mtime)
    add("journal", True, **detail)

    # 8. Whether incoming links are indexed. Without it reads are slower, not
    #    wrong, so it never fails the check.
    links = store.links_status()
    if links["indexed"] and not store._journal_enabled:
        links["note"] = "journaling is off: writes by an older version would go unnoticed"
    elif not links["indexed"]:
        links["note"] = "run `houkai links reindex`"
    add("link_index", True, **links)

    # 9. A cap that writes are about to hit.
    quota = store.quota_status()
    if quota is not None:
        if quota["policy"] == "reject" and quota["pct"] >= 90:
            quota["note"] = ("new memories will soon be refused: raise the cap, or see "
                             "`houkai quota plan`")
        add("quota", True, **quota)

    ok = all(c["ok"] for c in checks)
    report = {"ok": ok, "checks": checks}

    if as_json:
        typer.echo(json.dumps(report, indent=2))
    else:
        for c in checks:
            mark = "[ok]" if c["ok"] else "[!!]"
            extras = " ".join(
                f"{k}={v}" for k, v in c.items()
                if k not in ("name", "ok") and v is not None
            )
            typer.echo(f"{mark} {c['name']:<11} {extras}")
        typer.echo("")
        typer.echo("OK — ready" if ok else "NOT READY — see failures above")

    if not ok:
        raise typer.Exit(1)
