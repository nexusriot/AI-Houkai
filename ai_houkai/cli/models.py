"""The language model a command was told to use, once consent is settled."""

from __future__ import annotations

from typing import Optional

from ai_houkai.cli.config import load_llm
from ai_houkai.llm import LLM, ExternalEndpointError, build_llm, require_consent


def configured_model(spec: Optional[str], accept_external: bool, *, max_tokens: int,
                     otherwise: str) -> LLM:
    """Build the model from *spec* or the config file.

    Raises ``ValueError`` when there is none, its package is missing, or it
    would send memories off this machine without the user's agreement.
    """
    cfg = load_llm()
    try:
        model = build_llm(spec or cfg.model, max_tokens=max_tokens)
        if model is None:
            raise ValueError(f"no model configured: pass --llm provider:model, or {otherwise}")
        require_consent(model, accept_external or cfg.allow_external)
    except (ExternalEndpointError, ImportError) as exc:
        raise ValueError(str(exc)) from exc
    return model
