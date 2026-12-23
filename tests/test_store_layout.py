"""How the store is spread over modules, kept that way.

``MemoryStore`` is assembled from one mixin per concern. These rules keep the
pieces separate: no two define the same name, none reaches back into
``store.py``, and ``store.py`` does not grow back into one long file.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path

from ai_houkai.memory_system import MemoryStore

PACKAGE = Path(__file__).resolve().parents[1] / "ai_houkai" / "memory_system"
STORE_MAX_LINES = 1300
MODULE_MAX_LINES = 1300
# Modules above the mixins, which may use the finished store.
MAY_IMPORT_STORE = {"__init__.py", "async_store.py", "reflection.py"}


def test_no_name_is_defined_twice():
    owners = defaultdict(list)
    for cls in MemoryStore.__mro__[:-1]:
        for name in vars(cls):
            if not (name.startswith("__") and name.endswith("__")):
                owners[name].append(cls.__name__)
    assert {n: c for n, c in owners.items() if len(c) > 1} == {}


def test_modules_stay_readable():
    lines = {p.name: len(p.read_text(encoding="utf-8").splitlines())
             for p in PACKAGE.glob("*.py")}
    assert lines["store.py"] <= STORE_MAX_LINES
    assert {n: c for n, c in lines.items() if c > MODULE_MAX_LINES} == {}


def _runtime_store_imports(path: Path) -> list[int]:
    found = []

    def visit(node: ast.AST) -> None:
        if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.unparse(node.test):
            return
        if isinstance(node, ast.ImportFrom) and (
                (node.module or "").split(".")[-1] == "store"
                or any(a.name == "store" for a in node.names)):
            found.append(node.lineno)
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(ast.parse(path.read_text(encoding="utf-8")))
    return found


def test_mixins_do_not_import_the_store():
    found = {p.name: at for p in PACKAGE.glob("*.py")
             if p.name not in MAY_IMPORT_STORE and (at := _runtime_store_imports(p))}
    assert found == {}
