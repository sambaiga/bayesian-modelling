"""The library imports no application: every import of ``application`` points from the application to ``bayes``."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _imported_modules(path: Path) -> set[str]:
    """Dotted names that a source file imports, absolute imports only."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module)
        elif isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
    return found


def test_the_library_never_imports_an_application():
    offenders = {
        str(path.relative_to(ROOT)): sorted(
            name for name in _imported_modules(path) if name.split(".")[0] == "application"
        )
        for path in (ROOT / "bayes").rglob("*.py")
    }
    assert {file: names for file, names in offenders.items() if names} == {}


def test_every_module_of_the_applications_belongs_to_a_study_or_the_diagrams():
    studies = {"battery", "agriculture", "diagrams"}
    present = {path.name for path in (ROOT / "application").iterdir() if path.is_dir() and path.name != "__pycache__"}
    assert present == studies
