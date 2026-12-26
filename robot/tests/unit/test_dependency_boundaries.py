import ast
from pathlib import Path

ROOT = Path(__file__).parents[2]


def _tutor_imports(directory: Path) -> set[str]:
    imports: set[str] = set()
    for path in directory.rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(
                    alias.name
                    for alias in node.names
                    if alias.name.startswith("tutor.")
                )
            elif (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.startswith("tutor.")
            ):
                imports.add(node.module)
    return imports


def test_domain_has_no_outward_tutor_dependencies() -> None:
    imports = _tutor_imports(ROOT / "tutor/domain")
    assert all(module.startswith("tutor.domain") for module in imports)


def test_application_does_not_import_adapters_api_or_runtime() -> None:
    imports = _tutor_imports(ROOT / "tutor/application")
    forbidden = ("tutor.adapters", "tutor.api", "tutor.runtime")
    assert not any(module.startswith(forbidden) for module in imports)


def test_ports_do_not_import_adapters_or_frameworks() -> None:
    imports = _tutor_imports(ROOT / "tutor/ports")
    assert all(module.startswith("tutor.ports") for module in imports)


def test_api_does_not_import_concrete_adapters() -> None:
    imports = _tutor_imports(ROOT / "tutor/api")
    assert not any(module.startswith("tutor.adapters") for module in imports)
