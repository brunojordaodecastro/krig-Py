import ast
import hashlib
from pathlib import Path


PYTHON_ROOT = Path(__file__).resolve().parents[2]
R_REPOSITORY_ROOT = PYTHON_ROOT.parent / "app Krig" / "krigagem-R"
PRODUCTION_ROOTS = (PYTHON_ROOT / "src", PYTHON_ROOT / "apps", PYTHON_ROOT / "config")
TEXT_SUFFIXES = {".py", ".yml", ".yaml", ".toml", ".json"}
FORBIDDEN_PRODUCTION_TERMS = {
    "salvador",
    "curitiba",
    "regression_reference",
    "raster_reference",
    "moran_reference",
    "rpy2",
    "rscript",
}
APP_R_REFERENCE_SHA256 = "a82bf43bd2735c36cde7672ea66c565e1b971c59e6632364510d5db612cdf7ca"


def _production_files():
    for root in PRODUCTION_ROOTS:
        if root.exists():
            yield from (path for path in root.rglob("*") if path.is_file() and path.suffix in TEXT_SUFFIXES)


def test_reference_material_and_r_runtime_do_not_enter_production() -> None:
    findings = []
    for path in _production_files():
        content = path.read_text(encoding="utf-8").casefold()
        for term in FORBIDDEN_PRODUCTION_TERMS:
            if term in content:
                findings.append(f"{path.relative_to(PYTHON_ROOT)}: {term}")

    assert findings == []


def test_production_does_not_import_test_packages() -> None:
    findings = []
    for path in (PYTHON_ROOT / "src").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            if any(name == "tests" or name.startswith("tests.") for name in names):
                findings.append(str(path.relative_to(PYTHON_ROOT)))

    assert findings == []


def test_r_app_entrypoint_remains_at_frozen_baseline() -> None:
    digest = hashlib.sha256((R_REPOSITORY_ROOT / "app.R").read_bytes()).hexdigest()

    assert digest == APP_R_REFERENCE_SHA256
