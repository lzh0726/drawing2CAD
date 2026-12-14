"""Safe modeling-language policy for Zero-to-CAD CadQuery scripts inside bwrap."""
import ast
import re

MAX_CODE = 64_000

FORBIDDEN_CALLS = {
    "exec", "eval", "open", "compile", "input", "getattr", "setattr", "delattr",
    "globals", "locals", "vars", "breakpoint", "help", "dir", "memoryview",
    "exit", "quit", "__import__",
}

FORBIDDEN_ATTRS = {
    "exporters", "importers", "export", "exportStep", "exportStl", "exportBrep",
    "exportBin", "importStep", "importBrep", "read", "write", "system", "popen",
    "remove", "unlink", "mkdir", "rmdir", "subprocess", "pathlib",
}

ALLOWED_IMPORT_MODULES = {
    "cadquery", "math", "numpy", "copy", "dataclasses", "collections",
    "itertools", "functools", "typing",
}

ALLOWED_FROM_MODULES = {
    "cadquery": None,
    "cadquery.selectors": None,
    "math": None,
    "numpy": None,
    "copy": {"copy", "deepcopy"},
    "dataclasses": {"dataclass", "field", "asdict", "astuple", "replace"},
    "collections": {"namedtuple", "defaultdict", "Counter", "deque"},
    "itertools": None,
    "functools": {"partial", "reduce"},
    "typing": None,
    "types": {"SimpleNamespace"},
}


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        cq_blocks = [b for b in blocks if "cadquery" in b or "Workplane" in b]
        code = (cq_blocks[-1] if cq_blocks else blocks[-1]).strip()
    else:
        code = text.strip()
    if not code or len(code.encode("utf-8")) > MAX_CODE:
        raise ValueError("Code is empty or exceeds 64 KB.")
    return code + "\n"


def validate_code(code: str) -> None:
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if alias.name not in ALLOWED_IMPORT_MODULES and root != "cadquery":
                    raise ValueError(f"Unsupported import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level != 0 or mod not in ALLOWED_FROM_MODULES:
                raise ValueError(f"Unsupported from-import: {mod}")
            allow = ALLOWED_FROM_MODULES[mod]
            for alias in node.names:
                if alias.name == "*" or alias.name.startswith("__") or alias.name in FORBIDDEN_ATTRS:
                    raise ValueError(f"Forbidden imported symbol: {alias.name}")
                if allow is not None and alias.name not in allow:
                    raise ValueError(f"Unsupported symbol from {mod}: {alias.name}")
        elif isinstance(node, (ast.AsyncFunctionDef, ast.With, ast.AsyncWith,
                               ast.Global, ast.Nonlocal, ast.Delete)):
            raise ValueError(f"Unsupported construct: {type(node).__name__}")
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id in FORBIDDEN_CALLS:
                raise ValueError(f"Forbidden name: {node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr in FORBIDDEN_ATTRS:
                raise ValueError(f"Forbidden attribute: {node.attr}")
    if not any(isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id == "result"
               for n in ast.walk(tree)):
        raise ValueError("Assign the final CadQuery object to result.")
