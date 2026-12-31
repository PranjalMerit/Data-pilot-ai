"""Abstract Syntax Tree (AST) security validator for generated Python code."""

import ast
from typing import Set


ALLOWED_MODULES: Set[str] = {
    "pandas",
    "numpy",
    "math",
    "datetime",
    "statistics",
    "json",
    "re",
    "collections",
    "itertools",
    "sklearn",
    "xgboost",
    "plotly",
}

FORBIDDEN_CALLS: Set[str] = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
    "input",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "dir",
    "breakpoint",
    "exit",
    "quit",
}


class SecurityViolationError(ValueError):
    """Raised when generated Python code violates sandbox security rules."""


class _SecurityVisitor(ast.NodeVisitor):
    """AST visitor enforcing module allowlists and blocking dangerous primitives."""

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root_pkg = alias.name.split(".")[0]
            if root_pkg not in ALLOWED_MODULES:
                raise SecurityViolationError(
                    f"Forbidden import '{alias.name}'. Only allowlisted data-science modules are permitted."
                )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level and node.level > 0:
            raise SecurityViolationError("Relative imports are forbidden in the sandbox.")
        if not node.module:
            raise SecurityViolationError("Empty import module is forbidden.")
        root_pkg = node.module.split(".")[0]
        if root_pkg not in ALLOWED_MODULES:
            raise SecurityViolationError(
                f"Forbidden import from '{node.module}'. Only allowlisted data-science modules are permitted."
            )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
            raise SecurityViolationError(
                f"Forbidden built-in call '{node.func.id}()' is not permitted in the sandbox."
            )
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr.startswith("__") and node.attr.endswith("__"):
            raise SecurityViolationError(
                f"Forbidden dunder attribute access '{node.attr}' is not permitted."
            )
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id.startswith("__") and node.id.endswith("__"):
            raise SecurityViolationError(
                f"Forbidden dunder identifier '{node.id}' is not permitted."
            )
        self.generic_visit(node)


class ASTSecurityValidator:
    """Validates Python source code against strict AST security rules before execution."""

    def validate(self, code: str) -> None:
        """Parse and validate `code`, raising SecurityViolationError on any violation."""
        if not code or not code.strip():
            raise SecurityViolationError("Submitted Python code is empty.")

        try:
            tree = ast.parse(code, mode="exec")
        except SyntaxError as exc:
            raise SecurityViolationError(f"Python syntax error: {exc}") from exc

        _SecurityVisitor().visit(tree)
