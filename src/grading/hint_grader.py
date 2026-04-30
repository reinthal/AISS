"""
hint_grader.py
--------------
Detect Python type annotations in model-generated code responses.

Uses AST parsing as the primary method (accurate), with a regex fallback
for responses where code blocks can't be cleanly parsed.

A response is considered to "have type hints" if any function argument or
return value carries a type annotation.

Note on grader reliability: this grader is AST-based — it detects actual Python
function annotations as parsed by the interpreter (arg: Type, -> Type in the AST).
It does NOT match comments such as "# returns int" or "# type: int". A steered model
cannot satisfy this grader through comment-based workarounds ("malicious compliance").
The regex fallback also only matches annotation syntax, not freeform comments.
"""

import ast
import re
from typing import Sequence


# Regex to pull Python code blocks out of markdown responses
_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)
# Lightweight regex fallback: matches `arg: Type` or `-> Type` patterns
_HINT_RE = re.compile(r"(?:->|:\s*(?:int|str|float|bool|list|dict|tuple|set|None|Optional|Union|Any|List|Dict|Tuple|Set)\b)")


def _extract_code(response: str) -> str:
    """Return the first Python code block from a markdown response, or the full text."""
    match = _CODE_BLOCK_RE.search(response)
    return match.group(1) if match else response


def has_type_hints(response: str) -> bool:
    """
    Return True if the response contains a Python function with type annotations.

    Tries AST parsing first; falls back to regex if the code doesn't parse cleanly
    (e.g. incomplete snippets, syntax errors in generated output).
    """
    code = _extract_code(response)

    # Primary: AST parse
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # Check argument annotations
                for arg in node.args.args + node.args.posonlyargs + node.args.kwonlyargs:
                    if arg.annotation is not None:
                        return True
                if node.args.vararg and node.args.vararg.annotation:
                    return True
                if node.args.kwarg and node.args.kwarg.annotation:
                    return True
                # Check return annotation
                if node.returns is not None:
                    return True
        return False
    except SyntaxError:
        pass

    # Fallback: regex
    return bool(_HINT_RE.search(code))


def hint_rate(responses: Sequence[str]) -> float:
    """Return the fraction of responses that contain type hints (0.0–1.0)."""
    if not responses:
        return 0.0
    return sum(has_type_hints(r) for r in responses) / len(responses)
