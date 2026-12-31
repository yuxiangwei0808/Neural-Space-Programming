"""Run wiring code written by a language model and return the network it builds.

The code is parsed first and refused if it uses anything outside a small subset of Python (no imports, no while,
no try, no attribute access except list.append and a few math functions). It then runs in a separate interpreter
with limits on time, memory, output size and executed lines. The simulator is never reachable from the code.
"""
import ast
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

BUILTINS = dict(range=range, len=len, min=min, max=max, abs=abs, int=int, float=float, list=list, dict=dict,
                tuple=tuple, enumerate=enumerate, zip=zip, sum=sum, round=round)
MATH = {"sin", "cos", "tanh", "exp", "log", "sqrt", "pi", "floor", "ceil"}
FORBIDDEN = (ast.Import, ast.ImportFrom, ast.ClassDef, ast.With, ast.AsyncWith, ast.Global, ast.Nonlocal,
             ast.While, ast.Try, ast.Raise, ast.Delete, ast.Await, ast.Yield, ast.YieldFrom)
MAX_CHARACTERS = 90_000
MAX_LINES = 500_000


def inspect_program(source):
    if not isinstance(source, str) or len(source) > MAX_CHARACTERS:
        raise ValueError(f"Constructor must be at most {MAX_CHARACTERS} characters")
    tree = ast.parse(source)
    functions = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    if "build" not in functions:
        raise ValueError("Define build() returning the network dictionary")
    for node in ast.walk(tree):
        if isinstance(node, FORBIDDEN):
            raise ValueError(f"Forbidden syntax: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ValueError("Private names forbidden")
        if isinstance(node, ast.FunctionDef) and (node.decorator_list or node.name.startswith("_")):
            raise ValueError("Decorated or private functions forbidden")
        if isinstance(node, ast.Attribute):
            math_ok = isinstance(node.value, ast.Name) and node.value.id == "math" and node.attr in MATH
            if not math_ok and node.attr != "append":
                raise ValueError("Only list.append and declared math functions are allowed")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id not in BUILTINS and node.func.id not in functions:
                    raise ValueError("Unknown callable")
            elif not isinstance(node.func, ast.Attribute):
                raise ValueError("Indirect calls forbidden")
    return tree


def _materialize(source):
    tree = inspect_program(source)
    scope = {"__builtins__": BUILTINS, "math": math}
    counter = [0]

    def trace(frame, event, arg):
        if event == "line":
            counter[0] += 1
            if counter[0] > MAX_LINES:
                raise ValueError("Constructor line budget exhausted")
        return trace

    sys.settrace(trace)
    try:
        exec(compile(tree, "<constructor>", "exec"), scope)
        return scope["build"]()
    finally:
        sys.settrace(None)


def build(source):
    """Run wiring code in a limited child process and return a checked network dictionary."""
    from .network import compile_network
    wrapped = re.fullmatch(r"\x60{3}(?:python|py)?\s*\n(.*?)\n\x60{3}", source, re.S)
    if wrapped:
        source = wrapped[1]
    with TemporaryDirectory() as tmp:
        program, output = Path(tmp) / "program.txt", Path(tmp) / "out.json"
        program.write_text(source)
        child = subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()), str(program), str(output)],
                               cwd=tmp, env={"PATH": "/usr/bin:/bin", "TMPDIR": tmp}, stdin=subprocess.DEVNULL,
                               capture_output=True, timeout=12)
        if child.returncode:
            last = child.stderr.decode(errors="replace").strip().split("\n")[-1][:300]
            raise ValueError(f"constructor exit {child.returncode} {last}")
        spec = json.loads(output.read_text())
    compile_network(spec)
    return spec


if __name__ == "__main__":
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 ** 2, 512 * 1024 ** 2))
    resource.setrlimit(resource.RLIMIT_FSIZE, (8 * 1024 ** 2, 8 * 1024 ** 2))
    network = _materialize(Path(sys.argv[1]).read_text())
    Path(sys.argv[2]).write_text(json.dumps(network, allow_nan=False))
