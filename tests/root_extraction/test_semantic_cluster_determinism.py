from __future__ import annotations

import ast
from pathlib import Path


def test_fuzzy_cluster_initialization_uses_fixed_seed() -> None:
    module_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "enochian_lm"
        / "root_extraction"
        / "utils"
        / "semantic_search.py"
    )
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    wrapper = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_run_fuzzy_cmeans"
    )
    call = next(
        node
        for node in ast.walk(wrapper)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "cmeans"
    )
    keywords = {keyword.arg: keyword.value for keyword in call.keywords}

    assert isinstance(keywords.get("seed"), ast.Name)
    assert keywords["seed"].id == "FUZZY_CLUSTER_SEED"
