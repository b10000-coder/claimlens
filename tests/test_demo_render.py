import importlib.util
import sys
import types
from pathlib import Path

import pytest


def load_render():
    # The demo imports gradio at module level; a stub keeps this test free of that dependency.
    if "gradio" not in sys.modules:
        gr = types.ModuleType("gradio")

        class _Ctx:
            def __init__(self, *a, **k):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def __getattr__(self, name):
                return lambda *a, **k: _Ctx()

        for name in ("Blocks", "Row", "Markdown", "Textbox", "Radio", "Button", "Examples"):
            setattr(gr, name, _Ctx)
        sys.modules["gradio"] = gr
    pytest.importorskip("httpx")
    path = Path(__file__).parent.parent / "demo" / "gradio_app.py"
    spec = importlib.util.spec_from_file_location("gradio_app", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.render


def test_render_report():
    render = load_render()
    report = {
        "decomposition": "off",
        "timings_s": {"retrieve": 0.03, "verify": 1.2, "route": 0.0},
        "claims": [
            {
                "claim": "A causes B",
                "label": "CONFLICTING",
                "confidence": 0.71,
                "route": "human_review",
                "documents": [
                    {"label": "SUPPORTS", "confidence": 0.9, "title": "T1", "rationale": ["s1"]},
                    {"label": "REFUTES", "confidence": 0.71, "title": "T2", "rationale": []},
                ],
            }
        ],
    }
    md = render(report)
    assert "CONFLICTING" in md and "human review" in md and "_s1_" in md
    assert "verify 1.20s" in md and "route" not in md.split("Timings:")[1]
    assert render({"claims": [], "timings_s": {}}) == "No checkable claim found."
