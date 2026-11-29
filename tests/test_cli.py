"""CLI smoke tests: every script parses its options (heavy imports live inside main)."""

import importlib.util
import re
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
# Rich forces colours on CI (e.g. GitHub Actions); strip ANSI codes before matching.
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "name",
    ["prepare_data", "eval_retrieval", "eval_rationale", "eval_verifier", "train_sft"],
)
def test_script_accepts_config_option(name):
    app = typer.Typer()
    app.command()(_load(name).main)
    result = CliRunner().invoke(app, ["--help"], env={"NO_COLOR": "1", "TERM": "dumb"})
    output = ANSI.sub("", result.output)
    assert result.exit_code == 0, output
    if name != "prepare_data":
        assert "--config" in output
