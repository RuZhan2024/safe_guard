import pytest

import safe_guard_ml


def test_version_is_set() -> None:
    assert safe_guard_ml.__version__ == "0.1.0"


def test_cli_version_command() -> None:
    typer_testing = pytest.importorskip("typer.testing")
    from safe_guard_ml.cli import app

    result = typer_testing.CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert "safe-guard-ml 0.1.0" in result.output
