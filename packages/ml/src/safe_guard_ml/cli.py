"""``sg-ml`` command-line entry point. Pipeline stages are added milestone by milestone."""

import typer

import safe_guard_core
import safe_guard_ml

app = typer.Typer(help="Safe Guard ML pipeline.", no_args_is_help=True)


@app.command()
def version() -> None:
    """Print package versions."""
    typer.echo(f"safe-guard-ml {safe_guard_ml.__version__}")
    typer.echo(f"safe-guard-core {safe_guard_core.__version__}")


@app.callback()
def main() -> None:
    """Safe Guard ML pipeline."""


if __name__ == "__main__":
    app()
