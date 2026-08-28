from __future__ import annotations

import argparse

from shiny import run_app


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="krigagem-ui",
        description="Inicia a interface Python do App de Krigagem.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument(
        "--open",
        action="store_true",
        dest="launch_browser",
        help="Abre o navegador depois de iniciar o servidor.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if not 0 <= args.port <= 65535:
        _parser().error("a porta deve estar entre 0 e 65535")
    run_app(
        "krigagem.ui.app:app",
        host=args.host,
        port=args.port,
        app_dir=None,
        launch_browser=args.launch_browser,
        dev_mode=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
