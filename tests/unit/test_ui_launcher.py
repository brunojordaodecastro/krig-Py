from krigagem.ui import launcher


def test_launcher_uses_packaged_app_and_operational_defaults(monkeypatch) -> None:
    call = {}

    def fake_run_app(app, **options) -> None:
        call["app"] = app
        call["options"] = options

    monkeypatch.setattr(launcher, "run_app", fake_run_app)

    assert launcher.main([]) == 0
    assert call == {
        "app": "krigagem.ui.app:app",
        "options": {
            "host": "127.0.0.1",
            "port": 8768,
            "app_dir": None,
            "launch_browser": False,
            "dev_mode": False,
        },
    }


def test_launcher_accepts_host_port_and_browser(monkeypatch) -> None:
    call = {}
    monkeypatch.setattr(
        launcher,
        "run_app",
        lambda app, **options: call.update(app=app, options=options),
    )

    launcher.main(["--host", "0.0.0.0", "--port", "9000", "--open"])

    assert call["options"]["host"] == "0.0.0.0"
    assert call["options"]["port"] == 9000
    assert call["options"]["launch_browser"] is True
