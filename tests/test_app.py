"""Offline smoke test of the Streamlit app (issue #32): every tab renders without exceptions."""

from __future__ import annotations

from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setenv("ENERGY_RISK_OFFLINE", "1")
    # Keep the app's cache and route history out of the working tree.
    import history_store
    import live_gdelt

    monkeypatch.setattr(live_gdelt, "CACHE_DIRECTORY", tmp_path / "cache")
    monkeypatch.setattr(history_store, "DATABASE_PATH", tmp_path / "history.sqlite")


def _run(**sidebar) -> AppTest:
    app = AppTest.from_file(APP, default_timeout=180)
    app.run()
    for index, value in sidebar.get("selectboxes", {}).items():
        app.sidebar.selectbox[index].set_value(value)
        app.run()
    for index, value in sidebar.get("toggles", {}).items():
        app.sidebar.toggle[index].set_value(value)
        app.run()
    return app


def test_bundled_snapshot_renders_every_tab():
    app = _run(selectboxes={1: "South Asia"})
    assert not app.exception, [e.value for e in app.exception]
    assert len(app.tabs) == 8
    assert app.metric[0].label == "Route risk (weakest link)"


def test_replay_mode_renders_full_route_and_orchestrator():
    app = _run(toggles={1: True})
    assert not app.exception, [e.value for e in app.exception]
    assert any("Replay mode" in warning.value for warning in app.warning)
    assert app.metric[1].value == "3 / 3"  # Gulf -> Europe via Suez: every chokepoint scored
    assert any("Option" in frame.value.columns for frame in app.dataframe)


def test_unsupported_pair_stops_cleanly():
    app = _run(selectboxes={0: "South Asia", 1: "East Asia"})
    assert not app.exception
    assert any("not covered" in info.value for info in app.info)
