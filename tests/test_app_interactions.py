from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_stress_buttons_change_and_clear_the_scenario():
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.segmented_control[0].set_value("Stress").run(timeout=60)

    app.button[0].click().run(timeout=60)
    assert not app.exception
    assert [slider.value for slider in app.slider[:4]] == [-25, -5.0, 45, 400]

    app.button[1].click().run(timeout=60)
    assert not app.exception
    assert [slider.value for slider in app.slider[:4]] == [0, 0.0, 0, 0]


def test_buyer_selection_and_portfolio_switch_rerun_cleanly():
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.selectbox[1].set_value("BalticBuild Projects sp. z o.o.").run(timeout=60)
    assert not app.exception

    app.segmented_control[0].set_value("Portfolio").run(timeout=60)
    app.toggle[0].set_value(False).run(timeout=60)
    assert not app.exception
    assert app.toggle[0].value is False
