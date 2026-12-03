from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_all_dashboard_views_render_without_exceptions():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    assert app.segmented_control[0].value == "Review"
    assert len(app.get("plotly_chart")) == 6

    for view, expected_charts in [
        ("Stress", 3),
        ("Portfolio", 4),
        ("Model", 3),
        ("About", 0),
    ]:
        app.segmented_control[0].set_value(view).run(timeout=60)
        assert not app.exception
        assert len(app.get("plotly_chart")) == expected_charts
