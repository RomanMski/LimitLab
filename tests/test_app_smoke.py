from streamlit.testing.v1 import AppTest


def test_all_dashboard_views_render_without_exceptions():
    app = AppTest.from_file("app.py", default_timeout=60).run()
    assert not app.exception
    assert len(app.get("plotly_chart")) == 4

    for view, expected_charts in [("Stress Lab", 3), ("Portfolio", 3), ("Model Card", 2)]:
        app.segmented_control[0].set_value(view).run(timeout=60)
        assert not app.exception
        assert len(app.get("plotly_chart")) == expected_charts
