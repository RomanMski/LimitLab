from streamlit.testing.v1 import AppTest


def test_all_dashboard_views_render_without_exceptions():
    app = AppTest.from_file("app.py", default_timeout=60).run()
    assert not app.exception
    assert app.segmented_control[0].value == "Start Here"
    assert len(app.get("plotly_chart")) == 0

    for view, expected_charts in [
        ("Underwrite", 6),
        ("Stress Lab", 3),
        ("Portfolio", 4),
        ("Model & Trust", 3),
    ]:
        app.segmented_control[0].set_value(view).run(timeout=60)
        assert not app.exception
        assert len(app.get("plotly_chart")) == expected_charts
