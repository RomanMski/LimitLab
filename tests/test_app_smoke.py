from streamlit.testing.v1 import AppTest


def test_all_dashboard_views_render_without_exceptions():
    app = AppTest.from_file("app.py", default_timeout=60).run()
    assert not app.exception
    assert app.segmented_control[0].value == "Buyer Review"
    assert len(app.get("plotly_chart")) == 6

    for view, expected_charts in [
        ("Downside", 3),
        ("Portfolio", 4),
        ("Model Review", 3),
        ("Guide", 0),
    ]:
        app.segmented_control[0].set_value(view).run(timeout=60)
        assert not app.exception
        assert len(app.get("plotly_chart")) == expected_charts
