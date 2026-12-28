import json
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_saved_and_live_views():
    app = AppTest.from_file("../app/main.py", default_timeout=45).run()
    assert not app.exception
    b = json.loads(Path("docs/runs.json").read_text())["B"]["outputs"]
    assert app.metric[0].value == f"{b['width_m'] * 1e6:.1f} µm"
    app.number_input[0].set_value(90.0)
    app.number_input[1].set_value(1.2)
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert app.metric[0].value != f"{b['width_m'] * 1e6:.1f} µm"
    for page in (
        "Process map",
        "Search",
        "Experiment",
        "Transfer study",
        "Replication",
        "Printability (v2)",
        "Ti-6Al-4V (v2)",
        "UQ & BO (v2)",
        "Melt flow (v3)",
    ):
        app.segmented_control[0].set_value(page).run()
        assert not app.exception and not app.error
        if page == "Search":
            assert len(app.dataframe) == 3
            assert len(app.dataframe[1].value) == 3
            assert len(app.dataframe[2].value) == 18
        if page == "Replication":
            assert len(app.dataframe) == 1
            assert len(app.dataframe[0].value) == 14


def test_v3_surface_comparison():
    app = AppTest.from_file("../app/main.py", default_timeout=45).run()
    app.segmented_control[0].set_value("Melt flow (v3)").run()
    app.radio[0].set_value("Curvature study").run()
    assert not app.exception and not app.error
    assert len(app.dataframe[0].value) == 7
    app.radio[0].set_value("Moving grid").run()
    assert not app.exception and not app.error
    assert len(app.dataframe[0].value) == 7
    assert app.metric[2].value == "11.85 µm"
