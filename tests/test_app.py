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


def test_flow_explorer():
    app = AppTest.from_file("../app/main.py", default_timeout=45).run()
    app.segmented_control[0].set_value("3D flow (v4)").run()
    assert not app.exception and not app.error
    app.radio[1].set_value("Transverse").run()
    assert not app.exception
    app.radio[0].set_value("Before and after").run()
    assert not app.exception and not app.error
    assert len(app.dataframe[0].value) == 4
    app.radio[1].set_value(2024).run()
    assert not app.exception
    app.radio[0].set_value("Ray feedback").run()
    assert not app.exception and not app.error
    assert app.metric[2].value == "10.03 µm"
    app.radio[1].set_value("Coupling (%)").run()
    assert app.metric[2].value == "29.07 pp"
    app.radio[0].set_value("Liquid-only flow").run()
    assert not app.exception and not app.error
    assert len(app.get("plotly_chart")) == 1
    app.selectbox[0].set_value("Transverse").run()
    app.selectbox[1].set_value("Supplement").run()
    assert not app.exception and not app.error
    assert len(app.dataframe[1].value) == 12
    sections = next(tab for tab in app.tabs if tab.label == "Fusion sections")
    assert "Integrated beam" in sections.dataframe[0].value.columns
    assert len(sections.dataframe[1].value) == 27
    targets = next(tab for tab in app.tabs if tab.label == "V4 targets")
    assert len(targets.dataframe[0].value) == 5
    assert "Calibrated V4" in targets.dataframe[1].value.columns
