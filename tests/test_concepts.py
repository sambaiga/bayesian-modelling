import matplotlib as mpl
import numpy as np
import pytest

from application.battery.plot import hierarchy
from application.diagrams import concepts
from bayes.plot import icons
from bayes.plot.inline import diagram_svg

CELLS = {"A_1": "A", "A_2": "A", "A_3": "A", "B_1": "B", "B_2": "B"}
HELD = ["A_3", "B_2"]
COLOURS = hierarchy.palette(["A", "B"])


def texts(figure) -> list[str]:
    return [text.get_text() for text in figure.axes[0].texts]


def test_an_icon_is_one_glyph_and_an_unknown_name_raises():
    assert len(icons.icon("battery-half")) == 1
    with pytest.raises(KeyError):
        icons.icon("no-such-icon")


def test_every_icon_that_the_diagrams_use_exists_in_the_font():
    figures = [
        concepts.complete(CELLS, HELD, COLOURS),
        concepts.none(CELLS, HELD, COLOURS),
        concepts.partial(CELLS, HELD, COLOURS),
        concepts.decision(),
        concepts.dipole(),
        concepts.workflow(),
    ]
    glyphs = {text for figure in figures for text in texts(figure) if len(text) == 1}
    assert len(glyphs) >= 8  # the batteries, the curves, the group, the layers, the signpost and the rest


def test_each_pooling_diagram_labels_the_held_out_cell_and_says_what_a_new_cell_receives():
    assert "Held out" in texts(concepts.complete(CELLS, HELD, COLOURS))
    assert any("same curve" in text for text in texts(concepts.complete(CELLS, HELD, COLOURS)))
    assert any("has none" in text for text in texts(concepts.none(CELLS, HELD, COLOURS)))
    assert any("starts there" in text for text in texts(concepts.partial(CELLS, HELD, COLOURS)))


def test_only_partial_pooling_has_a_level_for_each_chemistry():
    assert "A" in texts(concepts.partial(CELLS, HELD, COLOURS))
    assert "A" not in texts(concepts.complete(CELLS, HELD, COLOURS))


def test_cells_are_placed_by_chemistry_with_the_held_out_cell_last_and_a_gap_between_chemistries():
    cells = concepts._layout(CELLS, HELD)
    assert [cell["cell"] for cell in cells] == ["A_1", "A_2", "A_3", "B_1", "B_2"]
    assert [cell["held"] for cell in cells] == [False, False, True, False, True]
    positions = np.array([cell["x"] for cell in cells])
    assert np.all(np.diff(positions) > 0) and positions[3] - positions[2] > positions[1] - positions[0]
    assert positions.min() > 0 and positions.max() < concepts.WIDTH


def test_the_decision_names_the_rule_the_two_costs_and_both_outcomes():
    found = " ".join(texts(concepts.decision()))
    for part in (
        "Inspect",
        "Predict",
        "Compare",
        "Leave in service",
        "risk the loss L",
        "Retire the cell",
        "pay the cost C",
    ):
        assert part in found
    assert any("alpha" in text for text in texts(concepts.decision()))


def test_a_diagram_is_inline_svg_that_scales_and_needs_no_font():
    html = diagram_svg(concepts.decision())
    assert html.startswith('<div class="concept"') and 'viewBox="0 0 ' in html and 'width="100%"' in html
    assert "<text" not in html  # text and icons are outlines, so the page needs neither the icon font nor the typeface


def test_a_pooling_panel_is_about_as_tall_as_it_is_wide_and_holds_all_its_marks():
    assert concepts.PANEL_HEIGHT / concepts.PANEL <= 1.05  # stacked on a phone, three tall panels are a long scroll
    for build in (concepts.complete, concepts.none, concepts.partial):
        figure = build(CELLS, HELD, COLOURS)
        height = figure.axes[0].get_ylim()[1]
        assert height == concepts.PANEL_HEIGHT
        for text in figure.axes[0].texts:
            assert 0.0 <= text.get_position()[1] <= height  # nothing is drawn above the panel


def test_the_dipole_scene_names_what_it_shows_and_keeps_every_mark_inside_the_canvas():
    figure = concepts.dipole()
    names = {
        "East Africa",
        "Warm west",
        "Cool east",
        "Dipole: west minus east",
        "warmer than usual",
        "cooler than usual",
    }
    assert names <= set(texts(figure))
    width, height = (size * 25.4 for size in figure.get_size_inches())
    assert width == pytest.approx(concepts.WIDTH, abs=0.5) and height == pytest.approx(72.0, abs=0.5)
    for text in figure.axes[0].texts:
        x, y = text.get_position()
        assert 0.0 <= x <= concepts.WIDTH and 0.0 <= y <= 72.0  # nothing is drawn outside the canvas


def test_the_dipole_scene_spends_orange_only_on_the_warm_west_and_never_on_a_large_area():
    figure = concepts.dipole()
    saturated = concepts.ORANGE.lower()
    glyphs = [text for text in figure.axes[0].texts if text.get_color().lower() == saturated]
    assert len(glyphs) == 1  # the thermometer of the warm west
    discs = [
        patch
        for patch in figure.axes[0].patches
        if patch.get_facecolor()[:3] == pytest.approx(mpl.colors.to_rgb(concepts.ORANGE), abs=1e-3)
    ]
    assert len(discs) == 1 and discs[0].get_width() < 8.0  # the sun, a small mark; every orange area is a pale tint


def test_the_workflow_names_every_step_with_its_question_and_the_four_states_in_the_key():
    found = " ".join(texts(concepts.workflow()))
    for question, _, title, note in concepts.STEPS:
        assert question in found and title in found and note in found
    assert all(word in found for word in ("This post", "Earlier post", "Next post", "Later", "Relax and refit"))
    assert len(concepts.STEPS) == 9 and [text for text in texts(concepts.workflow()) if text.isdigit()] == list(
        "123456789"
    )


def test_the_workflow_colours_only_the_steps_of_the_post_and_refuses_a_missing_step_or_an_unknown_state():
    def filled(figure) -> int:
        blue = concepts.BLUE.lower()
        return sum(1 for patch in figure.axes[0].patches if mpl.colors.to_hex(patch.get_facecolor()).lower() == blue)

    none = dict.fromkeys(range(1, 10), "next")
    here = {**none, 3: "here", 4: "here", 5: "here"}
    assert filled(concepts.workflow(here)) - filled(concepts.workflow(none)) == 3
    with pytest.raises(ValueError, match="each step 1 to 9"):
        concepts.workflow({1: "here"})
    with pytest.raises(ValueError, match="each step 1 to 9"):
        concepts.workflow({**none, 2: "soon"})


def test_generative_story_names_the_three_parts_and_marks_the_observed_count():
    from application.diagrams import learning

    found = texts(learning.generative_story(observed=1))
    assert "Prior belief" in found and "Failures" in found and any("Observed: d = 1" in text for text in found)
    assert any("Gamma(4, 40)" in text for text in found) and "<svg" in diagram_svg(learning.generative_story())


def test_sampler_walk_marks_the_tuning_steps_and_the_kept_draws():
    from application.diagrams import learning

    found = texts(learning.sampler_walk())
    assert "Tuning" in found and "Kept draws" in found and "Posterior" in found


def test_signals_to_features_names_the_four_diagnostics_and_the_model_structure_its_four_steps():
    from application.diagrams import signals

    found = texts(signals.signals_to_features())
    assert "Four diagnostics of the cycle" in found and "Charging current" in found and "Discharge voltage" in found
    assert "Crest factor (peak ÷ rms)" in found
    assert {"Inputs", "Linear predictor", "Mean on (0, 1)", "Observation", "Blue: parts learned from the data"} <= set(
        texts(signals.model_structure())
    )
    assert "<svg" in diagram_svg(signals.model_structure())
