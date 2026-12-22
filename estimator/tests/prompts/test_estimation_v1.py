"""The v1 templates. These test the rendered prompt, not the model: no API calls."""

import re

import pytest
from jinja2 import TemplateNotFound

from app.prompts.loader import render_estimation_prompt
from app.schemas import EstimationRequest

PER_PHASE = "supuestos de cada fase"


def request(**changes) -> EstimationRequest:
    fields = {
        "description": "App móvil con login, chat y notificaciones push.",
        "project_type": "mobile_app",
        "detail_level": "medium",
        "output_format": "line_items",
    }
    return EstimationRequest(**fields | changes)


def test_description_is_inside_its_block_of_the_user_message():
    system, user = render_estimation_prompt(request())
    block = re.search(r"<project_description>\n(.*?)\n</project_description>", user, re.S)
    assert block[1] == "App móvil con login, chat y notificaciones push."
    assert "notificaciones push." not in system


def test_template_syntax_in_the_description_is_not_evaluated():
    _, user = render_estimation_prompt(request(description="Un CRM con {{ 7 * 7 }} módulos y más."))
    assert "{{ 7 * 7 }}" in user


def test_phases_table_instructions_only_appear_for_that_format():
    assert "confidence_pct" in render_estimation_prompt(request(output_format="phases_table"))[0]
    assert "confidence_pct" not in render_estimation_prompt(request(output_format="narrative"))[0]


def test_per_phase_assumptions_are_only_asked_for_in_detailed():
    assert PER_PHASE in render_estimation_prompt(request(detail_level="detailed"))[0]
    assert PER_PHASE not in render_estimation_prompt(request(detail_level="summary"))[0]


@pytest.mark.parametrize("output_format", ["phases_table", "line_items", "narrative"])
def test_every_format_asks_for_the_closing_lines_the_validator_checks(output_format):
    system, _ = render_estimation_prompt(request(output_format=output_format))
    for line in ("Total estimado", "Equipo recomendado", "Duración estimada"):
        assert f"**{line}:" in system


def test_the_cag_reference_estimations_are_included():
    system, _ = render_estimation_prompt(request())
    assert system.count("<example>") == 6
    assert "Plataforma de Gestión de Inventario" in system


def test_project_type_is_written_for_humans():
    assert "mobile app" in render_estimation_prompt(request())[0]


def test_an_unknown_version_fails_instead_of_falling_back():
    with pytest.raises(TemplateNotFound):
        render_estimation_prompt(request(), version="v99")
