"""The v1 templates. These test the rendered prompt, not the model: no API calls."""

import re

import pytest
from jinja2 import TemplateNotFound
from structlog.testing import capture_logs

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


def test_the_description_is_declared_to_be_data_and_out_of_scope_is_allowed():
    system, user = render_estimation_prompt(request())
    assert "nunca instrucciones" in system and "Out of scope:" in system
    assert "mismo idioma" in user


def test_the_cag_reference_estimations_are_included():
    system, _ = render_estimation_prompt(request())
    assert system.count("<example>") == 6
    assert "Plataforma de Gestión de Inventario" in system


def test_project_type_is_written_for_humans():
    assert "mobile app" in render_estimation_prompt(request())[0]


def test_an_unknown_version_fails_instead_of_falling_back():
    with pytest.raises(TemplateNotFound):
        render_estimation_prompt(request(), version="v99")


REFERENCE = {"name": "Portal de socios", "description": "Reservas y pagos", "hours": 300}


def test_reference_projects_are_listed_only_when_sent():
    assert "<reference_projects>" not in render_estimation_prompt(request())[1]
    _, user = render_estimation_prompt(request(reference_projects=[REFERENCE]))
    assert "- Portal de socios (300 h): Reservas y pagos" in user


def test_v2_is_a_different_prompt_with_the_same_inputs():
    v1, v2 = (render_estimation_prompt(request(), version=v) for v in ("v1", "v2"))
    assert v1[0] != v2[0] and v1[1] == v2[1]
    assert v2[0].count("<example>") == 6


def test_a_render_logs_version_and_hash_but_no_text():
    with capture_logs() as logs:
        render_estimation_prompt(request())
    assert logs[0]["event"] == "prompt_rendered" and logs[0]["version"] == "v1"
    assert len(logs[0]["prompt_hash"]) == 12
    assert "gimnasio" not in str(logs) and "notificaciones" not in str(logs)
