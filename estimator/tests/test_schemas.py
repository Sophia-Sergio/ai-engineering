import pytest
from pydantic import ValidationError

from app.schemas import EstimationRequest, EstimationResult
from tests.fakes import ESTIMATE

VALID = {
    "description": "App móvil con login, chat y notificaciones push.",
    "project_type": "mobile_app",
    "detail_level": "medium",
    "output_format": "line_items",
}
OUT_OF_SCOPE = {
    "summary": "Out of scope: no es un proyecto de software.",
    "confidence_pct": 0, "phases": [], "total_hours": 0, "total_duration_weeks": 0,
}


def test_accepts_the_enum_values_as_strings():
    request = EstimationRequest(**VALID)
    assert request.model_dump(mode="json", exclude_none=True) == VALID


@pytest.mark.parametrize(
    "field, value",
    [
        ("description", "corta"),
        ("description", "x" * 2001),
        ("project_type", "MOBILE_APP"),
        ("detail_level", "huge"),
        ("output_format", "pdf"),
    ],
)
def test_rejects_out_of_contract_values(field, value):
    with pytest.raises(ValidationError):
        EstimationRequest(**VALID | {field: value})


def test_a_coherent_estimate_and_an_out_of_scope_answer_are_valid():
    EstimationResult(**ESTIMATE)
    EstimationResult(**OUT_OF_SCOPE)  # zero totals: nothing is divided by them


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"total_hours": 90}, "sum of the phase hours"),
        ({"total_duration_weeks": 2}, "total_duration_weeks"),
        ({"total_duration_weeks": 40}, "total_duration_weeks"),
        ({"confidence_pct": 10}, "Out of scope:"),
        ({"phases": [], "total_hours": 0}, "at least one phase"),
        ({"summary": "Out of scope: raro, pero con fases."}, "must have no phases"),
    ],
)
def test_business_rules(changes, message):
    with pytest.raises(ValidationError, match=message):
        EstimationResult(**ESTIMATE | changes)
