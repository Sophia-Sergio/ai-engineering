import pytest
from pydantic import ValidationError

from app.schemas import EstimationRequest

VALID = {
    "description": "App móvil con login, chat y notificaciones push.",
    "project_type": "mobile_app",
    "detail_level": "medium",
    "output_format": "line_items",
}


def test_accepts_the_enum_values_as_strings():
    request = EstimationRequest(**VALID)
    assert request.model_dump(mode="json") == VALID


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
