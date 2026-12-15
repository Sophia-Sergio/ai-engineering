import pytest

from app.services.postprocessing import validate_estimation

# The exact format of the CAG examples.
PLAIN = """\
## Desglose de tareas:

1. Diseño UI/UX: 40 horas
2. Backend API: 60 horas

**Total estimado: 100 horas**
**Equipo recomendado: 2 desarrolladores + 1 QA**
**Duración estimada: 6-8 semanas**
"""

# What the model sometimes returns instead: bold task names, headings for the
# team and the duration, and the total on its own line. All of it is valid.
MARKDOWN_HEADINGS = """\
## Desglose de tareas

1. **Diseño UI/UX (cliente + admin):** 40 horas
2. **Backend API - Tracking:** 60 horas

**Total estimado: 100 horas**

## Equipo recomendado
- 2 desarrolladores backend
- 1 QA

## Duración estimada
**11-13 semanas**
"""


@pytest.mark.parametrize("text", [PLAIN, MARKDOWN_HEADINGS], ids=["plain", "markdown"])
def test_both_formats_are_valid(text):
    assert validate_estimation(text) == []


def test_bold_task_names_are_parsed():
    text = MARKDOWN_HEADINGS.replace("60 horas", "70 horas")  # the total no longer matches
    issues = validate_estimation(text)
    assert len(issues) == 1
    assert "100 h" in issues[0] and "110 h" in issues[0]


def test_accepts_h_abbreviation_and_total_without_colon():
    text = PLAIN.replace("40 horas", "40 h").replace("Total estimado:", "Total estimado")
    assert validate_estimation(text) == []


def test_reports_every_missing_section():
    issues = validate_estimation("Una estimación sin formato.")
    assert len(issues) == 4


def test_still_catches_an_incoherent_total():
    issues = validate_estimation(PLAIN.replace("100 horas", "120 horas"))
    assert len(issues) == 1
    assert "120 h" in issues[0]
