import pytest

from app.schemas import OutputFormat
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


CLOSING = """
**Total estimado: 100 horas**
**Equipo recomendado: 2 desarrolladores**
**Duración estimada: 6 semanas**
"""
TABLE = """\
| Fase | Horas | Duración (semanas) | Confianza (confidence_pct) |
|---|---|---|---|
| **Diseño** | 40 | 2 | 80 % |
| Desarrollo | 60 h | 4 | 70 % |
""" + CLOSING


def test_a_phases_table_is_valid():
    assert validate_estimation(TABLE, OutputFormat.PHASES_TABLE) == []


def test_a_phases_table_total_must_match_its_rows():
    issues = validate_estimation(TABLE.replace("| 40 |", "| 50 |"), OutputFormat.PHASES_TABLE)
    assert len(issues) == 1 and "110 h" in issues[0]


def test_a_total_row_in_the_table_is_not_counted_twice():
    text = TABLE.replace(CLOSING, "| Total | 100 | 6 | 75 % |\n" + CLOSING)
    assert validate_estimation(text, OutputFormat.PHASES_TABLE) == []


def test_a_narrative_needs_only_the_closing_lines():
    assert validate_estimation("Visión general del proyecto." + CLOSING, OutputFormat.NARRATIVE) == []
    assert len(validate_estimation("Visión general.", OutputFormat.NARRATIVE)) == 3
