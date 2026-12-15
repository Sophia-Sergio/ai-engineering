"""Postprocessing of the model's estimation text.

The LLM returns free text. Before it goes back to the caller we check that it
keeps the format the prompt asks for and that its numbers are coherent.
"""

import re

_TASK = re.compile(r"^\s*\d+\.\s+(?P<name>.+?):\s*(?P<hours>\d+)\s*(?:horas?|h)\b", re.MULTILINE)
_TOTAL = re.compile(r"Total estimado:?\s*(?P<hours>\d+)\s*(?:horas?|h)\b", re.IGNORECASE)
_TEAM = re.compile(r"Equipo recomendado", re.IGNORECASE)
_DURATION = re.compile(r"Duraci[oó]n estimada", re.IGNORECASE)

# Markdown emphasis and heading marks. The model alternates between
# `**Total estimado: 385 horas**` and `## Equipo recomendado`; both are valid.
_MARKDOWN = re.compile(r"[*_`]+|^\s*#+\s*", re.MULTILINE)


def _plain(text: str) -> str:
    """The text without Markdown marks, so the checks look at the content only."""
    return _MARKDOWN.sub("", text)


def validate_estimation(text: str) -> list[str]:
    """Return the problems found in an estimation; an empty list means it is coherent."""
    issues: list[str] = []
    text = _plain(text)

    tasks = [(m["name"].strip(), int(m["hours"])) for m in _TASK.finditer(text)]
    if not tasks:
        issues.append("No se encontró el desglose de tareas con horas.")

    total_match = _TOTAL.search(text)
    if total_match is None:
        issues.append("Falta el total estimado.")
    elif tasks:
        stated = int(total_match["hours"])
        computed = sum(hours for _, hours in tasks)
        if stated != computed:
            issues.append(
                f"El total indicado ({stated} h) no coincide con la suma de las "
                f"tareas ({computed} h)."
            )

    if not _TEAM.search(text):
        issues.append("Falta el equipo recomendado.")
    if not _DURATION.search(text):
        issues.append("Falta la duración estimada.")

    return issues
