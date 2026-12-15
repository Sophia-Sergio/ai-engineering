from fastapi import FastAPI

from app.routers import estimations

app = FastAPI(
    title="Estimador CAG",
    description=(
        "Genera estimaciones de proyectos de software a partir de la "
        "transcripción de una reunión. Usa arquitectura CAG: los ejemplos "
        "de estimaciones previas viajan en el prompt de cada llamada al LLM."
    ),
    version="0.1.0",
)

app.include_router(estimations.router, prefix="/api/v1", tags=["estimations"])


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
