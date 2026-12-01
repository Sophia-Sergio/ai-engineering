"""Static context injected into every LLM call (CAG architecture).

Each example pairs a summary of a past client meeting with the estimation
that was produced for it. They act as few-shot examples for the model.
"""

ESTIMATION_EXAMPLES = [
    {
        "meeting_summary": (
            "El cliente necesita una plataforma web de gestión de inventario "
            "para su cadena de tiendas. Quiere registrar productos y stock por "
            "almacén, gestionar usuarios con distintos roles (administrador, "
            "encargado, consulta) y ver un dashboard con métricas de rotación "
            "y stock bajo. No hay diseño previo."
        ),
        "estimation": """
## Estimación: Plataforma de Gestión de Inventario

### Desglose de tareas:
1. Diseño UI/UX: 40 horas
2. Backend API (CRUD inventario): 60 horas
3. Autenticación y roles: 20 horas
4. Dashboard con métricas: 30 horas
5. Testing y QA: 25 horas

**Total estimado: 175 horas**
**Equipo recomendado: 2 desarrolladores full-stack + 1 diseñador UX (part-time)**
**Duración estimada: 6-8 semanas**
""",
    },
    {
        "meeting_summary": (
            "Una consultora quiere una app móvil (iOS y Android) para que sus "
            "clientes reserven citas con consultores. Requiere calendario con "
            "disponibilidad en tiempo real, notificaciones push, pago online "
            "con Stripe y un panel de administración web básico. El diseño "
            "está hecho en Figma."
        ),
        "estimation": """
## Estimación: App móvil de reserva de citas

### Desglose de tareas:
1. Setup del proyecto y CI/CD: 15 horas
2. App móvil multiplataforma (React Native): 90 horas
3. Backend API (citas, disponibilidad, usuarios): 55 horas
4. Integración de pagos con Stripe: 25 horas
5. Notificaciones push: 15 horas
6. Panel de administración web: 35 horas
7. Testing y QA (dispositivos iOS/Android): 30 horas

**Total estimado: 265 horas**
**Equipo recomendado: 2 desarrolladores móvil/full-stack + 1 QA (part-time)**
**Duración estimada: 8-10 semanas**
""",
    },
    {
        "meeting_summary": (
            "Un cliente de e-commerce pide integrar su tienda Shopify con su "
            "ERP actual para sincronizar pedidos, stock y facturas de forma "
            "automática. Quiere un panel sencillo para ver errores de "
            "sincronización. La API del ERP está documentada."
        ),
        "estimation": """
## Estimación: Integración Shopify - ERP

### Desglose de tareas:
1. Análisis de APIs y diseño de la integración: 15 horas
2. Sincronización de pedidos: 30 horas
3. Sincronización de stock y precios: 25 horas
4. Generación y envío de facturas: 20 horas
5. Panel de monitorización de errores: 20 horas
6. Testing y QA: 20 horas

**Total estimado: 130 horas**
**Equipo recomendado: 1-2 desarrolladores backend**
**Duración estimada: 4-5 semanas**
""",
    },
    {
        "meeting_summary": (
            "Una agencia de arquitectura necesita un sitio web corporativo "
            "con portfolio de proyectos, blog y formulario de contacto. Quiere "
            "gestionar el contenido por su cuenta con un CMS. El diseño está "
            "definido en Figma."
        ),
        "estimation": """
## Estimación: Sitio corporativo con blog

### Desglose de tareas:
1. Setup del proyecto y configuración del CMS: 15 horas
2. Maquetación de plantillas (inicio, portfolio, blog): 40 horas
3. Integración del CMS y modelado de contenido: 25 horas
4. Formulario de contacto y envío de emails: 8 horas
5. SEO básico y optimización de rendimiento: 12 horas
6. Testing y QA: 10 horas

**Total estimado: 110 horas**
**Equipo recomendado: 1 desarrollador frontend + 1 desarrollador backend (part-time)**
**Duración estimada: 3-4 semanas**
""",
    },
    {
        "meeting_summary": (
            "Una fintech quiere exponer una API pública REST para que sus "
            "socios consulten saldos y movimientos. Requiere autenticación con "
            "OAuth2, límites de uso por cliente, documentación OpenAPI y un "
            "entorno sandbox. El backend actual es un monolito en Python."
        ),
        "estimation": """
## Estimación: API pública para socios

### Desglose de tareas:
1. Diseño de la API y contrato OpenAPI: 25 horas
2. Endpoints de saldos y movimientos: 50 horas
3. Autenticación OAuth2 y gestión de clientes: 45 horas
4. Límites de uso (rate limiting) y métricas: 20 horas
5. Entorno sandbox con datos de prueba: 30 horas
6. Documentación para desarrolladores: 15 horas
7. Testing, seguridad y QA: 35 horas

**Total estimado: 220 horas**
**Equipo recomendado: 2 desarrolladores backend + 1 especialista en seguridad (part-time)**
**Duración estimada: 7-9 semanas**
""",
    },
    {
        "meeting_summary": (
            "Una escuela de idiomas quiere una plataforma de cursos online con "
            "vídeo, seguimiento del progreso del alumno, cuestionarios con "
            "corrección automática y pago por suscripción mensual. Necesita un "
            "panel para que los profesores vean el avance de sus grupos. No hay "
            "diseño previo."
        ),
        "estimation": """
## Estimación: Plataforma de cursos online

### Desglose de tareas:
1. Diseño UI/UX: 50 horas
2. Backend API (cursos, lecciones, usuarios): 70 horas
3. Reproductor de vídeo y gestión de contenido: 40 horas
4. Cuestionarios con corrección automática: 35 horas
5. Suscripciones y pagos: 30 horas
6. Panel de seguimiento para profesores: 40 horas
7. Testing y QA: 35 horas

**Total estimado: 300 horas**
**Equipo recomendado: 2 desarrolladores full-stack + 1 diseñador UX + 1 QA (part-time)**
**Duración estimada: 10-12 semanas**
""",
    },
]
