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
]
