"""Select the registered inference app for the released MONAI Label server."""

from pathlib import Path

from fastapi import FastAPI
from monailabel.config import settings
from monailabel.interfaces.utils.app import app_instance, clear_cache

from monai_service.config import ServiceSettings


def create_app(service_settings: ServiceSettings) -> FastAPI:
    """Configure one released Label server per process, as upstream expects.

    The Label app in ``label_app/main.py`` composes the service; it is created here so
    that its routes serve the first request.
    """
    settings.MONAI_LABEL_APP_DIR = str(Path(__file__).resolve().parents[1] / "label_app")
    if not settings.MONAI_LABEL_STUDIES:
        settings.MONAI_LABEL_STUDIES = str(service_settings.work_dir / "studies")
    settings.MONAI_LABEL_APP_CONF = {"service_settings": service_settings}
    settings.MONAI_LABEL_AUTO_UPDATE_SCORING = False
    settings.MONAI_LABEL_TASKS_TRAIN = False
    settings.MONAI_LABEL_TASKS_STRATEGY = False
    settings.MONAI_LABEL_TASKS_SCORING = False
    settings.MONAI_LABEL_TASKS_BATCH_INFER = False
    clear_cache()
    app_instance()

    from monailabel.app import app

    return app
