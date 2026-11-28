"""Native MONAI Label app discovered through the standard main.py loader."""

import logging
from typing import Any

from label_inference.routes import configure_routes
from label_inference.sessions import SynchronizedSessions
from monailabel.config import settings
from monailabel.interfaces.app import MONAILabelApp
from monailabel.interfaces.tasks.infer_v2 import InferTask

from monai_service.application import InferenceService
from monai_service.config import ServiceSettings
from monai_service.tasks import LabelInferTask
from vessel_deployment import from_env

logger = logging.getLogger(__name__)


class RegisteredInferenceApp(MONAILabelApp):
    """The service's composition root, which Label creates at startup and on reload.

    ``create_app`` passes its service settings in ``conf``; native ``start_server``
    discovery passes none, so they are read from the environment.
    """

    def __init__(self, app_dir: str, studies: str, conf: dict[str, Any]) -> None:
        self.service_settings: ServiceSettings = (
            conf["service_settings"] if "service_settings" in conf else from_env()
        )
        # Upstream builds its app on import, from the settings Label was started with.
        from monailabel.app import app

        configure_routes(app)
        if not settings.MONAI_LABEL_SESSION_PATH:
            settings.MONAI_LABEL_SESSION_PATH = str(self.service_settings.work_dir / "sessions")
        super().__init__(
            app_dir=app_dir,
            studies=studies,
            conf=conf,
            name="Registered inference",
            description="MONAI Label inference through configured workflow deployments.",
            version="0.1.0",
        )

    def _load_sessions(self, load: bool = False) -> SynchronizedSessions | None:
        if not load:
            return None
        return SynchronizedSessions(
            settings.MONAI_LABEL_SESSION_PATH, settings.MONAI_LABEL_SESSION_EXPIRY
        )

    def cleanup_sessions(self) -> None:
        sessions = self.sessions()
        if sessions is not None:
            count = sessions.remove_expired()
            logger.debug("Total sessions cleaned up: %s", count)

    def init_infers(self) -> dict[str, InferTask]:
        return {
            identifier: LabelInferTask(
                InferenceService(deployment, self.service_settings.work_dir / "requests")
            )
            for identifier, deployment in self.service_settings.registrations.items()
        }

    def init_strategies(self) -> dict[str, Any]:
        return {}

    # Label annotates its factory as Callable, while this app disables it with None.
    def init_batch_infer(self) -> Any:
        return None
