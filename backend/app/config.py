"""Central settings. Every value can be overridden with an environment variable
prefixed ``CARDIOVISION_`` (e.g. ``CARDIOVISION_DATA_DIR=/mnt/data``) or a ``.env`` file.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CARDIOVISION_", env_file=".env", extra="ignore")

    # Where cases (volumes, meshes, results) are stored on disk.
    data_dir: Path = REPO_ROOT / "data"
    # Where trained weights live (segmentation .pt, PINN .pt, risk .json).
    models_dir: Path = REPO_ROOT / "models"

    # All volumes are resampled to this isotropic spacing (mm) on ingest.
    # Training uses the same value, so a model and the app always agree.
    working_spacing_mm: float = 0.8

    # Segmentation
    segmentation_checkpoint: str = "segmentation_best.pt"
    mc_dropout_passes: int = 8          # passes for uncertainty estimation
    uncertainty_threshold: float = 0.15  # std of foreground probability marked "uncertain"

    # Meshing
    mesh_smoothing_iterations: int = 15

    # Hemodynamics
    pinn_checkpoint: str = "hemodynamics_pinn.pt"

    # Demo cases created automatically on first start-up.
    create_demo_cases: bool = True

    # CORS origins for the frontend dev server.
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    @property
    def cases_dir(self) -> Path:
        return self.data_dir / "cases"


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.cases_dir.mkdir(parents=True, exist_ok=True)
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    return settings
