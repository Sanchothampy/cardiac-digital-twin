from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]  # repository root


class Settings(BaseSettings):
    """All settings can be overridden with environment variables prefixed CT_ or in backend/.env."""

    model_config = SettingsConfigDict(env_file=".env", env_prefix="CT_", extra="ignore")

    database_url: str = "sqlite:///" + str(ROOT / "backend" / "cardiotwin.db")
    model_path: Path = ROOT / "ml" / "checkpoints" / "resnet1d.pt"
    ml_dir: Path = ROOT / "ml"
    dashboard_dir: Path = ROOT / "dashboard"

    auth_enabled: bool = False
    jwt_secret: str = "dev-only-change-me"
    jwt_hours: int = 8

    fs: int = 250               # expected device sampling rate (Hz)
    window_s: int = 10          # analysis window, matches the model input (10 s)
    analyse_every_s: int = 5    # run the analysis every N seconds of new signal
    offline_after_s: int = 120  # device counts as offline after this silence


settings = Settings()
