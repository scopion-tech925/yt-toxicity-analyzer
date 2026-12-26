"""Central configuration for the YouTube Comment Toxicity Analyzer.

Secrets and switches are loaded and type-checked with pydantic-settings:
  1. real environment variables win, otherwise
  2. values come from a local `.env` file (copy `.env.example` to `.env`).
`.env` is git-ignored, so the API key never reaches GitHub.
"""
import os
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).with_name(".env"), env_file_encoding="utf-8", extra="ignore")

    youtube_api_key: str = ""                                   # env var: YOUTUBE_API_KEY
    toxicity_backend: Literal["lexicon", "transformer"] = "lexicon"   # env var: TOXICITY_BACKEND


_settings = Settings()

# --- YouTube Data API ---
API_KEY = _settings.youtube_api_key.strip()

# Either a list of video IDs, or channel handles (@name) / channel IDs to pull videos from.
VIDEO_IDS = []                   # example
CHANNELS = ["@mkbhd", "@MrBeast", "@PewDiePie", "@Asmongold",
            "@BBCNews", "@AlJazeeraEnglish", "@ESPN", "@Veritasium"]             # example; leave empty to skip

MAX_COMMENTS_PER_VIDEO = 500                     # safety cap per video
MAX_VIDEOS_PER_CHANNEL = 25                      # most recent N videos per channel

# --- Storage ---
DATA_DIR   = "data"
RAW_PATH   = os.path.join(DATA_DIR, "raw_comments.jsonl")      # extract -> transform
CLEAN_CSV  = os.path.join(DATA_DIR, "comments_clean.csv")      # load output
DB_PATH    = os.path.join(DATA_DIR, "youtube_toxicity.db")     # load output
REPORT_DIR = os.path.join(DATA_DIR, "reports")

# --- Toxicity model ---
# "lexicon" (offline, zero deps) or "transformer" (detoxify, needs torch)
TOXICITY_BACKEND = _settings.toxicity_backend
TOXIC_THRESHOLD  = 0.5