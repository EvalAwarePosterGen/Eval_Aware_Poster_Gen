"""
configuration loader
"""

from pathlib import Path
import os

import yaml

def load_config():
    """Load configuration from poster_config.yaml"""
    configured = os.getenv("EAPG_POSTER_CONFIG")
    config_path = Path(configured) if configured else Path(__file__).resolve().parents[3] / "configs" / "poster_config.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)
