"""
configuration loader
"""

from pathlib import Path
import os

import yaml

def _deep_merge(base, override):
    """Recursively merge mapping values without mutating ``base``."""
    if not isinstance(base, dict) or not isinstance(override, dict):
        return override
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config():
    """Load configuration from poster_config.yaml"""
    base_path = Path(__file__).resolve().parents[3] / "configs" / "poster_config.yaml"
    with open(base_path, 'r', encoding='utf-8') as f:
        base_config = yaml.safe_load(f) or {}

    configured = os.getenv("EAPG_POSTER_CONFIG")
    if not configured:
        return base_config

    config_path = Path(configured)
    with open(config_path, 'r', encoding='utf-8') as f:
        override_config = yaml.safe_load(f) or {}
    return _deep_merge(base_config, override_config)


def resolve_typography(config, style_spec=None):
    """Merge a StylistAgent ``style_spec`` over config typography.

    Font families are taken from the spec only when they appear in the
    ``stylist.allowed_fonts`` whitelist; font sizes are clamped to
    ``typography.size_bounds``. Returns ``{"fonts": {...}, "sizes": {...},
    "section_title_variant": str}``. Safe to call with ``style_spec=None`` — it
    then returns the plain config typography. This is the single source of truth
    consumed by the layout, font, and section-title agents.
    """
    typo = config.get("typography", {})
    fonts = dict(typo.get("fonts", {}))
    sizes = dict(typo.get("sizes", {}))
    spec = style_spec or {}

    allowed = set(config.get("stylist", {}).get("allowed_fonts", []) or fonts.values())
    for key, value in (spec.get("fonts") or {}).items():
        if key in fonts and value in allowed:
            fonts[key] = value

    bounds = typo.get("size_bounds", {})
    min_size = sizes.get("min_font_size", 36)
    for key, value in (spec.get("font_sizes") or {}).items():
        if key in sizes and isinstance(value, (int, float)):
            lo, hi = bounds.get(key, [min_size, 400])
            sizes[key] = int(min(max(value, lo), hi))

    variants = config.get("typography", {}).get("section_title_variants", ["rectangle_left"])
    default_variant = config.get("stylist", {}).get("default_section_title_variant", "rectangle_left")
    variant = spec.get("section_title_variant", default_variant)
    if variant not in variants:
        variant = default_variant

    return {"fonts": fonts, "sizes": sizes, "section_title_variant": variant}
