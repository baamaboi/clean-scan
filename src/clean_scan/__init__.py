"""clean-scan: Hybrid deterministic + neural scanned-book restoration CLI."""

from clean_scan.models import PageMetadata, PipelineConfig
from clean_scan.pipeline import run_pipeline

__version__ = "0.2.0"

__all__ = ["PageMetadata", "PipelineConfig", "__version__", "run_pipeline"]
