"""DocRes model and restoration engine."""

from clean_scan.docres.engine import (
    DOCRES_WEIGHTS_URL,
    DocResEngine,
    ensure_weights,
    resolve_device,
)
from clean_scan.docres.mbd import MBD_WEIGHTS_URL, MBDMaskPredictor, ensure_mbd_weights

__all__ = [
    "DOCRES_WEIGHTS_URL",
    "MBD_WEIGHTS_URL",
    "DocResEngine",
    "MBDMaskPredictor",
    "ensure_mbd_weights",
    "ensure_weights",
    "resolve_device",
]
