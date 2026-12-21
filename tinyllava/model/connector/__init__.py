import os

from ...utils import import_modules


CONNECTOR_FACTORY = {}

#: Connector names removed in the OCR refactor.  Loading an old checkpoint
#: with one of these raises an explicit incompatibility error.
LEGACY_CONNECTOR_TYPES = ("oqpf_gpoe", "mlp_3d")


def ConnectorFactory(connector_name):
    name_cf = str(connector_name or "")
    if any(tok in name_cf.lower() for tok in LEGACY_CONNECTOR_TYPES):
        raise ValueError(
            f"connector_type={connector_name!r} belongs to the removed 3D point-cloud / "
            "24x24 grid gPoE architecture. The adapter was refactored to OCR region-level "
            "retrieval + dual-quality gating; use connector_type='ocr_context' or "
            "'mlp_ocr' and regenerate/re-train the checkpoint."
        )
    model = None
    if name_cf in CONNECTOR_FACTORY:
        model = CONNECTOR_FACTORY[name_cf]
    else:
        for name in CONNECTOR_FACTORY.keys():
            if name.lower() in name_cf.lower():
                model = CONNECTOR_FACTORY[name]
    assert model, f"{connector_name} is not registered"
    return model


def register_connector(name):
    def register_connector_cls(cls):
        if name in CONNECTOR_FACTORY:
            return CONNECTOR_FACTORY[name]
        CONNECTOR_FACTORY[name] = cls
        return cls
    return register_connector_cls


# automatically import any Python files in the models/ directory
models_dir = os.path.dirname(__file__)
import_modules(models_dir, "tinyllava.model.connector")

# Explicit import so "ocr_context" / "mlp_ocr" are registered regardless of scan order.
from . import ocr_projector  # noqa: E402,F401
from . import mlp_ocr  # noqa: E402,F401
