"""Built-in tabular regressors. Each call constructs an unfitted model."""

from registries import MODEL_REGISTRY


MODEL_TYPES = MODEL_REGISTRY  # Backwards-compatible name for existing training CLIs.


def create_model(name, parameters=None):
    if name not in MODEL_TYPES:
        raise ValueError(f"Unknown model {name!r}; choose from {list(MODEL_TYPES)}")
    parameters = dict(parameters or {})
    if name in ("elastic_net", "random_forest", "hist_gradient_boosting"):
        parameters.setdefault("random_state", 42)
    return MODEL_TYPES[name](**parameters)
