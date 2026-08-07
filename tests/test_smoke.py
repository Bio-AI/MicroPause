"""Smoke tests: package imports and config loading."""


def test_import():
    import micropause
    assert micropause.__version__


def test_config_loads():
    import pathlib
    import yaml
    cfg = pathlib.Path(__file__).resolve().parents[1] / "configs" / "train_default.yaml"
    with open(cfg) as f:
        doc = yaml.safe_load(f)
    assert "model" in doc and "training" in doc
