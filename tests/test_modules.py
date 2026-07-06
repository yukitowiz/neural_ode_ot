from pipeline.config import Config
from pipeline.utils.validation import require_shape


def test_config_defaults():
    cfg = Config()
    assert cfg.ot.num_bins == 30
    assert cfg.node.method == "rk4"


def test_losses_return_scalar_tensor():
    import pytest
    torch = pytest.importorskip("torch")
    pytest.importorskip("numpy")
    from pipeline.core.losses import correlation_preservation_loss, combined_distribution_matching_loss

    x = torch.randn(12, 5)
    y = torch.randn(12, 5)
    cov = correlation_preservation_loss(x, y)
    dist = combined_distribution_matching_loss(x, y)
    assert cov.ndim == 0
    assert dist.ndim == 0


def test_metrics_have_expected_keys():
    import pytest
    np = pytest.importorskip("numpy")
    from pipeline.analysis.metrics import compute_all_metrics

    pred = np.random.randn(6, 10, 4)
    target = np.random.randn(10, 4)
    out = compute_all_metrics(pred, target)
    assert set(out.keys()) == {"emd", "smoothness", "continuity", "local_continuity"}


def test_validation_shape_check():
    import pytest
    np = pytest.importorskip("numpy")

    arr = np.zeros((3, 2, 1))
    require_shape(arr, 3, "arr")
    with pytest.raises(ValueError):
        require_shape(arr, 2, "arr")
