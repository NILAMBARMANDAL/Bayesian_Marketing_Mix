from src.config import load_config
from src.simulate import simulate


def test_simulate_shapes_and_truth():
    cfg = load_config()
    cfg["simulation"]["weeks"] = 30
    df, ground_truth = simulate(cfg)

    assert len(df) == 30
    assert "revenue" in df.columns
    channels = [c["name"] for c in cfg["simulation"]["channels"]]
    for c in channels:
        assert f"spend_{c}" in df.columns
        assert (df[f"spend_{c}"] >= 0).all()

    assert set(ground_truth["true_roi"].keys()) == set(channels)
    for roi in ground_truth["true_roi"].values():
        assert roi >= 0


def test_simulate_is_reproducible():
    cfg = load_config()
    cfg["simulation"]["weeks"] = 20
    df1, _ = simulate(cfg)
    df2, _ = simulate(cfg)
    assert (df1["revenue"] == df2["revenue"]).all()
