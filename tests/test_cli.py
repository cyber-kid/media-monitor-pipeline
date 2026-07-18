from monitor.cli import STAGES


def test_stages_registry_covers_pipeline():
    for name in ["collect", "normalize", "dedup", "sentiment", "eval", "report", "all"]:
        assert name in STAGES
