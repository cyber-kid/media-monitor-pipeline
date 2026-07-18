from __future__ import annotations

import sys

from monitor.config import load_config
from monitor.collect_rss import collect_rss
from monitor.collect_telegram import collect_telegram
from monitor.normalize import normalize
from monitor.dedup import dedup
from monitor.sentiment import score
from monitor.evaluate import run_eval
from monitor.report import render_report


def _collect(cfg):
    collect_rss(cfg)
    collect_telegram(cfg)


def _eval(cfg):
    try:
        run_eval()
    except (FileNotFoundError, ValueError) as exc:
        print(f"[eval] skipped: {exc} (hand-label eval/gold.csv first)")


STAGES = {
    "collect": _collect,
    "normalize": lambda cfg: normalize(),
    "dedup": lambda cfg: dedup(cfg),
    "sentiment": lambda cfg: score(cfg),
    "eval": _eval,
    "report": lambda cfg: render_report(cfg),
}
STAGES["all"] = None  # sentinel; handled in main


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    stage = argv[0] if argv else "all"
    if stage not in STAGES:
        print(f"unknown stage {stage!r}; choose from {sorted(STAGES)}")
        return 2
    cfg = load_config()
    order = ["collect", "normalize", "dedup", "sentiment", "eval", "report"]
    to_run = order if stage == "all" else [stage]
    for name in to_run:
        STAGES[name](cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
