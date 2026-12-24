"""Проверка приоритета VIP. Запуск: python -m lab3.validation"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from lab3.model import CallCenter, generate_calls
from lab3.stats import erlang_c, interval

RESULTS = Path(__file__).parent / "results"
N, MU, LAM = 3, 0.25, 0.6  # загрузка 0,8
SEEDS = range(101, 131)
MORE_SEEDS = range(131, 581)  # большая контрольная серия для закона Литтла
CALLS, WARMUP = 20_000, 2_000
VARIANTS = {"FIFO": (0.2, False), "p = 0,1": (0.1, True), "p = 0,2": (0.2, True), "p = 0,3": (0.3, True)}


def measure(job):
    (vip_share, vip_first), seed = job
    center = CallCenter(N, vip_first)
    calls = center.run(generate_calls(seed, CALLS, LAM, MU, vip_share))
    window = calls[WARMUP:]
    return {
        "all": mean(call.wait for call in window),
        "vip": mean(call.wait for call in window if call.vip),
        "usual": mean(call.wait for call in window if not call.vip),
        "queue": center.queue_area / center.env.now,
        "little": LAM * mean(call.wait for call in calls),
        "load": sum(call.end - call.start for call in calls) / (N * center.env.now),
    }


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    jobs = [(variant, seed) for variant in VARIANTS.values() for seed in SEEDS]
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(measure, jobs))
        more = list(pool.map(measure, [(VARIANTS["p = 0,2"], seed) for seed in MORE_SEEDS], chunksize=10))
    runs = {name: rows[i * len(SEEDS) : (i + 1) * len(SEEDS)] for i, name in enumerate(VARIANTS)}
    base, fifo = runs["p = 0,2"], runs["FIFO"]

    def report(values):
        found = interval(list(values))
        return {"center": found.center, "half": found.half}

    summary = {
        "theory": erlang_c(LAM, MU, N)[1],
        "conservation": {
            "priority": report(row["all"] for row in base),
            "fifo": report(row["all"] for row in fifo),
            "difference": report(a["all"] - b["all"] for a, b in zip(base, fifo)),
        },
        "little": {
            "queue": report(row["queue"] for row in base),
            "lam_wait": report(row["little"] for row in base),
            "difference": report(row["queue"] - row["little"] for row in base),
            "control": report(row["queue"] - row["little"] for row in more),
        },
        "load": report(row["load"] for row in base),
        "by_type": {
            name: {key: report(row[key] for row in own) for key in ("vip", "all", "usual")}
            for name, own in runs.items()
        },
    }
    text = json.dumps(summary, ensure_ascii=False, indent=1)
    (RESULTS / "validation.json").write_text(text, encoding="utf-8")
    print(text)
