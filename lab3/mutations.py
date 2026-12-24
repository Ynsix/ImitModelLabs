"""Мутационное тестирование. Запуск: python -m lab3.mutations

Для каждой мутации папка lab3 копируется, в model.py вносится одно изменение
и на копии запускается весь набор тестов.
"""

import csv
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as xml
from pathlib import Path
from statistics import mean, stdev

LAB = Path(__file__).parent
RESULTS = LAB / "results"

TALK = "yield self.env.timeout(call.service)"
RESOURCE = "simpy.PriorityResource(self.env, capacity=n_operators)"
RANDOM_ORDER = '''

class RandomOrder(simpy.PriorityResource):
    """Перед каждым выбором очередь перемешивается."""

    rng = random.Random(0)

    def _trigger_put(self, event):
        self.rng.shuffle(self.put_queue)
        super()._trigger_put(event)
'''
VIP_STILL_FIRST = "        self.put_queue.sort(key=lambda request: request.priority)\n"
CALL = "RandomOrder(self.env, capacity=n_operators)"

# Название: (что заменить в model.py, на что, что дописать в конец файла)
MUTATIONS = {
    "Без мутации": ("", "", ""),
    "M1": ("priority = 0 if call.vip and self.vip_first else 1", "priority = 1", ""),
    "M2": (RESOURCE, CALL, RANDOM_ORDER),
    "M2б": (RESOURCE, CALL, RANDOM_ORDER.replace("        super()", VIP_STILL_FIRST + "        super()")),
    "M3": (TALK, "yield self.env.timeout(0.7 * call.service)", ""),
    "M4": (TALK, "yield self.env.timeout(call.service * (0.5 if call.vip else 1))", ""),
    "M5": (TALK, TALK + "\n            call.start = self.env.now", ""),
}

# Строки матрицы из задания и тесты, которые к ним относятся
GROUPS = {
    "Детерминированный порядок и FIFO": [
        "test_calls_are_conserved",
        "test_vip_is_second_and_does_not_interrupt",
        "test_fifo_inside_priority",
    ],
    "Эрланг при p = 0": ["test_waiting_matches_erlang"],
    "Закон сохранения": ["test_priority_does_not_change_total_waiting"],
    "Закон Литтла": ["test_little_law"],
    "Монотонность VIP < обычные": [
        "test_vip_waits_less_than_usual",
        "test_usual_calls_wait_longer_when_vip_share_grows",
    ],
    "Загрузка операторов": ["test_load_matches_theory"],
}


def mutate(name, folder):
    """Копия lab3 с одним изменением в model.py."""
    old, new, extra = MUTATIONS[name]
    shutil.copytree(LAB, folder / "lab3", ignore=shutil.ignore_patterns("results", "__pycache__"))
    path = folder / "lab3" / "model.py"
    source = path.read_text(encoding="utf-8")
    if old and source.count(old) != 1:
        raise ValueError(f"{name}: место для мутации не найдено")
    path.write_text((source.replace(old, new) if old else source) + extra, encoding="utf-8")
    return path


def failed_tests(folder):
    report = folder / "report.xml"
    command = [sys.executable, "-m", "pytest", "lab3", f"--junitxml={report}", "-o", "pythonpath=."]
    subprocess.run(command, cwd=folder, stdout=subprocess.DEVNULL, check=False)
    cases = list(xml.parse(report).iter("testcase"))
    return {case.get("name") for case in cases if len(case)}, len(cases)


def numbers(path, name):
    """Что мутация делает с ожиданием: одна и та же нагрузка, 20 повторений по 10 000 вызовов."""
    spec = importlib.util.spec_from_file_location(f"mutant_{list(MUTATIONS).index(name)}", path)
    model = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = model
    spec.loader.exec_module(model)
    rows = []
    for seed in range(1, 21):
        center = model.CallCenter(3)
        calls = center.run(model.generate_calls(seed, 10_000, 0.6, 0.25, 0.2))
        window = calls[1000:]
        rows.append(
            [
                mean(c.wait for c in window),
                mean(c.wait for c in window if c.vip),
                mean(c.wait for c in window if not c.vip),
                stdev(c.wait for c in window),
                sum(c.end - c.start for c in calls) / (3 * center.env.now),
            ]
        )
    return dict(zip(("all", "vip", "usual", "sd", "load"), (mean(column) for column in zip(*rows))))


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    failed, effect = {}, {}
    for mutation in MUTATIONS:
        with tempfile.TemporaryDirectory() as temporary:
            copy = mutate(mutation, Path(temporary))
            failed[mutation], total = failed_tests(Path(temporary))
            effect[mutation] = numbers(copy, mutation)
        print(f"{mutation}: упало {len(failed[mutation])} из {total}", *sorted(failed[mutation]), sep="\n    ")

    matrix = [["Тест", *MUTATIONS]]
    for group, tests in GROUPS.items():
        matrix.append([group, *("✓" if failed[m] & set(tests) else "✗" for m in MUTATIONS)])
    with open(RESULTS / "mutations.csv", "w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows(matrix)
    summary = {"failed": {m: sorted(tests) for m, tests in failed.items()}, "numbers": effect}
    text = json.dumps(summary, ensure_ascii=False, indent=1)
    (RESULTS / "mutations.json").write_text(text, encoding="utf-8")
    print(*(" | ".join(row) for row in matrix), text, sep="\n")
