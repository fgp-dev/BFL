"""Generate machine-readable summaries and an SVG from the measured CSV files."""
import argparse
import csv
from html import escape
import json
import math
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys


def rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def summary(values):
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else None
    radius = 2.262157 * sd / math.sqrt(10) if len(values) == 10 else None
    return dict(n=len(values), mean=mean, sd=sd,
                ci95=[mean-radius, mean+radius] if radius is not None else None)


def environment(build):
    cpu = platform.processor()
    linux_cpu = Path("/proc/cpuinfo")
    if linux_cpu.is_file():
        match = re.search(r"^model name\s*:\s*(.+)$", linux_cpu.read_text(), re.MULTILINE)
        if match:
            cpu = match[1]
    cache = (build / "CMakeCache.txt").read_text(encoding="utf-8")
    compiler = re.search(r"^CMAKE_CXX_COMPILER:FILEPATH=(.+)$", cache, re.MULTILINE)
    if compiler is None:
        compiler = re.search(r"^CMAKE_CXX_COMPILER:STRING=(.+)$", cache, re.MULTILINE)
    commands = json.loads((build / "compile_commands.json").read_text(encoding="utf-8"))
    flags = re.findall(r"(?<!\S)-(?:O\S+|D\S+|W\S+|std=\S+|f\S+)", commands[0]["command"])
    distribution = platform.freedesktop_os_release().get("PRETTY_NAME") if platform.system() == "Linux" else None
    return dict(cpu=cpu, machine=platform.machine(), os=platform.system(), distribution=distribution,
                kernel=platform.release(), python=platform.python_version(),
                cmake=subprocess.check_output(["cmake", "--version"], text=True).splitlines()[0],
                compiler=subprocess.check_output([compiler[1], "--version"], text=True).splitlines()[0],
                flags=flags, performance=dict(seeds=list(range(10)), restarts=4, sweeps=6,
                pairs=16, restart_threads=2, inference_batch_rows=2048, repetitions=100),
                additional=dict(seeds=list(range(10)), restarts=8, sweeps=10, pairs=24,
                                epochs=40, workers=4), logic=dict(seeds=list(range(10)), epochs=80, workers=4))


def svg(summary_rows):
    methods = ("bfl", "lookup", "tree", "mlp", "bnn", "random_search", "logic_softmax")
    colors = ("#173956", "#64748b", "#16a34a", "#a855f7", "#c2410c", "#be123c", "#0891b2")
    chart = {r["task"]: {} for r in summary_rows}
    for r in summary_rows:
        chart[r["task"]][r["method"]] = float(r["mean"])
    height = 98 + 74*len(chart)
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="790" height="{height}" viewBox="0 0 790 {height}">',
             f'<rect width="790" height="{height}" fill="#fff"/>',
             '<g font-family="sans-serif" font-size="13" fill="#172a3a">',
             '<text x="14" y="23" font-size="19">Held-out bit accuracy across ten seeds</text>']
    for i, (method, color) in enumerate(zip(methods, colors)):
        x = 14 + 109*i
        lines.append(f'<rect x="{x}" y="39" width="12" height="12" fill="{color}"/>')
        lines.append(f'<text x="{x+17}" y="50">{method}</text>')
    for i in range(6):
        x = 225 + 106*i
        lines.append(f'<line x1="{x}" y1="80" x2="{x}" y2="{height-10}" stroke="#e2e8f0"/>')
        lines.append(f'<text x="{x}" y="75" text-anchor="middle">{20*i}%</text>')
    for i, (task, scores) in enumerate(chart.items()):
        top = 84 + 74*i
        lines.append(f'<text x="14" y="{top+24}">{escape(task)}</text>')
        for j, (method, color) in enumerate(zip(methods, colors)):
            if method in scores:
                y = top + 9*j
                lines.append(f'<rect x="225" y="{y}" width="{530*scores[method]:.3f}" height="7" fill="{color}"><title>{method} {scores[method]:.2%}</title></rect>')
    return "\n".join(lines + ["</g>", "</svg>"]) + "\n"


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--build", type=Path, default=Path("build"))
    args = parser.parse_args()
    results = args.results
    performance = rows(results / "performance.csv")
    grouped = {}
    for row in performance:
        key = (row["depth"], row["width"], row["backend"], row["incremental"])
        grouped.setdefault(key, []).append(row)
    fields = ("train_seconds", "test_accuracy", "evaluations", "latency_ns", "rows_per_second")
    compiled = [dict(depth=int(d), width=int(w), backend=b, incremental=bool(int(i)),
                     metrics={field: summary([float(r[field]) for r in data]) for field in fields})
                for (d,w,b,i), data in grouped.items()]
    paper = json.loads((results / "paper.json").read_text(encoding="utf-8"))
    columns = ["task", "split_seed", "train", "validation", "test", "lookup", "copy",
               "unseen", "seconds", "evaluations", "accepted", "rejected", "pair_accepted",
               "pair_rejected"]
    with (results / "paper.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for record in paper:
            writer.writerow(dict(record, **dict(zip(columns[2:5], record["accuracy"]))))
    additional = [dict(task=r["task"], method=r["method"], n=int(r["n"]),
                       **{f: float(r[f]) if r[f] else None
                          for f in ("mean", "sd", "ci95_low", "ci95_high")})
                  for r in rows(results / "additional-summary.csv") + rows(results / "logic-summary.csv")]
    write(results / "summary.json", dict(performance=compiled, additional=additional,
                                        cpp_peak_rss_kib=int((results / "performance-peak-rss-kib.txt").read_text())))
    write(results / "environment.json", environment(args.build))
    (results / "accuracy.svg").write_text(svg(additional), encoding="utf-8")


if __name__ == "__main__":
    main()
