"""Copy the reviewed source and results into an empty standalone Git repository."""
import argparse
import hashlib
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
FILES = """
.gitignore
.github/workflows/ci.yml
.github/workflows/release.yml
CHANGELOG.md
CITATION.cff
CMakeLists.txt
CONTRIBUTING.md
LICENSE
README.md
SECURITY.md
benchmarks/additional.py
benchmarks/baselines.py
benchmarks/logic.py
benchmarks/logic_baseline.py
benchmarks/luts.py
benchmarks/paper.py
benchmarks/performance.cpp
cpp/bfl.cpp
docs/implementation.md
docs/publication.md
examples/xor.py
include/bfl/bfl.hpp
BFL.pdf
paper/BFL.tex
python/bfl.py
results/README.md
results/accuracy.svg
results/additional-summary.csv
results/additional.csv
results/environment.json
results/logic-summary.csv
results/logic.csv
results/luts.csv
results/paper.csv
results/paper.json
results/performance-peak-rss-kib.txt
results/performance.csv
results/summary.json
scripts/prepare_publication.py
scripts/report.py
scripts/reproduce.sh
tests/test.cpp
tests/test_baselines.py
tests/test_reference.py
""".split()
PAPER_HASH = "44beb76d10275de9c5a2b0bea56975ae6794b158c021193a2568de5ce47b66e2"
PATTERNS = [
    re.compile(rb"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----"),
    re.compile(rb"(?:gh[pousr]_[a-zA-Z0-9]{24,}|github_pat_[a-zA-Z0-9_]{24,})"),
    re.compile(rb"(?:AKIA|ASIA)[0-9A-Z]{16}"),
    re.compile(rb"/(?:home|Users)/[a-zA-Z0-9_.-]+/"),
    re.compile(rb"https?://[^/\s:@]+:[^/\s@]+@"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    destination = args.destination.resolve()
    if destination.is_relative_to(ROOT) or (destination.exists() and any(destination.iterdir())):
        raise SystemExit("Use an empty destination outside the source tree.")
    for name in FILES:
        path = ROOT / name
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(ROOT):
            raise SystemExit(f"Invalid publication file: {name}")
        data = path.read_bytes()
        if name == "BFL.pdf":
            if hashlib.sha256(data).hexdigest() != PAPER_HASH:
                raise SystemExit("Paper differs from the reviewed artifact.")
        elif any(pattern.search(data) for pattern in PATTERNS):
            raise SystemExit(f"Potential disclosure in {name}. Review before exporting.")
    destination.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    subprocess.run(["git", "init", "--initial-branch=main", "--template="], cwd=destination, check=True)
    print(f"Exported {len(FILES)} reviewed files to {destination}")


if __name__ == "__main__":
    main()
