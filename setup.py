from setuptools import setup, find_packages
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
REQUIREMENTS_FILE = BASE_DIR / "requirements.txt"

def parse_requirements(filename):
    requirements = []
    with open(filename, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            if line.startswith("-") or line.startswith("--"):
                continue

            requirements.append(line)

    return requirements


setup(
    name="qctd",
    version="0.1.0",
    description="Quantum Computing-based Topology Design",
    author="Shinyoung Kang",
    packages=find_packages(),
    install_requires=parse_requirements(REQUIREMENTS_FILE),
    python_requires=">=3.10",
)