"""
setup.py
"""
from pathlib import Path
from typing import List

from setuptools import find_packages, setup


def get_requirements(file_path: str) -> List[str]:
    requirements_path = Path(__file__).parent / file_path
    with requirements_path.open(encoding="utf-8") as requirements_file:
        return [
            line.strip()
            for line in requirements_file
            if line.strip()
            and not line.lstrip().startswith("#")
            and line.strip() != "-e ."
        ]


setup(
    name="networksecurity",
    version="0.0.1",
    author="Hiten",
    author_email="hiten@example.com",
    packages=find_packages(),
    install_requires=get_requirements("requirements.txt"),
)

    

