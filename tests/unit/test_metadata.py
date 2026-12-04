"""The version is written in pyproject.toml and CITATION.cff; keep them in step."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _version(path: str, pattern: str) -> str:
    match = re.search(pattern, (ROOT / path).read_text(), re.MULTILINE)
    assert match, f"no version found in {path}"
    return match.group(1)


def test_pyproject_and_citation_versions_match():
    pyproject = _version("pyproject.toml", r'^version\s*=\s*"([^"]+)"')
    citation = _version("CITATION.cff", r"^version:\s*([^\s]+)")
    assert pyproject == citation
