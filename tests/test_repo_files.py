import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_the_readme_declared_in_pyproject_exists():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert (ROOT / project["readme"]).is_file()


def test_docs_do_not_point_at_a_missing_readme():
    for doc in (ROOT / "docs").glob("*.md"):
        if "README" in doc.read_text(encoding="utf-8"):
            assert (ROOT / "README.md").is_file(), doc.name
