"""Guard pyproject.toml against misplaced keys. Run with:  python -m unittest -v

A TOML table header such as [project.optional-dependencies] claims every line
after it, so a [project] key written below it silently becomes an "extra" and
breaks `pip install` (this happened once: keywords/classifiers became extras).
"""

import re
import sys
import unittest
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"

# PEP 508 distribution name, optionally followed by extras/version specifiers
REQUIREMENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(\[[A-Za-z0-9,._-]+\])?\s*([<>=!~].*)?$")


@unittest.skipIf(sys.version_info < (3, 11), "tomllib needs Python 3.11+")
class PyprojectTests(unittest.TestCase):
    def setUp(self):
        import tomllib
        self.project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]

    def test_metadata_keys_live_under_project(self):
        for key in ("name", "version", "dependencies", "keywords", "classifiers"):
            self.assertIn(key, self.project, msg=key)

    def test_extras_are_only_requirements(self):
        extras = self.project.get("optional-dependencies", {})
        self.assertEqual(set(extras), {"fast", "dev", "validation", "ias15", "paper"})
        for group, reqs in extras.items():
            for req in reqs:
                self.assertRegex(req, REQUIREMENT, msg=f"{group}: {req!r}")

    def test_version_matches_package(self):
        import nbody
        self.assertEqual(self.project["version"], nbody.__version__)


if __name__ == "__main__":
    unittest.main()
