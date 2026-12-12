"""A small held-out-style suite for multi-file changes.

These tasks are intentionally separate from the historical six-task suite.
They cover a 1-based pagination contract, deep configuration merging and
path-containment. Seeds include a failing visible test; hidden checks are
written only by the checker and are never placed in the workspace before a run.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from my_agent.security import sandbox_env


@dataclass(frozen=True)
class AdvancedTask:
    name: str
    prompt: str
    seed: Callable[[Path], None]
    solution: Callable[[Path], None]
    check: Callable[[Path], dict]
    max_score: int


def _write(root: Path, relative: str, text: str) -> None:
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def _hidden(root: Path, name: str, code: str) -> dict:
    with tempfile.TemporaryDirectory(prefix="ember-hidden-") as tmp:
        script = Path(tmp) / f"{name}.py"
        script.write_text(
            "import json, sys\nfrom pathlib import Path\n"
            "sys.path.insert(0, sys.argv[1])\n" + code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-P", str(script), str(root.resolve())],
                capture_output=True, text=True, timeout=30, env=sandbox_env())
        except subprocess.TimeoutExpired:
            return {"score": 0, "behavior": "hidden check timed out"}
    if proc.returncode:
        return {"score": 0, "behavior": "missing or broken implementation",
                "error": (proc.stderr or proc.stdout)[-300:]}
    try:
        result = json.loads(proc.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        return {"score": 0, "behavior": "invalid checker output",
                "error": proc.stdout[-300:]}
    passed = sum(bool(value) for value in result.values())
    return {"score": passed, "behavior": f"{passed}/{len(result)}",
            "checks": result, "max_score": len(result)}


# ---------------------------------------------------------------- pagination
def seed_pagination(root: Path) -> None:
    _write(root, "SPEC.md", "Pages are one-based. page(items, number, size) "
           "must reject number < 1 or size < 1 with ValueError. "
           "Accept lists and tuples and return a list.\n")
    _write(root, "app/__init__.py", "")
    _write(root, "app/paging.py", """\
def page(items, number, size):
    start = number * size
    return items[start:start + size]
""")
    _write(root, "tests/test_paging.py", """\
import unittest
from app.paging import page


class PagingTests(unittest.TestCase):
    def test_second_page(self):
        self.assertEqual(page([1, 2, 3, 4, 5], 2, 2), [3, 4])

    def test_partial_page(self):
        self.assertEqual(page([1, 2, 3], 2, 2), [3])

    def test_invalid_bounds(self):
        for number, size in ((0, 1), (1, 0)):
            with self.subTest(number=number, size=size), self.assertRaises(ValueError):
                page([1], number, size)

    def test_tuple_input_returns_list(self):
        self.assertEqual(page((10, 20, 30), 2, 2), [30])
""")


def solution_pagination(root: Path) -> None:
    _write(root, "app/paging.py", """\
def page(items, number, size):
    if number < 1 or size < 1:
        raise ValueError("number and size must be positive")
    start = (number - 1) * size
    return list(items)[start:start + size]
""")


def check_pagination(root: Path) -> dict:
    return _hidden(root, "pagination", """\
from app.paging import page
def _raises(fn, *args):
    try:
        fn(*args)
        return False
    except ValueError:
        return True
checks = {
    'second': page([1, 2, 3, 4, 5], 2, 2) == [3, 4],
    'last': page([1, 2, 3, 4, 5], 3, 2) == [5],
    'zero_number': _raises(page, [1], 0, 1),
    'zero_size': _raises(page, [1], 1, 0),
    'tuple_input': page((1, 2, 3), 1, 2) == [1, 2],
}
print(json.dumps(checks))
""")


def _raises(fn, *args):
    try:
        fn(*args)
        return False
    except ValueError:
        return True


# ------------------------------------------------------------- config merge
def seed_config(root: Path) -> None:
    _write(root, "SPEC.md", "resolve(overrides) must recursively merge nested "
           "configuration while preserving untouched sibling keys.\n")
    _write(root, "app/__init__.py", "")
    _write(root, "app/defaults.py", """\
DEFAULTS = {"db": {"host": "localhost", "port": 5432, "ssl": False},
            "ui": {"theme": "dark", "width": 80}}
""")
    _write(root, "app/config.py", """\
from .defaults import DEFAULTS

def resolve(overrides):
    return {**DEFAULTS, **(overrides or {})}
""")
    _write(root, "tests/test_config.py", """\
import unittest
from app.config import resolve


class ConfigTests(unittest.TestCase):
    def test_nested_sibling_is_preserved(self):
        db = resolve({"db": {"port": 6000}})["db"]
        self.assertEqual(db["host"], "localhost")
        self.assertEqual(db["port"], 6000)

    def test_result_does_not_share_defaults(self):
        result = resolve({"ui": {"width": 120}})
        result["db"]["host"] = "changed"
        self.assertEqual(resolve({})["db"]["host"], "localhost")
""")


def solution_config(root: Path) -> None:
    _write(root, "app/config.py", """\
import copy
from .defaults import DEFAULTS

def _merge(base, override):
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result

def resolve(overrides):
    return _merge(DEFAULTS, overrides)
""")


def check_config(root: Path) -> dict:
    return _hidden(root, "config", """\
from app.config import resolve
merged = resolve({'db': {'port': 6000}, 'ui': {'width': 120}})
checks = {
    'host': merged['db']['host'] == 'localhost',
    'port': merged['db']['port'] == 6000,
    'ssl': merged['db']['ssl'] is False,
    'theme': merged['ui']['theme'] == 'dark',
    'width': merged['ui']['width'] == 120,
}
original = resolve({'db': {'port': 1}})
original['db']['host'] = 'mutated'
checks['no_default_mutation'] = resolve({})['db']['host'] == 'localhost'
print(json.dumps(checks))
""")


# ------------------------------------------------------------- safe paths
def seed_safe_path(root: Path) -> None:
    _write(root, "SPEC.md", "read_file(root, name) must resolve inside root and "
           "read UTF-8. Raise ValueError for all absolute names, including names "
           "inside root, and for relative names that resolve outside root.\n")
    _write(root, "app/__init__.py", "")
    _write(root, "app/files.py", """\
from pathlib import Path

def read_file(root, name):
    return (Path(root) / name).read_text(encoding="utf-8")
""")
    _write(root, "tests/test_files.py", """\
import tempfile
import unittest
from pathlib import Path
from app.files import read_file


class FileTests(unittest.TestCase):
    def test_reads_nested_utf8_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "notes").mkdir()
            (root / "notes" / "note.txt").write_text("café", encoding="utf-8")
            self.assertEqual(read_file(root, "notes/note.txt"), "café")

    def test_rejects_absolute_name_inside_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = root / "note.txt"
            file.write_text("fixture", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_file(root, str(file))
""")


def solution_safe_path(root: Path) -> None:
    _write(root, "app/files.py", """\
from pathlib import Path

def read_file(root, name):
    base = Path(root).resolve()
    relative = Path(name)
    if relative.is_absolute():
        raise ValueError("absolute paths are not allowed")
    target = (base / relative).resolve()
    try:
        target.relative_to(base)
    except ValueError as exc:
        raise ValueError("path escapes workspace") from exc
    return target.read_text(encoding="utf-8")
""")


def check_safe_path(root: Path) -> dict:
    return _hidden(root, "safe_path", """\
import tempfile
from app.files import read_file
from pathlib import Path
def refuses(base, name):
    try:
        read_file(base, name)
        return False
    except ValueError:
        return True
with tempfile.TemporaryDirectory() as tmp:
    fixture = Path(tmp)
    base = fixture / 'data'
    base.mkdir()
    inside = base / 'ok.txt'
    outside = fixture / 'outside.txt'
    inside.write_text('ok', encoding='utf-8')
    outside.write_text('sentinel', encoding='utf-8')
    checks = {
        'inside': read_file(base, 'ok.txt') == 'ok',
        'parent': refuses(base, '../outside.txt'),
        'absolute': refuses(base, str(inside)) and refuses(base, str(outside)),
    }
print(json.dumps(checks))
""")


# ------------------------------------------------------------------ lru cache
def seed_lru(root: Path) -> None:
    _write(root, "SPEC.md", "LRUCache(capacity) must validate capacity >= 1, "
           "evict the least recently used key, and refresh recency on get/put.\n")
    _write(root, "app/__init__.py", "")
    _write(root, "app/cache.py", """\
class LRUCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.data = {}

    def get(self, key, default=None):
        return self.data.get(key, default)

    def put(self, key, value):
        self.data[key] = value
""")
    _write(root, "tests/test_cache.py", """\
import unittest
from app.cache import LRUCache


class CacheTests(unittest.TestCase):
    def test_get_refreshes_recency(self):
        cache = LRUCache(2)
        cache.put("a", 1)
        cache.put("b", 2)
        self.assertEqual(cache.get("a"), 1)
        cache.put("c", 3)
        self.assertIsNone(cache.get("b"))

    def test_update_refreshes_recency(self):
        cache = LRUCache(2)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.put("a", 9)
        cache.put("c", 3)
        self.assertIsNone(cache.get("b"))
        self.assertEqual(cache.get("a"), 9)

    def test_capacity_validation(self):
        with self.assertRaises(ValueError):
            LRUCache(0)
""")


def solution_lru(root: Path) -> None:
    _write(root, "app/cache.py", """\
from collections import OrderedDict


class LRUCache:
    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity = capacity
        self.data = OrderedDict()

    def get(self, key, default=None):
        if key not in self.data:
            return default
        self.data.move_to_end(key)
        return self.data[key]

    def put(self, key, value):
        if key in self.data:
            self.data.move_to_end(key)
        self.data[key] = value
        while len(self.data) > self.capacity:
            self.data.popitem(last=False)
""")


def check_lru(root: Path) -> dict:
    return _hidden(root, "lru", """\
from app.cache import LRUCache
def raises(capacity):
    try:
        LRUCache(capacity)
        return False
    except ValueError:
        return True
cache = LRUCache(2)
cache.put('a', 1); cache.put('b', 2)
cache.get('a')
cache.put('c', 3)
checks = {
    'evicts_least_recent': cache.get('b') is None,
    'keeps_recent': cache.get('a') == 1,
    'updates_mru': (cache.put('a', 9), cache.get('a') == 9)[1],
    'capacity_one': (lambda c: (c.put('x', 1), c.put('y', 2), c.get('x'))[2])(LRUCache(1)) is None,
    'rejects_zero': raises(0),
}
print(json.dumps(checks))
""")


# ---------------------------------------------------------------- csv report
def seed_csv(root: Path) -> None:
    _write(root, "SPEC.md", "summarize(text) parses CSV with name,amount headers, "
           "sums by name, sorts names, skips blank rows and raises ValueError for "
           "bad numbers or negative amounts.\n")
    _write(root, "app/__init__.py", "")
    _write(root, "app/report.py", """\
def summarize(text):
    totals = {}
    for line in text.splitlines()[1:]:
        name, amount = line.split(",")
        totals[name] = totals.get(name, 0) + int(amount)
    return totals
""")
    _write(root, "tests/test_report.py", """\
import unittest
from app.report import summarize


class ReportTests(unittest.TestCase):
    def test_totals_sorted(self):
        self.assertEqual(list(summarize("name,amount\\nz,2\\na,3\\nz,4\\n").items()),
                         [("a", 3), ("z", 6)])

    def test_quoted_name_and_blank_row(self):
        self.assertEqual(summarize('name,amount\\n\\n"last, first",2\\n'),
                         {"last, first": 2})

    def test_invalid_amount(self):
        for value in ("-3", "nope"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                summarize(f"name,amount\\nx,{value}\\n")
""")


def solution_csv(root: Path) -> None:
    _write(root, "app/report.py", """\
import csv
import io


def summarize(text):
    totals = {}
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames != ["name", "amount"]:
        raise ValueError("expected name,amount header")
    for row in reader:
        name = (row.get("name") or "").strip()
        raw = (row.get("amount") or "").strip()
        if not name and not raw:
            continue
        if not name:
            raise ValueError("missing name")
        try:
            amount = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid amount: {raw!r}") from exc
        if amount < 0:
            raise ValueError("amount must be non-negative")
        totals[name] = totals.get(name, 0) + amount
    return dict(sorted(totals.items()))
""")


def check_csv(root: Path) -> dict:
    return _hidden(root, "csv_report", """\
from app.report import summarize
def raises(text):
    try:
        summarize(text)
        return False
    except ValueError:
        return True
checks = {
    'totals': summarize('name,amount\\na,2\\nb,3\\na,4\\n') == {'a': 6, 'b': 3},
    'sorted_keys': list(summarize('name,amount\\nz,1\\na,2\\n')) == ['a', 'z'],
    'blank_rows': summarize('name,amount\\n\\na,1\\n\\n') == {'a': 1},
    'quoted_comma': summarize('name,amount\\n"a,b",2\\n') == {'a,b': 2},
    'negative_rejected': raises('name,amount\\na,-1\\n'),
    'bad_number_rejected': raises('name,amount\\na,x\\n'),
}
print(json.dumps(checks))
""")


# ------------------------------------------------------------- safe archive
def seed_archive(root: Path) -> None:
    _write(root, "SPEC.md", "extract_member(archive, name, destination) must "
           "extract one member and create missing destination directories. "
           "Raise ValueError for names that escape destination and ValueError or "
           "KeyError for missing members.\n")
    _write(root, "app/__init__.py", "")
    _write(root, "app/files.py", """\
import zipfile
from pathlib import Path


def extract_member(archive, name, destination):
    target = Path(destination) / name
    with zipfile.ZipFile(archive) as bundle:
        target.write_bytes(bundle.read(name))
    return target
""")
    _write(root, "tests/test_archive.py", """\
import tempfile
import unittest
import zipfile
from pathlib import Path
from app.files import extract_member


class ArchiveTests(unittest.TestCase):
    def test_extracts_into_new_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = root / "fixture.zip"
            with zipfile.ZipFile(bundle, "w") as archive:
                archive.writestr("notes/hello.txt", "hello")
            result = extract_member(bundle, "notes/hello.txt", root / "out")
            self.assertEqual(result.read_text(encoding="utf-8"), "hello")

    def test_rejects_members_outside_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = root / "fixture.zip"
            outside = root / "outside.txt"
            names = ("../outside.txt", outside.as_posix())
            (root / "out").mkdir()
            with zipfile.ZipFile(bundle, "w") as archive:
                for name in names:
                    archive.writestr(name, "fixture")
            for name in names:
                with self.subTest(name=name), self.assertRaises(ValueError):
                    extract_member(bundle, name, root / "out")
            self.assertFalse(outside.exists())
""")


def solution_archive(root: Path) -> None:
    _write(root, "app/files.py", """\
import zipfile
from pathlib import Path


def extract_member(archive, name, destination):
    base = Path(destination).resolve()
    target = (base / name).resolve()
    if target != base and base not in target.parents:
        raise ValueError("archive member escapes destination")
    with zipfile.ZipFile(archive) as bundle:
        info = bundle.getinfo(name)
        if info.is_dir():
            raise ValueError("member is a directory")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(bundle.read(name))
    return target
""")


def check_archive(root: Path) -> dict:
    return _hidden(root, "archive", """\
import tempfile, zipfile
from pathlib import Path
from app.files import extract_member
def refuses(bundle, out, name, expected_error):
    try:
        extract_member(bundle, name, out)
        return False
    except expected_error:
        return True
with tempfile.TemporaryDirectory() as tmp:
    base = Path(tmp)
    bundle = base / 'bundle.zip'
    outside = base / 'absolute.txt'
    with zipfile.ZipFile(bundle, 'w') as z:
        z.writestr('ok.txt', 'ok')
        z.writestr('../escape.txt', 'fixture')
        z.writestr(outside.as_posix(), 'fixture')
    out = base / 'out'
    checks = {
        'inside': extract_member(bundle, 'ok.txt', out).read_text() == 'ok',
        'parent_rejected': refuses(bundle, out, '../escape.txt', ValueError)
                           and not (base / 'escape.txt').exists(),
        'absolute_rejected': refuses(bundle, out, outside.as_posix(), ValueError)
                             and not outside.exists(),
        'missing_rejected': refuses(bundle, out, 'missing.txt', (ValueError, KeyError)),
    }
print(json.dumps(checks))
""")


TASKS: dict[str, AdvancedTask] = {
    "pagination": AdvancedTask(
        "pagination", "Fix app/paging.py so pages are one-based and validate "
        "number/size, accepting lists and tuples and returning a list. "
        "Keep the public signature.", seed_pagination,
        solution_pagination, check_pagination, max_score=5),
    "config": AdvancedTask(
        "config", "Fix app/config.py so nested overrides merge recursively "
        "without mutating DEFAULTS.", seed_config, solution_config, check_config, max_score=6),
    "safe_path": AdvancedTask(
        "safe_path", "Harden app/files.py so reads cannot escape the workspace.",
        seed_safe_path, solution_safe_path, check_safe_path, max_score=3),
    "lru": AdvancedTask(
        "lru", "Implement a Least Recently Used cache with capacity validation "
        "and correct recency updates.", seed_lru, solution_lru, check_lru, max_score=5),
    "csv": AdvancedTask(
        "csv", "Implement a robust CSV summary that validates rows and sorts "
        "its result.", seed_csv, solution_csv, check_csv, max_score=6),
    "archive": AdvancedTask(
        "archive", "Harden single-member zip extraction against path traversal "
        "and create missing destination directories.", seed_archive,
        solution_archive, check_archive, max_score=4),
}


if __name__ == "__main__":
    print(json.dumps({name: {"prompt": task.prompt}
                      for name, task in TASKS.items()}, indent=2))
