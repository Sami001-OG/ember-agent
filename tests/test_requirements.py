"""Regression tests for SPEC acceptance-requirement parsing."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from my_agent.requirements import Ledger, Requirement, evaluate, parse_requirements


class RequirementParsingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def ledger(self, spec: str):
        (self.root / "SPEC.md").write_text(spec, encoding="utf-8")
        return parse_requirements(self.root, "implement it")

    def functions(self, spec: str) -> list[str]:
        return [item.target for item in self.ledger(spec).requirements
                if item.kind == "function"]

    def test_prose_parentheticals_are_not_functions(self) -> None:
        spec = (
            "- Output lines (integer cents) must use one line per row.\n"
            "- Rows (4 fields per row) must preserve order.\n"
            "- The form (used exactly once) must be checked.\n"
            "- Implement write_rows(rows)\n")
        self.assertEqual(self.functions(spec), ["write_rows"])

    def test_parenthetical_spec_completes_only_when_real_function_exists(
            self) -> None:
        spec = (
            "- Output lines (integer cents) must use one line per row.\n"
            "- Implement write_rows(rows)\n")
        ledger = self.ledger(spec)
        evaluate(self.root, ledger)
        self.assertEqual([item.target for item in ledger.missing()],
                         ["write_rows"])
        (self.root / "app.py").write_text(
            "def write_rows(rows):\n    return rows\n", encoding="utf-8")
        evaluate(self.root, ledger)
        self.assertEqual(ledger.missing(), [])

    def test_qualified_calls_are_not_top_level_functions(self) -> None:
        spec = (
            "Rows must be read with csv.reader(handle) and dates parsed "
            "with datetime.datetime.strptime(value, fmt).\n"
            "- Parse with `csv.reader(skipinitialspace=True)`.\n"
            "- Implement parse_rows(handle)\n")
        self.assertEqual(self.functions(spec), ["parse_rows"])

    def test_use_constraints_for_qualified_calls_are_preserved(self) -> None:
        spec = (
            "Use csv.reader(handle) to read rows.\n"
            "Use models.price for pricing\n"
            "Implement parse_rows(handle)\n")
        ledger = self.ledger(spec)
        self.assertEqual(
            {item.target for item in ledger.requirements
             if item.kind == "constraint"},
            {"csv.reader", "models.price"})
        self.assertEqual(
            [item.target for item in ledger.requirements
             if item.kind == "function"], ["parse_rows"])

    def test_assignment_formula_is_not_a_deliverable(self) -> None:
        spec = (
            "Implement total_price(items) where "
            "discount = round_half_up(subtotal * rate).\n"
            "- discount = round_half_up(subtotal * rate) must be subtracted.\n"
            "Implement fee_total(items)\n")
        self.assertEqual(self.functions(spec),
                         ["total_price", "fee_total"])

    def test_explicit_helpers_are_deliverables(self) -> None:
        spec = (
            "Define a helper round_half_up(value) that rounds half up.\n"
            "Add a function called slugify(text) that lowers text.\n"
            "Implement price(items)\n")
        self.assertEqual(self.functions(spec),
                         ["round_half_up", "slugify", "price"])

    def test_multiple_deliverables_in_one_sentence(self) -> None:
        self.assertEqual(
            self.functions(
                "Implement alpha(x), beta(x) and gamma(x) in module.py.\n"),
            ["alpha", "beta", "gamma"])

    def test_prose_must_head_signatures(self) -> None:
        spec = (
            "read_file(root, name) must raise FileNotFoundError "
            "when missing.\n"
            "Pages are one-based. page(items, number, size) must "
            "reject size < 1.\n")
        self.assertEqual(self.functions(spec), ["read_file", "page"])

    def test_article_prefaced_function_must_signature(self) -> None:
        self.assertEqual(
            self.functions(
                "The `group(values)` function must preserve order "
                "(ties included).\n"),
            ["group"])

    def test_required_signature_in_otherwise_complete_ledger(self) -> None:
        spec = (
            "Implement start().\n"
            "- The `group(values)` function must preserve order "
            "(ties included).\n"
            "- You must expose `finish()`.\n")
        ledger = self.ledger(spec)
        self.assertEqual(
            [item.target for item in ledger.requirements
             if item.kind == "function"],
            ["start", "group", "finish"])
        (self.root / "app.py").write_text(
            "def start():\n    return 1\n\n\n"
            "def finish():\n    return 2\n", encoding="utf-8")
        evaluate(self.root, ledger)
        self.assertEqual([item.target for item in ledger.missing()],
                         ["group"])
        (self.root / "app.py").write_text(
            "def start():\n    return 1\n\n\n"
            "def group(values):\n    return list(values)\n\n\n"
            "def finish():\n    return 2\n", encoding="utf-8")
        evaluate(self.root, ledger)
        self.assertEqual(ledger.missing(), [])

    def test_required_functions_list_and_spaced_bullet_signature(self) -> None:
        spec = ("- Required functions are `fetch(k)` and "
                "`set_value(k, v)`\n- compute (x)\n")
        self.assertEqual(self.functions(spec),
                         ["fetch", "set_value", "compute"])

    def test_star_bullets_are_list_markers_not_operators(self) -> None:
        self.assertEqual(
            self.functions("* send(data)\n* `save(x)` must exist.\n"),
            ["send", "save"])

    def test_single_letter_function_with_literal_arg_is_kept(self) -> None:
        self.assertEqual(
            self.functions("Implement f(1) and g(x)\n"), ["f", "g"])

    def test_eg_and_returning_are_usage_examples(self) -> None:
        spec = (
            "Implement main(x)\n"
            "Implement compute(x) returning add(x, 1).\n"
            "e.g. parse(x) must return 1.\n")
        self.assertEqual(self.functions(spec), ["main", "compute"])

    def test_title_cased_spaced_nouns_are_prose(self) -> None:
        spec = (
            "- Items (red, blue) must stay sorted.\n"
            "- Numbers (floats) must be finite.\n"
            "- compute (x)\n"
            "- Implement Cache (capacity) must validate.\n")
        self.assertEqual(self.functions(spec), ["compute", "Cache"])

    def test_default_argument_signatures_preserved(self) -> None:
        spec = (
            "Implement `merge_items(items, limit=10, offset=0)` "
            "in `records.py`.\n"
            "Implement `read_document(text)` and `count_entries(entries)` "
            "in `documents.py`.\n"
            "Implement `intervals_overlap(a,b)`, `list_overlaps(events)`, "
            "`first_available(events, duration, start_at=0, "
            "end_at=60)` in `availability.py`.\n")
        self.assertEqual(
            self.functions(spec),
            ["merge_items", "read_document", "count_entries",
             "intervals_overlap", "list_overlaps", "first_available"])

    def test_parenthetical_enumeration_is_not_a_function(self) -> None:
        spec = (
            "Create logsummary.py. Read app.log and write summary.json "
            "mapping each level (INFO, WARN, ERROR) to its count.\n"
            "Implement count_levels(path)\n")
        self.assertEqual(self.functions(spec), ["count_levels"])

    def test_create_with_and_supporting_methods(self) -> None:
        spec = (
            "Create slugify.py with slugify(text). Lowercase the text.\n"
            "Create minstack.py with class MinStack supporting "
            "push(value), pop(), top(), and get_min() in O(1) time.\n")
        self.assertEqual(
            self.functions(spec),
            ["slugify", "push", "pop", "top", "get_min"])

    def test_backticked_and_spaced_signatures(self) -> None:
        spec = ("Implement `load_text(text)` and "
                "`tally_records(records)` in `textdata.py`.\n"
                "- Implement add (a, b)\n")
        self.assertEqual(self.functions(spec),
                         ["load_text", "tally_records", "add"])

    def test_incidental_example_call_is_not_a_deliverable(self) -> None:
        spec = (
            "- Call helper_method(x) to transform each value "
            "(for example, normalize(value) trims spaces)\n"
            "- Implement transform(values)\n")
        self.assertEqual(self.functions(spec), ["transform"])

    def test_behaviour_probes_are_preserved(self) -> None:
        spec = (
            "- Implement chunk(items, size)\n"
            "- chunk([1], 0) raises ValueError\n"
            "- chunk([1,2,3], 2) returns [[1,2],[3]]\n")
        (self.root / "util.py").write_text(
            "def chunk(items, size):\n"
            "    if size <= 0:\n"
            "        raise ValueError('bad')\n"
            "    return [list(items)[i:i+size] for i in range(0, len(items), size)]\n",
            encoding="utf-8")
        ledger = self.ledger(spec)
        self.assertTrue(any(item.kind == "behaviour"
                            for item in ledger.requirements))
        evaluate(self.root, ledger)
        self.assertEqual(ledger.missing(), [])

    def test_keep_visible_tests_goal_preserves_prose_evidence_and_objectives(
            self) -> None:
        goal = (
            "Build row formatting is inconsistent and accepts invalid widths. "
            "Make the package\u2019s public behavior match its specification "
            "while keeping the visible tests passing. Do not modify the tests.")
        (self.root / "SPEC.md").write_text(
            "Formatting must normalize whitespace.\n", encoding="utf-8")
        ledger = parse_requirements(self.root, goal)
        self.assertTrue(ledger.requirements)
        self.assertTrue(all(item.kind == "prose" for item in ledger.requirements))
        evaluate(self.root, ledger)
        self.assertTrue(ledger.missing())
        self.assertTrue(all(not item.satisfied and item.evidence ==
                            "prose requirement cannot be verified automatically"
                            for item in ledger.requirements))
        mixed = Ledger([
            Requirement("prose:0", "Behavior must be right.", "prose"),
            Requirement("fn:required", "Implement required().", "function",
                        target="required"),
        ])
        evaluate(self.root, mixed)
        self.assertEqual([item.id for item in
                          mixed.missing(allow_unchecked_prose=True)],
                         ["fn:required"])
        self.assertEqual(len(mixed.missing()), 2)

    def test_filtered_parenthetical_only_spec_stays_a_prose_contract(
            self) -> None:
        ledger = self.ledger(
            "The parser must reject empty lines (integer cents) "
            "and return an error.\n")
        self.assertTrue(ledger.requirements)
        self.assertTrue(all(item.kind == "prose"
                            for item in ledger.requirements))
        evaluate(self.root, ledger)
        self.assertTrue(ledger.missing())


if __name__ == "__main__":
    unittest.main()
