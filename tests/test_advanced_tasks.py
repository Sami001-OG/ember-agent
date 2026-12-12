"""Validate the advanced task seeds, hidden checks and reference solutions."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tests.advanced_tasks import TASKS
from my_agent.verify import detect_command, run


class AdvancedTaskTests(unittest.TestCase):
    def test_each_task_fails_before_and_passes_after_reference_solution(self) -> None:
        for name, task in TASKS.items():
            with self.subTest(task=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                task.seed(root)
                command = detect_command(root)
                self.assertIn("-m unittest discover", command)
                self.assertEqual(run(command, root).status, "failed")
                before = task.check(root)
                self.assertLess(before["score"], task.max_score)
                task.solution(root)
                after = task.check(root)
                self.assertEqual(after["score"], task.max_score)
                visible = run(command, root)
                self.assertEqual(visible.status, "passed", visible.output)


    def test_pagination_rejects_a_correct_slice_with_the_wrong_return_type(self) -> None:
        task = TASKS["pagination"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task.seed(root)
            task.solution(root)
            implementation = root / "app" / "paging.py"
            implementation.write_text(
                implementation.read_text().replace("list(items)", "items"),
                encoding="utf-8")
            self.assertEqual(task.check(root)["score"], 4)
            visible = run(detect_command(root), root)
            self.assertEqual(visible.status, "failed")
            self.assertIn("test_tuple_input_returns_list", visible.output)


if __name__ == "__main__":
    unittest.main()
