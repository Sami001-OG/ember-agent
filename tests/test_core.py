"""Fast offline unit tests: python3 -m unittest discover -s tests -v"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from my_agent.config import Config
from my_agent.llm import LLM
from my_agent.memory import Memory
from my_agent.policy import PolicyGate
from my_agent.session import Session
from my_agent.skills import SkillRegistry
from my_agent.todo import TodoList
from my_agent.tools.builtin import calculator
from my_agent.tools.common import redact, safe_path
from my_agent.tools.intelligence import register_all
from my_agent.tools.registry import ToolContext, get, schemas, tools_for


class CoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = Config(workdir=self.root, session_dir=self.root / "sessions",
                             memory_file=self.root / "memory.json", autonomy_mode="hybrid")
        register_all()
        self.ctx = ToolContext(config=self.config, ask_user=lambda q, o: "a")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_calculator(self) -> None:
        self.assertEqual(json.loads(calculator(self.ctx, "12*3"))["result"], 36)
        self.assertIn("error", json.loads(calculator(self.ctx, "__import__('os')")))

    def test_path_sandbox(self) -> None:
        self.assertTrue(str(safe_path(self.root, "sub/file.txt")).startswith(str(self.root)))
        with self.assertRaises(ValueError):
            safe_path(self.root, "../escape.txt")

    def test_redaction(self) -> None:
        os.environ["TEST_SECRET_KEY"] = "supersecretvalue123"
        text = redact("key=supersecretvalue123 nvapi-abcdefgh12345678 token")
        self.assertNotIn("supersecretvalue123", text)
        self.assertNotIn("nvapi-abcdefgh12345678", text)
        self.assertIn("REDACTED", text)
        del os.environ["TEST_SECRET_KEY"]

    def test_registry(self) -> None:
        names = {t.name for t in tools_for({"core", "web", "intel"})}
        for expected in ("terminal", "web_search", "delegate_task", "use_skill", "patch"):
            self.assertIn(expected, names)
        all_schemas = schemas({"core"})
        self.assertTrue(any(s["function"]["name"] == "terminal" for s in all_schemas))
        self.assertIsNotNone(get("web_fetch"))

    def test_policy_modes(self) -> None:
        gate = PolicyGate(self.config)
        tool = get("terminal")
        assert tool is not None
        decision = gate.check(tool, {"command": "echo hi"}, self.ctx)
        self.assertTrue(decision.allowed)  # hybrid: simulated approval

        ctx_deny = ToolContext(config=self.config, ask_user=lambda q, o: "d")
        denied = gate.check(tool, {"command": "echo hi"}, ctx_deny)
        self.assertFalse(denied.allowed)

        self.config.autonomy_mode = "auto"
        auto = gate.check(tool, {"command": "echo hi"}, ctx_deny)
        self.assertTrue(auto.allowed)

        self.config.deny_tools = {"terminal"}
        blocked = gate.check(tool, {"command": "echo hi"}, ctx_deny)
        self.assertFalse(blocked.allowed)

    def test_session(self) -> None:
        session = Session.new(self.config.session_dir, "test")
        session.append({"role": "user", "content": "hello world"})
        loaded = Session.load(self.config.session_dir, session.id)
        self.assertEqual(loaded.messages[0]["content"], "hello world")
        self.assertEqual(len(loaded.search("hello")), 1)
        self.assertEqual(len(Session.list(self.config.session_dir)), 1)

    def test_session_persistence_scrubs_secrets(self) -> None:
        session = Session.new(self.config.session_dir, "secret")
        session.append({"role": "user", "content": "key sk-abcdefghijklmnop"})
        session.append({"role": "assistant", "content": "ok",
                        "reasoning": "key sk-abcdefghijklmnop",
                        "tool_calls": [{
                            "id": "c1", "type": "function",
                            "function": {"name": "write_file",
                                         "arguments": '{"content": "sk-abcdefghijklmnop"}'}}]})
        text = (session.path.read_text(encoding="utf-8")
                + session.log_path.read_text(encoding="utf-8"))
        self.assertNotIn("sk-abcdefghijklmnop", text)
        self.assertIn("sk-abcdefghijklmnop", session.messages[0]["content"])
        self.assertIn("sk-abcdefghijklmnop", session.messages[1]["reasoning"])

    def test_session_incremental_log_round_trip(self) -> None:
        session = Session.new(self.config.session_dir, "log")
        for index in range(3):
            session.append({"role": "user", "content": f"message {index}"})
        self.assertTrue(session.log_path.exists())
        loaded = Session.load(self.config.session_dir, session.id)
        self.assertEqual([m["content"] for m in loaded.messages],
                         ["message 0", "message 1", "message 2"])
        self.assertEqual(Session.list(self.config.session_dir)[0]["messages"], "3")
        session.delete()
        self.assertFalse(session.log_path.exists())

    def test_session_incremental_compaction(self) -> None:
        session = Session.new(self.config.session_dir, "compact")
        for index in range(25):
            session.append({"role": "user", "content": f"m{index}"})
        loaded = Session.load(self.config.session_dir, session.id)
        self.assertEqual(len(loaded.messages), 25)
        if loaded.log_path.exists():
            self.assertLess(len(loaded.log_path.read_text().splitlines()), 20)

    def test_session_list_ignores_unrelated_json(self) -> None:
        session = Session.new(self.config.session_dir, "test")
        session.append({"role": "user", "content": "keep me"})
        (self.config.session_dir / "memory.json").write_text(json.dumps([1, 2, 3]))
        (self.config.session_dir / "broken.json").write_text("{not json")
        rows = Session.list(self.config.session_dir)
        self.assertEqual([row["id"] for row in rows], [session.id])
        with self.assertRaises(ValueError):
            Session.load(self.config.session_dir, "memory")

    def test_memory(self) -> None:
        store = Memory(self.config.memory_file)
        store.add("favorite color is teal")
        store.add("lives in mars")
        self.assertEqual(store.search("favorite color")[0]["text"], "favorite color is teal")
        self.assertEqual(len(store.list()), 2)

    def test_todo(self) -> None:
        todos = TodoList()
        todos.set(["one", "two"])
        todos.update("t1", "done")
        self.assertIn("1/2 done", todos.render())

    def test_bundled_skill_assets_match_repo_skills(self) -> None:
        root = Path(__file__).resolve().parents[1]
        repo = {p.relative_to(root / "skills"): p.read_bytes()
                for p in (root / "skills").rglob("*") if p.is_file()}
        assets = {p.relative_to(root / "my_agent" / "assets" / "skills"): p.read_bytes()
                  for p in (root / "my_agent" / "assets" / "skills").rglob("*")
                  if p.is_file()}
        self.assertEqual(repo, assets)

    def test_skills(self) -> None:
        skill_dir = self.root / "skills" / "demo"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: demo\ndescription: A demo skill\nargs: topic\n---\n"
            "Do the demo thing about {{topic:everything}}."
        )
        registry = SkillRegistry([self.root / "skills"], user_root=self.root / "skills")
        self.assertEqual(registry.list()[0]["name"], "demo")
        self.assertIn("everything", registry.load("demo"))
        self.assertIn("python", registry.invoke("demo", {"topic": "python"})["content"])

    def test_skill_create_and_hot_reload(self) -> None:
        registry = SkillRegistry([self.root / "skills"], user_root=self.root / "skills")
        path = registry.create("custom", "A custom skill", "Run {{task}}", args=["task"])
        self.assertTrue(path.exists())
        self.assertIn("Run hi", registry.invoke("custom", {"task": "hi"})["content"])
        path.write_text(path.read_text().replace("Run {{task}}", "Replaced {{task}}"))
        self.assertIn("Replaced ok", registry.invoke("custom", {"task": "ok"})["content"])

    def test_llm_provider_parsing(self) -> None:
        cfg = Config(model="nim/nvidia/nemotron-3.5-lightning-30b-a3b",
                     workdir=self.root, session_dir=self.root / "s")
        llm = LLM(cfg)
        self.assertEqual(llm.provider, "nim")
        self.assertEqual(llm.model_name, "nvidia/nemotron-3.5-lightning-30b-a3b")
        self.assertIn("integrate.api.nvidia.com", llm.base_url)


if __name__ == "__main__":
    unittest.main()
