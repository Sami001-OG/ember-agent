"""MCP client tests using a tiny in-process stdio JSON-RPC server."""

from __future__ import annotations

import json
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from my_agent.mcp import MCPManager, _provider_tool_name

SERVER = textwrap.dedent('''
    import json, sys
    for line in sys.stdin:
        try:
            msg = json.loads(line)
        except Exception:
            continue
        if "id" not in msg:
            continue
        method = msg.get("method")
        if method == "initialize":
            result = {"protocolVersion": "2024-11-05", "capabilities": {},
                      "serverInfo": {"name": "mock", "version": "1"}}
        elif method == "tools/list":
            result = {"tools": [{"name": "echo", "description": "Echo text",
                "inputSchema": {"type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"]}}]}
        elif method == "tools/call":
            text = msg.get("params", {}).get("arguments", {}).get("text", "")
            result = {"content": [{"type": "text", "text": "ECHO:" + text}],
                      "isError": False}
        else:
            result = {}
        print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}), flush=True)
''')


class MCPTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        server = self.root / "server.py"
        server.write_text(SERVER, encoding="utf-8")
        config = {
            "mcpServers": {
                "mock": {"command": sys.executable, "args": [str(server)],
                         "risk": "low", "timeout": 10},
                "off": {"command": "no-such-binary", "enabled": False},
            }
        }
        self.config_path = self.root / "mcp.json"
        self.config_path.write_text(json.dumps(config), encoding="utf-8")
        self.manager = MCPManager(self.config_path, self.root)
        self.manager.connect_all()

    def tearDown(self) -> None:
        self.manager.close()
        self.tmp.cleanup()

    def test_discovery(self) -> None:
        self.assertIn("mcp__mock__echo", self.manager.tools)
        status = {row["server"]: row for row in self.manager.status()}
        self.assertTrue(status["mock"]["connected"])
        self.assertEqual(status["mock"]["tools"], 1)
        self.assertFalse(status["off"]["connected"])

    def test_call(self) -> None:
        from my_agent.tools.registry import get

        tool = get("mcp__mock__echo")
        self.assertIsNotNone(tool)
        result = tool.handler(None, text="hello")  # type: ignore[union-attr]
        self.assertIn("ECHO:hello", result)

    def test_reconnect_keeps_equivalent_schema_bytes_but_applies_real_changes(self) -> None:
        from my_agent.tools.registry import schemas

        def wire():
            return json.dumps(schemas({"mcp"}), separators=(",", ":"))

        server = self.root / "server.py"
        reordered = SERVER.replace('{"type": "object",\n'
                                   '                "properties": {"text": {"type": "string"}},\n'
                                   '                "required": ["text"]}',
                                   '{"required": ["text"], "properties": {"text": '
                                   '{"type": "string"}}, "type": "object"}')
        self.assertNotEqual(reordered, SERVER)
        original = wire()
        self.assertEqual(wire(), original)
        server.write_text(reordered, encoding="utf-8")
        self.manager.reconnect_all()
        self.assertEqual(wire(), original)
        server.write_text(reordered.replace("Echo text", "Return text"), encoding="utf-8")
        self.manager.reconnect_all()
        self.assertNotEqual(wire(), original)
        self.assertIn("Return text", wire())

    def test_missing_tool(self) -> None:
        result = self.manager.call("mcp__mock__nope", {})
        self.assertIn("error", result)

    def test_native_function_names_are_provider_safe(self) -> None:
        self.assertEqual(_provider_tool_name("mock", "echo"), "mcp__mock__echo")
        first = _provider_tool_name("long.server." + "x" * 80, "search.files")
        self.assertRegex(first, r"^[A-Za-z0-9_-]{1,64}$")
        self.assertEqual(first, _provider_tool_name("long.server." + "x" * 80,
                                                   "search.files"))
        self.assertNotEqual(first, _provider_tool_name("long.server." + "x" * 80,
                                                      "search_files"))


if __name__ == "__main__":
    unittest.main()
