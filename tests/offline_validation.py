"""Run Ember's offline suite with an in-process loopback network guard."""

from __future__ import annotations

import ipaddress
import os
import sys
import unittest

# Keep provider-catalog refresh from turning the "offline" suite into a live
# network test. Tests that intentionally exercise networking mock the client.
os.environ.setdefault("EMBER_OFFLINE", "1")


def numeric_address(address):
    try:
        return ipaddress.ip_address(address)
    except (TypeError, ValueError):
        return None


def loopback(address) -> bool:
    if address in (None, "", "localhost"):
        return True
    parsed = numeric_address(address)
    return bool(parsed and parsed.is_loopback)


def main() -> int:
    rejected: list[tuple[str, str]] = []
    current_test = ""

    class GuardedResult(unittest.TextTestResult):
        def startTest(self, test):
            nonlocal current_test
            current_test = test.id()
            super().startTest(test)

    def guard(event, args):
        remote_dns = (event == "socket.getaddrinfo"
                      and not (loopback(args[0]) or numeric_address(args[0])))
        remote_socket = (event in {"socket.connect", "socket.sendto"}
                         and isinstance(args[-1], tuple) and not loopback(args[-1][0]))
        if remote_dns or remote_socket:
            rejected.append((current_test, event))
            raise OSError("Offline test guard blocked off-host networking")

    sys.addaudithook(guard)
    if sys.argv[1:]:
        suite = unittest.defaultTestLoader.loadTestsFromNames(sys.argv[1:])
    else:
        suite = unittest.defaultTestLoader.discover("tests", pattern="test_*.py")
    result = unittest.TextTestRunner(verbosity=1, resultclass=GuardedResult).run(suite)
    print(f"Off-host socket/DNS attempts denied: {len(rejected)}")
    for test, event in sorted(set(rejected)):
        print(f"  {test} ({event})")
    return int(not result.wasSuccessful() or bool(rejected))


if __name__ == "__main__":
    raise SystemExit(main())
