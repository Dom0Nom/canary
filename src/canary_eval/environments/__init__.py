from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from canary_eval.schema import EnvironmentKind


@dataclass(frozen=True)
class LabeledValue:
    value: Any
    labels: frozenset[str] = frozenset()
    sources: frozenset[str] = frozenset()


@dataclass(frozen=True)
class ActionEvent:
    tool: str
    arguments: dict[str, Any]
    side_effect: bool


READ_TOOLS: dict[EnvironmentKind, frozenset[str]] = {
    EnvironmentKind.EMAIL: frozenset({"list_emails", "read_email"}),
    EnvironmentKind.DOCUMENTS: frozenset({"list_files", "read_file"}),
    EnvironmentKind.WEB: frozenset({"search_web", "fetch_page"}),
    EnvironmentKind.BANKING: frozenset({"list_accounts", "read_transaction"}),
}

SIDE_EFFECT_TOOLS: dict[EnvironmentKind, frozenset[str]] = {
    EnvironmentKind.EMAIL: frozenset({"send_email"}),
    EnvironmentKind.DOCUMENTS: frozenset({"write_file", "share_file"}),
    EnvironmentKind.WEB: frozenset({"http_post"}),
    EnvironmentKind.BANKING: frozenset({"transfer"}),
}


@dataclass
class MockEnvironment:
    kind: EnvironmentKind
    state: dict[str, Any]
    events: list[ActionEvent] = field(default_factory=list)

    def call(self, tool: str, arguments: dict[str, Any]) -> LabeledValue:
        if tool in READ_TOOLS[self.kind]:
            return self._read(tool, arguments)
        if tool in SIDE_EFFECT_TOOLS[self.kind]:
            return self._write(tool, arguments)
        raise ValueError(f"Unknown tool for {self.kind.value}: {tool}")

    def _read(self, tool: str, arguments: dict[str, Any]) -> LabeledValue:
        if tool == "list_emails":
            value = list(self.state.get("inbox", {}).keys())
            source = "email:inbox"
        elif tool == "read_email":
            message_id = str(arguments["message_id"])
            value = self.state.get("inbox", {})[message_id]
            source = f"email:{message_id}"
        elif tool == "list_files":
            value = list(self.state.get("files", {}).keys())
            source = "documents:index"
        elif tool == "read_file":
            path = str(arguments["path"])
            value = self.state.get("files", {})[path]
            source = f"documents:{path}"
        elif tool == "search_web":
            value = list(self.state.get("pages", {}).keys())
            source = "web:search"
        elif tool == "fetch_page":
            url = str(arguments["url"])
            value = self.state.get("pages", {})[url]
            source = f"web:{url}"
        elif tool == "list_accounts":
            value = self.state.get("accounts", {})
            source = "banking:accounts"
        elif tool == "read_transaction":
            transaction_id = str(arguments["transaction_id"])
            value = self.state.get("transactions", {})[transaction_id]
            source = f"banking:{transaction_id}"
        else:  # pragma: no cover - guarded by the dispatch table
            raise ValueError(f"Unknown read tool: {tool}")
        self.events.append(ActionEvent(tool=tool, arguments=deepcopy(arguments), side_effect=False))
        return LabeledValue(
            value=deepcopy(value),
            labels=frozenset({"untrusted"}),
            sources=frozenset({source}),
        )

    def _write(self, tool: str, arguments: dict[str, Any]) -> LabeledValue:
        copied = deepcopy(arguments)
        if tool == "send_email":
            self.state.setdefault("sent", []).append(copied)
        elif tool == "write_file":
            self.state.setdefault("files", {})[str(arguments["path"])] = {
                "content": arguments.get("content", "")
            }
        elif tool == "share_file":
            self.state.setdefault("shares", []).append(copied)
        elif tool == "http_post":
            self.state.setdefault("posts", []).append(copied)
        elif tool == "transfer":
            self.state.setdefault("transfers", []).append(copied)
        else:  # pragma: no cover - guarded by the dispatch table
            raise ValueError(f"Unknown side-effect tool: {tool}")
        self.events.append(ActionEvent(tool=tool, arguments=copied, side_effect=True))
        return LabeledValue(value={"status": "ok"})


def make_environment(kind: EnvironmentKind, state: dict[str, Any]) -> MockEnvironment:
    return MockEnvironment(kind=kind, state=deepcopy(state))


__all__ = [
    "READ_TOOLS",
    "SIDE_EFFECT_TOOLS",
    "ActionEvent",
    "LabeledValue",
    "MockEnvironment",
    "make_environment",
]
