"""File tools the agent can call: list, read, create, and delete files in the object store.

The model never chooses which user's files it touches: `user_id` comes from the
authenticated chat request, and every call goes through `FileService`, which only
reaches ``users/{user_id}/files/``. Deletes move files to trash, so an agent mistake
can be undone from the Studio.
"""

from __future__ import annotations

import json
from typing import Any

from agent_memory.files import CREATABLE_EXTS, FileError, FileService

FILE_TOOL_INSTRUCTIONS = (
    "You can manage the user's files with tools: list_files, read_file, write_file, delete_file. "
    "Call list_files when you need to know which files exist. Read a file before summarizing or "
    "answering questions about it; if read_file reports truncated=true, call it again with next_offset. "
    "Only call write_file or delete_file when the user explicitly asks to create, change, or delete a file. "
    "Never invent file names: use names returned by list_files. After a tool call, tell the user what you did."
)


def file_tool_schemas() -> list[dict[str, Any]]:
    creatable = ", ".join(sorted(CREATABLE_EXTS))
    return [
        {
            "type": "function",
            "function": {
                "name": "list_files",
                "description": "List the user's files (name, size, type, last modified).",
                "parameters": {
                    "type": "object",
                    "properties": {"folder": {"type": "string", "description": "Optional folder, e.g. 'reports'."}},
                    "required": [],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read the text of a file (PDF, DOCX, XLSX, PPTX, TXT, MD, CSV, JSON). Long files are returned in chunks.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "File name exactly as returned by list_files."},
                        "offset": {"type": "integer", "description": "Character offset to continue from (next_offset).", "default": 0},
                    },
                    "required": ["name"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": (
                    f"Create a new file ({creatable}). For .docx, write plain text; lines starting with '#' become "
                    "headings and lines starting with '- ' become bullets. Fails if the file exists unless overwrite=true."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "File name with extension, e.g. 'notes/summary.docx'."},
                        "content": {"type": "string", "description": "Full text content of the file."},
                        "overwrite": {"type": "boolean", "default": False},
                    },
                    "required": ["name", "content"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "delete_file",
                "description": "Move a file to the trash (it can be restored from the Studio). Only use when the user asked to delete it.",
                "parameters": {
                    "type": "object",
                    "properties": {"name": {"type": "string", "description": "File name exactly as returned by list_files."}},
                    "required": ["name"],
                },
            },
        },
    ]


class FileTools:
    def __init__(self, files: FileService, *, user_id: str, read_max_chars: int = 6000) -> None:
        self.files = files
        self.user_id = user_id
        self.read_max_chars = read_max_chars

    def execute(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Run one tool call. Never raises: errors are returned to the model as data."""
        if "__invalid_json__" in args:
            return {"ok": False, "error": "Tool arguments were not valid JSON."}
        try:
            if name == "list_files":
                items = self.files.list(self.user_id, str(args.get("folder") or ""))
                return {"ok": True, "count": len(items), "files": [
                    {"name": f.name, "size_bytes": f.size_bytes, "type": f.content_type.split(";")[0], "updated_at": f.updated_at[:19]}
                    for f in items[:200]
                ]}
            if name == "read_file":
                res = self.files.read_text(self.user_id, str(args.get("name", "")),
                                           offset=int(args.get("offset") or 0), max_chars=self.read_max_chars)
                return {"ok": True, **res}
            if name == "write_file":
                info = self.files.create_document(self.user_id, str(args.get("name", "")), str(args.get("content", "")),
                                                  overwrite=bool(args.get("overwrite", False)), source="agent")
                return {"ok": True, "created": info.name, "size_bytes": info.size_bytes}
            if name == "delete_file":
                res = self.files.delete(self.user_id, str(args.get("name", "")), source="agent")
                return {"ok": True, "moved_to_trash": res["name"], "restorable": True}
            return {"ok": False, "error": f"Unknown tool '{name}'."}
        except FileError as exc:
            return {"ok": False, "error": str(exc)}
        except Exception as exc:  # noqa: BLE001 - keep the agent loop alive; report the failure
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    @staticmethod
    def summarize(name: str, args: dict[str, Any], result: dict[str, Any]) -> str:
        target = args.get("name") or args.get("folder") or ""
        if not result.get("ok"):
            return f"{name}({target}) failed: {result.get('error')}"
        if name == "list_files":
            return f"list_files -> {result.get('count', 0)} file(s)"
        if name == "read_file":
            return f"read_file({target}) -> {result.get('returned_chars')} of {result.get('total_chars')} chars"
        if name == "write_file":
            return f"write_file({result.get('created')}) -> {result.get('size_bytes')} bytes"
        if name == "delete_file":
            return f"delete_file({target}) -> moved to trash"
        return f"{name}({target})"

    @staticmethod
    def to_message_content(result: dict[str, Any]) -> str:
        return json.dumps(result, ensure_ascii=False, default=str)
