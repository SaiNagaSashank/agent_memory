"""User files (PDF, DOCX, XLSX, text, images) in the object store, for people and the agent.

Layout (same keys on local disk and SeaweedFS/S3):
    users/{user_id}/files/{name}               live files
    users/{user_id}/trash/{timestamp}__{name}  soft-deleted files (restorable)

Every operation is scoped to one user_id, so neither the API nor the agent can reach
another user's files. Uploads are checked against an allowlist of extensions *and* the
file's leading bytes, so a renamed HTML/script file is rejected. Deletes move files to
trash; only an explicit purge removes them permanently.
"""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from agent_memory.event_bus import EventBus
from agent_memory.storage import ObjectStoreBackend

TEXT_EXTS = {".txt", ".md", ".csv", ".json", ".log"}
OFFICE_EXTS = {".docx", ".xlsx", ".pptx"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp"}
ALLOWED_EXTS = TEXT_EXTS | OFFICE_EXTS | IMAGE_EXTS | {".pdf"}
# The agent may only author formats it can write correctly.
CREATABLE_EXTS = TEXT_EXTS | {".docx"}

CONTENT_TYPES = {
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".csv": "text/csv; charset=utf-8",
    ".json": "application/json",
    ".log": "text/plain; charset=utf-8",
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}

_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._ \-()]+")


class FileError(ValueError):
    """Invalid request (bad name, type, size, or missing file). Message is safe to show users."""


class FileNotFound(FileError):
    pass


class FileExists(FileError):
    pass


def _ext(name: str) -> str:
    dot = name.rfind(".")
    return name[dot:].lower() if dot > 0 else ""


def normalize_name(name: str) -> str:
    """Sanitize a user/agent supplied path like ``reports/Q3 summary.pdf``."""
    raw = str(name or "").replace("\\", "/").strip().strip("/")
    segments = []
    for seg in raw.split("/"):
        seg = _SEGMENT_RE.sub("_", seg).strip(" .")
        if not seg or seg in (".", ".."):
            continue
        segments.append(seg[:120])
    if not segments:
        raise FileError("File name is empty.")
    if len(segments) > 5:
        raise FileError("Folders can be at most 5 levels deep.")
    clean = "/".join(segments)
    if _ext(clean) not in ALLOWED_EXTS:
        raise FileError(f"Unsupported file type {_ext(clean) or '(none)'}. Allowed: {', '.join(sorted(ALLOWED_EXTS))}")
    return clean


def sniff_ok(ext: str, data: bytes) -> bool:
    """Check that the bytes match the extension."""
    if ext == ".pdf":
        return data[:1024].lstrip().startswith(b"%PDF-")
    if ext in OFFICE_EXTS:
        if not data.startswith(b"PK\x03\x04"):
            return False
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                return "[Content_Types].xml" in zf.namelist()
        except zipfile.BadZipFile:
            return False
    if ext == ".png":
        return data.startswith(b"\x89PNG\r\n\x1a\n")
    if ext in (".jpg", ".jpeg"):
        return data.startswith(b"\xff\xd8\xff")
    if ext == ".gif":
        return data[:6] in (b"GIF87a", b"GIF89a")
    if ext == ".webp":
        return data[:4] == b"RIFF" and data[8:12] == b"WEBP"
    if ext in TEXT_EXTS:
        if b"\x00" in data[:8192]:
            return False
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            return False
        if ext == ".json":
            try:
                json.loads(data.decode("utf-8") or "null")
            except json.JSONDecodeError:
                return False
        return True
    return False


# ---------------- text extraction ----------------

def _pdf_text(data: bytes) -> tuple[str, dict[str, Any]]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:  # noqa: BLE001
            raise FileError("PDF is password-protected.") from exc
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        pages.append(f"[page {i}]\n{(page.extract_text() or '').strip()}")
    return "\n\n".join(pages), {"pages": len(reader.pages)}


def _docx_text(data: bytes) -> tuple[str, dict[str, Any]]:
    import docx

    doc = docx.Document(io.BytesIO(data))
    parts = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style = (para.style.name or "").lower() if para.style is not None else ""
        if style.startswith("heading"):
            level = "".join(ch for ch in style if ch.isdigit()) or "1"
            text = "#" * min(int(level), 6) + " " + text
        parts.append(text)
    for t_idx, table in enumerate(doc.tables, start=1):
        parts.append(f"[table {t_idx}]")
        for row in table.rows:
            parts.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(parts), {"paragraphs": len(doc.paragraphs), "tables": len(doc.tables)}


def _xlsx_text(data: bytes, max_rows: int = 2000) -> tuple[str, dict[str, Any]]:
    from openpyxl import load_workbook

    wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    parts, rows_read = [], 0
    for ws in wb.worksheets:
        parts.append(f"[sheet {ws.title}]")
        for row in ws.iter_rows(values_only=True):
            if rows_read >= max_rows:
                parts.append(f"... (stopped after {max_rows} rows)")
                break
            if any(v is not None for v in row):
                parts.append(" | ".join("" if v is None else str(v) for v in row))
                rows_read += 1
    sheets = len(wb.worksheets)
    wb.close()
    return "\n".join(parts), {"sheets": sheets}


def _pptx_text(data: bytes) -> tuple[str, dict[str, Any]]:
    # python-pptx is optional; fall back to reading slide XML text runs directly.
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        slides = sorted(
            (n for n in zf.namelist() if re.match(r"ppt/slides/slide\d+\.xml$", n)),
            key=lambda n: int(re.findall(r"\d+", n)[-1]),
        )
        parts = []
        for i, name in enumerate(slides, start=1):
            xml = zf.read(name).decode("utf-8", errors="ignore")
            runs = re.findall(r"<a:t>([^<]*)</a:t>", xml)
            parts.append(f"[slide {i}]\n" + " ".join(r.strip() for r in runs if r.strip()))
    return "\n\n".join(parts), {"slides": len(slides)}


def extract_text(name: str, data: bytes) -> tuple[str, dict[str, Any]]:
    ext = _ext(name)
    if ext in TEXT_EXTS:
        return data.decode("utf-8", errors="replace"), {}
    if ext == ".pdf":
        return _pdf_text(data)
    if ext == ".docx":
        return _docx_text(data)
    if ext == ".xlsx":
        return _xlsx_text(data)
    if ext == ".pptx":
        return _pptx_text(data)
    if ext in IMAGE_EXTS:
        return "", {"note": "Image file; no text to extract."}
    raise FileError(f"Cannot read text from {ext} files.")


def build_docx(text: str) -> bytes:
    """Create a .docx from plain text. Lines starting with '#' become headings, '- ' bullets."""
    import docx

    doc = docx.Document()
    for line in text.splitlines():
        stripped = line.strip()
        heading = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if heading:
            doc.add_heading(heading.group(2), level=min(len(heading.group(1)), 4))
        elif stripped.startswith(("- ", "* ")):
            doc.add_paragraph(stripped[2:], style="List Bullet")
        elif stripped:
            doc.add_paragraph(stripped)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


# ---------------- service ----------------

@dataclass
class FileInfo:
    name: str
    key: str
    size_bytes: int
    content_type: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


class FileService:
    def __init__(self, object_store: ObjectStoreBackend, event_bus: EventBus | None = None, *,
                 max_upload_bytes: int = 25 * 1024 * 1024) -> None:
        self.store = object_store
        self.event_bus = event_bus
        self.max_upload_bytes = max_upload_bytes

    @staticmethod
    def _user(user_id: str) -> str:
        uid = str(user_id or "").strip()
        if not uid or "/" in uid or "\\" in uid or uid in (".", ".."):
            raise FileError("Invalid user_id.")
        return uid

    def _root(self, user_id: str) -> str:
        return f"users/{self._user(user_id)}/files/"

    def _trash_root(self, user_id: str) -> str:
        return f"users/{self._user(user_id)}/trash/"

    def _emit(self, event_type: str, summary: str, user_id: str, payload: dict[str, Any]) -> None:
        if self.event_bus is not None:
            self.event_bus.emit(event_type, "storage", summary, user_id=user_id, payload=payload)

    def _info(self, root: str, meta: Any) -> FileInfo:
        name = meta.key[len(root):]
        return FileInfo(name=name, key=meta.key, size_bytes=meta.size_bytes,
                        content_type=CONTENT_TYPES.get(_ext(name), meta.content_type or "application/octet-stream"),
                        updated_at=meta.updated_at)

    # ---- listing ----

    def list(self, user_id: str, prefix: str = "") -> list[FileInfo]:
        root = self._root(user_id)
        search = root + (prefix.strip("/") + "/" if prefix.strip("/") else "")
        infos = [self._info(root, m) for m in self.store.list_objects(search) if not m.key.endswith((".tmp", "/"))]
        return sorted(infos, key=lambda f: f.name.lower())

    def list_trash(self, user_id: str) -> list[dict[str, Any]]:
        root = self._trash_root(user_id)
        out = []
        for meta in self.store.list_objects(root):
            trash_name = meta.key[len(root):]
            deleted_at, _, original = trash_name.partition("__")
            out.append({"trash_name": trash_name, "original_name": original or trash_name,
                        "deleted_at": deleted_at, "size_bytes": meta.size_bytes})
        return sorted(out, key=lambda x: x["trash_name"], reverse=True)

    def exists(self, user_id: str, name: str) -> bool:
        return self.store.head(self._root(user_id) + normalize_name(name)) is not None

    # ---- write ----

    def save(self, user_id: str, name: str, data: bytes, *, overwrite: bool = False, source: str = "upload") -> FileInfo:
        clean = normalize_name(name)
        if len(data) == 0:
            raise FileError("File is empty.")
        if len(data) > self.max_upload_bytes:
            raise FileError(f"File is {len(data) // (1024 * 1024)} MB; the limit is {self.max_upload_bytes // (1024 * 1024)} MB.")
        ext = _ext(clean)
        if not sniff_ok(ext, data):
            raise FileError(f"File content does not look like a valid {ext} file.")
        key = self._root(user_id) + clean
        if not overwrite and self.store.head(key) is not None:
            raise FileExists(f"'{clean}' already exists. Choose another name or overwrite it.")
        meta = self.store.put_bytes(key, data, CONTENT_TYPES.get(ext, "application/octet-stream"))
        info = FileInfo(name=clean, key=key, size_bytes=len(data), content_type=CONTENT_TYPES.get(ext, ""),
                        updated_at=meta.updated_at)
        self._emit("file_saved", f"Saved file {clean} ({len(data)} bytes, {source})", user_id,
                   {"name": clean, "size_bytes": len(data), "source": source, "overwrite": overwrite})
        return info

    def create_document(self, user_id: str, name: str, content: str, *, overwrite: bool = False,
                        source: str = "agent") -> FileInfo:
        clean = normalize_name(name)
        ext = _ext(clean)
        if ext not in CREATABLE_EXTS:
            raise FileError(f"Can only create {', '.join(sorted(CREATABLE_EXTS))} files, not {ext}.")
        if ext == ".docx":
            data = build_docx(content)
        else:
            if ext == ".json":
                try:
                    content = json.dumps(json.loads(content), indent=2, ensure_ascii=False)
                except json.JSONDecodeError as exc:
                    raise FileError(f"Content is not valid JSON: {exc}") from exc
            elif ext == ".csv":
                list(csv.reader(io.StringIO(content)))  # raises csv.Error on malformed input
            data = content.encode("utf-8")
        return self.save(user_id, clean, data, overwrite=overwrite, source=source)

    # ---- read ----

    def read_bytes(self, user_id: str, name: str) -> tuple[str, bytes]:
        clean = normalize_name(name)
        data = self.store.get_bytes(self._root(user_id) + clean)
        if data is None:
            raise FileNotFound(f"No file named '{clean}'.")
        return clean, data

    def read_text(self, user_id: str, name: str, *, offset: int = 0, max_chars: int = 6000) -> dict[str, Any]:
        clean, data = self.read_bytes(user_id, name)
        text, info = extract_text(clean, data)
        offset = max(0, int(offset))
        chunk = text[offset: offset + max_chars]
        end = offset + len(chunk)
        return {
            "name": clean,
            "content_type": CONTENT_TYPES.get(_ext(clean), ""),
            "total_chars": len(text),
            "offset": offset,
            "returned_chars": len(chunk),
            "truncated": end < len(text),
            "next_offset": end if end < len(text) else None,
            "text": chunk,
            **info,
        }

    # ---- delete / restore ----

    def delete(self, user_id: str, name: str, *, source: str = "user") -> dict[str, Any]:
        clean = normalize_name(name)
        key = self._root(user_id) + clean
        if self.store.head(key) is None:
            raise FileNotFound(f"No file named '{clean}'.")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        trash_name = f"{stamp}__{clean.replace('/', '__')}"
        self.store.copy_object(key, self._trash_root(user_id) + trash_name)
        self.store.delete_object(key)
        self._emit("file_deleted", f"Moved {clean} to trash ({source})", user_id,
                   {"name": clean, "trash_name": trash_name, "source": source})
        return {"name": clean, "trash_name": trash_name, "restorable": True}

    def restore(self, user_id: str, trash_name: str, *, overwrite: bool = False) -> FileInfo:
        trash_name = str(trash_name or "")
        if "/" in trash_name or "\\" in trash_name or ".." in trash_name or "__" not in trash_name:
            raise FileError("Invalid trash entry.")
        src = self._trash_root(user_id) + trash_name
        if self.store.head(src) is None:
            raise FileNotFound("Trash entry not found.")
        original = normalize_name(trash_name.partition("__")[2].replace("__", "/"))
        dst = self._root(user_id) + original
        if not overwrite and self.store.head(dst) is not None:
            raise FileExists(f"'{original}' exists again. Delete or rename it before restoring.")
        self.store.copy_object(src, dst)
        self.store.delete_object(src)
        self._emit("file_restored", f"Restored {original} from trash", user_id, {"name": original})
        meta = self.store.head(dst)
        return self._info(self._root(user_id), meta)

    def purge(self, user_id: str, trash_name: str) -> bool:
        if "/" in trash_name or "\\" in trash_name or ".." in trash_name:
            raise FileError("Invalid trash entry.")
        key = self._trash_root(user_id) + trash_name
        if self.store.head(key) is None:
            raise FileNotFound("Trash entry not found.")
        self.store.delete_object(key)
        self._emit("file_purged", f"Permanently deleted {trash_name}", user_id, {"trash_name": trash_name})
        return True
