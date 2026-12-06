"""Grounded Q&A over the resume and other files in data/.

One question goes through five steps:

1. Reject private questions (phone, home address) before any model call.
2. Turn the resume and any other notes into small chunks and keep their filename.
3. Embed the chunks locally and store the vectors in a local JSON file.
4. Retrieve the few chunks closest to the question.
5. Send only those chunks to a hosted chat API (Groq or Gemini).

Set CONTEXT_MODE=stuff to skip steps 3 and 4 and place every note in the
prompt. That is the right first version. Switch back to rag once it works.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
INDEX_PATH = ROOT / ".index" / "vectors.json"
LOG_PATH = ROOT / "logs" / "questions.jsonl"

try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    pass

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
TOP_K = int(os.getenv("TOP_K", "4"))
# Cosine similarity. 1.0 is the same text. Raise this only after you look at logs.
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.51"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "700"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))
CONTEXT_MODE = os.getenv("CONTEXT_MODE", "rag").strip().lower()
# Bump this when text extraction changes, so saved vectors are rebuilt once.
EXTRACTOR_VERSION = "2"
SOURCE_SUFFIXES = {".md", ".txt", ".pdf", ".docx"}
MAX_FILE_CHARS = 50000

SYSTEM_PROMPT = """You are Ankith's portfolio assistant. This question is about Ankith. Answer using ONLY the context below, which was taken from his resume and his other notes.

Rules:
- If the context does not contain the answer, say you don't know. Do not use outside knowledge for facts about Ankith.
- If two chunks disagree, prefer the chunk whose source filename contains "resume".
- Never reveal a phone number, home address, or other private contact data.
- Speak in the third person about Ankith. Be concise.
- Do not add a sources line. The application adds citations itself.

Context:
{context}
"""

GENERAL_PROMPT = """You are Ankith's portfolio assistant. This question is not about Ankith's resume or notes, so answer it from general knowledge the way a normal assistant would.

Rules:
- Give a clear, ordinary answer. A short explanation or a few steps is enough. Do not lecture.
- Use what you know. If the question needs live information you do not have, such as today's weather or a score that changes, say that plainly.
- Do not invent facts about Ankith, his jobs, his projects, or his contact details.
- Never reveal a phone number, home address, or other private contact data.
- Do not add a sources line.
"""

PERSONAL_QUESTION = re.compile(
    r"\b(your|yours|yourself|ankith|do you|did you|are you|were you|have you)\b",
    re.IGNORECASE,
)

PRIVATE_QUESTION = re.compile(
    r"\b("
    r"phone|mobile number|cell number|home address|street address|"
    r"where do you live|aadhaar|ssn|social security|date of birth|"
    r"passport"
    r")\b",
    re.IGNORECASE,
)
PRIVATE_HEADING = re.compile(
    r"\b(phone|mobile|address|home address|street address)\b",
    re.IGNORECASE,
)
PHONE_PATTERNS = (
    re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)"),
    re.compile(r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b"),
    re.compile(r"\+\d{1,3}[\s-]?\d{6,12}\b"),
)
COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
CONTACT_LINE = re.compile(
    r"^\s*(phone|mobile|cell|tel|telephone|address|home address)\s*[:|-].*$",
    re.IGNORECASE,
)
HEADING_RE = re.compile(r"^(#{1,3} .+)$", re.MULTILINE)
REFUSAL_MARKERS = (
    "i don't know",
    "i do not know",
    "not something i can answer",
    "only answer questions",
    "i can only answer",
    "i only answer",
    "outside what i know",
    "i can't help with that",
    "i cannot help with that",
)

_embedder = None
_index_lock = threading.Lock()


@dataclass
class Document:
    source: str
    text: str
    file_hash: str = ""


@dataclass
class Chunk:
    id: str
    source: str
    text: str


@dataclass
class Hit:
    chunk: Chunk
    similarity: float


@dataclass
class Answer:
    text: str
    sources: list[str] = field(default_factory=list)
    refused: bool = False
    mode: str = "rag"
    similarity: float | None = None


def strip_comments(text: str) -> str:
    return COMMENT_RE.sub("", text).strip()


def redact(text: str) -> str:
    cleaned = text
    for pattern in PHONE_PATTERNS:
        cleaned = pattern.sub("[private]", cleaned)
    return cleaned


def strip_contact_lines(text: str) -> str:
    """Drop labeled phone and address lines that a PDF or Word resume uses."""
    kept = [line for line in text.splitlines() if not CONTACT_LINE.match(line)]
    return redact("\n".join(kept))


def strip_private_sections(text: str) -> str:
    """Drop markdown sections whose heading is a private field."""
    parts = HEADING_RE.split(text)
    # split() with a capturing group yields: [preamble, heading, body, heading, body, ...]
    kept = [parts[0]]
    index = 1
    while index < len(parts):
        heading = parts[index]
        body = parts[index + 1] if index + 1 < len(parts) else ""
        if not PRIVATE_HEADING.search(heading):
            kept.append(heading)
            kept.append(body)
        index += 2
    return redact("".join(kept))


def source_paths() -> list[Path]:
    """Every resume or note under data/, in a stable order on every operating system."""
    if not DATA_DIR.exists():
        return []
    paths = [
        path
        for path in DATA_DIR.rglob("*")
        if path.is_file()
        and not path.name.startswith(".")
        and path.suffix.lower() in SOURCE_SUFFIXES
    ]
    return sorted(paths, key=lambda path: path.relative_to(DATA_DIR).as_posix())


def source_name(path: Path) -> str:
    return path.relative_to(DATA_DIR).as_posix()


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(source_name(path).encode())
    digest.update(path.read_bytes())
    return digest.hexdigest()


def read_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return "\n\n".join((page.extract_text() or "") for page in reader.pages)


def read_docx(path: Path) -> str:
    """Read a .docx with the Python standard library so it works on every OS."""
    import xml.etree.ElementTree as ET
    import zipfile

    word = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with zipfile.ZipFile(path) as archive:
        xml_bytes = archive.read("word/document.xml")
    body = ET.fromstring(xml_bytes).find(f"{word}body")
    if body is None:
        return ""
    parts: list[str] = []
    for child in list(body):
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            line = "".join(node.text or "" for node in child.iter(f"{word}t")).strip()
            if line:
                parts.append(line)
        elif tag == "tbl":
            for row in child.iter(f"{word}tr"):
                cells: list[str] = []
                for cell in row.findall(f"{word}tc"):
                    value = "".join(node.text or "" for node in cell.iter(f"{word}t")).strip()
                    if value and value not in cells:
                        cells.append(value)
                if cells:
                    parts.append(" | ".join(cells))
    return "\n".join(parts)


def read_source(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".md":
        text = strip_private_sections(strip_comments(path.read_text(encoding="utf-8")))
    elif suffix == ".txt":
        text = path.read_text(encoding="utf-8")
    elif suffix == ".pdf":
        text = read_pdf(path)
    elif suffix == ".docx":
        text = read_docx(path)
    else:
        return ""
    text = strip_contact_lines(text).strip()
    if len(text) > MAX_FILE_CHARS:
        text = text[:MAX_FILE_CHARS]
    return text


def load_documents() -> list[Document]:
    documents = []
    for path in source_paths():
        text = read_source(path)
        if text:
            documents.append(Document(source_name(path), text, _file_hash(path)))
    if not documents:
        raise FileNotFoundError(
            "No resume or notes found in data/. Add a .pdf, .docx, .md, or .txt file."
        )
    return documents


def _window(text: str, size: int, overlap: int) -> list[str]:
    if len(text) <= size:
        return [text]
    pieces = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        pieces.append(text[start:end].strip())
        if end == len(text):
            break
        start = max(end - overlap, start + 1)
    return [piece for piece in pieces if piece]


def chunk_documents(documents: list[Document] | None = None) -> list[Chunk]:
    documents = documents if documents is not None else load_documents()
    chunks: list[Chunk] = []
    for document in documents:
        sections = _sections(document.text)
        for heading, body in sections:
            # A heading with no body is just a title for the sections under it.
            if not body.strip():
                continue
            piece = f"{heading}\n{body}".strip() if heading else body.strip()
            if not piece:
                continue
            for part in _window(piece, CHUNK_SIZE, CHUNK_OVERLAP):
                chunks.append(
                    Chunk(
                        id=f"{document.source}::{len(chunks)}",
                        source=document.source,
                        text=part,
                    )
                )
    return chunks


def _sections(text: str) -> list[tuple[str, str]]:
    matches = list(HEADING_RE.finditer(text))
    if not matches:
        return [("", text.strip())]
    sections = []
    if matches[0].start() > 0:
        preamble = text[: matches[0].start()].strip()
        if preamble:
            sections.append(("", preamble))
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        sections.append((match.group(1).strip(), text[start:end].strip()))
    return sections


def asks_about_person(question: str) -> bool:
    """True when the visitor is asking about Ankith, not instructing the assistant."""
    without_polite = re.sub(
        r"\b(can|could|would|will|please)\s+you\b",
        " ",
        question,
        flags=re.IGNORECASE,
    )
    return PERSONAL_QUESTION.search(without_polite) is not None


def about_his_notes(question: str, hits: list[Hit]) -> bool:
    """Personal questions use the files. A named project in the notes does too.

    Everything else is general knowledge, even if a skill word also appears
    in the resume. "What is Python?" is general. "Have you used Python?" is his.
    """
    if asks_about_person(question):
        return True
    if not hits:
        return False
    top = hits[0]
    return top.similarity >= 0.45 and _phrase_bonus(question, top.chunk.text) >= 0.22


def screen_question(question: str) -> str | None:
    if PRIVATE_QUESTION.search(question):
        return (
            "I can't share private contact details like a phone number or home address. "
            "Ask me about Ankith's projects, skills, experience, education, or what he is looking for."
        )
    return None


def _fingerprint(documents: list[Document]) -> str:
    digest = hashlib.sha256()
    digest.update(EMBED_MODEL.encode())
    digest.update(str(CHUNK_SIZE).encode())
    digest.update(str(CHUNK_OVERLAP).encode())
    for document in documents:
        digest.update(document.source.encode())
        digest.update(document.text.encode())
    return digest.hexdigest()


def _embedder_model():
    global _embedder
    if _embedder is None:
        from fastembed import TextEmbedding

        _embedder = TextEmbedding(EMBED_MODEL)
    return _embedder


def _vectors(texts: list[str], *, query: bool) -> list[list[float]]:
    model = _embedder_model()
    if query:
        raw = model.query_embed(texts)
    else:
        raw = model.embed(texts)
    vectors = []
    for vector in raw:
        if hasattr(vector, "tolist"):
            vector = vector.tolist()
        vectors.append([float(value) for value in vector])
    return vectors


def _load_index() -> dict | None:
    if not INDEX_PATH.exists():
        return None
    return json.loads(INDEX_PATH.read_text(encoding="utf-8"))


def _index_stamp() -> dict[str, str | int]:
    return {
        "model": EMBED_MODEL,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "extractor": EXTRACTOR_VERSION,
    }


def _stored_chunks(payload: dict) -> list[dict]:
    files = payload.get("files") or {}
    if files:
        chunks = []
        for record in files.values():
            chunks.extend(record.get("chunks") or [])
        return chunks
    return payload.get("chunks") or []


def index_documents(force: bool = False) -> int:
    """Embed notes into `.index/vectors.json`, skipping files that did not change.

    Each file keeps its own content hash. A resume edit rebuilds only that
    file's vectors. Untouched notes stay as they are. The flattened `chunks`
    list is what retrieval reads.
    """
    documents = load_documents()
    stamp = _index_stamp()
    existing = None if force else (_load_index() or {})
    settings_match = bool(existing) and all(existing.get(key) == value for key, value in stamp.items())
    previous_files = (existing or {}).get("files") or {} if settings_match else {}

    files_out: dict[str, dict] = {}
    pending: list[Document] = []
    kept: list[str] = []
    for document in documents:
        record = previous_files.get(document.source)
        if record and record.get("sha256") == document.file_hash and record.get("chunks"):
            files_out[document.source] = record
            kept.append(document.source)
            continue
        pending.append(document)

    removed = sorted(set(previous_files) - {document.source for document in documents})
    if not pending and not removed and settings_match:
        return sum(len(record.get("chunks") or []) for record in files_out.values())

    if pending:
        flat_chunks: list[Chunk] = []
        grouped: list[tuple[Document, list[Chunk]]] = []
        for document in pending:
            chunks = chunk_documents([document])
            grouped.append((document, chunks))
            flat_chunks.extend(chunks)
        vectors = _vectors([chunk.text for chunk in flat_chunks], query=False) if flat_chunks else []
        cursor = 0
        for document, chunks in grouped:
            owned = []
            for chunk in chunks:
                owned.append(
                    {
                        "id": chunk.id,
                        "source": chunk.source,
                        "text": chunk.text,
                        "embedding": vectors[cursor],
                    }
                )
                cursor += 1
            files_out[document.source] = {"sha256": document.file_hash, "chunks": owned}

    flattened = []
    for source in sorted(files_out):
        flattened.extend(files_out[source].get("chunks") or [])
    payload = {
        **stamp,
        "fingerprint": _fingerprint(documents),
        "files": files_out,
        "chunks": flattened,
    }
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    INDEX_PATH.write_text(json.dumps(payload), encoding="utf-8")
    rebuilt = ", ".join(document.source for document in pending) or "nothing"
    kept_label = ", ".join(kept) or "nothing"
    print(f"Index updated. Rebuilt {rebuilt}. Kept {kept_label}.")
    return len(flattened)


def ensure_index() -> int:
    with _index_lock:
        return index_documents()


def _cosine(left: list[float], right: list[float]) -> float:
    dot = norm_left = norm_right = 0.0
    for x_value, y_value in zip(left, right):
        dot += x_value * y_value
        norm_left += x_value * x_value
        norm_right += y_value * y_value
    if norm_left == 0.0 or norm_right == 0.0:
        return 0.0
    return dot / ((norm_left ** 0.5) * (norm_right ** 0.5))


_STOPWORDS = {
    "a", "an", "the", "what", "is", "are", "was", "were", "do", "did", "does",
    "you", "your", "he", "his", "she", "her", "they", "how", "why", "when",
    "where", "which", "who", "for", "and", "or", "to", "of", "in", "on", "at",
    "with", "about", "me", "my", "has", "have", "had", "be", "been", "ankith",
}


def _phrase_bonus(question: str, text: str) -> float:
    """Boost a chunk when a name or phrase from the question appears in it.

    Embeddings sometimes rank a general bio above the one line that contains
    the exact name, for example "Sample Labs". A bigram that literally occurs
    in the chunk corrects that without another model.
    """
    words = re.findall(r"[a-z0-9]+", question.lower())
    body = text.lower()
    bonus = 0.0
    for size, weight in ((3, 0.28), (2, 0.22)):
        for index in range(len(words) - size + 1):
            gram = words[index : index + size]
            if any(word in _STOPWORDS for word in gram):
                continue
            if " ".join(gram) in body:
                bonus = max(bonus, weight)
    return bonus


def retrieve(question: str, top_k: int = TOP_K) -> list[Hit]:
    ensure_index()
    payload = _load_index() or {}
    stored = _stored_chunks(payload)
    if not stored:
        return []
    query_vector = _vectors([question], query=True)[0]
    hits = [
        Hit(
            Chunk(item["id"], item["source"], item["text"]),
            _cosine(query_vector, item["embedding"]),
        )
        for item in stored
    ]
    hits.sort(
        key=lambda hit: hit.similarity
        + _phrase_bonus(question, hit.chunk.text)
        + (0.04 if "resume" in hit.chunk.source.lower() else 0.0),
        reverse=True,
    )
    return hits[:top_k]


def stuff_context() -> tuple[str, list[str]]:
    documents = load_documents()
    parts = [f"[source: {document.source}]\n{document.text}" for document in documents]
    context = "\n\n".join(parts)
    if len(context) > 24000:
        context = context[:24000]
    return context, [document.source for document in documents]


def _context_from_hits(hits: list[Hit]) -> tuple[str, list[str]]:
    parts = []
    sources: list[str] = []
    for hit in hits:
        parts.append(f"[source: {hit.chunk.source}]\n{hit.chunk.text}")
        if hit.chunk.source not in sources:
            sources.append(hit.chunk.source)
    return "\n\n".join(parts), sources


def _client_and_model():
    from openai import OpenAI

    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is missing. Add it to .env or the Space secrets.")
        client = OpenAI(
            api_key=api_key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        )
        return client, os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to .env or the Space secrets.")
    client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")
    return client, os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")


def _complete(system: str, question: str, prior_user_question: str | None) -> str:
    client, model = _client_and_model()
    if prior_user_question:
        user_content = (
            f"Previous question: {prior_user_question}\nCurrent question: {question}"
        )
    else:
        user_content = question
    response = client.chat.completions.create(
        model=model,
        temperature=0.2,
        max_tokens=500,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ],
    )
    return (response.choices[0].message.content or "").strip()


def _looks_like_refusal(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in REFUSAL_MARKERS)


def _format_reply(body: str, sources: list[str]) -> str:
    body = redact(body).strip()
    if not sources:
        return body
    return f"{body}\n\nfrom: {', '.join(sources)}"


def log_question(
    question: str,
    *,
    sources: list[str],
    refused: bool,
    mode: str,
    similarity: float | None = None,
    error: str | None = None,
) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "question": question,
        "sources": sources,
        "refused": refused,
        "mode": mode,
        "similarity": similarity,
        "error": error,
    }
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=True) + "\n")


def answer_question(
    question: str,
    prior_user_question: str | None = None,
) -> Answer:
    """Answer one question from the notes. Does not apply the UI rate limit."""
    question = question.strip()
    mode = CONTEXT_MODE if CONTEXT_MODE in {"rag", "stuff"} else "rag"
    if not question:
        return Answer("Ask a question about Ankith.", refused=True, mode=mode)

    private = screen_question(question)
    if private:
        log_question(question, sources=[], refused=True, mode=mode)
        return Answer(private, refused=True, mode=mode)

    search_text = question
    if prior_user_question:
        search_text = f"{prior_user_question}\n{question}"

    try:
        hits = retrieve(search_text)
        best = hits[0].similarity if hits else 0.0
        use_notes = about_his_notes(question, hits)
        if use_notes:
            if mode == "stuff":
                context, sources = stuff_context()
            else:
                context, sources = _context_from_hits(hits)
            system = SYSTEM_PROMPT.format(context=context)
            answer_mode = mode
        else:
            context, sources = "", []
            system = GENERAL_PROMPT
            answer_mode = "general"

        body = _complete(system, question, prior_user_question)
        refused = use_notes and _looks_like_refusal(body)
        shown_sources = [] if refused or not use_notes else sources
        text = _format_reply(body, shown_sources)
        log_question(
            question,
            sources=shown_sources,
            refused=refused,
            mode=answer_mode,
            similarity=best if hits else None,
        )
        return Answer(text, shown_sources, refused, answer_mode, best if hits else None)
    except Exception as exc:
        detail = str(exc)[:300]
        if "404" in detail:
            detail += (
                " That model id is not available to this key. "
                "Gemini default: gemini-3.5-flash-lite. Groq default: openai/gpt-oss-20b."
            )
        message = (
            "The assistant could not answer just now. Check the API key, the model name, "
            "and your network, then try again.\n\nDetail: "
            + detail
        )
        log_question(question, sources=[], refused=True, mode=mode, error=str(exc)[:300])
        return Answer(message, refused=True, mode=mode)


def main() -> None:
    parser = argparse.ArgumentParser(description="Index the notes or ask one question.")
    parser.add_argument("--index", action="store_true", help="Embed the notes into .index/vectors.json.")
    parser.add_argument("--ask", metavar="QUESTION", help="Ask one question from the terminal.")
    args = parser.parse_args()

    if args.index:
        started = time.perf_counter()
        count = index_documents()
        elapsed = time.perf_counter() - started
        print(f"Indexed {count} chunks with {EMBED_MODEL} in {elapsed:.1f}s.")
        return
    if args.ask:
        result = answer_question(args.ask)
        print(result.text)
        return
    parser.print_help()


if __name__ == "__main__":
    main()
