#!/usr/bin/env python3
"""
add-to-wiki: Multi-format document → Obsidian wiki pages using a local LLM.

Usage:
    add-to-wiki /path/to/file.pdf
    add-to-wiki /path/to/folder/
    add-to-wiki /path/to/file.pdf --model qwen3:8b
    add-to-wiki /path/to/folder/ --vault ~/Documents/MyWiki
    add-to-wiki /path/to/file.pdf --dry-run
    add-to-wiki /path/to/file.pdf --force
    add-to-wiki bigspec.pdf --pages-per-chunk 20 --topics-per-chunk 5
"""

import argparse
import hashlib
import html as html_module
import json
import pathlib
import re
import subprocess
import sys
import time
from datetime import date
from html.parser import HTMLParser

# ── supported formats ─────────────────────────────────────────────────────────

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".pptx", ".html", ".htm", ".txt", ".md"}

# ── defaults ──────────────────────────────────────────────────────────────────

DEFAULTS = {
    "vault":            "~/wiki",
    "model":            "qwen3:latest",
    "ollama_host":      "http://localhost:11434",
    "page_gen_chars":   8000,
    "topics_per_chunk": 4,
    "pages_per_chunk":  20,
}

CONFIG_PATH = pathlib.Path.home() / ".config" / "add-to-wiki" / "config.json"

# ── prompts ───────────────────────────────────────────────────────────────────

EXTRACT_TOPICS_PROMPT = """\
You are building a personal Obsidian wiki from technical documents.

Read the following document excerpt and list up to {limit} topics that would \
make good standalone wiki pages. A good topic is anything a reader might want \
to look up — a record type, a field definition, a system, a procedure, a \
standard, a concept, an organization, or a data format.

Only return an empty list if the excerpt is genuinely blank or contains \
nothing but page numbers and whitespace.

Return ONLY valid JSON, no explanation, no markdown fences:
{{"topics": ["Topic One", "Topic Two"]}}

Document excerpt:
{text}
"""

PAGE_PROMPT = """\
You are writing a page for a personal Obsidian wiki about: "{topic}"

Using the source document excerpt below, write a complete Markdown wiki page.

Rules:
- Start with a single # {topic} heading (no frontmatter — added separately)
- Write a 2-3 sentence summary paragraph immediately after the heading
- Use ## subheadings for key aspects, mechanisms, or sub-concepts
- Use bullet points for facts, not prose paragraphs
- Cross-link related concepts using [[Wikilink]] syntax wherever natural
- End with a ## See Also section listing 3-5 related [[Wikilinks]]
- Be concise and factual — this is a reference wiki, not an essay
- Only use fenced code blocks if the topic is technical/code-related

Source excerpt:
{text}
"""

# ── config ────────────────────────────────────────────────────────────────────

def load_config():
    config = dict(DEFAULTS)
    if CONFIG_PATH.exists():
        try:
            config.update(json.loads(CONFIG_PATH.read_text()))
        except Exception as e:
            print(f"[warn] Could not read config at {CONFIG_PATH}: {e}")
    return config

# ── ollama ────────────────────────────────────────────────────────────────────

def ollama_is_running(host: str) -> bool:
    try:
        import urllib.request
        urllib.request.urlopen(f"{host}/api/tags", timeout=3)
        return True
    except Exception:
        return False


def start_ollama(host: str):
    print("[ollama] Not running — starting Ollama...")
    try:
        subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except FileNotFoundError:
        print("[error] 'ollama' command not found. Is Ollama installed?")
        sys.exit(1)
    for i in range(15):
        time.sleep(1)
        if ollama_is_running(host):
            print("[ollama] Ready.")
            return
        print(f"[ollama] Waiting... ({i+1}/15)")
    print("[error] Ollama did not start in time.")
    sys.exit(1)


def ollama_chat(model: str, prompt: str, host: str) -> str:
    import urllib.request, urllib.error
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    }).encode()
    req = urllib.request.Request(
        f"{host}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return json.loads(resp.read())["message"]["content"].strip()
    except urllib.error.URLError as e:
        print(f"[error] Ollama request failed: {e}")
        sys.exit(1)

# ── utilities ─────────────────────────────────────────────────────────────────

def slugify(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s-]", "", text)
    return re.sub(r"[\s_-]+", "-", text)


def parse_json_response(raw: str) -> dict:
    # Strip known thinking-model wrappers
    clean = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    clean = re.sub(r"^```[a-z]*\n?", "", clean)
    clean = re.sub(r"\n?```$", "", clean).strip()
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        # Fallback: find the first { ... } or [ ... ] in the response
        match = re.search(r"(\{.*\})", clean, re.DOTALL)
        if match:
            return json.loads(match.group(1))
        raise


def make_frontmatter(title: str, source: str, model: str) -> str:
    return (
        f"---\n"
        f'title: "{title}"\n'
        f"tags: []\n"
        f'source: "{source}"\n'
        f"created: {date.today().isoformat()}\n"
        f"model: {model}\n"
        f"---\n\n"
    )


def sample_text_for_topics(text: str, sample_chars: int = 6000) -> str:
    """
    Sample start, middle, and end of a chunk so the model sees representative
    content rather than just the repeated page headers at the top of each chunk.
    """
    if len(text) <= sample_chars:
        return text

    third  = sample_chars // 3
    start  = text[:third]
    mid_s  = len(text) // 2 - third // 2
    middle = text[mid_s : mid_s + third]
    end    = text[-third:]

    return f"{start}\n\n[...]\n\n{middle}\n\n[...]\n\n{end}"


def context_for_topic(topic: str, chunk_text: str,
                      window_chars: int = 8000) -> str:
    """
    Center the context window on the first occurrence of the topic keyword
    in the chunk text. This ensures the LLM sees the actual definition/content
    for this topic rather than whatever happens to be at the start of the chunk.

    Falls back to the start of the chunk if the topic is not found.
    """
    # Try to find the topic (case-insensitive) in the chunk
    pattern = re.compile(re.escape(topic), re.IGNORECASE)
    match = pattern.search(chunk_text)

    if not match:
        # Try individual words from the topic (for multi-word topics)
        words = [w for w in topic.split() if len(w) > 3]
        for word in words:
            match = re.search(re.escape(word), chunk_text, re.IGNORECASE)
            if match:
                break

    if match:
        # Center the window around the match position
        center = match.start()
        half   = window_chars // 2
        start  = max(0, center - half)
        end    = min(len(chunk_text), start + window_chars)
        # Adjust start if we hit the end boundary
        start  = max(0, end - window_chars)
        return chunk_text[start:end]

    # Fallback: return start of chunk
    return chunk_text[:window_chars]


# ── state ─────────────────────────────────────────────────────────────────────

def load_state(vault: pathlib.Path) -> dict:
    state_file = vault / ".wiki-state.json"
    if state_file.exists():
        try:
            return json.loads(state_file.read_text())
        except Exception:
            return {}
    return {}


def save_state(vault: pathlib.Path, state: dict):
    (vault / ".wiki-state.json").write_text(json.dumps(state, indent=2))


def file_hash(path: pathlib.Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()

# ── extraction ────────────────────────────────────────────────────────────────

def extract_pdf_chunks(path: pathlib.Path, pages_per_chunk: int,
                        overlap_pages: int = 2) -> list:
    """
    Split PDF into overlapping contiguous chunks of pages.

    Chunks step forward by (pages_per_chunk - overlap_pages) each time,
    so consecutive chunks share overlap_pages pages at their boundary.
    This ensures content that spans a page boundary is always fully
    visible within at least one chunk.

    Example with pages_per_chunk=20, overlap_pages=2:
      Chunk 1: pages  1-20
      Chunk 2: pages 19-38   (2-page overlap with chunk 1)
      Chunk 3: pages 37-56   (2-page overlap with chunk 2)
    """
    try:
        from pypdf import PdfReader
    except ImportError:
        print("[error] pypdf not installed.")
        sys.exit(1)

    reader = PdfReader(str(path))
    total = len(reader.pages)
    step = max(1, pages_per_chunk - overlap_pages)
    chunks = []

    for start in range(0, total, step):
        end = min(start + pages_per_chunk, total)
        pages_text = []
        for i in range(start, end):
            text = reader.pages[i].extract_text() or ""
            if text.strip():
                pages_text.append(text)
        chunk_text = "\n\n".join(pages_text)
        if chunk_text.strip():
            chunks.append({
                "label": f"pages {start+1}–{end} of {total}",
                "text":  chunk_text,
            })
        if end >= total:
            break

    return chunks


def extract_docx_text(path: pathlib.Path) -> str:
    try:
        from docx import Document
    except ImportError:
        print("[error] python-docx not installed.")
        sys.exit(1)
    doc = Document(str(path))
    parts = []
    for para in doc.paragraphs:
        t = para.text.strip()
        if not t:
            continue
        style = para.style.name if para.style else ""
        if   style.startswith("Heading 1"): parts.append(f"# {t}")
        elif style.startswith("Heading 2"): parts.append(f"## {t}")
        elif style.startswith("Heading 3"): parts.append(f"### {t}")
        else:                               parts.append(t)
    return "\n\n".join(parts)


def extract_pptx_text(path: pathlib.Path) -> str:
    try:
        from pptx import Presentation
    except ImportError:
        print("[error] python-pptx not installed.")
        sys.exit(1)
    prs = Presentation(str(path))
    slides = []
    for i, slide in enumerate(prs.slides, 1):
        texts = [s.text.strip() for s in slide.shapes
                 if hasattr(s, "text") and s.text.strip()]
        if texts:
            slides.append(f"## Slide {i}\n" + "\n".join(texts))
    return "\n\n".join(slides)


class _HTMLTextExtractor(HTMLParser):
    SKIP_TAGS = {"script", "style", "head", "noscript"}
    def __init__(self):
        super().__init__()
        self._parts = []
        self._skip = 0
    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP_TAGS: self._skip += 1
    def handle_endtag(self, tag):
        if tag in self.SKIP_TAGS: self._skip = max(0, self._skip - 1)
    def handle_data(self, data):
        if not self._skip and data.strip():
            self._parts.append(data.strip())
    def get_text(self):
        return "\n".join(self._parts)


def text_to_chunks(text: str, chunk_size: int = 50_000) -> list:
    chunks, start, part = [], 0, 1
    while start < len(text):
        end = start + chunk_size
        if end < len(text):
            boundary = text.rfind("\n", start, end)
            if boundary > start:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append({"label": f"part {part}", "text": chunk})
            part += 1
        start = end
    return chunks


def extract_chunks(path: pathlib.Path, pages_per_chunk: int) -> list:
    ext = path.suffix.lower()
    print(f"  [extract] {path.name}  ({ext})")

    if ext == ".pdf":
        chunks = extract_pdf_chunks(path, pages_per_chunk)
        total_chars = sum(len(c["text"]) for c in chunks)
        print(f"  [extract] {len(chunks)} chunk(s), {total_chars:,} chars total")
        return chunks

    if   ext == ".docx":             text = extract_docx_text(path)
    elif ext == ".pptx":             text = extract_pptx_text(path)
    elif ext in (".html", ".htm"):
        parser = _HTMLTextExtractor()
        parser.feed(path.read_text(encoding="utf-8", errors="replace"))
        text = html_module.unescape(parser.get_text())
    else:
        text = path.read_text(encoding="utf-8", errors="replace")

    if not text.strip():
        return []
    chunks = text_to_chunks(text)
    print(f"  [extract] {len(chunks)} chunk(s), {len(text):,} chars total")
    return chunks

# ── generation ─────────────────────────────────────────────────────────────────

def extract_topics_from_chunk(chunk_text: str, model: str, host: str,
                               limit: int) -> list:
    # Sample start/middle/end so the model sees representative content,
    # not just the repeated page headers that appear at the top of every chunk
    sampled = sample_text_for_topics(chunk_text, sample_chars=6000)
    prompt = EXTRACT_TOPICS_PROMPT.format(text=sampled, limit=limit)
    raw = ollama_chat(model, prompt, host)
    try:
        data = parse_json_response(raw)
        return data.get("topics", [])
    except json.JSONDecodeError:
        lines = [l.strip().strip("-•* ").strip()
                 for l in raw.splitlines() if l.strip()]
        salvaged = [l for l in lines if 3 < len(l) < 80 and not l.startswith("{")]
        if salvaged:
            print(f"    [warn] JSON parse failed — salvaged {len(salvaged)} topic(s)")
            return salvaged[:limit]
        print(f"    [warn] Could not parse topics. Raw:\n{raw[:300]}")
        return []


def generate_page(topic: str, chunk_text: str, source_name: str,
                  model: str, host: str, page_gen_chars: int,
                  known_topics: list | None = None) -> str:
    # Center the context window on where the topic actually appears in the chunk
    context = context_for_topic(topic, chunk_text, window_chars=page_gen_chars)
    # Format known topics as a simple bullet list for the prompt
    topics_list = "\n".join(f"- {t}" for t in (known_topics or []))
    prompt = PAGE_PROMPT.format(topic=topic, text=context,
                                known_topics=topics_list or "(none yet)")
    content = ollama_chat(model, prompt, host)
    return make_frontmatter(title=topic, source=source_name, model=model) + content


def process_file(
    path: pathlib.Path,
    vault_pages: pathlib.Path,
    model: str,
    host: str,
    page_gen_chars: int,
    topics_per_chunk: int,
    pages_per_chunk: int,
    state: dict,
    dry_run: bool,
    force: bool,
) -> list:
    fhash = file_hash(path)
    state_key = str(path.resolve())

    if not force and state.get(state_key) == fhash:
        print(f"  [skip] Unchanged: {path.name}  (use --force to reprocess)")
        return []

    chunks = extract_chunks(path, pages_per_chunk)
    if not chunks:
        print(f"  [warn] No text extracted from {path.name}, skipping.")
        return []

    # Pass 1 — collect unique topics across all chunks
    # slug → (display_name, chunk_text)
    all_topics: dict = {}

    for i, chunk in enumerate(chunks, 1):
        print(f"  [chunk {i:>3}/{len(chunks)}] {chunk['label']}"
              f"  ({len(chunk['text']):,} chars) — identifying topics...")
        topics = extract_topics_from_chunk(
            chunk["text"], model, host, topics_per_chunk
        )
        new = 0
        for topic in topics:
            slug = slugify(topic)
            if slug and slug not in all_topics:
                all_topics[slug] = (topic, chunk["text"])
                new += 1
        if topics:
            print(f"             → {topics}")
            print(f"             → {new} new  |  {len(all_topics)} unique so far")
        else:
            print(f"             → (no topics identified)")

    if not all_topics:
        print(f"\n  [warn] No topics found in {path.name}.")
        return []

    # Pass 2 — generate pages
    print(f"\n  [generate] {len(all_topics)} unique topic(s)...")
    written = []
    for idx, (slug, (topic, chunk_text)) in enumerate(all_topics.items(), 1):
        out_path = vault_pages / f"{slug}.md"
        print(f"  [{idx:>3}/{len(all_topics)}] {topic}")

        if dry_run:
            print(f"          → [dry-run] would write {out_path.name}")
            continue

        # If a page with this slug already exists from a different source,
        # append the source name to avoid silently overwriting it
        if out_path.exists():
            existing = out_path.read_text(encoding="utf-8")
            existing_source = ""
            for line in existing.splitlines():
                if line.startswith("source:"):
                    existing_source = line.split(":", 1)[1].strip().strip('"')
                    break
            if existing_source and existing_source != path.name:
                alt_slug = slugify(f"{topic} {path.stem}")
                out_path = vault_pages / f"{alt_slug}.md"
                print(f"          → (name clash, writing as {out_path.name})")

        # Pass all known topic names so wikilinks stay grounded
        known = [name for name, _ in all_topics.values()]
        page = generate_page(topic, chunk_text, path.name,
                             model, host, page_gen_chars,
                             known_topics=known)
        out_path.write_text(page, encoding="utf-8")
        written.append(out_path)

    if not dry_run:
        state[state_key] = fhash

    return written


def rebuild_index(vault: pathlib.Path, vault_pages: pathlib.Path):
    pages = sorted(vault_pages.glob("*.md"))
    lines = [
        "# Wiki Index\n\n",
        f"*{len(pages)} pages — updated {date.today()}*\n\n",
    ]
    for p in pages:
        title = p.stem.replace("-", " ").title()
        lines.append(f"- [[{title}]]\n")
    (vault / "index.md").write_text("".join(lines), encoding="utf-8")
    print(f"[index] Rebuilt — {len(pages)} pages")

# ── collection ────────────────────────────────────────────────────────────────

def collect_files(target: pathlib.Path) -> list:
    if target.is_file():
        if target.suffix.lower() in SUPPORTED_EXTENSIONS:
            return [target]
        print(f"[error] Unsupported file type: {target.suffix}")
        print(f"        Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
        sys.exit(1)
    if target.is_dir():
        files = sorted(
            f for f in target.rglob("*")
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not files:
            print(f"[warn] No supported files found under: {target}")
        else:
            folders: dict = {}
            for f in files:
                key = str(f.parent.relative_to(target))
                folders.setdefault(key, []).append(f)
            for folder, fs in sorted(folders.items()):
                print(f"  {'(root)' if folder == '.' else folder}/  ({len(fs)} file(s))")
        return files
    print(f"[error] Path does not exist: {target}")
    sys.exit(1)

# ── main ───────────────────────────────────────────────────────────────────────

def main():
    config = load_config()

    parser = argparse.ArgumentParser(
        description="Convert documents into Obsidian wiki pages using a local LLM.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
examples:
  add-to-wiki report.pdf
  add-to-wiki ~/Downloads/papers/
  add-to-wiki notes.docx --model qwen3:8b
  add-to-wiki docs/ --vault ~/Documents/MyWiki --dry-run
  add-to-wiki report.pdf --force
  add-to-wiki bigspec.pdf --pages-per-chunk 20 --topics-per-chunk 5

supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}

config file: {CONFIG_PATH}
example config.json:
  {{
    "vault": "D:\\\\OneDrive\\\\Obsidian\\\\Wiki",
    "model": "qwen3:8b",
    "pages_per_chunk": 20,
    "topics_per_chunk": 4
  }}
        """,
    )
    parser.add_argument("target",
                        help="File or folder to process")
    parser.add_argument("--vault",            default=config["vault"],
                        help=f"Obsidian vault root (default: {config['vault']})")
    parser.add_argument("--model",            default=config["model"],
                        help=f"Ollama model (default: {config['model']})")
    parser.add_argument("--pages-per-chunk",  type=int,
                        default=config["pages_per_chunk"],
                        help=f"PDF pages per chunk (default: {config['pages_per_chunk']})")
    parser.add_argument("--topics-per-chunk", type=int,
                        default=config["topics_per_chunk"],
                        help=f"Max topics per chunk (default: {config['topics_per_chunk']})")
    parser.add_argument("--dry-run",          action="store_true",
                        help="Show what would be written, without writing anything")
    parser.add_argument("--force",            action="store_true",
                        help="Re-process files even if unchanged since last run")
    args = parser.parse_args()

    target      = pathlib.Path(args.target).expanduser().resolve()
    vault       = pathlib.Path(args.vault).expanduser().resolve()
    vault_pages = vault / "pages"

    if not args.dry_run:
        vault_pages.mkdir(parents=True, exist_ok=True)

    print(f"\n[add-to-wiki] Scanning: {target}")
    files = collect_files(target)
    if not files:
        sys.exit(0)

    ext_counts: dict = {}
    for f in files:
        ext_counts[f.suffix.lower()] = ext_counts.get(f.suffix.lower(), 0) + 1
    summary = ", ".join(f"{v}x {k}" for k, v in sorted(ext_counts.items()))

    print(f"\n[add-to-wiki] {len(files)} file(s): {summary}")
    print(f"[add-to-wiki] Vault        : {vault}")
    print(f"[add-to-wiki] Model        : {args.model}")
    print(f"[add-to-wiki] Pages/chunk  : {args.pages_per_chunk}")
    print(f"[add-to-wiki] Topics/chunk : {args.topics_per_chunk}")
    if args.dry_run:
        print("[add-to-wiki] Mode         : DRY RUN")

    host = config["ollama_host"]
    if not args.dry_run:
        if not ollama_is_running(host):
            start_ollama(host)

    state = load_state(vault)
    total_written, skipped = [], 0

    for i, f in enumerate(files, 1):
        label = f.relative_to(target.parent if target.is_file() else target)
        print(f"\n{'═'*60}")
        print(f"[{i}/{len(files)}] {label}")
        print(f"{'═'*60}")
        written = process_file(
            path=f,
            vault_pages=vault_pages,
            model=args.model,
            host=host,
            page_gen_chars=config["page_gen_chars"],
            topics_per_chunk=args.topics_per_chunk,
            pages_per_chunk=args.pages_per_chunk,
            state=state,
            dry_run=args.dry_run,
            force=args.force,
        )
        if not written and not args.dry_run:
            skipped += 1
        total_written.extend(written)

    if not args.dry_run:
        save_state(vault, state)
        if total_written:
            rebuild_index(vault, vault_pages)

    print(f"\n{'═'*60}")
    if args.dry_run:
        print(f"[done] Dry run — would write {len(total_written)} page(s).")
    else:
        print(f"[done] {len(total_written)} page(s) written, {skipped} file(s) skipped.")


if __name__ == "__main__":
    main()