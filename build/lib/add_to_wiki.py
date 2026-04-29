#!/usr/bin/env python3
"""
add-to-wiki: Multi-format document → Obsidian wiki pages using a local LLM.

Usage:
    add-to-wiki /path/to/file.pdf
    add-to-wiki /path/to/folder/
    add-to-wiki /path/to/file.pdf --model gemma4
    add-to-wiki /path/to/folder/ --vault ~/Documents/MyWiki
    add-to-wiki /path/to/file.pdf --dry-run
    add-to-wiki /path/to/file.pdf --force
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

# ── supported input formats ───────────────────────────────────────────────────

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".pptx", ".html", ".htm", ".txt", ".md"}

# ── default config (override via ~/.config/add-to-wiki/config.json) ──────────

DEFAULTS = {
    "vault":        "~/wiki",
    "model":        "qwen3:latest",
    "ollama_host":  "http://localhost:11434",
    "max_chars":    6000,
    "topic_limit":  8,
}

CONFIG_PATH = pathlib.Path.home() / ".config" / "add-to-wiki" / "config.json"

# ── prompts ───────────────────────────────────────────────────────────────────

EXTRACT_TOPICS_PROMPT = """\
You are building a personal Obsidian wiki. Given this document, identify the \
distinct concepts or topics it covers. Aim for {limit} or fewer topics.

Return ONLY valid JSON with no explanation, preamble, or markdown fences:
{{"topics": ["Topic One", "Topic Two"]}}

Document:
{text}
"""

PAGE_PROMPT = """\
You are writing a page for a personal Obsidian wiki about: "{topic}"

Using the source document below, write a complete Markdown wiki page.

Rules:
- Start with a single # {topic} heading (no frontmatter — added separately)
- Write a 2-3 sentence summary paragraph immediately after the heading
- Use ## subheadings for key aspects, mechanisms, or sub-concepts
- Use bullet points for facts, not prose paragraphs
- Cross-link related concepts using [[Wikilink]] syntax wherever natural
- End with a ## See Also section listing 3-5 related [[Wikilinks]]
- Be concise and factual — this is a reference wiki, not an essay
- Only use fenced code blocks if the topic is technical/code-related

Source document:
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
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.loads(resp.read())["message"]["content"].strip()
    except urllib.error.URLError as e:
        print(f"[error] Ollama request failed: {e}")
        sys.exit(1)

# ── text utilities ─────────────────────────────────────────────────────────────

def slugify(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s-]", "", text)
    return re.sub(r"[\s_-]+", "-", text)


def parse_json_response(raw: str) -> dict:
    # Strip <think>...</think> blocks (qwen3 extended thinking)
    clean = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    # Strip markdown fences
    clean = re.sub(r"^```[a-z]*\n?", "", clean)
    clean = re.sub(r"\n?```$", "", clean).strip()
    return json.loads(clean)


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

# ── extraction — one function per format, no ML ───────────────────────────────

def extract_pdf(path: pathlib.Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        print("[error] pypdf not installed. Run: uv tool install --with pypdf .")
        sys.exit(1)

    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(f"<!-- page {i+1} -->\n{text}")
    return "\n\n".join(pages)


def extract_docx(path: pathlib.Path) -> str:
    try:
        from docx import Document
    except ImportError:
        print("[error] python-docx not installed. Run: uv tool install --with python-docx .")
        sys.exit(1)

    doc = Document(str(path))
    parts = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style = para.style.name if para.style else ""
        if style.startswith("Heading 1"):
            parts.append(f"# {text}")
        elif style.startswith("Heading 2"):
            parts.append(f"## {text}")
        elif style.startswith("Heading 3"):
            parts.append(f"### {text}")
        else:
            parts.append(text)
    return "\n\n".join(parts)


def extract_pptx(path: pathlib.Path) -> str:
    try:
        from pptx import Presentation
    except ImportError:
        print("[error] python-pptx not installed. Run: uv tool install --with python-pptx .")
        sys.exit(1)

    prs = Presentation(str(path))
    slides = []
    for i, slide in enumerate(prs.slides, 1):
        texts = []
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text.strip():
                texts.append(shape.text.strip())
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
        if tag in self.SKIP_TAGS:
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in self.SKIP_TAGS:
            self._skip = max(0, self._skip - 1)

    def handle_data(self, data):
        if not self._skip and data.strip():
            self._parts.append(data.strip())

    def get_text(self):
        return "\n".join(self._parts)


def extract_html(path: pathlib.Path) -> str:
    raw = path.read_text(encoding="utf-8", errors="replace")
    parser = _HTMLTextExtractor()
    parser.feed(raw)
    return html_module.unescape(parser.get_text())


def extract_text(path: pathlib.Path) -> str:
    ext = path.suffix.lower()
    print(f"  [extract] {path.name}  ({ext})")

    if ext == ".pdf":
        return extract_pdf(path)
    elif ext == ".docx":
        return extract_docx(path)
    elif ext == ".pptx":
        return extract_pptx(path)
    elif ext in (".html", ".htm"):
        return extract_html(path)
    else:  # .txt, .md
        return path.read_text(encoding="utf-8", errors="replace")

# ── wiki generation ────────────────────────────────────────────────────────────

def extract_topics(text: str, model: str, host: str, limit: int) -> list:
    prompt = EXTRACT_TOPICS_PROMPT.format(text=text[:3000], limit=limit)
    raw = ollama_chat(model, prompt, host)
    try:
        data = parse_json_response(raw)
        topics = data.get("topics", [])
        print(f"  [topics] {topics}")
        return topics
    except json.JSONDecodeError:
        print(f"  [warn] Could not parse topics JSON. Raw:\n{raw[:400]}")
        return []


def generate_page(topic: str, text: str, source_name: str,
                  model: str, host: str, max_chars: int) -> str:
    prompt = PAGE_PROMPT.format(topic=topic, text=text[:max_chars])
    content = ollama_chat(model, prompt, host)
    return make_frontmatter(title=topic, source=source_name, model=model) + content


def process_file(
    path: pathlib.Path,
    vault_pages: pathlib.Path,
    model: str,
    host: str,
    max_chars: int,
    topic_limit: int,
    state: dict,
    dry_run: bool,
    force: bool,
) -> list:
    fhash = file_hash(path)
    state_key = str(path.resolve())

    if not force and state.get(state_key) == fhash:
        print(f"  [skip] Unchanged: {path.name}  (use --force to reprocess)")
        return []

    text = extract_text(path)
    if not text.strip():
        print(f"  [warn] No text extracted from {path.name}, skipping.")
        return []
    print(f"  [extract] Got {len(text):,} chars")

    topics = extract_topics(text, model, host, topic_limit)
    if not topics:
        print(f"  [warn] No topics identified for {path.name}, skipping.")
        return []

    written = []
    for topic in topics:
        slug = slugify(topic)
        out_path = vault_pages / f"{slug}.md"

        if dry_run:
            print(f"  [dry-run] Would write: {out_path}")
            continue

        page = generate_page(topic, text, path.name, model, host, max_chars)
        out_path.write_text(page, encoding="utf-8")
        print(f"  [wiki] Written: {out_path.name}")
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
    index_path = vault / "index.md"
    index_path.write_text("".join(lines), encoding="utf-8")
    print(f"[index] Rebuilt: {index_path} ({len(pages)} pages)")

# ── file collection ────────────────────────────────────────────────────────────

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
                label = "(root)" if folder == "." else folder
                print(f"  {label}/  ({len(fs)} file(s))")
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
  add-to-wiki notes.docx --model gemma4
  add-to-wiki docs/ --vault ~/Documents/MyWiki --dry-run
  add-to-wiki report.pdf --force

supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}

config file: {CONFIG_PATH}
example config.json:
  {{
    "vault": "~/Documents/MyWiki",
    "model": "qwen3:latest",
    "topic_limit": 6
  }}
        """,
    )
    parser.add_argument("target",
                        help="File or folder to process")
    parser.add_argument("--vault",   default=config["vault"],
                        help=f"Obsidian vault root (default: {config['vault']})")
    parser.add_argument("--model",   default=config["model"],
                        help=f"Ollama model (default: {config['model']})")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be written, without writing anything")
    parser.add_argument("--force",   action="store_true",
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
    print(f"\n[add-to-wiki] {len(files)} file(s) found: {summary}")
    print(f"[add-to-wiki] Vault : {vault}")
    print(f"[add-to-wiki] Model : {args.model}")
    if args.dry_run:
        print("[add-to-wiki] Mode  : DRY RUN — nothing will be written")

    host = config["ollama_host"]
    if not args.dry_run:
        if not ollama_is_running(host):
            start_ollama(host)

    state = load_state(vault)
    total_written = []
    skipped = 0

    for i, f in enumerate(files, 1):
        label = f.relative_to(target.parent if target.is_file() else target)
        print(f"\n── [{i}/{len(files)}] {label} ──")
        written = process_file(
            path=f,
            vault_pages=vault_pages,
            model=args.model,
            host=host,
            max_chars=config["max_chars"],
            topic_limit=config["topic_limit"],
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

    print(f"\n{'─'*50}")
    if args.dry_run:
        print(f"[done] Dry run complete. Would have written {len(total_written)} page(s).")
    else:
        print(f"[done] {len(total_written)} page(s) written, {skipped} file(s) skipped.")


if __name__ == "__main__":
    main()