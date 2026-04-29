# add-to-wiki

Convert documents into Obsidian wiki pages using Docling + a local LLM via Ollama.
No cloud, no always-on daemon — runs on demand and starts Ollama automatically if needed.

## Install

```bash
cd wiki-tool
pip install -e .
```

This installs the `add-to-wiki` command globally in your Python environment.

## Usage

```bash
# Single file
add-to-wiki report.pdf

# Entire folder (recursive)
add-to-wiki ~/Downloads/papers/

# Different model
add-to-wiki notes.docx --model gemma4

# Different vault
add-to-wiki docs/ --vault ~/Documents/MyWiki

# Preview without writing anything
add-to-wiki docs/ --dry-run

# Re-process a file you've already processed
add-to-wiki report.pdf --force
```

## What it does

1. Scans the file or folder for supported documents
2. Starts Ollama automatically if it isn't running
3. Extracts clean text from each document via **Docling**
4. Asks the LLM to identify distinct topics in the document
5. Generates one focused Markdown wiki page per topic
6. Writes pages to `<vault>/pages/<slug>.md` with YAML frontmatter
7. Rebuilds `<vault>/index.md` with wikilinks to all pages
8. Records a hash of each processed file — unchanged files are skipped on future runs

## Supported formats

PDF, DOCX, PPTX, HTML, TXT, MD

## Config

Copy `config.example.json` to `~/.config/add-to-wiki/config.json` and edit:

```json
{
  "vault":        "~/wiki",
  "model":        "qwen3:latest",
  "ollama_host":  "http://localhost:11434",
  "max_chars":    6000,
  "topic_limit":  8
}
```

Any CLI flag overrides the config file for that run.

## Vault structure

```
wiki/
├── index.md          ← auto-generated table of contents
├── .wiki-state.json  ← tracks processed files (don't delete)
└── pages/
    ├── some-topic.md
    ├── another-topic.md
    └── ...
```

Open the `wiki/` folder as an Obsidian vault.
Enable the **Dataview** and **Graph View** plugins for best results.

## Models

- **qwen3** — recommended for structured output and consistent markdown
- **gemma4** — good alternative; pass `--model gemma4` to use it

Both models are queried via your local Ollama instance.
