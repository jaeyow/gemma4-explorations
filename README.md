# Gemma 3 vs Gemma 4 Explorations

A local benchmark comparing Gemma 3 and Gemma 4 running via [Ollama](https://ollama.com). The comparison covers both **speed** (tokens/sec, latency) and **response quality** — speed alone does not tell the full story. Quality is evaluated either manually or automatically using Claude as a judge.

---

## Prerequisites

- [Ollama](https://ollama.com/download) installed
- Python 3.12+
- [uv](https://docs.astral.sh/uv/getting-started/installation/) package manager
- `ANTHROPIC_API_KEY` — only needed for the auto-evaluation step

---

## Setup

### 1. Install Ollama and start the server

```bash
# macOS
brew install ollama

ollama serve
```

To check if the server is already running:

```bash
curl http://localhost:11434   # prints "Ollama is running" if up
```

### 2. Download the models

```bash
ollama pull gemma3
ollama pull gemma4
```

These pull the `latest` tag. Downloads may be several GB each. Verify with:

```bash
ollama list
```

### 3. Set up the Python environment

```bash
uv sync
```

---

## Running the Benchmark

Because both models require significant RAM, they are run one at a time. Results are saved to disk so they can be compared after both have run.

### Step 1 — Run Gemma 3

Load the model and run the suite:

```bash
ollama run gemma3   # type /bye to exit
uv run compare.py --suite --model gemma3 --suite-name mini_eval_v1 --tasks-file mini_eval_tasks.json
```

### Step 2 — Switch to Gemma 4

```bash
ollama stop gemma3
ollama run gemma4   # type /bye to exit
uv run compare.py --suite --model gemma4 --suite-name mini_eval_v1 --tasks-file mini_eval_tasks.json
```

Check which model is loaded at any time:

```bash
ollama ps
```

### Step 3 — Compare speed and output

```bash
uv run compare.py --compare-suite --suite-name mini_eval_v1
```

This shows per-task timing, tokens/sec, and response length. **This only tells you which model was faster — not which was more accurate.**

### Step 4 — Evaluate response quality

Speed metrics alone are not enough. To compare answer quality, either:

**Option A — Auto-evaluate with Claude (recommended):**

```bash
export ANTHROPIC_API_KEY=sk-...
uv run evaluate.py --suite-name mini_eval_v1
uv run evaluate.py --suite-name mini_eval_v1 --compare
```

Claude scores each response 1–5 with a one-line justification. Scores are written back into the suite JSON files.

**Option B — Manual review:**

Open the result files directly and read through the responses:

```
results/suites/mini_eval_v1/gemma3.json
results/suites/mini_eval_v1/gemma4.json
```

---

## Task Suite

`mini_eval_tasks.json` contains 13 tasks covering:

| Capability | Tasks |
|---|---|
| Text | ML concepts, math reasoning, coding/debugging, SQL, summarisation, translation, planning, safety, structured JSON output |
| Multimodal (vision) | Image scene description, chart interpretation, grounded visual reasoning |

Both Gemma 3 (4B+) and Gemma 4 support vision input — all 13 tasks run on both models. Sample images are in `images/`.

You can also run a single prompt instead of the full suite:

```bash
uv run compare.py --model gemma3 "Your prompt here"
ollama stop gemma3 && ollama run gemma4
uv run compare.py --model gemma4 "Your prompt here"
uv run compare.py --compare
```

---

## How It Works

- `compare.py` calls the Ollama REST API at `http://localhost:11434`
- `evaluate.py` calls the Anthropic API using `claude-opus-4-6` as the judge
- Results are stored as JSON under `results/`
