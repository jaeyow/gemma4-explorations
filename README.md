# Gemma 3 vs Gemma 4 Explorations

A local benchmark comparing three models running via [Ollama](https://ollama.com):

| Key | Model |
|---|---|
| `gemma3` | `gemma3:4b` |
| `gemma4e2b` | `gemma4:e2b` |
| `gemma4e4b` | `gemma4:e4b` |

The comparison covers both **speed** (tokens/sec, latency) and **response quality** — speed alone does not tell the full story. Quality is evaluated either manually or automatically using Claude as a judge.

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
ollama pull gemma3:4b
ollama pull gemma4:e2b
ollama pull gemma4:e4b
```

Downloads may be several GB each. Verify with:

```bash
ollama list
```

### 3. Set up the Python environment

```bash
uv sync
```

---

## Running the Benchmark

Because all three models require significant RAM, run them one at a time. Results are saved to disk and compared after all three have run.

### Step 1 — Run Gemma 3

```bash
ollama run gemma3:4b   # type /bye to exit
USE_OLLAMA_NATIVE=1 uv run compare.py --suite --model gemma3 --suite-name mini_eval_v1 --tasks-file mini_eval_tasks.json
```

### Step 2 — Run Gemma 4 E2B

```bash
ollama stop gemma3
ollama run gemma4:e2b   # type /bye to exit
USE_OLLAMA_NATIVE=1 uv run compare.py --suite --model gemma4e2b --suite-name mini_eval_v1 --tasks-file mini_eval_tasks.json
```

### Step 3 — Run Gemma 4 E4B

```bash
ollama stop gemma4:e2b
ollama run gemma4:e4b   # type /bye to exit
USE_OLLAMA_NATIVE=1 uv run compare.py --suite --model gemma4e4b --suite-name mini_eval_v1 --tasks-file mini_eval_tasks.json
```

Check which model is currently loaded at any time:

```bash
ollama ps
```

### Step 4 — Compare speed and output

```bash
uv run compare.py --compare-suite --suite-name mini_eval_v1
```

This shows per-task timing, tokens/sec, and response length. **This only tells you which model was faster — not which was more accurate.**

### Step 5 — Evaluate response quality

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
results/suites/mini_eval_v1/gemma4e2b.json
results/suites/mini_eval_v1/gemma4e4b.json
```

---

## Task Suite

`mini_eval_tasks.json` contains 13 tasks covering:

| Capability | Tasks |
|---|---|
| Text | ML concepts, math reasoning, coding/debugging, SQL, summarisation, translation, planning, safety, structured JSON output |
| Multimodal (vision) | Image scene description, chart interpretation, grounded visual reasoning |

All three models support vision input — all 13 tasks run on all models. Sample images are in `images/`.

You can also run a single prompt instead of the full suite:

```bash
USE_OLLAMA_NATIVE=1 uv run compare.py --model gemma3 "Your prompt here"
ollama stop gemma3 && ollama run gemma4:e2b
USE_OLLAMA_NATIVE=1 uv run compare.py --model gemma4e2b "Your prompt here"
ollama stop gemma4:e2b && ollama run gemma4:e4b
USE_OLLAMA_NATIVE=1 uv run compare.py --model gemma4e4b "Your prompt here"
uv run compare.py --compare
```

---

## How It Works

`compare.py` supports two backends, controlled by the `USE_OLLAMA_NATIVE` environment variable:

### Ollama native backend (recommended for local benchmarking)

```bash
USE_OLLAMA_NATIVE=1 uv run compare.py ...
```

Calls Ollama's native `/api/chat` endpoint directly. This enables `think: false` for Gemma 4 models, suppressing the internal reasoning phase so responses are directly comparable to Gemma 3. Context size is fixed at 8K (`num_ctx: 8192`) and output is capped at 512 tokens (`num_predict: 512`) for both models.

To use a non-default Ollama URL:

```bash
OLLAMA_BASE_URL=http://my-server:11434 USE_OLLAMA_NATIVE=1 uv run compare.py ...
```

### OpenAI-compatible backend (default, provider-portable)

```bash
uv run compare.py ...
```

Uses the **OpenAI Python SDK** pointed at Ollama's OpenAI-compatible endpoint (`http://localhost:11434/v1`). You can swap Ollama for any OpenAI-compatible provider by setting:

```bash
export OPENAI_BASE_URL=https://api.openai.com/v1
export OPENAI_API_KEY=sk-...
```

Note: Gemma 4's thinking mode cannot be disabled via this endpoint, so responses may be empty if the model exhausts its token budget on internal reasoning before producing output.

---

- `evaluate.py` calls the Anthropic API using `claude-opus-4-6` as the judge.
- Results are stored as JSON under `results/`.
