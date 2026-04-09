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

## Results — mini_eval_v1

> Benchmark run on 2026-04-09 · `USE_OLLAMA_NATIVE=1` · `num_ctx=2048` (Gemma 4 only) · `num_predict=512` · thinking mode disabled for Gemma 4

### Throughput (tokens/sec)

```mermaid
xychart-beta
    title "Tokens per second (higher is better)"
    x-axis ["gemma3:4b (50.5)", "gemma4:e2b (99.7)", "gemma4:e4b (60.4)"]
    y-axis "tok/s" 0 --> 110
    bar [50.5, 99.7, 60.4]
```

### Average latency per task (seconds)

```mermaid
xychart-beta
    title "Average time per task in seconds (lower is better)"
    x-axis ["gemma3:4b (7.44s)", "gemma4:e2b (3.38s)", "gemma4:e4b (6.63s)"]
    y-axis "seconds" 0 --> 12
    bar [7.44, 3.38, 6.63]
```

### Per-task latency breakdown

```mermaid
%%{init: {'themeVariables': {'xyChart': {'plotColorPalette': '#ff0000,#0000ff,#00aa00'}}}}%%
xychart-beta
    title "Per-task latency in seconds (lower is better)"
    x-axis ["t01", "t02", "t03", "t04", "t05", "t06", "t07", "t08", "t09", "t10", "t11", "t12", "t13"]
    y-axis "seconds" 0 --> 14
    line [13.19, 6.55, 7.81, 12.08, 1.83, 6.87, 12.57, 10.48, 7.44, 1.10, 5.92, 4.30, 6.56]
    line [9.64, 3.59, 4.53, 5.33, 0.73, 2.37, 6.44, 1.52, 1.98, 1.03, 1.76, 2.25, 2.77]
    line [13.20, 7.43, 7.73, 10.38, 1.13, 4.48, 10.59, 11.06, 7.30, 1.21, 2.45, 3.83, 5.40]
```

**Legend:** 🔴 `gemma3:4b` · 🔵 `gemma4:e2b` · 🟢 `gemma4:e4b`

**Tasks:** t01=foundations\_ml · t02=math · t03=coding · t04=sql · t05=summarisation · t06=translation · t07=planning · t08=safety · t09=structured\_output · t10=multimodal\_text · t11=image\_scene · t12=chart · t13=image\_reasoning

### Summary

| Model | Avg time | Total time | tok/s | Avg response |
|---|---|---|---|---|
| `gemma3:4b` | 7.44s | 96.70s | 50.5 | 1021 chars |
| `gemma4:e2b` | 3.38s | 43.94s | **99.7** | 895 chars |
| `gemma4:e4b` | 6.63s | 86.19s | 60.4 | 1103 chars |

**Gemma 4 E2B is the fastest** — nearly 2× the tok/s of Gemma 3 and ~1.65× faster than E4B. It wins every single per-task timing comparison across all 13 tasks.

**Gemma 4 E4B** edges out Gemma 3 on throughput (60.4 vs 50.5 tok/s) but the margin is smaller than expected. See the analysis below.

> Quality scores pending — run `evaluate.py` to add Claude-as-judge scores.

### Why is E4B only marginally faster than Gemma 3?

Despite being a newer model, Gemma 4 E4B's speed advantage over Gemma 3 4B is modest (~19% more tok/s). Here's why:

**More layers, not fewer**
Gemma 3 4B has 34 transformer layers; E4B has 42. Every layer executes fully on every token, so the 8 extra layers add kernel launches and memory reads that offset architectural improvements elsewhere.

**Memory-bandwidth bound, not compute-bound**
At the 2–4B scale on consumer hardware (Apple Silicon, consumer GPU), decode speed is dominated by how fast weights can be loaded from memory — not raw compute. Both models saturate the memory bus at similar rates because their weight matrices are in the same size class.

**Per-Layer Embeddings (PLE) — optimised for mobile, not throughput**
E4B uses PLE, where each of its 42 layers stores its own embedding vector. This was designed to reduce RAM on mobile devices (Google's target for E2B/E4B is phones and Raspberry Pi), not to improve inference throughput on a laptop. Ollama's llama.cpp backend doesn't use the mobile-specific runtime (LiteRT) that would unlock this optimisation.

**Why E2B is nearly 2× faster**
E2B has 35 layers and ~48% fewer effective parameters than E4B. At this scale, fewer parameters means proportionally less memory bandwidth consumed per token — which maps almost linearly to throughput. E2B wins because it's simply smaller.

**Practical takeaway:** E4B's speed edge over Gemma 3 is real but bounded by the memory bandwidth ceiling both models share on local hardware. The more interesting question is whether E4B's quality scores justify the latency cost — which is what `evaluate.py` will reveal.

---

## How It Works

`compare.py` supports two backends, controlled by the `USE_OLLAMA_NATIVE` environment variable:

### Ollama native backend (recommended for local benchmarking)

```bash
USE_OLLAMA_NATIVE=1 uv run compare.py ...
```

Calls Ollama's native `/api/chat` endpoint directly. This enables `think: false` for Gemma 4 models, suppressing the internal reasoning phase so responses are directly comparable to Gemma 3. For Gemma 4 models, context size is fixed at 2048 (`num_ctx: 2048`) to match Gemma 3's natural Ollama default, and output is capped at 512 tokens (`num_predict: 512`).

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
