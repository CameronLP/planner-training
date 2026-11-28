# Uno planner training kit

Trains the planner for Uno Launcher's assistant: a LoRA adapter on **Qwen3.8-4B-Distill** (and one on **Qwen3.8-2B-Distill**) that turns
"wake me 30 minutes before my first meeting" into a plan the launcher can run. Everything needed is in this repository: the data, the
code, and the checks. Nothing is sent anywhere; the only download is the base model from Hugging Face.

**What you get** (in `out/<model>/release/`), for each model:

| File | What it is |
|---|---|
| `Qwen3.8-4B-Distill-Q4_K_M.gguf` | The stock model, quantised. Uno Lab answers questions with it, and the adapter sits on it. |
| `uno-planner-v2-4b.lora.gguf` | The planner adapter. Uno Lab puts it on only while it writes a plan. **This is the thing being trained.** |
| `uno-planner-v2-4b-merged-Q4_K_M.gguf` | The adapter merged into the model, as one file. A fallback and a cross-check. |
| `MANIFEST.json` | Checksums, and exactly which data, model revision and llama.cpp made them. |

The 2B's files are named the same way with `2b`/`2B`.

## Quick start

```bash
git clone <this repository> && cd uno-planner-training
python -m venv .venv && source .venv/bin/activate
pip install torch            # the build for your GPU: https://pytorch.org/get-started/locally/
pip install -r requirements.txt

python run.py check --model 4b      # is this machine ready
python run.py smoke --model both    # every stage on a handful of rows, for both models: proves the whole pipeline here first
python run.py all   --model both    # the real run: the 4B, then the 2B
```

When it finishes, send back, for each model: `out/<model>/release/`, `out/<model>/scores/`, `out/<model>/replies/` and
`out/<model>/train-report.json`. The `release` folder is about 4 GB for the 4B and 2 GB for the 2B; the rest is small.

**Run `smoke` first, for both models.** It downloads them (the downloads are needed anyway), trains three updates, exports real files
and checks them in llama.cpp. It trains nothing useful; it proves that this machine, these library versions and this llama.cpp work end
to end before hours are spent. Its scores mean nothing.

**What has and has not been run before.** On the 16 GB Apple laptop this kit was written on, with the 2B: `check`, `prepare`, `train`,
`evaluate`, `export` and `verify` all ran in smoke mode, on the Apple GPU. **Not run anywhere yet:** anything on CUDA (including
mixed-precision training), the 4B model at all, the `download` stage, the kit's own clone and build of llama.cpp (the laptop used
binaries it already had, from a different llama.cpp commit), the check of the merged file, and `augment`. So expect the first real run
to find something; `smoke` is there to find it in minutes.

## What it needs

- **A CUDA GPU with 24 GB or more** for the 4B at the settings given (16 GB works with smaller batches, below). The 2B fits in 16 GB.
- Python 3.10+, `git` and `cmake` (the export builds llama.cpp), about **60 GB of free disk** for the 4B and 35 GB for the 2B.
- A Hugging Face download of `empero-ai/Qwen3.8-4B-Distill` (9.3 GB) and `empero-ai/Qwen3.8-2B-Distill` (4.6 GB). Both are Apache-2.0
  and need no login. The exact revisions are pinned in `config/`.

**How long.** Not measured on a CUDA machine: this kit was written and smoke-tested on a 16 GB Apple laptop. The data is about 26,200
rows averaging 2,375 tokens (measured with the model's tokenizer), three epochs: about 190 million tokens through the model. As an estimate only: a few hours for the 4B on
one 24 GB card, less for the 2B. `train` prints its own time left after the first twenty updates; trust that, not this.

## The stages

`python run.py <stage> --model 4b|2b|both`. Each stage reads what the last one left in `out/<model>/`, so any of them can be run again alone.

| Stage | What it does |
|---|---|
| `check` | Python, torch, the GPU, disk, the tools the export needs, and that the data rebuilds its prompts exactly. |
| `download` | The base model at its pinned revision, into `out/<model>/base-hf/`. |
| `prepare` | Tokenises every row with the model's own tokenizer and reports lengths. Stops if a reply is longer than Uno Lab allows. |
| `augment` | **Optional, recommended if you can.** Rewords requests with a larger model. See below. |
| `train` | The LoRA fine-tune. Scores a sample of the dev set as it goes and keeps the best adapter in `adapter-best/`. `--resume` carries on after a stop. |
| `evaluate` | The best adapter on dev, test and regression, full precision, no grammar: what the weights learnt. |
| `export` | Builds llama.cpp at the commit Uno Lab uses, and writes the three GGUF files and their checksums. |
| `verify` | **The numbers that count.** Runs the exported files as the phone does (quantised base, adapter on, each row's grammar, Uno Lab's sampling) and scores them. |

### What the scores mean

Every score line looks like this:

```
exact 613/655 (93.6%) | new tools … | made-up … | UNSEEN tools … | tool absent … | look … | found … | failed … | retry … | 4-5 steps … | regression …
```

- **exact**: the reply is the expected plan: the same kind of reply, the same tools in the same order, the same values (a dropped "the" aside).
- **UNSEEN tools**: requests for tools that are in **no training row**, under any name. The model can only get these right by reading
  the tool list it is given. This is the number that says whether a tool added to the launcher later will work without training again.
  It is a measurement, not a promise.
- **tool absent**: the same requests with the tool taken out of the list. The right reply is a refusal.
- **look / found / failed / retry**: asking for a fact, planning from a fact (one that was found, or one that came with the request),
  planning again after a step failed, and answering again after a reply that broke a rule.
- **regression**: the first planner's frozen test sets, asked under the new contract. They must not get worse.

**Compare against** (measured on the same kind of rows with the planner in use today, a tuned 2B, and with the untuned models):

| | Old held-out paraphrases (57) | Old dev rows (161) |
|---|---|---|
| Tuned 2B in use today (v4) | 56 | 152 |
| Untuned 4B | 51 | 128 |
| Untuned 2B | 7 | 23 |

(The untuned 2B mostly does not answer in the reply's shape at all; the untuned 4B nearly always does. Size matters here before any training.)

These are from the old contract's rows, scored by what each turn does on a simulated phone, so they are a guide to "is the new one at
least as good", not the same test. A new adapter whose `regression` line is below about 95 % has lost something the old one had.

`test.jsonl` is for the final number. `train` looks only at `dev.jsonl`. Please do not tune settings against the test score: if you
change a setting and re-run, compare dev scores, and run `verify` once at the end.

### `augment`: more ways of saying things (optional)

The requests in the data are written by hand from templates, and the planner's known weakness is a verb it has not seen ("pencil in a
meeting", "stick milk on my list"). If you can serve a large instruction-following model behind an OpenAI-compatible endpoint
(vLLM, llama-server, anything), this stage asks it to reword several thousand requests, keeps only rewordings that still hold every
value the plan copies, word for word, and writes `data/train-aug.jsonl`:

```bash
python run.py augment --model 4b --teacher-url http://localhost:8000/v1 --teacher-model <name> --teacher-rows 4000
python run.py train   --model 4b --augmented
```

Nothing in the dev or test sets is ever reworded into training. This stage's filter has unit tests; the stage itself was **not** run
against a real endpoint when the kit was written, so look at a page of `data/train-aug.jsonl` before training on it.

## If something goes wrong

- **It runs out of memory.** Lower `batch_tokens` in `config/<model>.json` (halve it) and double `grad_accum` to keep the same effective
  batch; or pass `--batch-tokens 12000 --grad-accum 4`. The smallest that works is one row a batch, about 3,000. `--checkpointing` trades
  speed for memory.
- **The loss is not a number.** The kit trains in bf16 on CUDA. On a GPU without bf16, or in fp16, this model can overflow: use a GPU
  with bf16, or lower the learning rate (`--lr 5e-5`).
- **`could not load the checkpoint`.** The model is a Qwen3.5-family layout and needs a transformers that has it (5.23 was used). The
  message lists what was tried.
- **The export says only the multimodal class could load it.** Same cause: the text model class is missing from that transformers.
- **`train` stopped.** `python run.py train --model 4b --resume` carries on from the last save (every 100 updates).
- **llama.cpp does not build.** It needs cmake and a C++ compiler. The build is CPU-only on purpose: it only quantises and runs the
  final check. If the pinned commit cannot be fetched, see `LLAMA_COMMIT` in `kit/stages.py`; it must stay the commit Uno Lab is built
  with, or the files are not checked against what the phone runs.
- **Scores from `verify` are far below `evaluate`.** The exported files differ from the trained weights: do not ship them. Compare
  `out/<model>/scores/hf-test.json` with `gguf-adapter-test.json` and `gguf-merged-test.json`. If merged is fine and adapter is not, the
  adapter conversion is at fault; if both are low, the quantisation or the grammar is.

## Speed

On CUDA, transformers prints two notices when the model loads: `causal_conv1d` and `flash-linear-attention` are not installed, so it
falls back to plain PyTorch for this model's linear-attention layers, "correct but much slower". Install both before the real run
(`pip install causal-conv1d flash-linear-attention`, or as their own pages say for your CUDA version): they are the difference between
the estimate above and something a good deal longer. The kit runs without them.

## Versions

Trained and exported before with: torch 2.15, transformers 5.23, peft 0.21.3, llama.cpp `3b4d6ab` (the one in Uno Lab 0.3.10). The
base models are pinned by revision in `config/`. `requirements.txt` gives ranges; if a newer library breaks loading, these versions work.

## The kit's score and the launcher's

The kit scores a reply by comparing it with the expected plan (`kit/common.py`). The launcher has a better judge, which runs each reply
through the real assistant on a simulated phone and compares what happens, but it needs the Android toolchain. On the old planner's
saved replies the two agree closely and not exactly (the kit: 60/66, 54/57, 17/17, 585/644; the launcher's plan score: 64/66, 56/57,
17/17, 578/644): the launcher knows that "1200 seconds" is "20 minutes", and the kit does not. Use the kit's score to choose between
runs; the final word is the launcher's, from the `replies/` you send back.

## What is in the data

`data/` is generated by Uno Launcher's own code (its tests write it), and every reply in it has been read back by the launcher's real
parser. See [PROTOCOL.md](PROTOCOL.md) for the contract the model is trained on. In short:

- `train.jsonl` (26,172 rows), `dev.jsonl` (1,272), `test.jsonl` (655), `regression.jsonl` (140). The three splits share no request, and
  use different names, values and phrasings.
- Each row is `{"family", "query", "tools", "user", "completion"}`. `tools` is that row's tool list, in order: **every row has its own
  list**, so the model learns to read the list and not to remember one. The system turn and the grammar are put together from
  `parts.json`; `samples.jsonl` holds whole rows to check that against, and every stage does.
- 32 real tools, 24 made-up tools that appear in training lists, and 8 made-up tools held out of training entirely.
- `manifest.json` records the contract's hash and the launcher commit the data came from. An adapter is only right for that contract.

## Putting it on the phone (when the files come back)

1. Copy `Qwen3.8-4B-Distill-Q4_K_M.gguf` and `uno-planner-v2-4b.lora.gguf` to Uno Lab's files folder, as before.
2. **Uno Lab needs one change first:** its planner context is 2,048 tokens and the new tool list alone is about 2,500 (a whole turn is up to about 2,800). Set
   `HELPER_CONTEXT` to 4096 (`AssistantEngine.kt`). `prepare` prints the exact number needed.
3. Tell the launcher which contract the planner speaks: `adb shell settings put global unolab_protocol 2`.
4. The kit's `verify` scores are the numbers for this contract. The launcher's scorer by outcome (`ScoreOutcomes`) reads the first
   contract's rows and one fixed tool list, so it cannot score these replies as it stands; a version for this contract is still to be
   written, and the `replies/` files hold everything it will need (each row's tool list, prompt, expected plan and reply).
