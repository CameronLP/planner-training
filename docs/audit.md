# Audit: the kit on this machine (30 Nov 2026)

Asked: does this code work, does anything need to change, and how long does a run take. This file records the answers and the evidence.

## The short answer

The kit itself is sound. No blocking bug was found in the pipeline logic; three small defects and some rough edges are listed below, none of which stops a run on the machine the README asks for. **This machine is not that machine.**

1. **The training path hard-codes bf16 on CUDA, and a 2080 Ti has no bf16** (Turing has none). The kit's own `check` refuses to continue, and `all` and `smoke` both begin with `check` — so **nothing at all runs here, smoke included, until this is changed**. This is the one change that must be made.
2. **11 GB a card is under the kit's floor of 16 GB.** The 2B fits with smaller batches (the flags exist). The 4B is marginal at best: ~8 GB of weights leaves ~3 GB, so one row a batch and gradient checkpointing, in fp16, which the README warns can overflow on this model family. Expect an out-of-memory stop, or the clean stop on a non-finite loss, rather than a finished run.
3. **Nothing is installed**: the active python has no torch, transformers, peft, accelerate or huggingface_hub, and no model has been downloaded. A fresh venv and the pinned versions are needed first.

Rough time: the 2B here is **about 2–5 days end to end**; the 4B here is **days of training with a real chance it never completes**; on one 24 GB bf16 card the whole thing is the README's "a few hours" a model, plus about half a day of CPU checking. Details and arithmetic below.

## How the audit was done

- **Read**: `run.py`, `kit/common.py`, `kit/stages.py`, `kit/train.py`, `tests/test_kit.py`, `config/*.json`, `requirements.txt`, `README.md`, `PROTOCOL.md`, `docs/launcher-changes.md`, `data/manifest.json`, `.gitignore`.
- **Measured**: `nvidia-smi`; `/proc/meminfo`; `/proc/cpuinfo`; `df`; `wc -l` on every split; `du` on `data/`; `ls` of the conda envs.
- **Cross-checked**: manifest counts against measured row counts (equal: train 26,172, dev 1,272, test 655, regression 140, samples 48); the protocol hash and launcher commit in `manifest.json` against `PROTOCOL.md` (equal); the tool lists against `PROTOCOL.md` (equal: 32 real, 24 made-up, 8 held out).
- **Not run**: the unit tests, `check`, `prepare`, `smoke`. Python execution is blocked in this session by permission rules; nothing above needed it, but it means the data-assembly proof (`common.Parts().check()`, 48 sample rows) is asserted by the code and its tests, not re-proved here. Run `python -m unittest discover tests` (10 tests, no GPU needed) as the first thing after the environment is made.

## This machine

| What | Found | What the kit asks (README) |
|---|---|---|
| GPU | 2× RTX 2080 Ti, 11 GB each, idle. Turing, sm_75, **no bf16** | "A CUDA GPU with 24 GB or more" (16 GB with smaller batches); bf16 for training |
| Driver | 535.309.01, CUDA 12.2 | A torch wheel whose bundled CUDA the driver can run |
| CPU | i9-9900K, 8 cores / 16 threads | git + cmake for the llama.cpp build (both present) |
| RAM | 64 GB | Plenty: the export holds two fp16 4B copies (~16 GB) |
| Disk | Home is on NFS, 66 TB free | 60 GB (4B) + 35 GB (2B); a quota on the NFS volume, if any, is unknown — check before the real run |
| Python | 3.13, conda env `ac` (a geospatial env: GDAL, satpy, MKL) — no ML stack; the other envs do not have one either; no HF cache | 3.10+, a fresh venv |

## The code: what is sound

- **Stages are independent and resumable.** Each reads what the last left in `out/<model>/`; `train` saves every 100 updates with the optimizer and scheduler (kit/train.py:237-244), and `--resume` replays them (kit/train.py:164-167, 214-216).
- **The data proves itself.** `parts.json` must rebuild every sample row's system turn and grammar character for character, and every stage re-checks it (kit/common.py:70-77); the tests additionally prove no split shares a request and every expected reply scores right against itself (tests/test_kit.py:14-28).
- **The loss is on the reply alone**, the prompt masked (kit/train.py:50-66); logits are computed only over the supervised span, correctly aligned with the labels (kit/train.py:95-108).
- **Batching is by token budget** and never splits a row (kit/train.py:69-83, tested in tests/test_kit.py:73-79). Left padding puts every reply in the same place; a uniform position shift is harmless under RoPE.
- **Generalisation is measured, not assumed**: the 8 held-out tools are proven absent from train and dev by the tests (tests/test_kit.py:30-37), so the "UNSEEN tools" score is what it claims to be.
- **The export is pinned and checked**: llama.cpp at `LLAMA_COMMIT`, pinned model revisions in `config/`, `MANIFEST.json` recording hashes and provenance (kit/stages.py:13-14, 238-244). `verify` runs the files exactly as the phone does — quantised base, adapter on, each row's grammar, Uno Lab's sampling, context 4096 — and sorts rows by tool list so the shared prefix stays decoded between them (kit/stages.py:18-20, 250-253, 296-303).
- **The scorer is strict where it must be** (same tools in the same order, values that mean the same) and forgiving where the wording is the model's to choose (kit/common.py:128-146).
- **`prepare` gates the phone's limits with the model's own tokenizer**: a reply longer than the phone's 256-token plan stop aborts the run (kit/stages.py:122-123), and the context the phone must have is printed (kit/stages.py:124-125).
- **Smoke mode exists and the README is right to insist on it**: nothing CUDA-side, including the export and the merged-file check, has been run before by the kit's own account.

## The code: defects and rough edges

None of these stops a run; all are worth knowing.

1. **A failed verify start leaks `llama-server`.** If the server dies inside `__enter__`, `__exit__` never runs; the process is left holding port 8091 and any retry fails on the port (kit/stages.py:258-272). Kill it by hand if that happens.
2. **`verify` writes its server log inside `release/`** — `<model>.gguf.server.log` lands next to the files that are sent back (kit/stages.py:255). Harmless; delete it before shipping the folder.
3. **The epoch/update arithmetic is slightly approximate.** `per_epoch` is counted with `Random(0)` while each epoch's real plan uses `Random(seed+epoch)`, so packing can differ by a batch and the printed "updates each" can be off by one or two (kit/train.py:176 vs 212); resume's skip logic inherits that (kit/train.py:214-216). Cosmetic — the data seen and the schedule are unaffected in any way that matters.
4. **The 1%-skipped gate has never met the full corpus.** Smoke tokenises 40 rows only; if more than 1% of the 26,172 exceed `max_len` 3072, `train` stops by design and asks for a higher `max_len` (kit/train.py:155-156) — which costs memory. The mean is ~2,375, so this should pass, but the first full `prepare` is the proof.
5. **`augment` builds its user turn by string replace** that fails silently if `Request: <query>` is not an exact substring of `user` (kit/stages.py:387). Optional stage, never run against a real endpoint; read a page of `train-aug.jsonl` before training on it, as the README says.
6. **The README's "a few hours for the 4B on one 24 GB card" looks optimistic.** The corpus is ~62M tokens an epoch (26,172 rows × ~2,375), ~186M for three; the training pass alone is ~4.5e18 FLOPs for a 4B (6·N·T). Trust `train`'s own "~Xh left" after the first twenty updates (kit/train.py:230-234) — not that estimate, and not the ones below.

## What stops this machine, and the change that unblocks it

1. **bf16 — fatal, and it stops even smoke.** `device_and_dtype` returns bfloat16 for cuda unconditionally (kit/train.py:25); the loop autocasts to bfloat16 whenever the device is cuda (kit/train.py:218); and `check` refuses to continue without it (kit/stages.py:45-46). Turing has no bf16 hardware. **The change**: pick the dtype from `torch.cuda.is_bf16_supported()` (bf16 when supported, else fp16, fp32 last), make the autocast dtype follow it, and demote `check`'s refusal to a warning with the README's fp16 advice (`--lr 5e-5`; the loop already stops cleanly on a non-finite loss, kit/train.py:220-221). Three small edits in two files.
2. **VRAM.** 11 GB a card. 4B weights are ~8 GB in fp16, leaving ~3 GB for activations: one row a batch (~3,000 tokens) plus `--checkpointing`, and the default 24,000-token batches (config/4b.json) are hopeless here, the 2B's 32,000 nearly so. The CLI relief exists and the README's OOM section describes the rule: halve `batch_tokens`, double `grad_accum` to keep the effective batch.
3. **One device only.** The code loads onto a single GPU ("cuda" is card 0 of the visible set, kit/train.py:44); the two cards cannot be pooled without real work (no DDP). But they can be used at once: `CUDA_VISIBLE_DEVICES=0 … --model 4b` and `CUDA_VISIBLE_DEVICES=1 … --model 2b` are two independent runs — both halves of `all --model both` in half the wall time.
4. **Driver versus torch wheel.** Driver 535 runs CUDA up to 12.2; current torch wheels bundle newer CUDA runtimes (12.4+ wants driver 550+). Install a CUDA-12.1/12.2 build of torch ≥ 2.11 (the range in requirements.txt allows it) or upgrade the driver first. Then check `torch.cuda.is_available()`, and that the wheel still ships sm_75 kernels — recent builds prune old architectures. The pytorch.org install matrix is loaded by script and could not be checked from here: this is a first-thing-after-install check, not a finding.
5. **The optional speed kernels likely do not exist for this card.** `causal-conv1d` and `flash-linear-attention` (README, "Speed") target newer architectures; on sm_75 expect them not to build. The kit is correct without them, "much slower" — which the estimates below already assume.
6. **Environment.** Fresh venv; torch first, then requirements.txt (transformers ≥5.23,<6 must have `Qwen3_5ForCausalLM`, peft 0.21.x). If only the multimodal class can load the checkpoint, export aborts by design (kit/stages.py:210-212) and the loader's fallback order is in kit/train.py:36-47.

## Time, estimated

Nothing CUDA has been measured anywhere (the README says so), and this card is far from the one its estimates were written for. Broad ranges, then:

| Leg | This machine (2× 2080 Ti) | One 24 GB bf16 card |
|---|---|---|
| Setup: venv, downloads (14 GB), llama.cpp clone + build | ~1 h | ~1 h |
| `smoke`, both models | ~30–60 min, after the bf16 change | the README's minutes |
| `train` 2B | ~1.5–4 days (fp16, ~8–12k-token batches) | README: "less" than the 4B's few hours |
| `train` 4B | ~3–10 days, real risk it never finishes (OOM or a non-finite loss) | README: "a few hours" |
| `evaluate` (2,067 greedy rows a model) | 2B ~3–6 h; 4B ~6–14 h | faster |
| `export` (CPU) | ~1–2 h a model | same |
| `verify` (CPU llama.cpp) | 4B ~6–14 h; 2B ~3–6 h | same |
| **Both models end to end** | **~1–2 weeks, the 4B at risk** | **~1–2 days** |

- **In-train dev scoring adds up**: `eval_rows` is 240 and is config-only (no CLI flag), and small batches mean many more updates, so `eval_every` 400 could add a day of generation on the 4B. Take `--eval-every 1500` or more here (kit/train.py:189-190; the flag is run.py:32).
- **The 4B's other legs fit this machine fine**: `evaluate` (8 GB weights + a 4,096 context), `export` (CPU) and `verify` (CPU). The 4B can be trained elsewhere and checked here.
- Again: the number to trust is `train`'s own "~Xh left" after the first twenty updates, and the smoke run's timings are the first real signal.

## The order of work

1. Fresh venv; install a driver-compatible torch; `pip install -r requirements.txt`; `python -m unittest discover tests`.
2. The bf16 change (dtype selection + autocast in kit/train.py; the refusal in kit/stages.py demoted to a warning). Optionally, while in there: the server leak and the log path.
3. `python run.py check --model both` — expect both GPUs reported under 20 GB (advice only), disk fine, data rebuilt.
4. `python run.py smoke --model both` — the whole pipeline end to end, in minutes to an hour.
5. Decide from smoke: the 2B here with reduced batches, raised `grad-accum` and `eval-every`; the 4B on a bigger card if one can be found. If the 4B must run here: one-row batches, `--checkpointing`, `--lr 5e-5`, and patience — and treat any non-finite loss as the README's advice, not a mystery.

## Addendum: would an RTX 3080 do? (30 Nov 2026)

Half a yes. Ampere (sm_82) has bf16, so the kit runs **unmodified** — `check` passes, and the fast kernels (`causal-conv1d`, `flash-linear-attention`, whose floor is Ampere) should install, giving back the speed the 2080 Ti cannot have. But a 3080's 10 GB (12 on the later variant) is still under the kit's 16 GB floor:

- **2B**: comfortable, at reduced batches as above, and roughly 2–3× faster than the 2080 Ti — call it ~1–2 days of training.
- **4B**: unchanged in kind. ~8 GB of weights in 10 GB is a one-row-batch, `--checkpointing` squeeze with a real chance of an OOM stop — tighter than the 11 GB cards, not looser. The README's 24 GB ask for the 4B stands.
- The driver note still applies (535 runs CUDA up to 12.2).

So: a 3080 removes the code change and the overflow risk and roughly halves the times below — it does not make the 4B practical.
