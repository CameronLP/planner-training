# What this fork changes

The audit lives at [docs/audit.md](audit.md). This fork is its "order of work", item 2, done: the kit now runs on the machine it was audited for (2× RTX 2080 Ti — Turing, so no bf16, and 11 GB a card). Everything else is untouched: the data, the configs, the scoring and the export are upstream, byte for byte. The branch is `audit-2080ti`; upstream `main` is left clean for pulling.

## The changes

1. **The training dtype follows the GPU** (kit/train.py, `device_and_dtype`). bf16 where `torch.cuda.is_bf16_supported()` says so, as before; fp16 where it does not, with a notice printed at load. Off CUDA, nothing has changed (fp16 on mps, fp32 on cpu).
2. **The fp16 fallback is scaled.** A `GradScaler` guards the backward pass whenever the device is cuda and the dtype is fp16, and only then — on bf16 (or anywhere else) it is inert. The gradient clipping happens after `unscale_`, the documented order. The scaler is saved with the optimizer and resumed by `--resume`; a checkpoint from before this fork (which has no `scaler` key) still loads.
3. **The autocast follows the dtype** instead of hard-coded bfloat16, so an fp16 run is fp16 throughout. The loop's own non-finite loss check is unchanged: a fp16 overflow still stops the run loudly, exactly as the README's "If the loss is not a number" says, and `--lr 5e-5` remains its remedy.
4. **`check` no longer refuses a GPU without bf16** (kit/stages.py). It says what will happen instead — the fp16 fallback — and carries on. A card under 20 GB was already advice, not a refusal.
5. **`--eval-rows`** (run.py, kit/train.py): how many dev rows each in-training check scores. It was config-only; on a slow card the checks are worth shrinking, because small batches mean many more updates between them.
6. **`verify` cleans up after itself** (kit/stages.py, `Server`): a server that dies while starting is stopped instead of left holding port 8091, and the server log is written beside the release folder (`out/<model>/verify-*.log`), not inside the folder that is sent back.

The unit tests are unaffected: they cover the data, the scorer, the batch packing and the augment filter, none of which moved.

## What this does not change

11 GB a card still wants smaller batches than the configs carry, and the 4B on an 11 GB card is still a marginal run — that is the audit's finding, not something a dtype can fix. The flags for this machine, per the README's own OOM rule (halve `batch_tokens`, double `grad_accum`, keep the effective batch):

```bash
CUDA_VISIBLE_DEVICES=0 python run.py train --model 2b --batch-tokens 10000 --grad-accum 6 --eval-every 800
CUDA_VISIBLE_DEVICES=1 python run.py train --model 4b --batch-tokens 3000 --grad-accum 16 --checkpointing --eval-every 1500 --lr 5e-5
```

(The 4B's effective batch there is the config's own 48,000 tokens: 3,000 × 16. Two cards, two models, one run each — the kit trains one model at a time on the GPU it can see.)

`smoke` first, on both, before believing any of this.
