"""LoRA fine-tune of the text decoder on the protocol-2 corpus.

Plain LoRA on the full-precision base (no DoRA, no extra saved modules): Uno Lab applies the result as a llama.cpp adapter over the
quantised base, and that is the only kind llama.cpp's converter takes. The loss is on the reply alone; the prompt is masked.
"""
import json
import math
import os
import random
import shutil
import time

from . import common


def device_and_dtype(torch, want=None):
    if want:
        device = want
    elif torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if dtype == torch.float16:
            print("this GPU has no bf16: training in fp16 with a gradient scaler (README, 'If the loss is not a number': --lr 5e-5 if the loss is not finite)", flush=True)
    else:
        dtype = torch.float16 if device == "mps" else torch.float32
    return device, dtype


def load_text_model(path, dtype, device):
    """The text-only decoder. The checkpoint is a vision-language layout; the planner is text, and llama.cpp's converter wants the
    text model. Tries the text class first, then the language model inside the multimodal one."""
    import transformers
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    tried = []
    for name in ("Qwen3_5ForCausalLM", "AutoModelForCausalLM", "Qwen3_5ForConditionalGeneration"):
        cls = getattr(transformers, name, None)
        if cls is None:
            tried.append((name, "this transformers has no such class"))
            continue
        try:
            model = cls.from_pretrained(path, dtype=dtype)
            trainable = getattr(model.model, "language_model", model) if name.endswith("ConditionalGeneration") else model
            return name, tok, model.to(device), trainable
        except Exception as exc:  # noqa: BLE001 - each failure only means "try the next layout"
            tried.append((name, repr(exc)[:200]))
    raise SystemExit("could not load the checkpoint:\n" + "\n".join(f"  {n}: {e}" for n, e in tried))


def tokenise(tok, parts, rows, max_len):
    """Each row as ids and labels: the prompt masked (-100), the reply and its end-of-turn the labels. A system turn is tokenised once
    per distinct tool list. Rows over `max_len` are counted and left out, never cut short (a cut row teaches a cut reply)."""
    eos = tok.eos_token or "<|im_end|>"
    systems, out, skipped, longest = {}, [], 0, 0
    for row in rows:
        key = tuple(row["tools"])
        if key not in systems:
            systems[key] = tok(parts.system(row["tools"]), add_special_tokens=False).input_ids
        prompt = systems[key] + tok(row["user"], add_special_tokens=False).input_ids
        reply = tok(row["completion"] + eos, add_special_tokens=False).input_ids
        longest = max(longest, len(prompt) + len(reply))
        if len(prompt) + len(reply) > max_len:
            skipped += 1
            continue
        out.append({"input_ids": prompt + reply, "labels": [-100] * len(prompt) + reply})
    return out, skipped, longest


def batches(rows, batch_tokens, rng):
    """Batches of rows of similar length, each within `batch_tokens` once padded; the batches are then shuffled."""
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["input_ids"]) + rng.random())
    made, current, width = [], [], 0
    for i in order:
        n = len(rows[i]["input_ids"])
        if current and max(width, n) * (len(current) + 1) > batch_tokens:
            made.append(current)
            current, width = [], 0
        current.append(i)
        width = max(width, n)
    if current:
        made.append(current)
    rng.shuffle(made)
    return made


def collate(torch, rows, pad_id, device):
    width = max(len(r["input_ids"]) for r in rows)
    # Padded on the left, so the reply, which the loss reads from the end, is in the same place in every row.
    ids = torch.tensor([[pad_id] * (width - len(r["input_ids"])) + r["input_ids"] for r in rows], dtype=torch.long, device=device)
    labels = torch.tensor([[-100] * (width - len(r["labels"])) + r["labels"] for r in rows], dtype=torch.long, device=device)
    mask = torch.tensor([[0] * (width - len(r["input_ids"])) + [1] * len(r["input_ids"]) for r in rows], dtype=torch.long, device=device)
    return ids, labels, mask


def reply_loss(torch, model, ids, labels, mask, state):
    """Cross-entropy on the reply tokens. Where the model can give logits for the last positions only, the 248k-word projection is
    skipped for the two or three thousand prompt tokens: the same number, a good deal faster. Falls back to all logits once, loudly."""
    supervised = int((labels != -100).sum(dim=1).max())
    if state.get("keep", True):
        try:
            logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=supervised + 1).logits
            preds, targets = logits[:, -(supervised + 1):-1], labels[:, -supervised:]
            return torch.nn.functional.cross_entropy(preds.reshape(-1, preds.shape[-1]).float(), targets.reshape(-1), ignore_index=-100)
        except TypeError:
            state["keep"] = False
            print("this model does not take logits_to_keep: computing all logits (slower, same loss)", flush=True)
    logits = model(input_ids=ids, attention_mask=mask).logits
    return torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(), labels[:, 1:].reshape(-1), ignore_index=-100)


def generate(torch, model, tok, parts, rows, device, max_new_tokens=256, log_every=0):
    """Greedy replies for `rows`, one at a time, with no grammar: what the weights say on their own."""
    model.eval()
    eos_ids = [i for i in {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")} if isinstance(i, int) and i >= 0]
    replies = []
    with torch.no_grad():
        for n, row in enumerate(rows):
            ids = tok(parts.prompt(row), add_special_tokens=False, return_tensors="pt").input_ids.to(device)
            # use_cache on here whatever the model's training setting: without it every new token re-reads the whole 2,500-token prompt.
            out = model.generate(input_ids=ids, max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=eos_ids, pad_token_id=eos_ids[0], use_cache=True)
            replies.append(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip())
            if log_every and (n + 1) % log_every == 0:
                print(f"  generated {n + 1}/{len(rows)}", flush=True)
    model.train()
    return replies


def run(config, args):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model

    parts = common.Parts()
    parts.check()
    device, dtype = device_and_dtype(torch, args.device)
    base = args.base or common.out_dir(config, "base-hf")
    started = time.time()
    loaded_as, tok, model, trainable = load_text_model(base, dtype, device)
    print(f"loaded {loaded_as} on {device} ({dtype}) in {time.time() - started:.0f}s", flush=True)
    if hasattr(model, "config"):
        model.config.use_cache = False
    if args.checkpointing:
        try:
            trainable.gradient_checkpointing_enable()
        except Exception as exc:  # noqa: BLE001
            print(f"gradient checkpointing is not available here: {exc}", flush=True)

    train_file = os.path.join(common.DATA, "train-aug.jsonl" if args.augmented else "train.jsonl")
    train_rows = common.read_jsonl(train_file)
    dev_rows = common.read_jsonl(os.path.join(common.DATA, "dev.jsonl"))
    if args.smoke:
        train_rows, dev_rows = train_rows[:: max(1, len(train_rows) // 3)][:3], dev_rows[:: max(1, len(dev_rows) // 2)][:2]
    max_len = args.max_len or config["max_len"]
    train, skipped, longest = tokenise(tok, parts, train_rows, max_len)
    print(f"{len(train)} training rows from {os.path.basename(train_file)} ({skipped} over {max_len} tokens left out; the longest is {longest})", flush=True)
    if skipped > len(train_rows) * 0.01:
        raise SystemExit(f"{skipped} rows are longer than max_len={max_len}. Raise max_len in the config (the longest row is {longest} tokens).")

    out = common.out_dir(config, "adapter")
    best_dir = common.out_dir(config, "adapter-best")
    lora = LoraConfig(r=config["lora_r"], lora_alpha=config["lora_alpha"], lora_dropout=config["lora_dropout"], bias="none",
                      task_type="CAUSAL_LM", target_modules="all-linear")
    state = {"update": 0, "epoch": 0, "best": -1.0, "history": []}
    state_path = os.path.join(out, "state.json")
    if args.resume and os.path.exists(os.path.join(out, "adapter_config.json")) and os.path.exists(state_path):
        peft_model = PeftModel.from_pretrained(trainable, out, is_trainable=True)
        state = json.load(open(state_path))
        print(f"resuming at update {state['update']} (epoch {state['epoch']})", flush=True)
    else:
        peft_model = get_peft_model(trainable, lora)
    peft_model.print_trainable_parameters()

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    batch_tokens = args.batch_tokens or config["batch_tokens"]
    accum = args.grad_accum or config["grad_accum"]
    epochs = 1 if args.smoke else (args.epochs or config["epochs"])
    per_epoch = math.ceil(len(batches(train, batch_tokens, random.Random(0))) / accum)
    total = per_epoch * epochs
    warmup = max(1, int(total * config["warmup_fraction"]))
    params = [p for p in peft_model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr or config["learning_rate"], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup) * (0.5 * (1 + math.cos(math.pi * min(1.0, max(0, s - warmup) / max(1, total - warmup))))))
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda" and dtype == torch.float16)
    opt_path = os.path.join(out, "optimizer.pt")
    if state["update"] and os.path.exists(opt_path):
        saved = torch.load(opt_path, map_location="cpu")
        opt.load_state_dict(saved["optimizer"])
        sched.load_state_dict(saved["scheduler"])
        if "scaler" in saved:
            scaler.load_state_dict(saved["scaler"])
    print(f"{epochs} epochs, {per_epoch} updates each ({total} in all), {batch_tokens} tokens a batch x {accum}, warmup {warmup}", flush=True)

    eval_every = 10**9 if args.smoke else (args.eval_every or config["eval_every_updates"])  # a smoke run scores once, at the end
    eval_rows = dev_rows if args.smoke else dev_rows[:: max(1, len(dev_rows) // (args.eval_rows or config["eval_rows"]))]
    loss_state, amp_dtype = {}, dtype if device == "cuda" else torch.bfloat16

    def save(to):
        peft_model.save_pretrained(to)
        json.dump(state, open(os.path.join(to, "state.json"), "w"), indent=1)

    def evaluate():
        replies = generate(torch, peft_model, tok, parts, eval_rows, device)
        report = common.score(eval_rows, replies)
        state["history"].append({"update": state["update"], "dev_exact": report["rate"], "at": round(time.time() - started)})
        print(f"  dev (sample of {len(eval_rows)}): {common.headline(report)}", flush=True)
        if report["rate"] > state["best"]:
            state["best"] = report["rate"]
            if os.path.exists(best_dir):
                shutil.rmtree(best_dir)
            save(best_dir)
            print(f"  best so far -> {best_dir}", flush=True)

    peft_model.train()
    window, window_started = [], time.time()
    for epoch in range(state["epoch"], epochs):
        plan = batches(train, batch_tokens, random.Random(config["seed"] + epoch))
        done_in_epoch = state["update"] - epoch * per_epoch
        for b, index in enumerate(plan):
            if b // accum < done_in_epoch:
                continue  # resumed part-way through this epoch
            ids, labels, mask = collate(torch, [train[i] for i in index], pad_id, device)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=device == "cuda"):
                loss = reply_loss(torch, peft_model, ids, labels, mask, loss_state)
            if not torch.isfinite(loss):
                raise SystemExit(f"the loss is {float(loss)} at update {state['update']}. Lower the learning rate, or use bf16/fp32 instead of fp16.")
            scaler.scale(loss / accum).backward()
            window.append(float(loss.detach()))
            if (b + 1) % accum == 0 or b + 1 == len(plan):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
                state["update"] += 1
                if state["update"] % args.log_every == 0 or args.smoke:
                    per = (time.time() - window_started) / max(1, len(window) / accum)
                    left = (total - state["update"]) * per
                    print(f"update {state['update']}/{total}  loss {sum(window) / len(window):.4f}  lr {sched.get_last_lr()[0]:.2e}  {per:.2f}s/update  ~{left / 3600:.1f}h left", flush=True)
                    window, window_started = [], time.time()
                if state["update"] % eval_every == 0:
                    evaluate()
                if state["update"] % args.save_every == 0:
                    save(out)
                    torch.save({"optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "scaler": scaler.state_dict()}, opt_path)
            if device == "mps":
                torch.mps.synchronize()
        state["epoch"] = epoch + 1
        save(out)
        torch.save({"optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "scaler": scaler.state_dict()}, opt_path)
    evaluate()
    save(out)
    json.dump({"config": config, "loaded_as": loaded_as, "device": device, "dtype": str(dtype), "rows": len(train), "updates": state["update"],
               "best_dev_exact": state["best"], "seconds": round(time.time() - started), "history": state["history"], "train_file": os.path.basename(train_file)},
              open(common.out_dir(config, "train-report.json"), "w"), indent=1)
    print(f"trained in {(time.time() - started) / 3600:.2f}h; the adapter with the best dev score ({state['best']:.1%}) is in {best_dir}", flush=True)
