"""Every stage but training: the environment, the download, the data's own checks, scoring, export and the final check of the exported files."""
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request

from . import common

# The llama.cpp that Uno Lab is built with (its third_party/llama.cpp submodule). The files are converted and checked with the same one.
LLAMA_REPO = "https://github.com/ggml-org/llama.cpp"
LLAMA_COMMIT = "3b4d6ab3f79651935fba1dd93732f29022a7f5f5"
VENDOR = os.path.join(common.ROOT, "vendor", "llama.cpp")

# How Uno Lab samples a plan (its Planner.kt and AssistantEngine.kt): the reply is held to the row's grammar.
LAB = {"n_predict": 256, "temperature": 0.2, "top_p": 0.95, "top_k": 20}
# Uno Lab's planner context must hold the system turn, the request and the reply. It was 2,048 tokens when this kit was written.
LAB_CONTEXT_NEEDED = 4096


def run(cmd, **kw):
    print("$ " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


# ---------------------------------------------------------------------------------------------- check

def check(config, args):
    import platform
    problems = []
    print(f"python {platform.python_version()} on {platform.system()} {platform.machine()}")
    if sys.version_info < (3, 10):
        problems.append("Python 3.10 or newer is needed.")
    try:
        import torch
        print(f"torch {torch.__version__}; cuda {torch.cuda.is_available()}; mps {torch.backends.mps.is_available()}")
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                print(f"  gpu {i}: {p.name}, {p.total_memory / 2**30:.0f} GB")
                if p.total_memory < 20 * 2**30:
                    print("    under 20 GB: lower batch_tokens in the config (see README, 'If it runs out of memory').")
            if not torch.cuda.is_bf16_supported():
                print("    no bf16 on this GPU: training falls back to fp16 with a gradient scaler (see README, 'If the loss is not a number').")
        else:
            print("  no CUDA GPU: training will run, slowly (README has the measured Apple Silicon speed for the 2B).")
    except ImportError:
        problems.append("torch is not installed (install the build for your GPU first, then requirements.txt).")
    for name in ("transformers", "peft", "safetensors", "huggingface_hub"):
        try:
            module = __import__(name)
            print(f"{name} {getattr(module, '__version__', '?')}")
        except ImportError:
            problems.append(f"{name} is not installed (pip install -r requirements.txt).")
    try:
        import transformers
        if not hasattr(transformers, "Qwen3_5ForCausalLM"):
            print("  this transformers has no Qwen3_5ForCausalLM; the loader will try the other layouts (see kit/train.py).")
    except ImportError:
        pass
    for tool in ("git", "cmake"):
        if shutil.which(tool) is None:
            problems.append(f"{tool} is not on the PATH (needed to build llama.cpp for the export).")
    free = shutil.disk_usage(common.ROOT).free / 2**30
    need = 60 if config["name"] == "4b" else 35
    print(f"free disk: {free:.0f} GB (about {need} GB is used for the {config['name']})")
    if free < need and not args.smoke:
        problems.append(f"Not enough free disk: about {need} GB is needed.")
    n = common.Parts().check()
    manifest = json.load(open(os.path.join(common.DATA, "manifest.json")))
    print(f"data: protocol {manifest['protocol']}, catalogue {manifest['catalogueHash']}, {len(manifest['tools'])} tools, {n} sample rows rebuilt exactly")
    for split, counts in manifest["counts"].items():
        print(f"  {split}: {counts['_total']} rows")
    if problems:
        raise SystemExit("\nNot ready:\n" + "\n".join(f"  - {p}" for p in problems))
    print("ready")


# ---------------------------------------------------------------------------------------------- download

def download(config, args):
    if args.base:
        print(f"using the local copy at {args.base}")
        return
    from huggingface_hub import snapshot_download
    target = common.out_dir(config, "base-hf")
    if os.path.exists(os.path.join(target, "config.json")) and not args.force:
        print(f"{target} is already there")
        return
    print(f"downloading {config['base_model']} at {config['revision'][:12]} (pinned, so a later upload of the same name is not used)")
    snapshot_download(config["base_model"], revision=config["revision"], local_dir=target,
                      allow_patterns=["*.json", "*.jinja", "*.txt", "*.safetensors", "tokenizer*"])
    print(f"-> {target}")


# ---------------------------------------------------------------------------------------------- prepare

def prepare(config, args):
    """Proves the data and measures it with the model's own tokenizer: how long rows are, and whether Uno Lab's context holds them."""
    from transformers import AutoTokenizer
    from .train import tokenise
    parts = common.Parts()
    parts.check()
    tok = AutoTokenizer.from_pretrained(args.base or common.out_dir(config, "base-hf"))
    manifest = json.load(open(os.path.join(common.DATA, "manifest.json")))
    whole = len(tok(parts.system(manifest["tools"]), add_special_tokens=False).input_ids)
    print(f"the whole tool list is {whole} tokens as a system turn")
    report = {"system_tokens_all_tools": whole}
    for split in ("train", "dev", "test", "regression"):
        rows = common.read_jsonl(os.path.join(common.DATA, f"{split}.jsonl"))
        if args.smoke:
            rows = rows[:40]
        toks, skipped, longest = tokenise(tok, parts, rows, config["max_len"])
        lengths = sorted(len(t["input_ids"]) for t in toks)
        replies = max(sum(1 for x in t["labels"] if x != -100) for t in toks)
        mean = sum(lengths) / max(1, len(lengths))
        print(f"{split}: {len(toks)} rows, {skipped} over {config['max_len']}; tokens mean {mean:.0f}, 95% {lengths[int(len(lengths) * .95)]}, longest {longest}; longest reply {replies}")
        report[split] = {"rows": len(toks), "skipped": skipped, "mean": round(mean), "longest": longest, "longest_reply": replies,
                         "tokens_per_epoch": sum(lengths)}
        if replies > LAB["n_predict"]:
            raise SystemExit(f"a reply in {split} is {replies} tokens; Uno Lab stops a plan at {LAB['n_predict']}.")
    need = report["test"]["longest"] + 8
    print(f"Uno Lab's planner context must be at least {need} tokens (set it to {LAB_CONTEXT_NEEDED}; it was 2,048). See README, 'Putting it on the phone'.")
    report["lab_context_needed"] = need
    json.dump(report, open(common.out_dir(config, "data-report.json"), "w"), indent=1)


# ---------------------------------------------------------------------------------------------- evaluate (the weights, no grammar)

def evaluate(config, args):
    import torch
    from peft import PeftModel
    from .train import device_and_dtype, generate, load_text_model
    parts = common.Parts()
    device, dtype = device_and_dtype(torch, args.device)
    _, tok, model, trainable = load_text_model(args.base or common.out_dir(config, "base-hf"), dtype, device)
    adapter = common.out_dir(config, "adapter-best")
    if not args.base_only:
        trainable = PeftModel.from_pretrained(trainable, adapter)
    summary = {}
    for split in ("dev", "test", "regression"):
        rows = common.read_jsonl(os.path.join(common.DATA, f"{split}.jsonl"))
        if args.smoke:
            rows = rows[:: max(1, len(rows) // 3)][:3]
        started = time.time()
        replies = generate(torch, trainable, tok, parts, rows, device, log_every=100)
        report = common.score(rows, replies)
        tag = "base" if args.base_only else "hf"
        common.write_jsonl(common.out_dir(config, "replies", f"{tag}-{split}.jsonl"), [{"query": r["query"], "family": r["family"], "user": r["user"], "tools": r["tools"], "expected": r["completion"], "reply": p} for r, p in zip(rows, replies)])
        json.dump(report, open(common.out_dir(config, "scores", f"{tag}-{split}.json"), "w"), indent=1)
        summary[split] = common.headline(report)
        print(f"{split} ({time.time() - started:.0f}s): {summary[split]}", flush=True)
    return summary


# ---------------------------------------------------------------------------------------------- export

def llama(args=None):
    """llama.cpp at the commit Uno Lab is built with, with the two programs the export and its check need.

    UNO_LLAMA_BIN names a folder that already holds llama-quantize and llama-server, for a machine where the build here fails; the
    conversion scripts still come from the pinned checkout. Say so when you send the files back: they were then checked with another build."""
    global VENDOR
    if os.environ.get("UNO_LLAMA_DIR"):
        VENDOR = os.environ["UNO_LLAMA_DIR"]
    if os.environ.get("UNO_LLAMA_BIN"):
        if not os.path.exists(os.path.join(VENDOR, "convert_hf_to_gguf.py")):
            os.makedirs(os.path.dirname(VENDOR), exist_ok=True)
            run(["git", "clone", "--filter=blob:none", LLAMA_REPO, VENDOR])
            run(["git", "-C", VENDOR, "checkout", LLAMA_COMMIT])
        return os.environ["UNO_LLAMA_BIN"]
    if not os.path.exists(os.path.join(VENDOR, "convert_hf_to_gguf.py")):
        os.makedirs(os.path.dirname(VENDOR), exist_ok=True)
        run(["git", "clone", "--filter=blob:none", LLAMA_REPO, VENDOR])
    head = subprocess.run(["git", "-C", VENDOR, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != LLAMA_COMMIT:
        run(["git", "-C", VENDOR, "fetch", "origin", LLAMA_COMMIT])
        run(["git", "-C", VENDOR, "checkout", LLAMA_COMMIT])
    binaries = os.path.join(VENDOR, "build", "bin")
    if not all(os.path.exists(os.path.join(binaries, b)) for b in ("llama-quantize", "llama-server")):
        # A CPU build: it only quantises and runs the final check, and a CPU build is the one that behaves as the phone does.
        run(["cmake", "-S", VENDOR, "-B", os.path.join(VENDOR, "build"), "-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_CURL=OFF"])
        run(["cmake", "--build", os.path.join(VENDOR, "build"), "--target", "llama-quantize", "llama-server", "-j", str(os.cpu_count() or 4)])
    return binaries


def export(config, args):
    """Writes the three files, and their checksums:

      <base>-Q4_K_M.gguf          the stock model, quantised: what Uno Lab answers questions with, and what the adapter sits on
      uno-planner-v2-*.lora.gguf  the planner adapter: Uno Lab puts it on only while it writes a plan
      *-merged-Q4_K_M.gguf        the adapter merged in, as one file: a fallback, and a cross-check of the adapter
    """
    import torch
    from peft import PeftModel
    from .train import load_text_model
    binaries = llama()
    release = common.out_dir(config, "release")
    work = common.out_dir(config, "export")
    adapter = common.out_dir(config, "adapter-best")
    base_hf = args.base or common.out_dir(config, "base-hf")
    base_text = os.path.join(work, "base-text")
    merged = os.path.join(work, "merged")
    python = sys.executable

    # The text decoder alone, saved as the text model: the layout llama.cpp converts, with no vision tower and no MTP head.
    name, tok, model, _ = load_text_model(base_hf, torch.float16, "cpu")
    if name.endswith("ConditionalGeneration"):
        raise SystemExit("Only the multimodal class could load this checkpoint, so the text decoder cannot be saved on its own for the export. "
                         "Install a transformers with Qwen3_5ForCausalLM (README, 'Versions').")
    if not os.path.exists(os.path.join(base_text, "config.json")):
        model.save_pretrained(base_text, safe_serialization=True)
        tok.save_pretrained(base_text)
    if not os.path.exists(os.path.join(merged, "config.json")):
        PeftModel.from_pretrained(model, adapter).merge_and_unload().save_pretrained(merged, safe_serialization=True)
        tok.save_pretrained(merged)
    del model

    def gguf(source, f16, q4):
        # --no-nextn: the text model has no MTP head, and a file that says it has one does not load.
        if not os.path.exists(f16):
            run([python, os.path.join(VENDOR, "convert_hf_to_gguf.py"), source, "--outfile", f16, "--outtype", "f16", "--no-nextn"])
        if not os.path.exists(q4):
            run([os.path.join(binaries, "llama-quantize"), f16, q4, "Q4_K_M"])

    base_q4 = os.path.join(release, config["base_gguf_name"])
    merged_q4 = os.path.join(release, config["merged_name"])
    lora = os.path.join(release, config["adapter_name"])
    gguf(base_text, os.path.join(work, "base-f16.gguf"), base_q4)
    gguf(merged, os.path.join(work, "merged-f16.gguf"), merged_q4)
    if not os.path.exists(lora):
        run([python, os.path.join(VENDOR, "convert_lora_to_gguf.py"), adapter, "--base", base_text, "--outfile", lora, "--outtype", "f16"])
    if not lora.endswith(".lora.gguf"):
        raise SystemExit("the adapter's name must end in .lora.gguf, or Uno Lab takes it for a model")

    manifest = json.load(open(os.path.join(common.DATA, "manifest.json")))
    files = {os.path.basename(p): {"sha256": common.sha256(p), "bytes": os.path.getsize(p)} for p in (base_q4, lora, merged_q4)}
    json.dump({"model": config["base_model"], "revision": config["revision"], "protocol": manifest["protocol"], "catalogueHash": manifest["catalogueHash"],
               "launcherCommit": manifest["launcherCommit"], "llamaCpp": LLAMA_COMMIT, "files": files}, open(os.path.join(release, "MANIFEST.json"), "w"), indent=1)
    for name, info in files.items():
        print(f"{info['bytes'] / 2**20:8.0f} MB  {info['sha256'][:16]}  {name}")
    print(f"-> {release}")


# ---------------------------------------------------------------------------------------------- verify (the exported files, as the phone runs them)

class Server:
    def __init__(self, binaries, model, lora=None, port=8091, context=LAB_CONTEXT_NEEDED):
        cmd = [os.path.join(binaries, "llama-server"), "-m", model, "--port", str(port), "--host", "127.0.0.1", "-c", str(context), "--parallel", "1"]
        if lora:
            cmd += ["--lora", lora]
        self.port = port
        # The log goes beside the release folder, not inside it: the folder is sent back as it is.
        name = "verify-" + os.path.basename(model) + ("-adapter" if lora else "") + ".log"
        self.log = open(os.path.join(os.path.dirname(model), "..", name), "w")
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT)

    def __enter__(self):
        try:
            for _ in range(300):
                if self.proc.poll() is not None:
                    raise SystemExit(f"llama-server stopped; see {self.log.name}")
                try:
                    if b"ok" in urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2).read():
                        return self
                except Exception:  # noqa: BLE001
                    time.sleep(1)
            raise SystemExit("llama-server did not come up in five minutes")
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *exc):
        self.proc.terminate()
        self.proc.wait(timeout=30)
        self.log.close()

    def complete(self, prompt, grammar, sample):
        body = {"prompt": prompt, "n_predict": LAB["n_predict"], "cache_prompt": True, "grammar": grammar, "stop": ["<|im_end|>"]}
        body.update({"temperature": LAB["temperature"], "top_p": LAB["top_p"], "top_k": LAB["top_k"], "seed": 1} if sample else {"temperature": 0})
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(request, timeout=600)).get("content", "").strip()


def verify(config, args):
    """Scores the files that go on the phone, run as the phone runs them: the quantised base with the adapter on, the row's grammar,
    and Uno Lab's sampling. These are the numbers that count; the earlier ones were the full-precision weights with no grammar."""
    binaries = llama()
    parts = common.Parts()
    release = common.out_dir(config, "release")
    base_q4, lora, merged_q4 = (os.path.join(release, config[k]) for k in ("base_gguf_name", "adapter_name", "merged_name"))
    setups = [("adapter", base_q4, lora)] + ([] if args.smoke else [("merged", merged_q4, None)])
    summary = {}
    for tag, model, adapter in setups:
        with Server(binaries, model, adapter) as server:
            for split in ("dev", "test", "regression"):
                rows = common.read_jsonl(os.path.join(common.DATA, f"{split}.jsonl"))
                if args.smoke:
                    rows = rows[:: max(1, len(rows) // 3)][:3]
                # Rows that share a tool list are asked together, so llama.cpp keeps the list decoded between them, as Uno Lab does.
                order = sorted(range(len(rows)), key=lambda i: tuple(rows[i]["tools"]))
                replies = [None] * len(rows)
                started = time.time()
                for n, i in enumerate(order):
                    replies[i] = server.complete(parts.prompt(rows[i]), parts.grammar(rows[i]["tools"]), sample=not args.greedy)
                    if (n + 1) % 100 == 0:
                        print(f"  {tag} {split}: {n + 1}/{len(rows)}", flush=True)
                report = common.score(rows, replies)
                common.write_jsonl(common.out_dir(config, "replies", f"gguf-{tag}-{split}.jsonl"), [{"query": r["query"], "family": r["family"], "user": r["user"], "tools": r["tools"], "expected": r["completion"], "reply": p} for r, p in zip(rows, replies)])
                json.dump(report, open(common.out_dir(config, "scores", f"gguf-{tag}-{split}.json"), "w"), indent=1)
                summary[f"{tag}-{split}"] = common.headline(report)
                print(f"{tag} {split} ({time.time() - started:.0f}s): {summary[f'{tag}-{split}']}", flush=True)
    json.dump(summary, open(common.out_dir(config, "scores", "SUMMARY.json"), "w"), indent=1)
    return summary


# ---------------------------------------------------------------------------------------------- augment (optional)

AUGMENT_PROMPT = """Rewrite the request below {n} different ways, as different people would say or type it to a phone assistant.
Rules:
- Keep the meaning exactly. Do not add or remove any detail.
- Keep these parts word for word, including numbers: {keep}
- Vary the verb and the sentence shape. Use everyday words. Some may be terse, some polite, some a question.
- One per line. No numbering, no quotes, no commentary.

Request: {request}"""

AUGMENT_FAMILIES = {"new-tool", "v1-single", "made-up-tool", "event-time"}


def kept_values(row):
    """The parts of a request that the plan copies: any value of the plan that the request holds word for word."""
    k, steps = common.kind(row["completion"])
    if k != "steps":
        return []
    request = row["query"].lower()
    return sorted({v for _, params in steps for v in params.values() if len(v) > 1 and v.lower() in request}, key=len, reverse=True)


def acceptable(row, candidate, taken):
    """Whether a rewording may stand in for the request: every copied value is still there word for word, no number was added or
    lost, it is of a sane length, and nobody's test request."""
    import re
    text = candidate.strip().strip('"').strip()
    if not (3 <= len(text) <= 200) or "\n" in text or text.lower() in taken:
        return None
    if any(v.lower() not in text.lower() for v in kept_values(row)):
        return None
    if sorted(re.findall(r"\d+", text)) != sorted(re.findall(r"\d+", row["query"])):
        return None
    if not all(c.isalnum() or c in " .,:;/?_=&%+#'@!()*$-" for c in text):
        return None
    return text


def augment(config, args):
    """Optional. Asks a larger model (any OpenAI-compatible endpoint: vLLM, llama-server, ...) for other ways of saying the requests,
    keeps those that pass `acceptable`, and writes data/train-aug.jsonl: the training rows plus the rewordings. Train on it with
    `--augmented`. The corpus's own phrasings are written by hand; this is how verbs nobody thought of get in."""
    import random
    base_url = (args.teacher_url or os.environ.get("OPENAI_BASE_URL", "")).rstrip("/")
    if not base_url:
        raise SystemExit("give --teacher-url (or OPENAI_BASE_URL): an OpenAI-compatible endpoint serving a large instruction-following model")
    rows = common.read_jsonl(os.path.join(common.DATA, "train.jsonl"))
    taken = {r["query"].lower() for split in ("train", "dev", "test", "regression") for r in common.read_jsonl(os.path.join(common.DATA, f"{split}.jsonl"))}
    # One row a distinct request and plan: the corpus repeats each under several tool lists.
    distinct = {}
    for r in rows:
        if r["family"] in AUGMENT_FAMILIES and "\n" not in r["query"]:
            distinct.setdefault((r["query"], r["completion"]), r)
    chosen = list(distinct.values())
    random.Random(7).shuffle(chosen)
    chosen = chosen[: args.teacher_rows]
    added, asked = [], 0
    for row in chosen:
        keep = kept_values(row)
        body = {"model": args.teacher_model, "temperature": 0.9, "max_tokens": 400,
                "messages": [{"role": "user", "content": AUGMENT_PROMPT.format(n=args.teacher_n, keep="; ".join(f'"{k}"' for k in keep) or "(nothing)", request=row["query"])}]}
        request = urllib.request.Request(base_url + "/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("OPENAI_API_KEY", "none")})
        try:
            text = json.load(urllib.request.urlopen(request, timeout=300))["choices"][0]["message"]["content"]
        except Exception as exc:  # noqa: BLE001
            print(f"  the teacher failed on a row: {exc}", flush=True)
            continue
        asked += 1
        for line in text.splitlines():
            good = acceptable(row, line.lstrip("-*0123456789. "), taken)
            if good:
                taken.add(good.lower())
                added.append(dict(row, query=good, family=row["family"] + "+reworded", user=row["user"].replace("Request: " + row["query"], "Request: " + good)))
        if asked % 200 == 0:
            print(f"  {asked}/{len(chosen)} requests reworded, {len(added)} kept", flush=True)
    common.write_jsonl(os.path.join(common.DATA, "train-aug.jsonl"), rows + added)
    print(f"{len(added)} rewordings of {asked} requests kept -> data/train-aug.jsonl ({len(rows) + len(added)} rows). Train with --augmented.")
