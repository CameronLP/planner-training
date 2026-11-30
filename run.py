#!/usr/bin/env python3
"""The Uno planner training kit. See README.md.

    python run.py check    --model 4b        is this machine ready
    python run.py smoke    --model 2b        every stage, tiny, in a few minutes: run this first
    python run.py all      --model 4b        download, prepare, train, evaluate, export, verify
    python run.py all      --model both      the 4B, then the 2B

Stages can be run one at a time (download, prepare, augment, train, evaluate, export, verify); each picks up what the last left in out/<model>/.
"""
import argparse
import sys
import time

from kit import common, stages, train


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["check", "download", "prepare", "augment", "train", "evaluate", "export", "verify", "all", "smoke"])
    ap.add_argument("--model", default="4b", help="4b, 2b, both, or a path to a config file")
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: the best there is)")
    ap.add_argument("--base", default=None, help="a local copy of the base model, instead of out/<model>/base-hf")
    ap.add_argument("--resume", action="store_true", help="train: carry on from out/<model>/adapter")
    ap.add_argument("--augmented", action="store_true", help="train: use data/train-aug.jsonl (made by the augment stage)")
    ap.add_argument("--checkpointing", action="store_true", help="train: gradient checkpointing (less memory, slower)")
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--batch-tokens", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=0)
    ap.add_argument("--max-len", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--eval-rows", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--force", action="store_true", help="download: fetch again")
    ap.add_argument("--base-only", action="store_true", help="evaluate: the base model with no adapter (the before number)")
    ap.add_argument("--greedy", action="store_true", help="verify: temperature 0 instead of Uno Lab's sampling")
    ap.add_argument("--teacher-url", default=None, help="augment: an OpenAI-compatible endpoint")
    ap.add_argument("--teacher-model", default="teacher")
    ap.add_argument("--teacher-rows", type=int, default=4000, help="augment: how many distinct requests to reword")
    ap.add_argument("--teacher-n", type=int, default=6, help="augment: rewordings asked for per request")
    ap.add_argument("--smoke", action="store_true", help="a handful of rows and one update: proves the stage runs, trains nothing useful")
    args = ap.parse_args()

    names = ["4b", "2b"] if args.model == "both" else [args.model]
    for name in names:
        config = common.load_config(name)
        started = time.time()
        if args.stage == "smoke":
            args.smoke = True
        order = {"all": ["check", "download", "prepare", "train", "evaluate", "export", "verify"],
                 "smoke": ["check", "download", "prepare", "train", "evaluate", "export", "verify"]}.get(args.stage, [args.stage])
        for stage in order:
            print(f"\n===== {config['name']}: {stage} =====", flush=True)
            if stage == "train":
                train.run(config, args)
            else:
                getattr(stages, stage)(config, args)
        print(f"\n{config['name']}: {args.stage} finished in {(time.time() - started) / 3600:.2f} h", flush=True)
        if args.stage in ("all", "verify"):
            print(f"The files for the phone are in out/{config['name']}/release/. Send that folder and out/{config['name']}/scores/ and replies/ back.")


if __name__ == "__main__":
    sys.exit(main())
