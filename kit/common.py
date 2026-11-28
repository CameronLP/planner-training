"""What every stage shares: reading the corpus, putting a row's prompt and grammar together, and scoring a reply.

Nothing here needs a GPU, torch or transformers, so `python -m unittest` runs anywhere.
"""
import hashlib
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")


def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_config(name):
    path = name if os.path.exists(name) else os.path.join(ROOT, "config", f"{name}.json")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def out_dir(config, *parts):
    path = os.path.join(ROOT, "out", config["name"], *parts)
    os.makedirs(path if not os.path.splitext(path)[1] else os.path.dirname(path), exist_ok=True)
    return path


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class Parts:
    """The system turn and the grammar, in the pieces the launcher wrote (data/parts.json).

    A corpus row names its tools in order; the system turn is the head, each tool's block joined by a newline, and the tail. The grammar
    is put together the same way. `check()` proves the assembly against whole rows the launcher wrote (data/samples.jsonl), character for
    character: if that fails, nothing downstream can be trusted and every stage stops.
    """

    def __init__(self, data=DATA):
        with open(os.path.join(data, "parts.json"), encoding="utf-8") as fh:
            self.p = json.load(fh)
        self.data = data

    def system(self, tools):
        return self.p["systemHead"] + "\n".join(self.p["toolBlocks"][t] for t in tools) + self.p["systemTail"]

    def grammar(self, tools):
        rules = [self.p["grammarRules"][t] for t in tools]
        lines = self.p["grammarBefore"] + ["step ::= " + " | ".join(r["name"] for r in rules)] + [r["line"] for r in rules] + self.p["grammarAfter"]
        return "\n".join(lines) + "\n"

    def prompt(self, row):
        return self.system(row["tools"]) + row["user"]

    def check(self):
        samples = read_jsonl(os.path.join(self.data, "samples.jsonl"))
        for row in samples:
            if self.system(row["tools"]) != row["system"]:
                raise SystemExit("data/parts.json does not rebuild the system turn of data/samples.jsonl. The data is damaged or mismatched.")
            if self.grammar(row["tools"]) != row["grammar"]:
                raise SystemExit("data/parts.json does not rebuild the grammar of data/samples.jsonl. The data is damaged or mismatched.")
        return len(samples)


# ---------------------------------------------------------------------------------------------- scoring

_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)?", re.UNICODE)
_SMALL = {"the", "a", "an", "to", "please"}


def kind(reply):
    """What a reply is: ('steps', [...]), ('clarify', text), ('refuse', text), ('search', text), ('look', [...]) or ('invalid', why)."""
    text = (reply or "").strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        obj = json.loads(text)
    except Exception as exc:  # noqa: BLE001
        return "invalid", f"not JSON: {exc}"
    if not isinstance(obj, dict):
        return "invalid", "not an object"
    for key in ("clarify", "refuse", "search"):
        if isinstance(obj.get(key), str) and obj[key].strip():
            return key, obj[key].strip()
    if isinstance(obj.get("look"), list) and obj["look"]:
        return "look", [str(s) for s in obj["look"]]
    steps = obj.get("steps")
    if isinstance(steps, list) and steps and all(isinstance(s, dict) and isinstance(s.get("tool"), str) for s in steps):
        return "steps", [(s["tool"], {k: _plain(v) for k, v in (s.get("params") or {}).items()}) for s in steps]
    return "invalid", "neither steps, a question, a refusal, a search nor a look"


def _plain(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    return "" if value is None else str(value)


def _words(text):
    return [w for w in _WORD.findall(text.lower()) if w not in _SMALL]


def same_value(a, b):
    """Two values that mean the same: the same words (little words and punctuation aside), or the same digits for a number."""
    if a.strip().lower() == b.strip().lower():
        return True
    da, db = re.sub(r"\D", "", a), re.sub(r"\D", "", b)
    if da and da == db and not re.search(r"[A-Za-z]{3,}", a + b):
        return True
    return _words(a) == _words(b)


def score_row(expected_reply, reply):
    """How a reply did against the expected one. Returns (exact, kind_match, why)."""
    want_kind, want = kind(expected_reply)
    got_kind, got = kind(reply)
    if got_kind == "invalid":
        return False, False, got
    if want_kind != got_kind:
        return False, False, f"expected {want_kind}, got {got_kind}"
    if want_kind in ("clarify", "refuse", "search"):
        return True, True, ""  # the wording is the model's; that it asked, refused or offered is what is scored
    if want_kind == "look":
        return (set(want) == set(got)), True, "" if set(want) == set(got) else f"looked at {got}, not {want}"
    if [t for t, _ in want] != [t for t, _ in got]:
        return False, True, f"tools {[t for t, _ in got]}, not {[t for t, _ in want]}"
    for (tool, wp), (_, gp) in zip(want, got):
        for key, value in wp.items():
            if not same_value(value, gp.get(key, "")):
                return False, True, f"{tool}.{key}: {gp.get(key, '')!r}, not {value!r}"
    return True, True, ""


def score(rows, replies):
    """Scores `replies` (a list aligned with `rows`). Returns a report: overall, by family, and the misses."""
    by_family, misses, exact_total = {}, [], 0
    for row, reply in zip(rows, replies):
        exact, kind_match, why = score_row(row["completion"], reply)
        family = by_family.setdefault(row["family"], {"total": 0, "exact": 0, "kind": 0})
        family["total"] += 1
        family["exact"] += int(exact)
        family["kind"] += int(kind_match)
        exact_total += int(exact)
        if not exact:
            misses.append({"family": row["family"], "query": row["query"], "expected": row["completion"], "reply": reply, "why": why})
    return {"total": len(rows), "exact": exact_total, "rate": round(exact_total / max(1, len(rows)), 4),
            "by_family": dict(sorted(by_family.items())), "misses": misses}


def headline(report):
    families = report["by_family"]
    def rate(*names):
        total = sum(families.get(n, {}).get("total", 0) for n in names)
        exact = sum(families.get(n, {}).get("exact", 0) for n in names)
        return f"{exact}/{total}" if total else "-"
    return (f"exact {report['exact']}/{report['total']} ({report['rate']:.1%})"
            f" | new tools {rate('new-tool')} | made-up {rate('made-up-tool')} | UNSEEN tools {rate('unseen-tool')}"
            f" | tool absent {rate('tool-absent', 'unseen-tool-absent')} | look {rate('look')} | found {rate('found', 'found-ask', 'found-nothing', 'fact-given', 'fact-ask', 'fact-missing')}"
            f" | failed {rate('failed')} | retry {rate('retry')} | 4-5 steps {rate('multi-4', 'multi-5')} | regression {rate('regression')}")
