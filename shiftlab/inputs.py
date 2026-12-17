"""Immutable input snapshot, integrity checks and the limits of source provenance."""

import csv
import hashlib
import io
import json
import math
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen

MANIFEST = json.loads(Path(__file__).with_name("manifest.json").read_text(encoding="utf-8"))
TASKS = {"MMLU-Pro": ("mcq_n3000", 3000), "GPQA": ("gpqa", 448), "GSM8K": ("gsm8k", 1319)}
TARGETS = ("qwen", "llama", "mistral", "gemma12")
POOL = ("qwen2", "llama", "mistral", "gemma12")
# Pair aliases must resolve to canonical families, including adjacent updates.
FAMILY = {"qwen": "Qwen", "qwen2": "Qwen", "llama": "Llama",
          "llama23": "Llama", "mistral": "Mistral", "gemma12": "Gemma"}
ADJACENT = (("qwen2", "qwen"), ("llama23", "llama"))
LIMITS = (
    "No item IDs or prompt hashes: exact item identity and cross-task duplicates are unverified.",
    "No log availability times: some references may postdate the target upgrade.",
)
REQUIRED = {"gold", "old_pred", "new_pred", "conf_old", "old_correct",
            "new_correct", "negative_flip", "positive_flip"}


@dataclass(frozen=True)
class Log:
    gold: tuple[str, ...]
    old_pred: tuple[str, ...]
    new_pred: tuple[str, ...]
    old: tuple[int, ...]
    new: tuple[int, ...]
    confidence: tuple[float, ...]


def check_digest(data, spec, name):
    if len(data) != spec["size"] or hashlib.sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError(f"{name}: size or SHA-256 mismatch. Use the pinned files with LF endings.")


def fetch(name, spec):
    url = (f"https://raw.githubusercontent.com/{MANIFEST['repository']}/"
           f"{MANIFEST['commit']}/results/{name}")
    request = Request(url, headers={"User-Agent": "ShiftLab-replay/0.1"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=30) as response:
                data = response.read(spec["size"] + 1)
            check_digest(data, spec, name)
            return data
        except OSError as exc:
            if attempt == 2:
                raise OSError(f"Download failed for {name}: {exc}. See README for local input.") from exc
            time.sleep(2 ** attempt)


def materialize(directory, offline=False):
    """Never overwrite an existing failed hash or leave a partial download in the cache."""
    paths = MANIFEST["files"]
    expected = {f"results_{pair}_{suffix}.csv" for pair in FAMILY for suffix, _ in TASKS.values()}
    if set(paths) != expected:
        raise ValueError("Manifest does not cover the exact frozen file set")
    if not offline:
        directory.mkdir(parents=True, exist_ok=True)
    for name, spec in paths.items():
        path = directory / name
        if path.exists():
            check_digest(path.read_bytes(), spec, name)
        elif offline:
            raise FileNotFoundError(f"Missing offline input {path}. Run 'python -m shiftlab fetch'.")
        else:
            data = fetch(name, spec)
            with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp:
                tmp.write(data)
            try:
                os.replace(tmp.name, path)
            finally:
                Path(tmp.name).unlink(missing_ok=True)


def parse(data, size, name):
    reader = csv.reader(io.StringIO(data.decode("utf-8"), newline=""), strict=True)
    header = next(reader, [])
    if len(set(header)) != len(header) or not REQUIRED.issubset(header):
        raise ValueError(f"{name}: missing or duplicate CSV columns")
    rows = []
    for line, fields in enumerate(reader, 2):
        where = f"{name}:{line}"
        if len(fields) != len(header):
            raise ValueError(f"{where}: unexpected CSV field count")
        r = dict(zip(header, fields))
        flags = [r[k] for k in ("old_correct", "new_correct", "negative_flip", "positive_flip")]
        if not r["gold"].strip() or any(v not in ("0", "1") for v in flags):
            raise ValueError(f"{where}: missing gold or nonbinary flag")
        old, new, neg, pos = map(int, flags)
        if (neg, pos) != (old * (1 - new), new * (1 - old)):
            raise ValueError(f"{where}: inconsistent flip flags")
        conf = float(r["conf_old"])
        if not math.isfinite(conf):
            raise ValueError(f"{where}: nonfinite old confidence")
        rows.append((r["gold"], r["old_pred"], r["new_pred"], old, new, conf))
    if len(rows) != size or not rows:
        raise ValueError(f"{name}: expected {size} rows, found {len(rows)}")
    return Log(*zip(*rows))


def align(logs, task):
    if set(logs) != set(FAMILY):
        raise ValueError(f"{task}: missing or unexpected update pair")
    for name, log in logs.items():
        if log.gold != logs["qwen"].gold:
            raise ValueError(f"{task}/{name}: gold sequence mismatch")
    for earlier, later in ADJACENT:
        left, right = logs[earlier], logs[later]
        if left.new_pred != right.old_pred or left.new != right.old:
            raise ValueError(f"{task}: shared checkpoint mismatch for {earlier}/{later}")


def load_logs(directory, offline):
    materialize(directory, offline)
    tasks = {}
    for task, (suffix, size) in TASKS.items():
        logs = {}
        for pair in FAMILY:
            name = f"results_{pair}_{suffix}.csv"
            data = (directory / name).read_bytes()
            check_digest(data, MANIFEST["files"][name], name)
            logs[pair] = parse(data, size, name)
        align(logs, task)
        tasks[task] = logs
    return tasks


def provenance(require_prospective=False):
    if require_prospective:
        raise ValueError("Prospective audit blocked for this snapshot. " + " ".join(LIMITS))
    return {"scope": "retrospective", "prospective_ready": False,
            "source": MANIFEST["repository"], "commit": MANIFEST["commit"],
            "input_files": len(MANIFEST["files"]), "limitations": list(LIMITS)}
