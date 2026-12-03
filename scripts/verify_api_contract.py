#!/usr/bin/env python3
"""Static API-contract check for the pipeline's library calls.

The control host must not install torch/transformers/trl to confirm that
keyword arguments exist, so this reads the *source* of the pinned libraries:

  * trl + transformers: local git clones under /root/compress (the exact trees
    the image pins);
  * lm-eval 0.4.13 and peft 0.18.0: files fetched from their release tags into
    ./vendor (raw.githubusercontent.com), so a flag or dataclass field renamed
    upstream is caught before a 10 GB image build.

Checks, per script:
  1. every kwarg passed to SFTConfig / GRPOConfig / LoraConfig is a declared
     dataclass field (inherited transformers.TrainingArguments fields included);
  2. every lm_eval CLI flag used is declared by lm-eval's argparse;
  3. the backend classes named on the command line still exist.

`--selftest` feeds a fixture with one good and one bogus usage of each kind and
requires both defects to be reported: a checker that cannot fail proves nothing.
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

COMPRESS = Path("/root/compress")
VENDOR = Path(__file__).resolve().parent.parent / "vendor"

SOURCES = {
    "trl_sft": COMPRESS / "trl/trl/trainer/sft_config.py",
    "trl_grpo": COMPRESS / "trl/trl/trainer/grpo_config.py",
    "trl_base": COMPRESS / "trl/trl/trainer/base_config.py",
    "training_args": COMPRESS / "transformers/src/transformers/training_args.py",
    "peft_lora": VENDOR / "peft/lora_config.py",
    "peft_base": VENDOR / "peft/config.py",
}
LM_EVAL_CLI = [VENDOR / "lm_eval__cli_run.py",
               VENDOR / "lm_eval__cli_subcommand.py"]
LM_EVAL_MODELS = {
    "vllm": (VENDOR / "lm_eval_models_vllm_causallms.py", "class VLLM"),
    "hf": (VENDOR / "lm_eval_models_huggingface.py", "class HFLM"),
}
OWN_FLAGS = {"--out-dir", "--label", "--backend", "--limit", "--fewshot",
             "--baseline", "--finetuned", "--out", "--model-path", "--dataset-dir",
             "--output-dir", "--run-name", "--max-steps", "--epochs", "--lr",
             "--skip-merge", "--num-generations", "--max-completion-length",
             "--use-vllm"}


def dataclass_fields(path: Path) -> set[str]:
    if not path.exists():
        return set()
    tree = ast.parse(path.read_text())
    fields: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    fields.add(stmt.target.id)
                elif isinstance(stmt, ast.Assign):
                    for tgt in stmt.targets:
                        if isinstance(tgt, ast.Name):
                            fields.add(tgt.id)
    return fields


def field_sets() -> dict[str, set[str]]:
    base = dataclass_fields(SOURCES["trl_base"]) | dataclass_fields(SOURCES["training_args"])
    return {
        "SFTConfig": dataclass_fields(SOURCES["trl_sft"]) | base,
        "GRPOConfig": dataclass_fields(SOURCES["trl_grpo"]) | base,
        "LoraConfig": dataclass_fields(SOURCES["peft_lora"])
        | dataclass_fields(SOURCES["peft_base"]),
    }


def kwarg_calls(path: Path, classes: set[str]) -> list[tuple[int, str, str]]:
    tree = ast.parse(path.read_text())
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in classes:
            for kw in node.keywords:
                if kw.arg is not None:
                    found.append((node.lineno, node.func.id, kw.arg))
    return found


def lm_eval_flags() -> set[str]:
    flags: set[str] = set()
    for path in LM_EVAL_CLI:
        if not path.exists():
            continue
        text = path.read_text()
        for m in re.finditer(r'["\'](--[A-Za-z0-9_\-]+)["\']', text):
            flags.add(m.group(1))
    return flags


def cli_flags_used(path: Path) -> list[tuple[int, str]]:
    out = []
    for i, line in enumerate(path.read_text().splitlines(), 1):
        for m in re.finditer(r'"(--[A-Za-z0-9_\-]+)"', line):
            out.append((i, m.group(1)))
    return out


def probe_symbol_problems(text: str) -> list[str]:
    """Cross-check the probe's (module, attribute) tuples against vendored source.

    The probe is the last gate before a GPU node is billed, so an assertion
    that names a symbol which does not exist (`VLLMModel` for lm-eval's vLLM
    backend, which is `VLLM`) turns a healthy image into a red light. Read the
    names out of the probe and verify each one against the module file.
    """
    problems = []
    for m in re.finditer(r'\("(lm_eval[\w.]*)",\s*"([A-Za-z_]\w*)"\)', text):
        module, attr = m.group(1), m.group(2)
        rel = module.replace(".", "/") + ".py"
        for root in (COMPRESS / "lm-evaluation-harness", VENDOR):
            path = root / rel
            if path.exists():
                break
        else:
            problems.append(f"probe names {module}, whose source was not found")
            continue
        if not re.search(rf"^class {attr}\b", path.read_text(), re.M):
            real = re.findall(r"^class (\w+)", path.read_text(), re.M)[:6]
            problems.append(f"probe asserts {module}.{attr} which does not exist "
                            f"(classes present: {real})")
    return problems


def backend_problems(text: str) -> list[str]:
    problems = []
    for backend, (path, marker) in LM_EVAL_MODELS.items():
        if not path.exists():
            problems.append(f"missing vendored source for backend {backend}: {path.name}")
        elif marker not in path.read_text():
            problems.append(f"`{marker.replace('class ', '')}` not found in {path.name}")
    return problems


def check(path: Path, verbose: bool = True) -> list[str]:
    fields = field_sets()
    problems: list[str] = []
    for name, fs in fields.items():
        if not fs:
            problems.append(f"could not read fields for {name} (source tree missing?)")

    for line, cls, kw in kwarg_calls(path, set(fields)):
        if fields[cls] and kw not in fields[cls]:
            problems.append(f"{path.name}:{line} {cls}({kw}=...) not a declared field")

    flags = lm_eval_flags()
    if not flags:
        problems.append("could not read lm-eval flags (vendored CLI missing?)")
    for line, flag in cli_flags_used(path):
        if flag in OWN_FLAGS:
            continue
        if flags and flag not in flags:
            problems.append(f"{path.name}:{line} lm_eval flag {flag} not declared")

    problems += backend_problems(path.read_text())
    problems += probe_symbol_problems(path.read_text())
    if verbose:
        print(f"checked {path}: {len(problems)} problem(s)")
        for p in problems:
            print("  FAIL " + p)
    return problems


SELFTEST = '''
"""fixture: one real usage and one bogus usage of each kind."""
from trl import SFTConfig
cfg = SFTConfig(output_dir="/tmp/x", learning_rate=1e-4, definitively_not_a_field=True)
CMD = ["python3", "-m", "lm_eval", "--model", "vllm", "--tasks", "gsm8k",
       "--num_fewshot", "5", "--totally-bogus-flag", "1"]
'''


def selftest() -> int:
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        fixture = Path(td) / "fixture_bad.py"
        fixture.write_text(SELFTEST)
        problems = check(fixture, verbose=True)
    joined = "\n".join(problems)
    detected = "definitively_not_a_field" in joined and "totally-bogus-flag" in joined
    # and the good half must NOT be flagged
    clean = not any("output_dir" in p or "learning_rate" in p or "--num_fewshot" in p
                    for p in problems)
    ok = detected and clean
    print(f"selftest: {'PASS' if ok else 'FAIL'} "
          f"(bad kwarg={'yes' if 'definitively_not_a_field' in joined else 'no'}, "
          f"bad flag={'yes' if 'totally-bogus-flag' in joined else 'no'}, "
          f"good args flagged={'no' if clean else 'yes'})")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("paths", nargs="*")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    targets = args.paths or [
        "/root/test_training/src/finetune/train_sft.py",
        "/root/test_training/src/finetune/train_grpo.py",
        "/root/test_training/src/finetune/build_sft_dataset.py",
        "/root/test_training/src/eval/evaluate.py",
        "/root/test_training/src/eval/compare.py",
        "/root/test_training/src/entrypoint.py",
    ]
    total = 0
    for t in targets:
        total += len(check(Path(t)))
    print(f"TOTAL problems: {total}")
    return 1 if total else 0


if __name__ == "__main__":
    raise SystemExit(main())