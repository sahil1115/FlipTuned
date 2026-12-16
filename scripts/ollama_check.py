"""Check FlipTuned's GGUF + Modelfile export in a real Ollama, with synthetic prompts only.

Run it inside FlipTuned's environment on a machine with Ollama installed (``ollama`` on PATH):

    uv run python scripts/ollama_check.py --work ./.scratch/ollama-check --allow-download

It never touches your own Ollama setup: it starts a separate ``ollama serve`` on its own port
with its own model folder under ``--work``. For each model it:

1. downloads the catalog model (only with ``--allow-download``), writes it as GGUF with
   FlipTuned's converter, and writes FlipTuned's Modelfile (synthetic system prompt);
2. runs ``ollama create``;
3. asks Ollama three synthetic questions (greedy) and compares
   - the prompt Ollama built (from its debug log) with the prompt FlipTuned renders with the
     model's own chat template (and the catalog's template options), character for character;
   - Ollama's answer with Transformers' greedy answer from the original weights.

With ``--tiny-run`` it also trains the tiny test model on the synthetic fixtures, exports it with
``fliptuned export --gguf f16`` and checks that run's Modelfile the same way (prompt only: the
tiny model writes noise).

The summary (``ollama_check_summary.json`` in ``--work``) has counts, booleans and the first
point where answers differ; no answer text.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SYSTEM_PROMPT = (
    'You are the team\'s coding assistant. Answer in our house style: short, "plain" Python.\n'
    "Prefer the standard library — no extra packages. Unicode stays as is: café, 世界, 🚀."
)
QUESTIONS = [
    "How do I read a JSON file in Python?",
    "Write a function that returns the largest number in a list.",
    "What does `with open(path) as f:` do?",
]
MAX_TOKENS = 48


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Ollama:
    def __init__(self, exe: str, work: Path):
        self.exe = exe
        self.port = free_port()
        self.host = f"127.0.0.1:{self.port}"
        self.log_path = work / "ollama-serve.log"
        self.env = {
            **os.environ,
            "OLLAMA_HOST": self.host,
            "OLLAMA_MODELS": str(work / "ollama-models"),
            "OLLAMA_DEBUG": "1",
        }
        self.log = open(self.log_path, "w", encoding="utf-8")  # noqa: SIM115
        self.proc = subprocess.Popen(
            [exe, "serve"], env=self.env, stdout=self.log, stderr=subprocess.STDOUT
        )
        for _ in range(60):
            try:
                urllib.request.urlopen(f"http://{self.host}/api/version", timeout=2)
                return
            except OSError:
                time.sleep(1)
        raise RuntimeError("ollama serve did not start; see " + str(self.log_path))

    def version(self) -> str:
        with urllib.request.urlopen(f"http://{self.host}/api/version", timeout=10) as r:
            return json.loads(r.read())["version"]

    def create(self, name: str, modelfile: Path) -> tuple[bool, str]:
        done = subprocess.run(
            [self.exe, "create", name, "-f", str(modelfile)],
            env=self.env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=1800,
        )
        return done.returncode == 0, (done.stdout + done.stderr)[-2000:]

    def chat(self, name: str, question: str) -> dict:
        body = {
            "model": name,
            "messages": [{"role": "user", "content": question}],
            "stream": False,
            "options": {"temperature": 0, "top_k": 1, "seed": 0, "num_predict": MAX_TOKENS},
        }
        request = urllib.request.Request(
            f"http://{self.host}/api/chat",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=900) as r:
            return json.loads(r.read())

    def template_selection(self, name: str) -> str | None:
        """Which template Ollama used for ``name`` (``selected=`` in its log), if logged."""
        self.log.flush()
        text = self.log_path.read_text(encoding="utf-8", errors="replace")
        found = None
        for line in text.splitlines():
            if 'msg="template selection"' in line and f"/{name}:" in line:
                match = re.search(r"selected=(\S+)", line)
                found = match.group(1) if match else found
        return found

    def logged_prompts(self) -> list[str]:
        """Prompts from Ollama's debug log lines (``msg="chat request" ... prompt="..."``)."""
        self.log.flush()
        text = self.log_path.read_text(encoding="utf-8", errors="replace")
        prompts = []
        for line in text.splitlines():
            if "chat request" not in line or "prompt=" not in line:
                continue
            match = re.search(r'prompt=("(?:[^"\\]|\\.)*")', line)
            if match:
                prompts.append(ast.literal_eval(match.group(1)))
        return prompts

    def stop(self) -> None:
        self.proc.terminate()
        try:
            self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()


def first_difference(a: str, b: str) -> int | None:
    if a == b:
        return None
    return next(
        (i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b))
    )


def check_model(ollama: Ollama, catalog_id: str, gguf_type: str, work: Path, allow: bool) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from fliptuned.exports import gguf as gguf_writer
    from fliptuned.exports import ollama as modelfiles
    from fliptuned.inference.prompting import chat_messages
    from fliptuned.models.catalog import get_entry
    from fliptuned.models.hub import model_files

    entry = get_entry(catalog_id)
    kwargs = entry.chat_template_kwargs
    model_dir = model_files(entry, "hf_peft", allow_download=allow)
    folder = work / f"{catalog_id}-{gguf_type}"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    name = modelfiles.model_name(f"check {catalog_id} {gguf_type}")
    started = time.time()
    written = gguf_writer.write_gguf(
        model_dir, folder / f"{name}.gguf", gguf_type, name=name, chat_template_kwargs=kwargs
    )
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    template = modelfiles.go_template(tokenizer, kwargs)
    mf = modelfiles.build_modelfile(
        gguf_name=written.path.name,
        system_prompt=SYSTEM_PROMPT,
        template=template,
        license_name=entry.license,
        run_id="ollama-check",
        ollama_name=name,
        max_new_tokens=MAX_TOKENS,
    )
    (folder / "Modelfile").write_bytes(mf.text.encode("utf-8"))
    result: dict = {
        "model": catalog_id,
        "gguf_type": gguf_type,
        "gguf_mb": round(written.size_bytes / 1e6),
        "convert_seconds": round(time.time() - started, 1),
        "template_in_modelfile": mf.has_template,
        "system_in_modelfile": mf.has_system,
    }
    ok, output = ollama.create(name, folder / "Modelfile")
    result["ollama_create"] = ok
    if not ok:
        result["ollama_create_output_tail"] = output
        return result

    reference = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32, local_files_only=True
    )
    before = len(ollama.logged_prompts())
    items = []
    for question in QUESTIONS:
        messages = chat_messages(SYSTEM_PROMPT, [{"role": "user", "content": question}])
        expected_prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **kwargs
        )
        reply = ollama.chat(name, question)
        answer = reply["message"]["content"]
        ids = tokenizer(expected_prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
        n = ids.shape[1]
        with torch.no_grad():
            out = reference.generate(ids, max_new_tokens=MAX_TOKENS, do_sample=False)
        ref_tokens = out[0, n:].tolist()
        ref_answer = tokenizer.decode(ref_tokens, skip_special_tokens=True).strip()
        # Where the answers split: the reference model's margin between its top two tokens
        # there (a near-tie means numeric precision, not a different prompt).
        mine = tokenizer(answer, add_special_tokens=False)["input_ids"]
        split = next(
            (k for k, (a, b) in enumerate(zip(mine, ref_tokens, strict=False)) if a != b), None
        )
        margin = ollama_token_rank = None
        if split is not None:
            with torch.no_grad():
                logits = reference(out[:, : n + split]).logits[0, -1]
            top = torch.topk(logits, 2).values
            margin = round(float(top[0] - top[1]), 4)
            ollama_token_rank = int((logits > logits[mine[split]]).sum())  # 0 = top choice
        prompts = ollama.logged_prompts()[before:]
        before += len(prompts)
        logged = prompts[-1] if prompts else None
        items.append(
            {
                "prompt_logged": logged is not None,
                "prompt_identical": logged == expected_prompt,
                "prompt_first_difference": None
                if logged is None
                else first_difference(logged, expected_prompt),
                "answer_identical": answer.strip() == ref_answer,
                "answer_first_difference": first_difference(answer.strip(), ref_answer),
                "answer_chars": [len(answer.strip()), len(ref_answer)],
                "prompt_tokens": [reply.get("prompt_eval_count"), n],
                "split_token": split,
                "split_top2_logit_margin": margin,
                "ollama_token_rank_in_reference": ollama_token_rank,
            }
        )
    result["template_selected"] = ollama.template_selection(name)
    result["prompt_token_counts_equal"] = sum(
        i["prompt_tokens"][0] == i["prompt_tokens"][1] for i in items
    )
    result["questions"] = len(items)
    result["prompts_identical"] = sum(i["prompt_identical"] for i in items)
    result["answers_identical"] = sum(i["answer_identical"] for i in items)
    result["items"] = items
    return result


def check_tiny_run(ollama: Ollama, work: Path) -> dict:
    """Train the tiny model on the synthetic fixtures, export with --gguf, check the prompt."""
    import yaml
    from transformers import AutoTokenizer

    from fliptuned.inference.prompting import chat_messages

    home = work / "tiny-home"
    shutil.rmtree(home, ignore_errors=True)
    fliptuned = [sys.executable, "-m", "fliptuned"]
    config = work / "tiny-train.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "kind": "train",
                "name": "ollama check",
                "model": {"catalog_id": "tiny-qwen2"},
                "backend": "hf_peft",
                "device": "cpu",
                "preset": "quick",
                "training": {"max_epochs": 1, "gradient_checkpointing": False},
            }
        ),
        encoding="utf-8",
    )
    configs = ROOT / "configs"
    steps = [
        [*fliptuned, "ingest", "--config", str(configs / "ingest.sample.yaml")],
        [*fliptuned, "ingest", "--config", str(configs / "ingest-synthetic.sample.yaml")],
        [
            *fliptuned,
            "build-dataset",
            "--config",
            str(configs / "dataset.sample.yaml"),
            "--allow-download",
        ],
        [*fliptuned, "train", "--config", str(config), "--allow-download", "--json"],
    ]
    for argv in steps:
        done = subprocess.run(
            [*argv, "--home", str(home)], cwd=ROOT, capture_output=True, text=True, timeout=1800
        )
        if done.returncode != 0:
            return {"model": "tiny run", "failed_step": argv[3:5], "tail": done.stderr[-1500:]}
    run_id = json.loads(done.stdout)["run_id"]
    done = subprocess.run(
        [*fliptuned, "export", "--run", run_id, "--gguf", "f16", "--json", "--home", str(home)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    if done.returncode != 0:
        return {"model": "tiny run", "failed_step": "export", "tail": done.stderr[-1500:]}
    exported = json.loads(done.stdout)
    gguf = exported["gguf"]
    ok, output = ollama.create(gguf["ollama_name"], Path(gguf["modelfile"]))
    result = {"model": "tiny run (fliptuned export --gguf f16)", "ollama_create": ok}
    if not ok:
        result["ollama_create_output_tail"] = output
        return result
    plan = json.loads((Path(exported["path"]).parents[1] / "run_plan.json").read_text("utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(exported["merged_path"])
    before = len(ollama.logged_prompts())
    reply = ollama.chat(gguf["ollama_name"], QUESTIONS[0])
    prompts = ollama.logged_prompts()[before:]
    expected = tokenizer.apply_chat_template(
        chat_messages(plan["system_prompt"], [{"role": "user", "content": QUESTIONS[0]}]),
        tokenize=False,
        add_generation_prompt=True,
    )
    result["prompt_logged"] = bool(prompts)
    result["prompt_identical"] = bool(prompts) and prompts[-1] == expected
    expected_tokens = len(tokenizer(expected, add_special_tokens=False)["input_ids"])
    result["prompt_tokens"] = [reply.get("prompt_eval_count"), expected_tokens]
    result["template_selected"] = ollama.template_selection(gguf["ollama_name"])
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--ollama", default="ollama")
    parser.add_argument(
        "--models", default="qwen2.5-coder-0.5b:f16,qwen2.5-coder-0.5b:q8_0,qwen3-0.6b:f16"
    )
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--tiny-run", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    if not args.allow_download:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    exe = shutil.which(args.ollama) or args.ollama
    ollama = Ollama(exe, work)
    summary: dict = {"ollama_version": ollama.version(), "results": []}
    try:
        for spec in args.models.split(","):
            catalog_id, gguf_type = spec.split(":")
            try:
                summary["results"].append(
                    check_model(ollama, catalog_id, gguf_type, work, args.allow_download)
                )
            except Exception as exc:  # report and go on with the next model
                summary["results"].append({"model": spec, "error": repr(exc)[-1500:]})
            print(json.dumps(summary["results"][-1]), flush=True)
        if args.tiny_run:
            try:
                summary["results"].append(check_tiny_run(ollama, work))
            except Exception as exc:
                summary["results"].append({"model": "tiny run", "error": repr(exc)[-1500:]})
            print(json.dumps(summary["results"][-1]), flush=True)
    finally:
        ollama.stop()
    (work / "ollama_check_summary.json").write_text(json.dumps(summary, indent=2), "utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
