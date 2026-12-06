"""With/without comparison: the same art prompts in fresh headless sessions.

Usage (repo root):  .venv/bin/python .claude/skills/data-art/evals/ab/run_ab.py <arm> [budget_usd]
  arm = "with" or "without". For "without", move .claude/skills/data-art out of the repo
  first and put it back afterwards; the script refuses to run otherwise.
Each session: permission mode auto, capped at the budget, transcript saved as JSONL.
"""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
SKILL = Path(".claude/skills/data-art/SKILL.md")


def run(arm: str, key: str, template: str, budget: str) -> dict:
    src = f".claude/skills/data-art/evals/ab/{arm}-{key}/"
    out = f"outputs/art/_evals/{arm}-{key}/"
    Path(src).mkdir(parents=True, exist_ok=True)
    Path(out).mkdir(parents=True, exist_ok=True)
    prompt = template.format(src=src, out=out)
    cmd = ["claude", "-p", prompt, "--output-format", "stream-json", "--verbose",
           "--permission-mode", "auto", "--max-budget-usd", budget, "--no-session-persistence"]
    transcript = HERE / f"{arm}-{key}.jsonl"
    with open(transcript, "w") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, text=True, timeout=7200)
    return {"arm": arm, "key": key, "prompt": prompt, "returncode": proc.returncode,
            "transcript": str(transcript)}


def main():
    arm = sys.argv[1]
    budget = sys.argv[2] if len(sys.argv) > 2 else "6"
    if arm not in ("with", "without"):
        raise SystemExit("arm must be 'with' or 'without'")
    if arm == "without" and SKILL.exists():
        raise SystemExit("move .claude/skills/data-art out of the repo for the 'without' arm")
    if arm == "with" and not SKILL.exists():
        raise SystemExit("the data-art skill is missing")
    prompts = json.loads((HERE / "prompts.json").read_text())
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda kv: run(arm, kv[0], kv[1], budget), prompts.items()))
    (HERE / f"runs-{arm}.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
