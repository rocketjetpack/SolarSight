"""Which skill does a fresh headless session load for each prompt?

Each prompt runs in its own `claude -p` session that may only call the Skill tool
(everything else is denied without prompting), capped at $0.25: the skill decision
happens on the first turn. Results go to results.json.
Run from the repo root: .venv/bin/python .claude/skills/data-art/evals/triggers/run_triggers.py
"""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
CMD = ["claude", "-p", None, "--output-format", "stream-json", "--verbose",
       "--permission-mode", "dontAsk", "--allowedTools", "Skill",
       "--max-budget-usd", "0.25", "--no-session-persistence"]


def skills_called(stream: str) -> list[str]:
    found = []

    def walk(node):
        if isinstance(node, dict):
            if node.get("type") == "tool_use" and node.get("name") == "Skill":
                found.append(str(node.get("input", {}).get("skill")))
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    for line in stream.splitlines():
        try:
            walk(json.loads(line))
        except json.JSONDecodeError:
            continue
    return found


def run(item):
    group, prompt = item
    cmd = list(CMD)
    cmd[2] = prompt
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=300).stdout
    except subprocess.TimeoutExpired:
        out = ""
    return {"group": group, "prompt": prompt, "skills": skills_called(out)}


def main():
    prompts = json.loads((HERE / "prompts.json").read_text())
    items = [(g, p) for g, ps in prompts.items() for p in ps]
    with ThreadPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
        results = list(pool.map(run, items))
    (HERE / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    for g in prompts:
        rows = [r for r in results if r["group"] == g]
        hit = sum("data-art" in r["skills"] for r in rows)
        print(f"{g}: data-art loaded in {hit}/{len(rows)}")
        for r in rows:
            print(f"   {r['skills'] or '-'}  {r['prompt']}")


if __name__ == "__main__":
    main()
