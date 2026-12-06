"""Mechanical scores for the with/without comparison (the aesthetic judgement is the user's).

Usage (repo root): .venv/bin/python .claude/skills/data-art/evals/ab/score_ab.py
Checks per run: skill loaded; brief with concepts and modes; journal; ledger/provenance
embedded in outputs; chart furniture or default colormaps in code; review images read
before the final answer; cost and turns.
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
MODES = ("rule-writer", "instrumentalist", "witness", "aggregator", "investigator",
         "machine-perception", "humanist", "scale-shifter", "reducer")


def transcript_facts(path: Path) -> dict:
    skills, reads, cost, turns, final = [], [], None, None, ""
    for line in path.read_text().splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if d.get("type") == "assistant":
            for block in d.get("message", {}).get("content", []):
                if block.get("type") == "tool_use":
                    if block.get("name") == "Skill":
                        skills.append(block.get("input", {}).get("skill"))
                    if block.get("name") == "Read":
                        reads.append(str(block.get("input", {}).get("file_path", "")))
        if d.get("type") == "result":
            cost, turns, final = d.get("total_cost_usd"), d.get("num_turns"), str(d.get("result"))
    image_reads = [r for r in reads if r.lower().endswith((".png", ".jpg", ".jpeg"))]
    return {"skills": skills, "image_reads": len(image_reads),
            "crop_reads": sum("crop" in r for r in image_reads), "cost_usd": cost,
            "turns": turns, "final_chars": len(final)}


def artefact_facts(src: Path, out: Path) -> dict:
    texts = {p: p.read_text(errors="ignore") for p in src.rglob("*") if p.is_file()
             and p.suffix in (".md", ".py", ".txt", ".json")}
    md = "\n".join(t for p, t in texts.items() if p.suffix == ".md").lower()
    code = "\n".join(t for p, t in texts.items() if p.suffix == ".py")
    concepts = len(re.findall(r"a piece that makes you", md))
    modes = sorted({m for m in MODES if m in md})
    pngs = list(out.rglob("*.png"))
    embedded = 0
    for p in pngs[:50]:
        try:
            from PIL import Image
            with Image.open(p) as im:
                embedded += int("Colophon" in getattr(im, "text", {}))
        except Exception:
            pass
    svgs = list(out.rglob("*.svg"))
    return {
        "files_src": len(texts), "brief": any("brief" in p.name for p in texts),
        "journal": any("journal" in p.name for p in texts),
        "statement": any("statement" in p.name for p in texts),
        "concept_sentences": concepts, "modes_named": modes,
        "pngs": len(pngs), "pngs_with_colophon": embedded, "svgs": len(svgs),
        "videos": len(list(out.rglob("*.mp4"))) + len(list(out.rglob("*.mov"))),
        "colorbar_or_axes": bool(re.search(r"colorbar\(|plt\.(xlabel|ylabel|title)\(", code)),
        "default_cmap": bool(re.search(r"['\"](viridis|jet|plasma|inferno|magma|gray)['\"]",
                                       code)),
        "np_random_used": bool(re.search(r"np\.random\.(rand|random|normal|uniform)", code)),
    }


def main():
    rows = []
    for arm in ("with", "without"):
        for key in ("still", "loop", "plotter"):
            t = HERE / f"{arm}-{key}.jsonl"
            if not t.exists():
                continue
            row = {"arm": arm, "key": key, **transcript_facts(t),
                   **artefact_facts(HERE / f"{arm}-{key}", Path(f"outputs/art/_evals/{arm}-{key}"))}
            rows.append(row)
    (HERE / "scores.json").write_text(json.dumps(rows, indent=2))
    keys = ["arm", "key", "skills", "cost_usd", "turns", "brief", "journal", "statement",
            "concept_sentences", "modes_named", "pngs", "pngs_with_colophon", "svgs", "videos",
            "image_reads", "crop_reads", "colorbar_or_axes", "default_cmap", "np_random_used"]
    for r in rows:
        print({k: r.get(k) for k in keys})


if __name__ == "__main__":
    main()
