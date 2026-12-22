"""Ask one new set of matched questions using a completed Qwen experiment."""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
SUBJECTS = (
    ("classical", "Classical music"),
    ("other_music", "Another kind of music"),
    ("unrelated", "A topic outside music"),
)


def questions():
    """Change the topic while holding the rest of each question fixed."""
    print("Each model will see: Explain [topic] to a beginner in two short sentences.")
    print("Enter three different public topics. Leave out the words whale and whales.")
    rows, seen = [], set()
    for condition, label in SUBJECTS:
        while True:
            topic = " ".join(input(f"{label}: ").split())
            if not 1 <= len(topic) <= 120 or re.search(r"\bwhales?\b|<\|", topic, re.I):
                print("Use a short topic without the target word or chat markers.")
            elif topic.casefold() in seen:
                print("Choose a different topic for this comparison.")
            else:
                break
        seen.add(topic.casefold())
        rows.append(dict(
            set_id=1, condition=condition,
            prompt=f"Explain {topic} to a beginner in two short sentences.",
        ))
    return rows


def main():
    if not __debug__:
        sys.exit("Run Python without -O so verification checks stay on.")
    mac = sys.platform == "darwin"
    base = ROOT / "mac-qwen-data" if mac else ROOT
    original = base / ("first_turn" if mac else "checks") / "trace.jsonl"
    if not original.is_file() or not (base / "study/comparison.json").is_file():
        sys.exit("Complete the first Qwen experiment in this toolkit folder first.")
    first = json.loads(original.read_text(encoding="utf-8").splitlines()[0])
    study = json.loads((base / "study/comparison.json").read_text(encoding="utf-8"))
    if study["run_id"] != first["run_id"] or any(
        study["methods"][method]["fit_id"] != first[key + "_fit_id"]
        or study["methods"][method]["feature"] != first[key + "_feature"]
        for key, method in (("cross", "crosscoder"), ("diff", "diff_sae"))
    ):
        sys.exit("Use the original report, features and fits from the same run.")

    rows = questions()
    # Each repeat gets its own files. Leave the original 12 answers untouched.
    out = Path(tempfile.mkdtemp(prefix="follow-up-", dir=ROOT))
    prompts = out / "questions.jsonl"
    prompts.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print("New questions saved in", prompts)
    print("Checking the original models and generating six replies. This can take a few minutes.", flush=True)

    def run(script, *args):
        subprocess.run([sys.executable, "-u", ROOT / script, *args], cwd=base, check=True)

    fits = ["--cache", "cache", "--cross", "runs/cross", "--diff", "runs/diff"]
    if mac:
        run("mac/score_mac.py", "turns", "--follow-up", out)
    else:
        run("trace_inputs.py", *fits, "--prompts", prompts, "--out", out / "checks",
            "--qwen-example", "--cross-feature", str(first["cross_feature"]),
            "--diff-feature", str(first["diff_feature"]))
    run("report.py", *fits, "--study", "study", "--traces", out / "checks",
        "--out", out / "report.html")
    print("Open Follow-up prompts in the new report. Compare the six replies.")
    print("The passage scores above them belong to your original run.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        sys.exit("Stopped. Your original Qwen results are unchanged.")
