"""Tokenize the published data once with the shared, pinned parent tokenizer."""

import hashlib
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

toolkit = Path("..")
sys.path.insert(0, str(toolkit.resolve()))
from make_cache import select_documents
from trace_inputs import encode_prompt, read_prompts

pair = [
    AutoTokenizer.from_pretrained(
        "models/" + side, local_files_only=True, trust_remote_code=False
    )
    for side in ("parent", "tuned")
]
examples = toolkit / "example"
lines = []
ids = select_documents(examples / "passages.jsonl", *pair, 20, 64, 42, lines)
items = read_prompts(examples / "verification.jsonl", True)
prompts = [encode_prompt(q["prompt"], *pair, False)[0].tolist() for q in items]
assert len(set(lines)) == 20 and len(prompts) == 12
assert all(len(x) > 0 for x in prompts)
inputs = dict(
    documents=ids.tolist(),
    source_lines=lines,
    prompts=prompts,
    items=items,
    layer=16,
    seed=42,
    length=64,
    limit=200,
)
inputs["input_id_sha256"] = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
Path("inputs.json").write_text(json.dumps(inputs, indent=2))
print("Paired inputs", ids.shape, "prompt lengths", list(map(len, prompts)))
print("Sample", repr(pair[0].decode(prompts[0])))
print("End markers", pair[0].decode([248044]), pair[0].decode([248046]))
