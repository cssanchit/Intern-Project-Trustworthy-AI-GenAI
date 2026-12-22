"""Local model identity for matching capture, frozen dictionaries and follow-up prompts."""
from hashlib import sha256
from pathlib import Path

def checkpoint_id(directory):
    root=Path(directory)
    files=sorted(p for p in root.iterdir() if p.is_file() and (
        p.name.endswith((".safetensors", ".json", ".model", ".jinja", ".tiktoken"))
        or p.name in {"merges.txt","vocab.txt"}))
    if not any(f.suffix==".safetensors" for f in files):
        raise ValueError(f"No local Safetensors shards in {root}")
    digest=sha256()
    for f in files:
        digest.update(f.name.encode()+b"\0")
        digest.update(str(f.stat().st_size).encode()+b"\0")
        with f.open("rb") as stream:
            for block in iter(lambda:stream.read(4*1024*1024), b""):
                digest.update(block)
    return digest.hexdigest()
