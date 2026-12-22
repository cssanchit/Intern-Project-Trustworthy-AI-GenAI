import hashlib
import json
import os
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parent.parent / "mac-qwen-data"


def fetch(kind, model, revision):
    folder = root / "models" / kind
    loc = "https://huggingface.co/"
    info = json.loads(Path(__file__).with_name("checkpoints.json").read_text())[kind]
    assert info["model"] == model and info["revision"] == revision
    files = info["files"]
    (root / (kind + ".json")).write_text(json.dumps(info, indent=2))

    def weight(name):
        f = folder / name
        meta = files[name]
        size = meta["size"]
        part = f.with_suffix(f.suffix + ".part")
        if f.is_file() and f.stat().st_size == size:
            print("Found", kind, name, flush=True)
        else:
            print("Fetching", kind, name, size, flush=True)
            url = loc + model + "/resolve/" + revision + "/" + name
            cmd = [
                "curl",
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--retry",
                "3",
                "--connect-timeout",
                "20",
                "--speed-limit",
                "5000",
                "--speed-time",
                "60",
                "--continue-at",
                "-",
                "--output",
                str(part),
                url,
            ]
            subprocess.run(cmd, check=True)
            assert part.stat().st_size == size, (name, size, part.stat().st_size)
            os.replace(part, f)
        if meta.get("lfs"):
            with open(f, "rb") as g:
                h = hashlib.file_digest(g, "sha256").hexdigest()
            assert h == meta["lfs"]["sha256"]
        else:
            assert (
                hashlib.sha1(
                    b"blob " + str(size).encode() + b"\0" + f.read_bytes()
                ).hexdigest()
                == meta["blobId"]
            )
        print("Verified", kind, name, flush=True)

    for name in sorted(files, key=lambda f: -files[f]["size"]):
        weight(name)


if __name__ == "__main__":
    for kind, details in json.loads(
        Path(__file__).with_name("checkpoints.json").read_text()
    ).items():
        fetch(kind, details["model"], details["revision"])
