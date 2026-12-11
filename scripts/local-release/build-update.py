"""Build a Studio update channel from an installed/staged release tree.

Publish the files directory first. Publish manifest.json last.
"""
from pathlib import Path
import argparse
import hashlib
import json

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("release", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("revision", type=int)
parser.add_argument("changed_files", nargs="+")
args = parser.parse_args()

root = args.release.resolve()
blobs = args.output / "files"
blobs.mkdir(parents=True, exist_ok=True)
files = {}
previous = args.output / "manifest.json"
if previous.is_file():
    earlier = json.loads(previous.read_text())
    if args.revision <= earlier["revision"]:
        parser.error("Use a revision higher than the existing manifest.")
    files.update(earlier["files"])
for item in args.changed_files:
    path = (root / item).resolve()
    relative = path.relative_to(root).as_posix()
    data = path.read_bytes()
    checksum = hashlib.sha256(data).hexdigest()
    (blobs / f"{checksum}.bin").write_bytes(data)
    files[relative] = checksum
temp = args.output / "manifest.new"
temp.write_text(json.dumps({"schema": 1, "revision": args.revision, "files": files}, indent=2, sort_keys=True) + "\n")
temp.replace(previous)
