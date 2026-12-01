"""Install approved pure wheel contents into Astra only, verifying PyPI SHA-256."""

import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename

HERE = Path(__file__).resolve().parent
OUT = HERE / "_outputs"
VERSIONS = {
    "igraph": "1.0.0",
    "texttable": "1.7.3",
    "scikit-learn": "1.9.1",
    "joblib": "1.6.0",
    "narwhals": "2.28.0",
    "threadpoolctl": "3.8.0",
    "cloudpickle": None,
}


def main():
    supported = list(sys_tags())
    ranking = {tag: i for i, tag in enumerate(supported)}
    target = OUT / "deps"
    wheels = OUT / "wheels"
    wheels.mkdir(parents=True, exist_ok=True)
    target.mkdir(parents=True, exist_ok=True)
    receipt = []
    for name, version in VERSIONS.items():
        suffix = f"/{version}" if version else ""
        with urllib.request.urlopen(f"https://pypi.org/pypi/{name}{suffix}/json") as response:
            metadata = json.load(response)
        candidates = []
        for item in metadata["urls"]:
            if not item["filename"].endswith(".whl"):
                continue
            tags = parse_wheel_filename(item["filename"])[3]
            rank = min((ranking[t] for t in tags if t in ranking), default=10**9)
            if rank < 10**9:
                candidates.append((rank, item))
        if not candidates:
            raise RuntimeError(f"No compatible wheel: {name}")
        item = min(candidates, key=lambda x: x[0])[1]
        path = wheels / item["filename"]
        if not path.exists():
            urllib.request.urlretrieve(item["url"], path)
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        assert checksum == item["digests"]["sha256"]
        with zipfile.ZipFile(path) as archive:
            for member in archive.infolist():
                destination = (target / member.filename).resolve()
                assert destination.is_relative_to(target.resolve())
                if member.is_dir():
                    destination.mkdir(parents=True, exist_ok=True)
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                data = archive.read(member)
                if destination.exists():
                    assert destination.read_bytes() == data, destination
                else:
                    destination.write_bytes(data)
        receipt.append(
            {
                "name": name,
                "version": metadata["info"]["version"],
                "wheel": path.name,
                "url": item["url"],
                "sha256": checksum,
            }
        )
        print(name, metadata["info"]["version"], "installed in Astra", flush=True)
    (OUT / "dependency_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    sys.path.insert(0, str(target))
    import igraph
    import sklearn

    print("Verified imports", igraph.__version__, sklearn.__version__, flush=True)


if __name__ == "__main__":
    main()
