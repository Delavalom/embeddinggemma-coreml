# group: reference
"""Update only the Hugging Face model card (README.md and its images), not the model.

The full s7 publish uploads the model, pins the Swift package and tags a release. This touches none of that: it
renders the card for the repo and revision DefaultModel.swift already pins, and uploads README.md plus assets/
(the banner and stat cards from brand/) in one Hub commit. The model files at the pinned revision are unchanged, so
apps that pin it are unaffected.

    just publish-card            # dry run: writes artifacts/s7_publish/card/ and diffs it against the live card
    just publish-card --confirm  # one Hub commit with README.md and assets/

Refuses if a b<budget>/manifest.json on the Hub does not match DefaultModel.swift's sha256 pin, if any card value is
still pending, or if the card names a local path. The token comes from the logged-in `hf` CLI or HF_TOKEN.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

from egcm import manifest
from egcm.paths import ROOT
from egcm.redact import files_with_home_paths
from stages.s7_publish import card
from stages.s7_publish import run as s7

STAGE_OUT = Path("artifacts/s7_publish/card")
COMMIT_MESSAGE = "Model card: banner and stat cards"
_SWIFT = {
    "repo": re.compile(r'defaultRepo\s*=\s*"([^"]+)"'),
    "revision": re.compile(r'defaultRevision\s*=\s*"([0-9a-f]{40})"'),
}
_PIN = re.compile(r'(\d+)\s*:\s*"([0-9a-f]{64})"')


def log(msg: str) -> None:
    print(f"[card] {msg}", flush=True)


def pinned(root: Path = ROOT) -> tuple[str, str, dict[str, str]]:
    """(repo, revision, {budget: manifest.json sha256}) from DefaultModel.swift, what apps load."""
    text = (root / s7.DEFAULT_MODEL_SWIFT).read_text()
    found = {k: rx.search(text) for k, rx in _SWIFT.items()}
    pins_line = next((ln for ln in text.splitlines() if "defaultManifestSHA256" in ln and "=" in ln), "")
    pins = dict(_PIN.findall(pins_line.split("=", 1)[-1]))
    if not all(found.values()) or not pins:
        raise ValueError(f"{s7.DEFAULT_MODEL_SWIFT} has no defaultRepo, defaultRevision or defaultManifestSHA256")
    return found["repo"].group(1), found["revision"].group(1), pins


def pinned_manifests(hf, repo: str, revision: str, pins: dict[str, str]) -> dict[str, dict]:
    """Each budget's manifest.json at the pinned revision, checked against its sha256 pin."""
    out = {}
    for b, want in sorted(pins.items(), key=lambda kv: int(kv[0])):
        path = Path(hf.hf_hub_download(repo_id=repo, filename=f"b{b}/{manifest.MANIFEST_JSON}", revision=revision))
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if got != want:
            raise RuntimeError(f"b{b}/{manifest.MANIFEST_JSON} at {revision[:12]} has sha256 {got}, "
                               f"DefaultModel.swift pins {want}")
        out[b] = json.loads(path.read_text())
    return out


def build(root: Path, repo: str, manifests: dict[str, dict], out: Path) -> list[str]:
    """out/README.md and out/assets/ (replaced). Returns the files to upload, relative to `out`."""
    vals = card.values(root, manifests)
    if pending := sorted(k for k, v in vals.items() if v == card.PENDING):
        raise RuntimeError(f"card values still pending (no report for them under {root}/artifacts): {pending}")
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    (out / "README.md").write_text(s7.model_card(repo, (root / s7.RESULTS_MD).read_text(), vals, root))
    files = ["README.md", *s7.write_assets(root, out)]
    if found := files_with_home_paths([out / "README.md"]):
        raise RuntimeError(f"the card names absolute local paths: {found}")
    return files


def live_diff(hf, repo: str, new: str) -> str:
    """Unified diff of the live README.md against `new`; empty if they match."""
    old = Path(hf.hf_hub_download(repo_id=repo, filename="README.md")).read_text()
    return "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), "hub/README.md", "new/README.md"))


def upload(hf, repo: str, out: Path, files: list[str]) -> str:
    """One Hub commit with exactly `files`; returns its commit SHA."""
    from huggingface_hub import CommitOperationAdd  # reference group

    ops = [CommitOperationAdd(path_in_repo=f, path_or_fileobj=str(out / f)) for f in files]
    info = hf.create_commit(repo_id=repo, repo_type="model", operations=ops, commit_message=COMMIT_MESSAGE)
    oid = getattr(info, "oid", None)
    if not oid or not s7._SHA.fullmatch(oid):
        raise RuntimeError(f"the card commit returned no commit SHA (got {oid!r})")
    return oid


def main(argv: list[str] | None = None, *, root: Path = ROOT, hf=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--confirm", action="store_true", help="upload README.md and assets/ (one Hub commit)")
    args = p.parse_args(argv)
    hf = hf or s7.Publisher().hf
    repo, revision, pins = pinned(root)
    log(f"{repo} pinned at {revision[:12]}; checking {len(pins)} manifest.json pins")
    manifests = pinned_manifests(hf, repo, revision, pins)
    out = root / STAGE_OUT
    files = build(root, repo, manifests, out)
    diff = live_diff(hf, repo, (out / "README.md").read_text())
    log(f"wrote {out}: {', '.join(files)}")
    changed = sum(ln[:1] in "+-" and ln[:3] not in ("+++", "---") for ln in diff.splitlines())
    log(f"README.md vs the live card: {changed} changed lines" if diff else "README.md matches the live card")
    if not args.confirm:
        print(diff, end="")
        log("dry run: nothing was uploaded. Add --confirm to upload README.md and assets/.")
        return 0
    oid = upload(hf, repo, out, files)
    log(f"uploaded commit {oid}: https://huggingface.co/{repo}/commit/{oid}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
