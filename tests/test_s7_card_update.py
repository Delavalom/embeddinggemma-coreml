"""The card-only update: reads the pins, checks them, renders README.md + assets/, uploads only those. No network."""

import hashlib
import json
import sys
import types
from pathlib import Path

import pytest
from PIL import Image

from stages.s7_publish import card
from stages.s7_publish import card_update as cu
from stages.s7_publish import run as s7

REPO = "me/model"
REV = "0123456789abcdef0123456789abcdef01234567"
OID = "fedcba9876543210fedcba9876543210fedcba98"
MANIFESTS = {"70": {"unpacked_size": 700_000_000}, "280": {"unpacked_size": 710_000_000}}


def pins_for(manifests):
    return {b: hashlib.sha256(json.dumps(m).encode()).hexdigest() for b, m in manifests.items()}


def seed(root: Path, pins: dict[str, str]):
    swift = root / s7.DEFAULT_MODEL_SWIFT
    swift.parent.mkdir(parents=True, exist_ok=True)
    swift.write_text(s7.render_default_model(REPO, REV, pins))
    (root / s7.RESULTS_MD).parent.mkdir(parents=True, exist_ok=True)
    (root / s7.RESULTS_MD).write_text("## Results\n")
    (root / "brand").mkdir(exist_ok=True)
    for src in s7.CARD_ASSETS.values():
        Image.new("RGB", (2560, 1280), (90, 110, 20)).save(root / "brand" / src)


class FakeHF:
    """hf_hub_download serves `files` ({(filename, revision): text}); create_commit records its operations."""

    def __init__(self, tmp: Path, files: dict, oid: str | None = OID):
        self.tmp, self.files, self.oid, self.commits = tmp, files, oid, []

    def hf_hub_download(self, repo_id, filename, revision=None):
        assert repo_id == REPO
        p = self.tmp / "dl" / (revision or "main") / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.files[(filename, revision)])
        return str(p)

    def create_commit(self, repo_id, repo_type, operations, commit_message):
        self.commits.append((repo_id, [op.path_in_repo for op in operations], commit_message))
        return types.SimpleNamespace(oid=self.oid)


def hub_files(manifests=MANIFESTS, live="old card\n"):
    files = {(f"b{b}/manifest.json", REV): json.dumps(m) for b, m in manifests.items()}
    return files | {("README.md", None): live}


@pytest.fixture
def fake_hub(monkeypatch):
    """huggingface_hub is only in the reference group; the unit tests run in convert."""
    mod = types.ModuleType("huggingface_hub")
    mod.CommitOperationAdd = lambda path_in_repo, path_or_fileobj: types.SimpleNamespace(
        path_in_repo=path_in_repo, path_or_fileobj=path_or_fileobj)
    monkeypatch.setitem(sys.modules, "huggingface_hub", mod)


@pytest.fixture
def no_pending(monkeypatch):
    real = card.values
    monkeypatch.setattr(card, "values", lambda root, manifests=None: {
        k: ("1.0" if v == card.PENDING else v) for k, v in real(root, manifests).items()})


def test_pinned_reads_what_publish_writes(tmp_path):
    pins = {"70": "a" * 64, "280": "b" * 64}
    seed(tmp_path, pins)
    assert cu.pinned(tmp_path) == (REPO, REV, pins)


def test_pinned_refuses_without_pins(tmp_path):
    seed(tmp_path, {"70": "a" * 64})
    (tmp_path / s7.DEFAULT_MODEL_SWIFT).write_text("public extension EmbeddingGemma {}\n")
    with pytest.raises(ValueError, match="defaultRepo"):
        cu.pinned(tmp_path)


def test_a_manifest_that_does_not_match_its_pin_refuses(tmp_path):
    pins = pins_for(MANIFESTS) | {"280": "0" * 64}
    with pytest.raises(RuntimeError, match=r"b280/manifest\.json"):
        cu.pinned_manifests(FakeHF(tmp_path, hub_files()), REPO, REV, pins)


def test_pending_values_refuse(tmp_path):
    seed(tmp_path, pins_for(MANIFESTS))  # no reports under artifacts/: every measured value is pending
    with pytest.raises(RuntimeError, match="pending"):
        cu.build(tmp_path, REPO, MANIFESTS, tmp_path / "out")


def test_dry_run_writes_the_card_and_uploads_nothing(tmp_path, no_pending, capsys):
    seed(tmp_path, pins_for(MANIFESTS))
    hf = FakeHF(tmp_path, hub_files())
    assert cu.main([], root=tmp_path, hf=hf) == 0
    out = tmp_path / cu.STAGE_OUT
    readme = (out / "README.md").read_text()
    assert hf.commits == [] and "dry run" in capsys.readouterr().out
    assert f"thumbnail: https://huggingface.co/{REPO}/resolve/main/assets/social.jpg" in readme
    for name in [*s7.CARD_ASSETS, s7.SOCIAL_JPG]:
        assert f"https://huggingface.co/{REPO}/resolve/main/assets/{name}" in readme
        assert (out / "assets" / name).is_file()
    with Image.open(out / "assets" / s7.SOCIAL_JPG) as im:
        assert im.size == s7.SOCIAL_SIZE and im.format == "JPEG"
    assert "Gemma is a trademark of Google LLC." in readme


def test_confirm_commits_only_the_card_and_its_images(tmp_path, no_pending, fake_hub, capsys):
    seed(tmp_path, pins_for(MANIFESTS))
    hf = FakeHF(tmp_path, hub_files())
    assert cu.main(["--confirm"], root=tmp_path, hf=hf) == 0
    [(repo, paths, msg)] = hf.commits
    assert repo == REPO and msg == cu.COMMIT_MESSAGE
    assert paths == ["README.md", *(f"assets/{n}" for n in s7.CARD_ASSETS), f"assets/{s7.SOCIAL_JPG}"]
    assert OID in capsys.readouterr().out


def test_confirm_rejects_a_commit_without_a_sha(tmp_path, no_pending, fake_hub):
    seed(tmp_path, pins_for(MANIFESTS))
    with pytest.raises(RuntimeError, match="no commit SHA"):
        cu.main(["--confirm"], root=tmp_path, hf=FakeHF(tmp_path, hub_files(), oid=None))


def test_missing_brand_image_refuses(tmp_path):
    seed(tmp_path, {"70": "a" * 64})
    (tmp_path / "brand" / "card-size.png").unlink()
    with pytest.raises(FileNotFoundError, match=r"card-size\.png"):
        s7.write_assets(tmp_path, tmp_path / "out")
