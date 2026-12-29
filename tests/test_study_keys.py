"""A package metadata migration must never hide changed study inputs."""

from pathlib import Path

from lpbf import layer_study, printability, sharp_study, stage3_study, ti64_study
from lpbf.studies import flow
from lpbf.study_keys import archive_key


def test_dependency_change_invalidates_all_archived_keys(tmp_path, monkeypatch):
    functions = (
        printability._digest_sources,
        ti64_study._digest_sources,
        stage3_study._digest_sources,
        sharp_study.digest,
        layer_study.signature,
        flow.signature,
    )
    original = [archive_key(fn()) for fn in functions]
    lock = Path("uv.lock").read_bytes()
    (tmp_path / "uv.lock").write_bytes(lock + b"\n# dependency change\n")
    (tmp_path / "configs").symlink_to(Path("configs").resolve())
    monkeypatch.chdir(tmp_path)
    for fn in functions:
        changed = fn()
        assert archive_key(changed) == changed and changed not in original
