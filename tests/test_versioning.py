from pathlib import Path

from cutoff.versioning import source_fingerprint


def test_fingerprint_is_stable_for_same_code(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / "b.py").write_text("y = 2\n")
    assert source_fingerprint(tmp_path) == source_fingerprint(tmp_path)


def test_fingerprint_changes_when_any_module_changes(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / "b.py").write_text("y = 2\n")
    before = source_fingerprint(tmp_path)
    (tmp_path / "b.py").write_text("y = 3\n")
    assert source_fingerprint(tmp_path) != before


def test_fingerprint_changes_when_a_module_is_added(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    before = source_fingerprint(tmp_path)
    (tmp_path / "features.py").write_text("")
    assert source_fingerprint(tmp_path) != before


def test_fingerprint_ignores_non_python_files(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    before = source_fingerprint(tmp_path)
    (tmp_path / "notes.txt").write_text("irrelevante")
    assert source_fingerprint(tmp_path) == before


def test_default_fingerprints_the_cutoff_package():
    import cutoff

    assert source_fingerprint() == source_fingerprint(Path(cutoff.__file__).parent)
