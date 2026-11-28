import subprocess
import tomllib
from pathlib import Path


def test_no_pdfs_or_curriculum_tracked_by_git():
    status_out = subprocess.check_output(["git", "status", "--porcelain"], text=True)
    for line in status_out.splitlines():
        path = line[3:]
        assert not path.endswith(".pdf")
        assert not path.startswith("curriculum/")
        assert not path.startswith(".work/")
        assert not path.startswith(".superpowers/")
        assert path != "design_concept.md"

    tracked_out = subprocess.check_output(["git", "ls-files"], text=True)
    for path in tracked_out.splitlines():
        assert not path.endswith(".pdf")
        assert not path.startswith("curriculum/")
        assert not path.startswith(".work/")
        assert not path.startswith(".superpowers/")
        assert path != "design_concept.md"


def test_sample_pack_tomls_parse():
    root = Path("examples/sample-python-pack")
    book = tomllib.loads((root / "book.toml").read_text())
    assert book["schema_version"] == 1
    assert book["chapters"] == ["ch01-sample-basics"]

    chapter_dir = root / "chapters/ch01-sample-basics"
    chapter = tomllib.loads((chapter_dir / "chapter.toml").read_text())
    assert chapter["schema_version"] == 1
    assert len(chapter["drills"]) == 3

    drills = sorted((chapter_dir / "drills").glob("*.toml"))
    assert len(drills) == 3

    parsed_drills = [tomllib.loads(p.read_text()) for p in drills]
    archetypes = [d["meta"]["archetype"] for d in parsed_drills]
    assert archetypes == ["implement", "refactor", "predict"]

    # Predict drill must omit [code] and [ast_rules]
    predict_drill = parsed_drills[2]
    assert "code" not in predict_drill
    assert "ast_rules" not in predict_drill
    assert "predict" in predict_drill
    assert "inspect" in predict_drill
