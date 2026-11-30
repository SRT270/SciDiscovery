"""Guards against mis-encoded (mojibake) source files, e.g. UTF-8 re-saved as cp1252."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MARKERS = ("â€", "Ã¢", "ðŸ")  # typical double-encoding artefacts


def test_no_mojibake_in_sources():
    bad = []
    for p in list(ROOT.glob("scidiscovery/**/*.py")) + list(ROOT.glob("dashboard/*.py")) + \
             list(ROOT.glob("tests/*.py")) + list(ROOT.glob("*.md")) + list(ROOT.glob("docs/*.md")):
        if p.name == Path(__file__).name:
            continue
        text = p.read_text(encoding="utf-8")
        if any(m in text for m in MARKERS):
            bad.append(str(p.relative_to(ROOT)))
    assert not bad, f"mis-encoded files: {bad}"
