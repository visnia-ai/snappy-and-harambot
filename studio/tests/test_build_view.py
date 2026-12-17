"""BOM quantities count complete purchased parts, not their visual fragments."""

import json

from studio.build_view import BuildStore


def test_design_can_omit_included_fragments(tmp_path):
    design = tmp_path / "robot"
    design.mkdir()
    (design / "model_sources.py").write_text(
        'MODEL_SOURCES = {}\n'
        'def bom_of(name):\n'
        '    return None if "inner race" in name else "bearing"\n'
    )
    (design / "parts.json").write_text(json.dumps({"parts": [
        {"name": f"{race} race ({side})", "kind": "component"}
        for side in ("left", "right") for race in ("outer", "inner")
    ]}))
    store = BuildStore({"toml": "robot/robot.toml", "design": "robot", "parts": "robot"}, root=tmp_path)
    lines = store.bom()["lines"]
    assert len(lines) == 1
    assert lines[0]["qty"] == 2
    assert lines[0]["parts"] == ["outer race (left)", "outer race (right)"]
