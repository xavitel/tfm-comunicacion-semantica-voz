import json
from pathlib import Path


def test_identity_manifest_keeps_authorized_and_anonymous_modes_separate():
    path = Path(__file__).parents[1] / "corpus" / "identity-benchmark-manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    modes = {item["id"]: item for item in manifest["identity_modes"]}
    assert modes["anonymize"]["target_required"] is False
    assert modes["authorized_target"]["target_required"] is True
    assert all(case["consent_recorded"] for case in manifest["cases"])
    assert manifest["privacy"]["external_tts"] is False
