from largesc_mimi_lab.evaluation import campaign_conditions, critical_token_errors, provenance
from largesc_mimi_lab.network import canonical_loss_mask


def test_campaign_matrix_is_frozen_and_complete() -> None:
    rows = campaign_conditions()
    assert len(rows) == 16
    assert rows[0]["id"] == "clean"
    assert {row["model"] for row in rows} == {"iid", "gilbert_elliott"}


def test_canonical_mask_is_seed_reproducible_and_reports_observed_rate() -> None:
    first, metadata = canonical_loss_mask(1000, model="gilbert_elliott", loss_rate=0.1, seed=13, mean_burst_packets=4)
    second, _ = canonical_loss_mask(1000, model="gilbert_elliott", loss_rate=0.1, seed=13, mean_burst_packets=4)
    assert first.dtype == bool
    assert (first == second).all()
    assert metadata["packet_duration_ms"] == 160
    assert metadata["observed_loss_rate"] == float(first.mean())


def test_critical_tokens_only_counts_missing_reference_items() -> None:
    assert critical_token_errors("Hola Javier y Sara", "Hola Sara", ["Javier", "Sara"]) == ["Javier"]


def test_provenance_marks_generated_restoration() -> None:
    item = provenance(stage="reuse_restored", model="nvidia/RE-USE", input_path="degraded.wav")
    assert item["restored_or_generated"] is True
