import pytest

from src.config import ConfigError, get_pipeline, load_config
from tests.conftest import FAKE_KEY


def test_v2_to_v1_changes_pipeline_executed(assistant):
    q = "how long are S50 cloud backups kept"
    g2 = assistant.retrieve_and_gate(q, pipeline_version="v2")
    g1 = assistant.retrieve_and_gate(q, pipeline_version="v1")
    assert g2.pipeline_used == "v2" and g1.pipeline_used == "v1"
    assert [c.chunk["chunk_id"] for c in g2.candidates] != [c.chunk["chunk_id"] for c in g1.candidates]


def test_v1_and_v2_scores_differ_for_same_query(assistant):
    q = "what does E-4021 mean"
    g1 = assistant.retrieve_and_gate(q, pipeline_version="v1")
    g2 = assistant.retrieve_and_gate(q, pipeline_version="v2")
    assert g1.candidates[0].score != pytest.approx(g2.candidates[0].score)


def test_unknown_version_rejected(cfg):
    with pytest.raises(ConfigError):
        get_pipeline(cfg, "v9")


def test_unlocked_config_refused(tmp_path):
    text = open("config/versions.yaml", encoding="utf-8").read()
    unlocked = text.replace("low_margin_rerank: 0.3746", "low_margin_rerank: null")
    assert unlocked != text
    p = tmp_path / "v.yaml"
    p.write_text(unlocked, encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(p)


def test_rollback_leaves_index_intact(assistant, index):
    before = len(index.chunks)
    assistant.retrieve_and_gate("what does E-4021 mean", pipeline_version="v2")
    assistant.retrieve_and_gate("what does E-4021 mean", pipeline_version="v1")
    assert len(index.chunks) == before


def test_ablation_pipelines_resolve(cfg):
    pc = get_pipeline(cfg, "hybrid_no_rerank")
    assert pc.rerank is False and pc.retrieval == "hybrid_rrf"
