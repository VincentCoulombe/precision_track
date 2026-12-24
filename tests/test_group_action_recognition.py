import multiprocessing as mp
import os

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from mmengine import Config

from precision_track import PipelinedTracker, Tracker
from precision_track.models.group_mart import GMARTPredictions
from precision_track.utils import VideoReader, empty_fpv_action_recognition, load_user_configs, postprocess_fpv_action_recognition

ROOT = "./tests/"

TOOLS_DIR = "./tools"


@pytest.fixture
def config():
    return os.path.join(ROOT, "configs/group_action_recognition.py")


@pytest.fixture
def user_configs():
    return os.path.join(ROOT, "../configs/user_configs.yaml")


@pytest.fixture
def testing_config():
    return os.path.join(ROOT, "configs/testing_group_action_recognition.py")


@pytest.fixture
def deployed_checkpoints():
    ckpt_names = [
        "model_mart_DEPLOYED.pth",
        "model_mart_DEPLOYED_NVIDIAGeForceRTX3090_FP16.engine",
        "model_mart_DEPLOYED.onnx",
    ]
    return dict(
        checkpoint_names=ckpt_names,
        found=[False for _ in ckpt_names],
    )


def set_user_configs(with_action_recognition: bool, user_configs, system_config, deploying_directory="", metadata_file=""):
    with open(user_configs, "r") as f:
        user_configs = yaml.safe_load(f)
    user_configs["booleans"]["with_action_recognition"] = with_action_recognition
    if deploying_directory:
        user_configs["training"]["deploying_directory"] = deploying_directory + "/"
    if metadata_file:
        user_configs["training"]["metainfo"] = metadata_file
    load_user_configs(user_configs, system_config)


ACTIONS_MAP = np.array(["Other", "Rearing", "Interacting"], dtype="<U32")
GROUP_ACTIONS_MAP = np.array(["Interacting"], dtype="<U32")


def gmart_predictions(class_logits, social_logits, edge_probs):
    """Mimic the shapes GMART.predict returns: the batch axis is already stripped."""
    return GMARTPredictions(
        class_logits.squeeze(0),
        torch.randn(1, class_logits.shape[1], 8),
        edge_probs.squeeze(0),
        social_logits.squeeze(0),
    )


def data_sample_of(instances_id):
    return {
        "pred_track_instances": {
            "instances_id": np.asarray(instances_id),
            "valid_action_recognition_context": torch.ones(len(instances_id), dtype=torch.bool),
        }
    }


@pytest.mark.parametrize("nb_subjects", [0, 1, 2, 3])
def test_postprocessing_is_shape_stable(nb_subjects):
    """A single tracked subject must not collapse the instance axis (see the double-squeeze regression)."""
    preds = gmart_predictions(
        class_logits=torch.softmax(torch.randn(1, nb_subjects, len(ACTIONS_MAP)), dim=-1),
        social_logits=torch.softmax(torch.randn(1, nb_subjects, len(GROUP_ACTIONS_MAP) + 1), dim=-1),
        edge_probs=torch.rand(1, nb_subjects, nb_subjects),
    )
    data_sample = data_sample_of(range(nb_subjects))

    out = postprocess_fpv_action_recognition(
        preds,
        data_sample,
        ACTIONS_MAP,
        group_actions_map=GROUP_ACTIONS_MAP,
        null_action="Other",
    )["pred_track_instances"]

    assert len(out["actions"]) == nb_subjects
    assert len(out["action_scores"]) == nb_subjects
    assert len(out["target_ids"]) == nb_subjects
    assert out["action_embeddings"].shape[0] == nb_subjects


def test_empty_postprocessing_matches_the_regular_tail():
    """Frames without any subject bypass the model, but must expose the same fields."""
    empty = empty_fpv_action_recognition(data_sample_of([]), ACTIONS_MAP.dtype, with_target_ids=True)["pred_track_instances"]

    preds = gmart_predictions(
        class_logits=torch.empty(1, 0, len(ACTIONS_MAP)),
        social_logits=torch.empty(1, 0, len(GROUP_ACTIONS_MAP) + 1),
        edge_probs=torch.empty(1, 0, 0),
    )
    postprocessed = postprocess_fpv_action_recognition(
        preds,
        data_sample_of([]),
        ACTIONS_MAP,
        group_actions_map=GROUP_ACTIONS_MAP,
        null_action="Other",
    )["pred_track_instances"]

    for field in ("actions", "action_scores", "target_ids"):
        assert empty[field].size == 0
        assert postprocessed[field].size == 0


def test_postprocessing_pairs_social_subjects():
    """The subject above the social threshold gets the group label and points at its partner."""
    class_logits = torch.tensor([[[0.05, 0.05, 0.9], [0.9, 0.05, 0.05]]])
    social_logits = torch.tensor([[[0.1, 0.9], [0.9, 0.1]]])
    edge_probs = torch.tensor([[[0.0, 0.9], [0.9, 0.0]]])
    data_sample = data_sample_of([10, 20])

    out = postprocess_fpv_action_recognition(
        gmart_predictions(class_logits, social_logits, edge_probs),
        data_sample,
        ACTIONS_MAP,
        group_actions_map=GROUP_ACTIONS_MAP,
        null_action="Other",
    )["pred_track_instances"]

    assert out["actions"].tolist() == ["Interacting", "Other"]
    assert out["target_ids"].tolist() == ["20", "-1"]


@pytest.mark.timeout(10 * 60)
@pytest.mark.parametrize(
    "checkpoints",
    [
        (
            os.path.join(ROOT, "configs/mart.pth"),
            os.path.join(ROOT, "configs/mart_DEPLOYED.pth"),
        )
    ],
)
def test_inference(checkpoints, config):
    config = Config.fromfile(config)
    analyzer = config["analyzer"]

    for checkpoint in checkpoints:
        analyzer["runtime"]["model"]["mart_checkpoint"] = checkpoint
        for i, pipelined in enumerate([True, False]):
            video = VideoReader(os.path.join(ROOT, "../assets/20mice_sanity_check.avi"))
            config["outputs"] = [
                dict(
                    type="CsvActions",
                    path=os.path.join(ROOT, f"work_dir/actions{i}.csv"),
                    instance_data="pred_track_instances",
                    metainfo=config["metainfo"],
                    precision=64,
                )
            ]
            if pipelined:
                mp.set_start_method("spawn", force=True)
                tracker = PipelinedTracker(
                    detector=config.get("detector"),
                    assigner=config.get("assigner"),
                    validator=config.get("validator"),
                    analyzer=config.get("analyzer"),
                    outputs=config.get("outputs"),
                    expected_resolution=(video.resolution[1], video.resolution[0], 3),
                    batch_size=config.get("batch_size"),
                    verbose=True,
                )
                tracker(video=video)
            else:
                tracker = Tracker(
                    detector=config.get("detector"),
                    assigner=config.get("assigner"),
                    validator=config.get("validator"),
                    analyzer=config.get("analyzer"),
                    outputs=config.get("outputs"),
                    batch_size=config.get("batch_size"),
                    verbose=True,
                )
                tracker(video=video)

        df0 = pd.read_csv(os.path.join(ROOT, "work_dir/actions0.csv"))
        assert not df0.empty
        df1 = pd.read_csv(os.path.join(ROOT, "work_dir/actions1.csv"))
        assert df0.equals(df1)


def _relationship_metric_inputs(n_subjects: int, partner: int, edge_prob: float):
    """One scene where subject 0 interacts with `partner` (both directions)."""
    from types import SimpleNamespace

    group_matrix = torch.full((n_subjects, n_subjects), -1, dtype=torch.long)
    group_matrix[0, partner] = 0
    group_matrix[partner, 0] = 0
    ds = SimpleNamespace(
        pred_track_instances=SimpleNamespace(valid_mask=torch.ones(n_subjects, dtype=torch.bool)),
        gt_instance_labels=SimpleNamespace(
            group_action_matrix=group_matrix,
            node_labels=torch.zeros(n_subjects, 1, dtype=torch.long),
        ),
    )
    edge_probs = torch.zeros(1, n_subjects, n_subjects)
    edge_probs[0, 0, partner] = edge_prob
    edge_probs[0, partner, 0] = edge_prob
    class_logits = torch.zeros(1, n_subjects, 5)
    class_logits[..., 0] = 1.0
    preds = GMARTPredictions(class_logits, torch.zeros(1, n_subjects, 1), edge_probs, None)
    return {"data_samples": [ds]}, preds


@pytest.mark.parametrize("partner", [1, 5])
def test_relationship_f1_scores_directed_pairs(partner, tmp_path):
    """Relationship F1 is computed over directed pairs, so a partner at any index is scored."""
    from precision_track.evaluation.metrics.classification import GroupActionRecognitionMetrics

    metric = GroupActionRecognitionMetrics(
        metainfo="configs/metadata/mice.py",
        confusion_matrix_save_dir=str(tmp_path),
        metric_save_dir=str(tmp_path),
    )
    data_batch, preds = _relationship_metric_inputs(n_subjects=6, partner=partner, edge_prob=0.9)
    metric.process(data_batch, preds)
    metrics = metric.compute_metrics(metric.results)
    assert metrics["Relationship F1"] == pytest.approx(1.0)

    metric.results.clear()
    data_batch, preds = _relationship_metric_inputs(n_subjects=6, partner=partner, edge_prob=0.1)
    metric.process(data_batch, preds)
    metrics = metric.compute_metrics(metric.results)
    assert metrics["Relationship Recall"] == pytest.approx(0.0)


def test_relationship_baseline_ignores_occluded_pairs():
    """Gated (occluded) keypoint priors are 0 and must not be picked as the closest partner."""
    from precision_track.models.group_mart import RelationshipDetectionPoseBaselineModel

    # 3 subjects, 2 keypoint pairs. Subject 0 -> 1: occluded (0, 0). Subject 0 -> 2: visible (0.8, 0.3).
    kp = torch.zeros(1, 3, 3, 2)
    kp[0, 0, 2] = torch.tensor([0.8, 0.3])
    kp[0, 1, 2] = torch.tensor([0.0, 0.0])
    dist = torch.tensor([[[0.0, 0.5, 0.4], [0.5, 0.0, 0.9], [0.4, 0.9, 0.0]]])

    pair = RelationshipDetectionPoseBaselineModel.pair_distances(kp, dist)
    assert pair[0, 0].argmin().item() == 2
    assert pair[0, 0, 2].item() == pytest.approx(0.3)
    # Subject 1 has no visible keypoint pair with anyone: falls back to the ungated distance prior.
    assert pair[0, 1].argmin().item() == 0
    assert torch.isinf(pair[0].diagonal()).all()

    # Without a distance prior, fully occluded pairs stay missing (inf) instead of looking closest.
    pair = RelationshipDetectionPoseBaselineModel.pair_distances(kp)
    assert torch.isinf(pair[0, 0, 1])
