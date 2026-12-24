import argparse
import glob
import json
import os
import os.path as osp
import shutil
from typing import Dict, List, Optional, Tuple

import pandas as pd
import provenance
from dlc_io import read_project_config


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", required=True, help="Path to the DLC project's config.yaml")
    parser.add_argument("--net-type", default="resnet_50", help="Backbone passed to create_training_dataset. Defaults to resnet_50.")
    parser.add_argument("--shuffle", type=int, default=1, help="Shuffle index. Defaults to 1.")
    parser.add_argument("--epochs", type=int, default=None, help="Pose-model training epochs. Defaults to the model recipe's value.")
    parser.add_argument("--batch-size", type=int, default=None, help="Pose-model batch size. Defaults to the model recipe's value.")
    parser.add_argument("--save-epochs", type=int, default=25, help="Snapshot interval, in epochs. Defaults to 25.")
    detector = parser.add_argument_group("top-down detector")
    detector.add_argument(
        "--detector-type",
        default=None,
        help="Detector for top-down models, e.g. fasterrcnn_resnet50_fpn_v2, fasterrcnn_mobilenet_v3_large_fpn, ssdlite. "
        "Defaults to DLC's choice (ssdlite).",
    )
    detector.add_argument("--detector-epochs", type=int, default=None, help="Detector training epochs. Defaults to the detector recipe's value (250).")
    detector.add_argument("--detector-batch-size", type=int, default=None, help="Detector batch size. Defaults to the detector recipe's value (1).")
    detector.add_argument(
        "--detector-snapshot",
        default=None,
        help="A trained snapshot-detector-*.pt to reuse. It is copied into this shuffle's train folder and the detector is not "
        "retrained (detector epochs forced to 0).",
    )
    detector.add_argument("--pose-epochs-zero", action="store_true", help="Train only the detector (pose epochs forced to 0).")
    parser.add_argument(
        "--ctd-conditions",
        default=None,
        metavar="SHUFFLE[:SNAPSHOT]",
        help="Conditional top-down (BUCTD, ctd_*) models: the bottom-up shuffle whose poses condition the model at inference, "
        "optionally with a snapshot name, e.g. 2:snapshot-best-175.pt. Training conditions on perturbed ground truth.",
    )
    detector.add_argument(
        "--detector-box-score-thresh",
        type=float,
        default=0.01,
        help="Detector proposal score threshold written to the config. DLC 3.0.1's config dataclass defaults it to None, which "
        "overrides the detector classes' own default (0.01) and crashes torchvision at the first inference; 0.01 restores it.",
    )
    parser.add_argument("--device", default=None, help="Torch device, e.g. cuda:0 or cpu. Defaults to DLC's auto-detection.")
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Override the optimizer's base learning rate. DLC's maDLC default (5e-4) can diverge on larger datasets.",
    )
    parser.add_argument(
        "--lr-milestones",
        type=int,
        nargs="*",
        default=None,
        metavar="EPOCH",
        help="Epochs at which the learning rate steps down, e.g. --lr-milestones 60 120.",
    )
    parser.add_argument(
        "--lr-decay",
        type=float,
        nargs="*",
        default=None,
        metavar="LR",
        help="Learning rate to use after each milestone, e.g. --lr-decay 2e-5 2e-6.",
    )
    parser.add_argument(
        "--init-backbone",
        default=None,
        metavar="SNAPSHOT",
        help="Transfer learning: a trained pose snapshot (.pt) whose backbone (and neck) weights initialise this model; the heads "
        "start from scratch (DLC's train_settings.weight_init with with_decoder=False). Requires the same net type.",
    )
    parser.add_argument("--random-split", action="store_true", help="Ignore the recorded COCO split and let DLC sample its own train/test split.")
    parser.add_argument("--skip-training-dataset", action="store_true", help="Reuse the existing training dataset for this shuffle.")
    parser.add_argument("--skip-evaluation", action="store_true", help="Do not run evaluate_network after training.")
    return parser.parse_args()


def coco_split_indices(config_path: str, scorer: str) -> Optional[Tuple[List[int], List[int]]]:
    project_dir = osp.dirname(osp.abspath(config_path))
    split_path = osp.join(project_dir, "training-datasets", "coco_split.json")
    if not osp.isfile(split_path):
        print(f"No {split_path}; falling back to DLC's own random train/test split.")
        return None

    with open(split_path, "r") as f:
        recorded = json.load(f)

    folder = recorded["folder"]
    collected = pd.read_hdf(osp.join(project_dir, "labeled-data", folder, f"CollectedData_{scorer}.h5"))
    row_of = {index[-1]: position for position, index in enumerate(collected.index)}

    train = [row_of[name] for name in recorded["splits"].get("train", []) if name in row_of]
    test = [row_of[name] for name in recorded["splits"].get("val", []) if name in row_of]
    if not train or not test:
        print("The recorded COCO split does not cover both train and val; falling back to DLC's own split.")
        return None

    print(f"Reusing the COCO split: {len(train)} training and {len(test)} test frames.")
    return sorted(train), sorted(test)


def record_training_fraction(config_path: str, n_train: int, n_test: int) -> float:
    from deeplabcut.utils import auxiliaryfunctions

    fraction = round(n_train / (n_train + n_test), 2)
    config = auxiliaryfunctions.read_config(config_path)
    fractions = list(config.get("TrainingFraction") or [])
    if not fractions or fractions[0] != fraction:
        config["TrainingFraction"] = [fraction] + [f for f in fractions if f != fraction]
        auxiliaryfunctions.write_config(config_path, config)
        print(f"Set TrainingFraction to {config['TrainingFraction']} to match the recorded split.")
    return fraction


def learning_rate_updates(args) -> Dict:
    updates = {}
    if args.lr is not None:
        updates["runner.optimizer.params.lr"] = args.lr
    if args.lr_milestones is not None:
        updates["runner.scheduler.params.milestones"] = list(args.lr_milestones)
    if args.lr_decay is not None:
        updates["runner.scheduler.params.lr_list"] = [[lr] for lr in args.lr_decay]
    if args.lr_milestones is not None and args.lr_decay is not None and len(args.lr_milestones) != len(args.lr_decay):
        raise SystemExit(f"--lr-milestones ({len(args.lr_milestones)} values) and --lr-decay ({len(args.lr_decay)} values) must have the same length.")
    return updates


def build_training_dataset(deeplabcut, config_path: str, args, split) -> None:
    kwargs = dict(num_shuffles=1, Shuffles=[args.shuffle], net_type=args.net_type, userfeedback=False)
    if args.detector_type:
        kwargs["detector_type"] = args.detector_type
    if args.ctd_conditions:
        shuffle, _, snapshot = str(args.ctd_conditions).partition(":")
        kwargs["ctd_conditions"] = (int(shuffle), snapshot) if snapshot else int(shuffle)
    if split is not None:
        train_indices, test_indices = split
        kwargs.update(trainIndices=[train_indices], testIndices=[test_indices])
        record_training_fraction(config_path, len(train_indices), len(test_indices))

    try:
        from deeplabcut.core.engine import Engine

        kwargs["engine"] = Engine.PYTORCH
    except ImportError:
        print("This DeepLabCut version has no PyTorch engine; using its default backend.")

    if hasattr(deeplabcut, "create_training_dataset"):
        deeplabcut.create_training_dataset(config_path, **kwargs)
    else:
        kwargs.pop("engine", None)
        deeplabcut.create_multianimaltraining_dataset(config_path, **kwargs)


def model_train_folder(config_path: str, shuffle: int) -> str:
    from deeplabcut.core.engine import Engine
    from deeplabcut.utils import auxiliaryfunctions

    cfg = auxiliaryfunctions.read_config(config_path)
    folder = auxiliaryfunctions.get_model_folder(cfg["TrainingFraction"][0], shuffle, cfg, engine=Engine.PYTORCH)
    return osp.join(cfg["project_path"], str(folder), "train")


def restore_recipe_crop(train_folder: str, net_type: str) -> Optional[Dict]:
    import yaml
    from deeplabcut.pose_estimation_pytorch.config.utils import get_config_folder_path

    recipes = glob.glob(osp.join(str(get_config_folder_path()), "*", f"{net_type}.yaml"))
    if not recipes:
        return None
    with open(recipes[0]) as handle:
        recipe = yaml.safe_load(handle) or {}
    config_path = osp.join(train_folder, "pytorch_config.yaml")
    with open(config_path) as handle:
        config = yaml.safe_load(handle)
    changed = {}
    for split in ("train", "inference"):
        wanted = ((recipe.get("data") or {}).get(split) or {}).get("top_down_crop")
        current = config.get("data", {}).get(split, {}).get("top_down_crop")
        if wanted and current != wanted:
            config["data"][split]["top_down_crop"] = wanted
            changed[split] = dict(was=current, now=wanted)
    if changed:
        with open(config_path, "w") as handle:
            yaml.safe_dump(config, handle, sort_keys=False)
        print(f"Restored {net_type}'s own top-down crop in {config_path}: {changed}")
    return changed or None


def install_detector_snapshot(snapshot: str, train_folder: str) -> str:
    snapshot = osp.abspath(osp.expanduser(snapshot))
    if not osp.isfile(snapshot) or not osp.basename(snapshot).startswith("snapshot-detector"):
        raise SystemExit(f"--detector-snapshot must be an existing snapshot-detector-*.pt, got {snapshot}")
    for stale in glob.glob(osp.join(train_folder, "snapshot-detector-*.pt")):
        if osp.abspath(stale) != snapshot:
            os.remove(stale)
    target = osp.join(train_folder, osp.basename(snapshot))
    if osp.abspath(target) != snapshot:
        shutil.copy2(snapshot, target)
    print(f"Reusing detector {snapshot} -> {target}")
    return target


def main(args):
    import deeplabcut

    config_path = osp.abspath(args.project)
    config = read_project_config(config_path)
    print(
        f"Project '{config.get('Task')}' by '{config.get('scorer')}': "
        f"{len(config.get('individuals', []))} individuals, "
        f"{len(config.get('multianimalbodyparts', []))} bodyparts."
    )

    if not args.skip_training_dataset:
        split = None if args.random_split else coco_split_indices(config_path, config["scorer"])
        build_training_dataset(deeplabcut, config_path, args, split)

    train_folder = model_train_folder(config_path, args.shuffle)
    train_kwargs = dict(shuffle=args.shuffle, save_epochs=args.save_epochs)
    for key, value in (
        ("epochs", 0 if args.pose_epochs_zero else args.epochs),
        ("batch_size", args.batch_size),
        ("detector_epochs", 0 if args.detector_snapshot else args.detector_epochs),
        ("detector_batch_size", args.detector_batch_size),
    ):
        if value is not None:
            train_kwargs[key] = value
    if args.detector_snapshot:
        install_detector_snapshot(args.detector_snapshot, train_folder)
    crop_fix = restore_recipe_crop(train_folder, args.net_type)
    if args.device:
        train_kwargs["device"] = args.device
    schedule = learning_rate_updates(args)
    if args.detector_type or args.detector_snapshot:
        schedule["detector.model.box_score_thresh"] = args.detector_box_score_thresh
    if args.init_backbone:
        init = osp.abspath(osp.expanduser(args.init_backbone))
        if not osp.isfile(init):
            raise SystemExit(f"--init-backbone: {init} does not exist")
        schedule["train_settings.weight_init"] = dict(snapshot_path=init, with_decoder=False)
    if schedule:
        train_kwargs["pytorch_cfg_updates"] = schedule
        print(f"Overriding the PyTorch training config with {schedule}")

    with provenance.stage_timer() as timer:
        deeplabcut.train_network(config_path, **train_kwargs)

    project_dir = osp.dirname(config_path)
    provenance.record_stage(
        train_folder,
        "train",
        params=dict(cli=vars(args), train_network_kwargs=train_kwargs, recipe_crop_restored=crop_fix),
        inputs=[
            config_path,
            osp.join(project_dir, "training-datasets", "coco_split.json"),
            *([osp.abspath(osp.expanduser(args.detector_snapshot))] if args.detector_snapshot else []),
        ],
        outputs=sorted(glob.glob(osp.join(train_folder, "snapshot-*best*.pt"))) + [osp.join(train_folder, "pytorch_config.yaml")],
        wall_time_s=timer["seconds"],
    )

    if not args.skip_evaluation and not args.pose_epochs_zero:
        deeplabcut.evaluate_network(config_path, Shuffles=[args.shuffle], plotting=False)

    print(f"\nDone. Track a video with:\n  python track.py <video> --project {config_path} --shuffle {args.shuffle}")


if __name__ == "__main__":
    main(parse_args())
