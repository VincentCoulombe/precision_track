import argparse
import os
import os.path as osp
from typing import Dict, List, Optional, Sequence, Tuple

import hf_backbones
import provenance
from slp_io import MODEL_GROUP_FILE, identity_coverage, load_labels, write_model_group

DEFAULT_MODELS_DIR = osp.join(osp.dirname(osp.abspath(__file__)), "models")

ARCHITECTURES: Dict[str, Tuple[str, ...]] = {
    "bottomup": ("bottomup",),
    "single_instance": ("single_instance",),
    "top-down": ("centroid", "centered_instance"),
    "multi_class_bottomup": ("multi_class_bottomup",),
    "multi_class_topdown": ("centroid", "multi_class_topdown"),
}

IDENTITY_HEADS = ("multi_class_bottomup", "multi_class_topdown")

CROPPING_HEADS = ("centered_instance", "multi_class_topdown")

SECONDARY_MAP_PART = {"bottomup": "pafs", "multi_class_bottomup": "class_maps"}

MIN_IDENTITY_FRAMES = 200

IMAGENET_WEIGHTS = {
    ("convnext", "tiny"): "ConvNeXt_Tiny_Weights",
    ("convnext", "small"): "ConvNeXt_Small_Weights",
    ("convnext", "base"): "ConvNeXt_Base_Weights",
    ("convnext", "large"): "ConvNeXt_Large_Weights",
    ("swint", "tiny"): "Swin_T_Weights",
    ("swint", "small"): "Swin_S_Weights",
    ("swint", "base"): "Swin_B_Weights",
}

MAX_HONEST_BATCH_SIZE = 8


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", default=None, help="Directory produced by coco2sleap.py, holding train.slp and val.slp.")
    parser.add_argument("--train-slp", default=None, help="Training .slp. Overrides --dataset-dir.")
    parser.add_argument("--val-slp", default=None, help="Validation .slp. Overrides --dataset-dir.")
    parser.add_argument("--head-config", choices=sorted(ARCHITECTURES), default="bottomup", help="Architecture to train. Defaults to bottomup.")
    parser.add_argument(
        "--backbone",
        default="unet_medium_rf",
        help="Backbone passed to sleap_nn.train, e.g. unet, unet_medium_rf, unet_large_rf, convnext, swint. "
        "Defaults to unet_medium_rf.",
    )
    encoders = parser.add_argument_group("encoder initialisation")
    encoders.add_argument(
        "--encoder-weights",
        choices=["none", "imagenet"],
        default="none",
        help="Initialise a convnext/swint encoder from torchvision's ImageNet weights. Defaults to none (sleap_nn's default: "
        "random init). UNet has no pretrained weights; the 'pretrained' family is controlled by --pretrained-*.",
    )
    encoders.add_argument(
        "--pretrained-model",
        default=None,
        help="Model id for --backbone pretrained: a HuggingFace AutoBackbone id (e.g. facebook/convnextv2-nano-22k-224) or "
        f"'{hf_backbones.PREFIX}<timm name>' for timm encoders (e.g. {hf_backbones.PREFIX}efficientnet_b0.ra_in1k).",
    )
    encoders.add_argument("--pretrained-revision", default=None, help="HuggingFace revision (commit sha) to pin for --backbone pretrained.")
    encoders.add_argument("--pretrained-random-init", action="store_true", help="Build the 'pretrained' encoder without loading its weights.")
    encoders.add_argument("--pretrained-freeze", action="store_true", help="Freeze the 'pretrained' encoder; only the decoder and heads train.")
    encoders.add_argument(
        "--init-backbone",
        default=None,
        help="Transfer learning: a trained model's best.ckpt whose backbone (encoder + decoder) weights initialise this model; "
        "the head layers start from scratch (sleap_nn's pretrained_backbone_weights). Requires the same backbone settings.",
    )
    parser.add_argument("--max-epochs", type=int, default=200, help="Training epochs. Defaults to 200.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help=f"Training batch size. Defaults to 8; above {MAX_HONEST_BATCH_SIZE} an epoch may stop being one full pass (see --help notes).",
    )
    parser.add_argument("--lr", type=float, default=1e-3, help="Base learning rate. Defaults to sleap_nn's 1e-3.")
    parser.add_argument("--optimizer", default="Adam", help="Optimizer name. Defaults to Adam.")
    parser.add_argument("--scale", type=float, default=1.0, help="Resize factor applied to the images. Defaults to 1.0.")
    parser.add_argument("--crop-size", type=int, default=None, help="Instance crop size for the cropping heads. Defaults to sleap_nn's estimate.")
    parser.add_argument("--num-workers", type=int, default=8, help="Dataloader workers. Defaults to 8.")

    strides = parser.add_argument_group("output strides (the dominant cost of training)")
    strides.add_argument(
        "--confmap-stride",
        type=int,
        default=2,
        help="Confidence-map output stride. sleap_nn's string shorthand implies 1, i.e. full-resolution maps "
        "generated on CPU for every sample, which makes training ~30x slower than it needs to be. Defaults to 2.",
    )
    strides.add_argument(
        "--paf-stride",
        type=int,
        default=4,
        help="Part-affinity-field (or class-map) output stride, for the heads that emit one. Defaults to 4.",
    )
    strides.add_argument(
        "--backbone-output-stride",
        type=int,
        default=None,
        help="Backbone output stride. Defaults to --confmap-stride, since the finest head cannot be finer than the features it reads.",
    )
    strides.add_argument("--sigma", type=float, default=None, help="Confidence-map sigma. Defaults to sleap_nn's value (5.0).")
    strides.add_argument(
        "--paf-sigma",
        type=float,
        default=None,
        help="Part-affinity-field sigma, i.e. how wide the limb lines are. Defaults to sleap_nn's value (15.0). "
        "On small animals the default leaves PAF targets so sparse (~0.2%% of cells) that the head cannot learn.",
    )
    strides.add_argument("--confmap-loss-weight", type=float, default=None, help="Weight on the confidence-map loss. Defaults to 1.0.")
    strides.add_argument(
        "--paf-loss-weight",
        type=float,
        default=None,
        help="Weight on the PAF (or class-map) loss. Defaults to 1.0, which on sparse targets lets the head settle at "
        "predicting zeros everywhere -- a near-optimal solution that makes bottom-up grouping impossible.",
    )

    pipeline = parser.add_argument_group("data pipeline")
    pipeline.add_argument(
        "--data-pipeline-fw",
        choices=["torch_dataset", "torch_dataset_cache_img_memory", "torch_dataset_cache_img_disk"],
        default="torch_dataset_cache_img_memory",
        help="Image caching strategy. Defaults to caching decoded images in RAM.",
    )
    pipeline.add_argument("--cache-img-path", default=None, help="Where torch_dataset_cache_img_disk writes its cache. Defaults to the run directory.")
    parser.add_argument("--models-dir", default=DEFAULT_MODELS_DIR, help=f"Where run directories are created. Defaults to {DEFAULT_MODELS_DIR}.")
    parser.add_argument("--run-name", default=None, help="Run directory name. Defaults to <head-config>.")
    parser.add_argument("--device", default=None, help="Accelerator: cuda, cpu, mps, or auto. Defaults to sleap_nn's auto-detection.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed. Defaults to 42.")
    parser.add_argument("--identity-slp-suffix", default="_id", help="Suffix of the identity-only .slp files coco2sleap.py --require-identity writes.")
    parser.add_argument(
        "--allow-thin-identity",
        action="store_true",
        help="Train a multi_class_* head even though too few frames carry a full set of identities. The model will be near-useless; "
        "this exists so the refusal can be overridden deliberately.",
    )
    parser.add_argument("--no-augmentation", action="store_true", help="Disable training-time augmentation.")
    parser.add_argument("--skip-evaluation", action="store_true", help="Do not evaluate on the validation split after training.")
    return parser.parse_args()


def resolve_labels(args) -> Tuple[str, str]:
    if args.train_slp and args.val_slp:
        return osp.abspath(osp.expanduser(args.train_slp)), osp.abspath(osp.expanduser(args.val_slp))
    if not args.dataset_dir:
        raise SystemExit("Pass --dataset-dir, or both --train-slp and --val-slp.")

    dataset_dir = osp.abspath(osp.expanduser(args.dataset_dir))
    needs_identity = any(head in IDENTITY_HEADS for head in ARCHITECTURES[args.head_config])
    suffix = args.identity_slp_suffix if needs_identity else ""

    train = osp.join(dataset_dir, f"train{suffix}.slp")
    val = osp.join(dataset_dir, f"val{suffix}.slp")
    if needs_identity and not (osp.isfile(train) and osp.isfile(val)):
        print(f"No train{suffix}.slp/val{suffix}.slp in {dataset_dir}; falling back to the full split. Re-run coco2sleap.py --require-identity to build them.")
        train, val = osp.join(dataset_dir, "train.slp"), osp.join(dataset_dir, "val.slp")

    for path in (train, val):
        if not osp.isfile(path):
            raise SystemExit(f"No {path}. Run coco2sleap.py first.")
    return train, val


def check_identity_support(head_configs: Sequence[str], train_slp: str, val_slp: str, allow_thin: bool) -> None:
    if not any(head in IDENTITY_HEADS for head in head_configs):
        return

    report = {}
    for split, path in (("train", train_slp), ("val", val_slp)):
        coverage = identity_coverage(load_labels(path))
        report[split] = coverage
        print(
            f"  {split}: {coverage['n_frames_all_tracked']}/{coverage['n_frames']} frame(s) fully identified, "
            f"{coverage['n_tracked_instances']}/{coverage['n_instances']} instance(s), {coverage['n_tracks']} track(s)"
        )

    usable = min(coverage["n_frames_all_tracked"] for coverage in report.values())
    if usable == 0:
        raise SystemExit(
            "No frame has every instance identified, so a multi_class_* head has nothing to learn from. "
            "Re-run coco2sleap.py --require-identity, or annotate identities, then retry."
        )
    if usable < MIN_IDENTITY_FRAMES and not allow_thin:
        raise SystemExit(
            f"Only {usable} frame(s) have a complete set of identities, well under the {MIN_IDENTITY_FRAMES} this refuses below.\n"
            "Two problems, not one:\n"
            f"  1. {usable} frames is far too little to learn an identity classifier.\n"
            "  2. COCO identities are numbered per source clip, so 'object_id 1' in one clip and in another are\n"
            "     different animals. A single global identity head over several clips is therefore ill-posed.\n"
            "Unblock it by annotating identities across the dataset, or by converting one clip on its own so the\n"
            "identity space is consistent. To train anyway (the model will be near-useless), pass --allow-thin-identity."
        )
    if usable < MIN_IDENTITY_FRAMES:
        print(f"--allow-thin-identity: training on {usable} fully-identified frame(s) anyway. Do not read anything into the result.")


def build_head_configs(head_config: str, args) -> Dict:
    confmaps: Dict = {"output_stride": args.confmap_stride}
    if args.sigma is not None:
        confmaps["sigma"] = args.sigma
    if args.confmap_loss_weight is not None:
        confmaps["loss_weight"] = args.confmap_loss_weight
    parts: Dict = {"confmaps": confmaps}

    secondary = SECONDARY_MAP_PART.get(head_config)
    if secondary:
        secondary_cfg: Dict = {"output_stride": args.paf_stride}
        if args.paf_sigma is not None:
            secondary_cfg["sigma"] = args.paf_sigma
        if args.paf_loss_weight is not None:
            secondary_cfg["loss_weight"] = args.paf_loss_weight
        parts[secondary] = secondary_cfg
    return {head_config: parts}


def build_backbone_config(backbone: str, output_stride: int, args=None) -> Dict:
    import attrs
    from sleap_nn.config.get_config import get_backbone_config

    resolved = get_backbone_config(backbone)
    for family in ("unet", "convnext", "swint", "pretrained"):
        sub = getattr(resolved, family, None)
        if sub is None:
            continue
        params = attrs.asdict(sub)
        if "output_stride" in params:
            params["output_stride"] = output_stride
        if args is None:
            return {family: params}

        if family in ("convnext", "swint") and args.encoder_weights == "imagenet":
            key = (family, params.get("model_type"))
            if key not in IMAGENET_WEIGHTS:
                raise SystemExit(f"No ImageNet weights known for {family} '{params.get('model_type')}'.")
            params["pre_trained_weights"] = IMAGENET_WEIGHTS[key]
        elif family == "unet" and args.encoder_weights == "imagenet":
            raise SystemExit("UNet has no pretrained weights; drop --encoder-weights imagenet.")

        if family == "pretrained":
            if not args.pretrained_model:
                raise SystemExit("--backbone pretrained needs --pretrained-model.")
            params["model_name"] = args.pretrained_model
            params["revision"] = args.pretrained_revision
            params["weights"] = not args.pretrained_random_init
            params["freeze"] = args.pretrained_freeze
        elif args.pretrained_model:
            raise SystemExit(f"--pretrained-model only applies to --backbone pretrained, not {backbone}.")
        return {family: params}
    raise SystemExit(f"Could not resolve the backbone '{backbone}' into a family config.")


def check_batch_size(batch_size: int, n_train_frames: int) -> None:
    steps = n_train_frames // max(batch_size, 1)
    if steps < 200:
        print(
            f"Warning: batch size {batch_size} gives {steps} steps/epoch over {n_train_frames} frames, below "
            f"sleap_nn's min_train_steps_per_epoch of 200. It will pad the epoch by oversampling, so --max-epochs "
            f"no longer counts full passes. Use --batch-size {MAX_HONEST_BATCH_SIZE} or lower for a like-for-like "
            "epoch count."
        )


def train_one(head_config: str, run_name: str, train_slp: str, val_slp: str, args) -> str:
    from sleap_nn.train import train as sleap_nn_train

    hf_backbones.install()
    models_dir = osp.abspath(osp.expanduser(args.models_dir))
    os.makedirs(models_dir, exist_ok=True)

    backbone_stride = args.backbone_output_stride or args.confmap_stride
    head_cfg = build_head_configs(head_config, args)
    backbone_cfg = build_backbone_config(args.backbone, backbone_stride, args)
    kwargs = dict(
        train_labels_path=[train_slp],
        val_labels_path=[val_slp],
        head_configs=head_cfg,
        backbone_config=backbone_cfg,
        max_epochs=args.max_epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        learning_rate=args.lr,
        optimizer=args.optimizer,
        scale=args.scale,
        seed=args.seed,
        data_pipeline_fw=args.data_pipeline_fw,
        save_ckpt=True,
        ckpt_dir=models_dir,
        run_name=run_name,
        use_augmentations_train=not args.no_augmentation,
    )
    if args.init_backbone:
        kwargs["pretrained_backbone_weights"] = osp.abspath(osp.expanduser(args.init_backbone))
    if args.cache_img_path:
        kwargs["cache_img_path"] = osp.abspath(osp.expanduser(args.cache_img_path))
    if args.crop_size is not None and head_config in CROPPING_HEADS:
        kwargs["crop_size"] = args.crop_size
    if args.device:
        kwargs["trainer_accelerator"] = args.device
    if not args.skip_evaluation:
        kwargs["test_file_path"] = val_slp

    print(f"\n=== Training '{head_config}' -> {osp.join(models_dir, run_name)} ===")
    with provenance.stage_timer() as timer:
        sleap_nn_train(**kwargs)

    model_dir = osp.join(models_dir, run_name)
    if not osp.isdir(model_dir):
        raise SystemExit(f"Training finished but {model_dir} does not exist; sleap_nn may have chosen another run name.")
    provenance.record_stage(
        model_dir,
        "train",
        params=dict(cli=vars(args), head_config=head_config, sleap_nn_train_kwargs=kwargs),
        inputs=[train_slp, val_slp],
        outputs=[osp.join(model_dir, name) for name in ("best.ckpt", "training_config.yaml", "initial_config.yaml")],
        wall_time_s=timer["seconds"],
    )
    return model_dir


def report_artifacts(model_dirs: Sequence[str]) -> List[str]:
    incomplete = []
    for model_dir in model_dirs:
        missing = [name for name in ("best.ckpt", "training_config.yaml") if not osp.isfile(osp.join(model_dir, name))]
        if missing:
            incomplete.append(f"{model_dir} (missing {', '.join(missing)})")
    return incomplete


def main(args):
    head_configs = ARCHITECTURES[args.head_config]
    train_slp, val_slp = resolve_labels(args)
    base_run_name = args.run_name or args.head_config

    print(f"Architecture '{args.head_config}': {len(head_configs)} model(s) -> {list(head_configs)}")
    print(f"  train: {train_slp}\n  val:   {val_slp}")
    print(
        f"  backbone {args.backbone} @ stride {args.backbone_output_stride or args.confmap_stride}, "
        f"confmaps @ stride {args.confmap_stride}, secondary maps @ stride {args.paf_stride}"
    )
    print(f"  batch {args.batch_size}, {args.num_workers} workers, {args.data_pipeline_fw}")
    check_batch_size(args.batch_size, len(load_labels(train_slp).labeled_frames))
    check_identity_support(head_configs, train_slp, val_slp, args.allow_thin_identity)

    model_dirs = []
    for head_config in head_configs:
        run_name = base_run_name if len(head_configs) == 1 else f"{base_run_name}_{head_config}"
        model_dirs.append(train_one(head_config, run_name, train_slp, val_slp, args))

    incomplete = report_artifacts(model_dirs)
    if incomplete:
        print("\nWarning: these run directories lack the files inference needs:")
        for entry in incomplete:
            print(f"  {entry}")

    if len(model_dirs) == 1:
        model_spec: Optional[str] = model_dirs[0]
    else:
        group_dir = osp.join(osp.abspath(osp.expanduser(args.models_dir)), base_run_name)
        os.makedirs(group_dir, exist_ok=True)
        model_spec = write_model_group(model_dirs, osp.join(group_dir, MODEL_GROUP_FILE))
        print(f"\nWrote {model_spec} recording the inference order: {[osp.basename(d) for d in model_dirs]}")

    print(f"\nDone. Track a video with:\n  python track.py <video>.mp4 --model {model_spec} --max-instances 5")


if __name__ == "__main__":
    main(parse_args())
