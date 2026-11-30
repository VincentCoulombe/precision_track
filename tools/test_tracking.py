import argparse
import os

from precision_track import Runner
from precision_track.utils import check_if_mot_dataset_is_ok, load_config, load_user_configs, load_validation_config


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--launcher", choices=["none", "pytorch", "slurm", "mpi"], default="none", help="job launcher")
    parser.add_argument("--local_rank", "--local-rank", type=int, default=0)
    parser.add_argument("--config", default="../configs/tasks/testing_tracking.py", help="tracking test config")
    parser.add_argument("--user-config", default="../configs/user_configs.yaml", help="user configs injected into the settings")
    args = parser.parse_args()
    if "LOCAL_RANK" not in os.environ:
        os.environ["LOCAL_RANK"] = str(args.local_rank)
    return args


def main(args):
    load_user_configs(args.user_config, args.config, tool="test_tracking")
    config = load_config(args.config)
    load_validation_config(config)
    config["test_cfg"]["validator"] = config.get("validator")
    mot_dataset_ok, feedback = check_if_mot_dataset_is_ok(config["mot_data_root"])
    assert mot_dataset_ok, f"Invalid MOT dataset at '{config['mot_data_root']}': {feedback}"
    runner = Runner(config, args.launcher, mode="test")
    runner()


if __name__ == "__main__":
    main(parse_args())
