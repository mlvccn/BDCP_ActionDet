import yaml
from yacs.config import CfgNode as CN

from .defaults import _C as cfg


def merge_cfg_from_file_compat(cfg_node, config_file):
    with open(config_file, "r", encoding="utf-8") as f:
        config_dict = yaml.safe_load(f) or {}

    solver_cfg = config_dict.get("SOLVER")
    if isinstance(solver_cfg, dict) and "CHECKPOINT_PERIOD" in solver_cfg:
        solver_cfg["CHECKPOINT_PERIOD"] = float(solver_cfg["CHECKPOINT_PERIOD"])

    cfg_node.merge_from_other_cfg(CN(config_dict))
