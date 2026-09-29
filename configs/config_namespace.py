
import argparse
import copy
import os
import yaml
import importlib

class RequiredArgs:
    train = {
        'samples_dim',
        'condition_dim',
        'L',
        'n_layers',
        'h_dim',
        'activation',
        'num_bins',
        'theta_resolution',
        'phi_resolution',
        'bbox_multiplier',
        'mixed_precision',
        'gradient_accumulation_steps',
        'tensorboard',
        'experiments_dir',
        'log_file',
        'channel_conditioning',
        'data_mode',
        'num_workers',
        'num_chunks',
        'num_samples',
        'xml_file',
        'online_capacity',
        'use_gpu_for_online_datagen',
        'dataset_type',
        'sphere_center',
        'sphere_radius',
        'coords_pos',
        'coords_dir',
        'online_chunk_size',
        'dataloader_drop_last',
        'optimizer',
        'lr',
        'lr_scheduler',
        'n_epochs',
        'lr_min',
        'lr_factor',
        'lr_patience',
        'resume_from_ckpt',
        'load_only_model_weights',
        'loss_scale',
        'grad_clip_norm',
        'log_freq',
        'save_freq',
    }

    relative_path_args = {
        'exr_output_dir',
        'color_exr_output_dir',
        'save_path',
        'ckpt_path',
        # Training
        'resume_from_ckpt',
    }

class CfgNamespace:
    def __init__(self, cfg=None, cfg_path=""):
        self.original_config_dicts = []
        self.cfg_paths = []
        if cfg:
            self.add_config(cfg, cfg_path=cfg_path)

    def add_config(self, d: dict, cfg_path: str = "", suffix: str = ""):
        cfg_dir = os.path.dirname(cfg_path)
        for k, v in d.items():
            if isinstance(v, dict):
                # Set only nested variables, not the parent
                for nk, nv in v.items():
                    prefix = ""
                    if nk in RequiredArgs.relative_path_args:
                        prefix = cfg_dir + "/"
                        if isinstance(nv, str):
                            if os.path.isabs(nv):
                                prefix = ""
                            elif nk == "resume_from_ckpt":
                                nv_norm = nv.replace("\\", "/")
                                if nv_norm.startswith("experiments/"):
                                    prefix = ""
                    # If we need to prefix a relative path, only do so for string values.
                    if prefix and isinstance(nv, str):
                        val = prefix + nv
                    else:
                        val = nv
                    setattr(self, f"{nk}{suffix}", val)
            else:
                prefix = ""
                if k in RequiredArgs.relative_path_args:
                    prefix = cfg_dir + "/"
                    if isinstance(v, str):
                        if os.path.isabs(v):
                            prefix = ""
                        elif k == "resume_from_ckpt":
                            v_norm = v.replace("\\", "/")
                            if v_norm.startswith("experiments/"):
                                prefix = ""
                # Only prepend prefix to string path values; preserve original types for numbers/bools/etc.
                if prefix and isinstance(v, str):
                    val = prefix + v
                else:
                    val = v
                setattr(self, f"{k}{suffix}", val)

        self.original_config_dicts.append(d)
        self.cfg_paths.append(cfg_path)

    def __repr__(self):
        return f"CfgNamespace({self.__dict__})"

def load_yaml(path: str) -> dict:
    try:
        with open(path, 'r') as f:
            cfg = yaml.safe_load(f)
    except Exception as e:
        raise RuntimeError(f"Failed to load config file {path}: {e}") from e
    return cfg

def parse_yaml_args():
    parser = argparse.ArgumentParser(description="YAML config parser")
    parser.add_argument('--config', type=str, help='Path to YAML config file (if not provided, will use train_NF_online_config.yaml)')
    parser.add_argument('--set', action='append', default=[], help='Override config entries: --set key=value (can repeat)')

    cli, unknown = parser.parse_known_args()
    cfg = load_yaml(cli.config) if cli.config else {}
    cfg_effective = copy.deepcopy(cfg) if isinstance(cfg, dict) else {}

    args = CfgNamespace(cfg, cfg_path=cli.config)
    args.cfg_path = cli.config

    def _coerce_cli_value(raw: str):
        text = str(raw).strip()
        low = text.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        try:
            parsed = yaml.safe_load(text)
        except Exception:
            return text
        if isinstance(parsed, str):
            # yaml.safe_load may keep scientific notation (e.g. "2e-4") as str.
            try:
                if any(ch in text for ch in [".", "e", "E"]):
                    return float(text)
                return int(text)
            except Exception:
                return parsed
        return parsed

    def _apply_to_cfg(cfg_dict: dict, key: str, value):
        if not isinstance(cfg_dict, dict):
            return
        if "." in key:
            parts = [p for p in key.split(".") if p]
            if not parts:
                return
            node = cfg_dict
            for part in parts[:-1]:
                if part not in node or not isinstance(node[part], dict):
                    node[part] = {}
                node = node[part]
            node[parts[-1]] = value
            return
        if key in cfg_dict:
            cfg_dict[key] = value
            return
        matches = []
        for _, nested in cfg_dict.items():
            if isinstance(nested, dict) and key in nested:
                matches.append(nested)
        if matches:
            for nested in matches:
                nested[key] = value
            return
        cfg_dict[key] = value

    cli_overrides = []

    # Apply CLI overrides
    for override in cli.set:
        if '=' not in override:
            raise ValueError(f"Invalid override format (expected key=value): {override}")
        key, value = override.split('=', 1)
        value_casted = _coerce_cli_value(value)
        setattr(args, key, value_casted)
        _apply_to_cfg(cfg_effective, key, value_casted)
        cli_overrides.append((key, value_casted))

    # Support direct CLI overrides like: --optimizer adamw --lr 2e-4 --flag --no-flag --key=value
    idx = 0
    while idx < len(unknown):
        token = unknown[idx]
        if not token.startswith("--"):
            raise ValueError(f"Unexpected CLI token '{token}'. Use --key value or --key=value.")
        raw = token[2:]
        if raw.startswith("no-"):
            key = raw[3:].replace("-", "_")
            value_casted = False
            idx += 1
        elif "=" in raw:
            key, value = raw.split("=", 1)
            key = key.replace("-", "_")
            value_casted = _coerce_cli_value(value)
            idx += 1
        else:
            key = raw.replace("-", "_")
            if idx + 1 < len(unknown) and not unknown[idx + 1].startswith("--"):
                value_casted = _coerce_cli_value(unknown[idx + 1])
                idx += 2
            else:
                value_casted = True
                idx += 1
        setattr(args, key, value_casted)
        _apply_to_cfg(cfg_effective, key, value_casted)
        cli_overrides.append((key, value_casted))

    args._config_dict = cfg_effective
    args._cli_overrides = cli_overrides
    return args

def _instantiate_model_from_dict(model_cfg: dict, model_name: str = "model"):
    """Instantiate a model from a config dictionary.
    
    Args:
        model_cfg: Dictionary with model configuration including 'path' key
        model_name: Name identifier for the model (for error messages)
    
    Returns:
        Instantiated model object
    """
    model_path = model_cfg.get('path', "")
    if not model_path:
        raise ValueError(f"Model path not specified for model '{model_name}'")
    
    # split module and class
    parts = model_path.rsplit('.', 1)
    module_str, class_name = parts[0], parts[1]
    try:
        model_module = importlib.import_module(module_str)
        cls = getattr(model_module, class_name)
    except Exception as e:
        raise RuntimeError(f"Failed to import model class {class_name} from module {module_str} for model '{model_name}': {e}") from e

    # Instantiate the model class with the config
    model_instance = cls(**{k: v for k, v in model_cfg.items() if k != 'path'})
    return model_instance


def load_models_from_config(cfg_path: str) -> dict:
    """Load multiple models from config file.
    
    Supports two formats:
    1. Single model format (backward compatible):
       model:
         path: models.xxx.ModelClass
         ...
    
    2. Multi-model format:
       models:
         model_name_1:
           path: models.xxx.ModelClass1
           ...
         model_name_2:
           path: models.xxx.ModelClass2
           ...
    
    Args:
        cfg_path: Path to the YAML config file
    
    Returns:
        Dictionary mapping model names to (model_instance, model_config) tuples.
        For single model format, returns {'model': (instance, config)}.
    """
    cfg = load_yaml(cfg_path)
    
    models_dict = {}
    
    # Check for multi-model format first
    if 'models' in cfg and isinstance(cfg['models'], dict):
        for model_name, model_cfg in cfg['models'].items():
            if not isinstance(model_cfg, dict):
                raise ValueError(f"Model config for '{model_name}' must be a dictionary")
            model_instance = _instantiate_model_from_dict(model_cfg, model_name)
            models_dict[model_name] = (model_instance, model_cfg)
    # Fall back to single model format
    elif 'model' in cfg:
        model_cfg = cfg.get('model', {})
        model_instance = _instantiate_model_from_dict(model_cfg, 'model')
        models_dict['model'] = (model_instance, model_cfg)
    else:
        raise ValueError(f"Config file {cfg_path} must contain either 'model' or 'models' section")
    
    return models_dict


def is_multi_model_config(cfg_path: str) -> bool:
    """Check if a config file uses multi-model format.
    
    Args:
        cfg_path: Path to the YAML config file
    
    Returns:
        True if config uses 'models' key with multiple models, False otherwise
    """
    cfg = load_yaml(cfg_path)
    return 'models' in cfg and isinstance(cfg['models'], dict)
