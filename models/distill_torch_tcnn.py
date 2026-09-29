import json
import torch

from models.encoding import OneHotEncoding

try:
    import tinycudann as tcnn
except Exception as exc:
    tcnn = None
    _TCNN_IMPORT_ERROR = exc
else:
    _TCNN_IMPORT_ERROR = None


class TorchDistillTCNN(torch.nn.Module):
    """
    Minimal wrapper around tcnn.NetworkWithInputEncoding for (pos,dir,normal) input.
    Expects a config dict compatible with NetworkWithInputEncoding.
    """

    def __init__(self, *, tcnn_config: dict, input_dim: int = 9, output_dim: int = 3):
        super().__init__()
        if tcnn is None:
            raise RuntimeError("tinycudann is required but is not installed.") from _TCNN_IMPORT_ERROR
        if not isinstance(tcnn_config, dict):
            raise TypeError("tcnn_config must be a dict")

        if "encoding_config" in tcnn_config:
            encoding_cfg = tcnn_config["encoding_config"]
        elif "encoding" in tcnn_config:
            encoding_cfg = tcnn_config["encoding"]
        else:
            raise KeyError("tcnn_config must contain 'encoding_config' (or 'encoding')")

        if "network_config" in tcnn_config:
            network_cfg = tcnn_config["network_config"]
        elif "network" in tcnn_config:
            network_cfg = tcnn_config["network"]
        else:
            raise KeyError("tcnn_config must contain 'network_config' (or 'network')")

        self.net = tcnn.NetworkWithInputEncoding(
            int(input_dim),
            int(output_dim),
            encoding_config=encoding_cfg,
            network_config=network_cfg,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TorchDistillTCNNChannelOneHot(torch.nn.Module):
    """
    TCNN wrapper that accepts base features plus a scalar channel id and applies
    OneHotEncoding(1, num_classes) internally before NetworkWithInputEncoding.
    """

    def __init__(
        self,
        *,
        tcnn_config: dict,
        base_input_dim: int,
        num_classes: int = 3,
        output_dim: int = 1,
    ):
        super().__init__()
        if tcnn is None:
            raise RuntimeError("tinycudann is required but is not installed.") from _TCNN_IMPORT_ERROR
        if not isinstance(tcnn_config, dict):
            raise TypeError("tcnn_config must be a dict")
        if int(base_input_dim) <= 0:
            raise ValueError(f"base_input_dim must be positive, got {base_input_dim}")
        if int(num_classes) <= 1:
            raise ValueError(f"num_classes must be > 1, got {num_classes}")

        if "encoding_config" in tcnn_config:
            encoding_cfg = tcnn_config["encoding_config"]
        elif "encoding" in tcnn_config:
            encoding_cfg = tcnn_config["encoding"]
        else:
            raise KeyError("tcnn_config must contain 'encoding_config' (or 'encoding')")

        if "network_config" in tcnn_config:
            network_cfg = tcnn_config["network_config"]
        elif "network" in tcnn_config:
            network_cfg = tcnn_config["network"]
        else:
            raise KeyError("tcnn_config must contain 'network_config' (or 'network')")

        self.base_input_dim = int(base_input_dim)
        self.num_classes = int(num_classes)
        self.expected_input_dim = self.base_input_dim + 1
        self.channel_onehot = OneHotEncoding(1, num_classes=self.num_classes)

        self.net = tcnn.NetworkWithInputEncoding(
            int(self.base_input_dim + self.num_classes),
            int(output_dim),
            encoding_config=encoding_cfg,
            network_config=network_cfg,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or int(x.shape[-1]) != self.expected_input_dim:
            raise ValueError(
                f"Expected input with shape (N, {self.expected_input_dim}), got {tuple(x.shape)}"
            )
        base = x[:, : self.base_input_dim]
        ch_scalar = x[:, self.base_input_dim : self.base_input_dim + 1]
        ch_onehot = self.channel_onehot(ch_scalar)
        net_input = torch.cat([base, ch_onehot], dim=-1)
        return self.net(net_input)


def load_tcnn_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _infer_input_dim_from_encoding_cfg(encoding_cfg: dict) -> int | None:
    if not isinstance(encoding_cfg, dict):
        return None
    if "n_dims_to_encode" in encoding_cfg:
        try:
            return int(encoding_cfg["n_dims_to_encode"])
        except Exception:
            return None

    if str(encoding_cfg.get("otype", "")).lower() != "composite":
        return None

    nested = encoding_cfg.get("nested")
    if not isinstance(nested, list) or len(nested) == 0:
        return None

    total = 0
    for child in nested:
        child_dim = _infer_input_dim_from_encoding_cfg(child)
        if child_dim is None:
            return None
        total += int(child_dim)
    return int(total) if total > 0 else None


def infer_tcnn_input_dim(tcnn_cfg: dict) -> int | None:
    if not isinstance(tcnn_cfg, dict):
        return None
    for key in ("input_dim", "n_input_dims"):
        if key in tcnn_cfg:
            try:
                return int(tcnn_cfg[key])
            except Exception:
                pass
    encoding_cfg = tcnn_cfg.get("encoding_config", tcnn_cfg.get("encoding"))
    return _infer_input_dim_from_encoding_cfg(encoding_cfg)
