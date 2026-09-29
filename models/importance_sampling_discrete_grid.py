import re

import torch
import torch.nn as nn
import json

from models.encoding import (
    AlternatingDenseGridEncoding,
    DenseGridEncoding,
    EncodingConcat,
    FrequencyEncodingNERF,
    HashGridEncoding,
    IdentityEncoding,
    Learnable2DFeatureEncoding,
    OneHotEncoding,
    OneBlobEncodingTCNN,
    SphericalHarmonicsTCNN,
)
from models.distill_torch_tcnn import infer_tcnn_input_dim, load_tcnn_config

try:
    import tinycudann as tcnn
except Exception as exc:
    tcnn = None
    _TCNN_IMPORT_ERROR = exc
else:
    _TCNN_IMPORT_ERROR = None

LOG_MAP_MAX = 80.0


class ConditionalDiscreteGridMap(nn.Module):
    """Predicts a conditional log-domain grid map for directional importance sampling."""

    def __init__(
        self,
        samples_dim,
        condition_dim=0,
        grid_resolution=16,
        map_channels=1,
        n_layers=4,
        h_dim=128,
        activation="silu",
        condition_enc="HashGrid(3)+OneBlob(1)",
        network_backend="tcnn",
        tcnn_config=None,
        tcnn_config_path=None,
        channel_conditioning=False,
        channel_num_classes=3,
        **kwargs,
    ):
        super().__init__()
        self.samples_dim = int(samples_dim)
        if self.samples_dim != 2:
            raise ValueError(f"ConditionalDiscreteGridMap expects samples_dim=2, got {self.samples_dim}.")

        self.condition_dim = int(condition_dim)
        if self.condition_dim <= 0:
            raise ValueError("ConditionalDiscreteGridMap expects condition_dim > 0.")
        self.channel_conditioning = bool(channel_conditioning)
        self.channel_num_classes = int(channel_num_classes)
        self.base_condition_dim = int(self.condition_dim)
        self.condition_input_dim = int(self.base_condition_dim)
        if self.channel_conditioning:
            if self.channel_num_classes <= 1:
                raise ValueError(
                    f"channel_num_classes must be > 1, got {self.channel_num_classes}."
                )
            self.condition_input_dim = int(self.base_condition_dim) + 1
            self._prepared_condition_dim = int(self.base_condition_dim) + int(self.channel_num_classes)
            self._channel_onehot = OneHotEncoding(1, num_classes=self.channel_num_classes, include_input=False)
        else:
            self._prepared_condition_dim = int(self.condition_dim)
            self._channel_onehot = None

        self.grid_resolution = int(grid_resolution)
        if self.grid_resolution <= 0:
            raise ValueError(f"grid_resolution must be > 0, got {self.grid_resolution}.")

        self.map_channels = int(map_channels)
        if self.map_channels not in (1, 3):
            raise ValueError(f"map_channels must be 1 or 3, got {self.map_channels}.")

        out_dim = self.map_channels * self.grid_resolution * self.grid_resolution
        self.network_backend = str(network_backend).strip().lower()
        if self.network_backend not in {"tcnn", "torch"}:
            raise ValueError(
                f"Unsupported network_backend '{network_backend}'. Expected one of {{'tcnn','torch'}}."
            )

        self._condition_encoding = None
        self._tcnn_condition_encoding = None
        self.net = None

        if self.network_backend == "tcnn":
            if tcnn_config is None and isinstance(tcnn_config_path, str) and tcnn_config_path.strip():
                tcnn_config = tcnn_config_path.strip()
            if tcnn is None:
                raise RuntimeError("tinycudann is required but is not installed.") from _TCNN_IMPORT_ERROR
            encoding_cfg, network_cfg = self._resolve_tcnn_configs(
                tcnn_config=tcnn_config,
                hidden_dim=int(h_dim),
                n_layers=int(n_layers),
                activation=str(activation),
            )
            inferred_input_dim = infer_tcnn_input_dim({"encoding_config": encoding_cfg})
            expected_tcnn_input_dim = int(self.base_condition_dim)
            if inferred_input_dim is not None and int(inferred_input_dim) != expected_tcnn_input_dim:
                raise ValueError(
                    "TCNN encoding input dims mismatch: "
                    f"encoding resolves to {int(inferred_input_dim)} dims, "
                    f"but base_condition_dim is {expected_tcnn_input_dim} "
                    f"(condition_dim={int(self.condition_dim)}, "
                    f"channel_conditioning={self.channel_conditioning}, "
                    f"channel_num_classes={self.channel_num_classes})."
                )
            if self.channel_conditioning:
                self._tcnn_condition_encoding = tcnn.Encoding(
                    int(self.base_condition_dim),
                    encoding_cfg,
                    dtype=torch.float32,
                )
                tcnn_input_dim = int(self._tcnn_condition_encoding.n_output_dims) + int(
                    self.channel_num_classes
                )
                self.net = tcnn.Network(
                    int(tcnn_input_dim),
                    int(out_dim),
                    network_cfg,
                )
            else:
                self.net = tcnn.NetworkWithInputEncoding(
                    int(self.base_condition_dim),
                    int(out_dim),
                    encoding_config=encoding_cfg,
                    network_config=network_cfg,
                )
        else:
            enc_input_dim = int(self._prepared_condition_dim)
            if self.channel_conditioning:
                if str(condition_enc).strip() == "HashGrid(3)+OneBlob(1)":
                    condition_enc = self._default_base_condition_enc()
                self._condition_encoding = self._build_composite_encoding(
                    condition_enc,
                    self.base_condition_dim,
                    convert_to_01=True,
                )
                enc_input_dim = int(self._condition_encoding.output_dim) + int(self.channel_num_classes)
            else:
                self._condition_encoding = self._build_composite_encoding(
                    condition_enc,
                    self._prepared_condition_dim,
                    convert_to_01=True,
                )
            if self._condition_encoding is None:
                raise ValueError(f"Unknown condition encoding: {condition_enc}")

            hidden_dim = int(h_dim)
            layers = [nn.Linear(enc_input_dim, hidden_dim)]
            act = self._build_activation(str(activation))
            layers.append(act)
            for _ in range(max(int(n_layers) - 1, 0)):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                layers.append(self._build_activation(str(activation)))
            layers.append(nn.Linear(hidden_dim, out_dim))
            self.net = nn.Sequential(*layers)

    def _default_base_condition_enc(self) -> str:
        if int(self.base_condition_dim) == 3:
            return "HashGrid(3)"
        if int(self.base_condition_dim) == 4:
            return "HashGrid(3)+OneBlob(1)"
        return f"Identity({int(self.base_condition_dim)})"

    @staticmethod
    def _build_activation(name: str) -> nn.Module:
        key = str(name).strip().lower()
        if key == "relu":
            return nn.ReLU(inplace=True)
        if key == "gelu":
            return nn.GELU()
        if key == "elu":
            return nn.ELU(inplace=True)
        if key == "leakyrelu":
            return nn.LeakyReLU(inplace=True)
        if key in {"silu", "swish"}:
            return nn.SiLU(inplace=True)
        if key == "tanh":
            return nn.Tanh()
        raise ValueError(f"Unsupported activation '{name}'.")

    @staticmethod
    def _tcnn_activation(name: str) -> str:
        key = str(name).strip().lower()
        if key in {"relu"}:
            return "ReLU"
        if key in {"silu", "swish"}:
            return "Silu"
        if key in {"tanh"}:
            return "Tanh"
        if key in {"none", "identity", ""}:
            return "None"
        # tiny-cuda-nn does not support GELU/ELU directly.
        return "ReLU"

    @classmethod
    def _resolve_tcnn_configs(cls, *, tcnn_config, hidden_dim: int, n_layers: int, activation: str):
        default_encoding_cfg = {"otype": "Identity"}
        default_network_cfg = {
            "otype": "CutlassMLP",
            "activation": cls._tcnn_activation(activation),
            "output_activation": "None",
            "n_neurons": int(hidden_dim),
            "n_hidden_layers": max(int(n_layers), 1),
        }

        cfg = tcnn_config
        if isinstance(cfg, str) and cfg.strip():
            cfg = load_tcnn_config(cfg.strip())
        if isinstance(cfg, (bytes, bytearray)):
            cfg = json.loads(cfg.decode("utf-8"))

        if isinstance(cfg, dict):
            encoding_cfg = cfg.get("encoding_config", cfg.get("encoding"))
            network_cfg = cfg.get("network_config", cfg.get("network"))

            # Convenience: accept a raw encoding dictionary with no wrapper keys.
            if encoding_cfg is None and network_cfg is None and "otype" in cfg:
                encoding_cfg = cfg

            if encoding_cfg is None:
                encoding_cfg = default_encoding_cfg
            if network_cfg is None:
                network_cfg = default_network_cfg
            return encoding_cfg, network_cfg

        if cfg is not None:
            raise TypeError("tcnn_config must be a dict, JSON path, or None.")

        # Reasonable default if user selects tcnn backend but doesn't provide a config.
        encoding_cfg = default_encoding_cfg
        network_cfg = default_network_cfg
        return encoding_cfg, network_cfg

    @staticmethod
    def _parse_encoding_parts(enc_spec):
        if enc_spec is None:
            return []
        if isinstance(enc_spec, (list, tuple)):
            return [str(item).strip() for item in enc_spec if str(item).strip()]
        text = str(enc_spec).strip()
        if not text:
            return []
        if "+" in text or "," in text:
            parts = re.split(r"[+,]", text)
            return [p.strip() for p in parts if p.strip()]
        return [text]

    @staticmethod
    def _parse_name_dim(part):
        match = re.fullmatch(r"\s*([A-Za-z0-9_]+)\s*(?:[:(]\s*(\d+)\s*\)?)?\s*", part)
        if not match:
            raise ValueError(f"Invalid encoding spec: '{part}'")
        name = match.group(1)
        dim = match.group(2)
        return name, (int(dim) if dim is not None else None)

    @staticmethod
    def _build_encoding(name, input_dim, convert_to_01=False):
        if name == "OneBlob":
            return OneBlobEncodingTCNN(input_dim, num_bins=32, convertTo01=convert_to_01, include_input=False)
        if name == "HashGrid":
            return HashGridEncoding(input_dim, convertTo01=convert_to_01, include_input=False)
        if name == "DenseGrid":
            return DenseGridEncoding(input_dim, convertTo01=convert_to_01, include_input=False)
        if name == "AlternatingDenseGrid":
            return AlternatingDenseGridEncoding(input_dim, convertTo01=convert_to_01, include_input=False)
        if name == "Identity":
            return IdentityEncoding(input_dim, convertTo01=convert_to_01)
        if name == "Frequency":
            return FrequencyEncodingNERF(input_dim, num_frequencies=12, convertTo01=convert_to_01, include_input=False)
        if name == "SphericalHarmonics":
            return SphericalHarmonicsTCNN(input_dim, degree=8, convertTo01=convert_to_01, include_input=False)
        if name == "Learnable2DFeature":
            return Learnable2DFeatureEncoding(input_dim, num_features=32, img_res=256, convertTo01=convert_to_01, include_input=False)
        raise ValueError(f"Unknown encoding: {name}")

    @classmethod
    def _build_composite_encoding(cls, enc_spec, input_dim, convert_to_01=False):
        parts = cls._parse_encoding_parts(enc_spec)
        if not parts:
            return None
        if len(parts) == 1:
            name, dim = cls._parse_name_dim(parts[0])
            if dim is not None and dim != input_dim:
                raise ValueError(f"{name} expects input_dim {dim}, got {input_dim}")
            return cls._build_encoding(name, input_dim, convert_to_01=convert_to_01)

        encs = []
        dims = []
        for part in parts:
            name, dim = cls._parse_name_dim(part)
            if dim is None:
                raise ValueError(
                    "Composite encoding requires explicit dims, "
                    f"e.g. 'DenseGrid(3)+OneBlob(1)'. Got '{enc_spec}'."
                )
            dims.append(dim)
            encs.append(cls._build_encoding(name, dim, convert_to_01=convert_to_01))

        if sum(dims) != input_dim:
            raise ValueError(
                f"Composite encoding dims {dims} sum to {sum(dims)} but input_dim is {input_dim}."
            )
        return EncodingConcat(encs)

    def _prepare_condition(self, cond: torch.Tensor) -> torch.Tensor:
        if cond is None:
            raise ValueError("Condition tensor is required.")
        if cond.ndim != 2 or cond.shape[1] != self.condition_input_dim:
            raise ValueError(
                f"Condition must have shape (N, {self.condition_input_dim}), got {tuple(cond.shape)}."
            )
        if not self.channel_conditioning:
            return cond

        base = cond[:, : self.base_condition_dim]
        ch_scalar = cond[:, self.base_condition_dim : self.base_condition_dim + 1]
        ch_idx = ch_scalar.long()
        if torch.any((ch_idx < 0) | (ch_idx >= self.channel_num_classes)):
            raise ValueError(
                "Channel ids out of range for channel-conditioned discrete grid model: "
                f"expected [0, {self.channel_num_classes - 1}], "
                f"got min={int(ch_idx.min().item())}, max={int(ch_idx.max().item())}."
            )
        ch_onehot = self._channel_onehot(ch_scalar)
        return torch.cat([base, ch_onehot], dim=-1)

    def _encode_condition(self, cond: torch.Tensor) -> torch.Tensor:
        prepared = self._prepare_condition(cond)
        if self.network_backend == "tcnn":
            if self.channel_conditioning:
                base = cond[:, : self.base_condition_dim]
                base_encoded = self._tcnn_condition_encoding(base)
                ch_onehot = prepared[:, self.base_condition_dim :]
                return torch.cat([base_encoded, ch_onehot], dim=-1)
            return prepared
        if self.channel_conditioning:
            base = cond[:, : self.base_condition_dim]
            base_encoded = self._condition_encoding(base)
            ch_onehot = prepared[:, self.base_condition_dim :]
            return torch.cat([base_encoded, ch_onehot], dim=-1)
        return self._condition_encoding(prepared)

    def predict_log_map(self, cond: torch.Tensor) -> torch.Tensor:
        encoded = self._encode_condition(cond)
        out = self.net(encoded)
        out = out.float()
        n = int(cond.shape[0])
        return out.reshape(n, self.map_channels, self.grid_resolution, self.grid_resolution)

    def predict_linear_map(self, cond: torch.Tensor) -> torch.Tensor:
        log_map = self.predict_log_map(cond)
        log_map = torch.clamp(log_map, max=LOG_MAP_MAX)
        return torch.expm1(log_map).clamp(min=0.0)

    def forward(self, c: torch.Tensor = None, condition: torch.Tensor = None, **kwargs) -> torch.Tensor:
        cond = c if c is not None else condition
        if cond is None:
            raise ValueError("Provide condition tensor via c=... or condition=...")
        return self.predict_log_map(cond)
