import torch

try:
    import tinycudann as tcnn
    _HAS_TCNN = True
except ImportError:
    _HAS_TCNN = False

_HASHGRID_INPUT_OFFSET = 0.005
_HASHGRID_INPUT_SCALE = 0.99


def _offset_hashgrid_inputs(x: torch.Tensor) -> torch.Tensor:
    return x * _HASHGRID_INPUT_SCALE + _HASHGRID_INPUT_OFFSET


def has_tcnn() -> bool:
    return _HAS_TCNN


def _require_tcnn() -> None:
    if not _HAS_TCNN:
        raise RuntimeError("tinycudann is required but is not installed.")


def _encoder_output_dim(encoder) -> int:
    if hasattr(encoder, "n_output_dims"):
        return int(encoder.n_output_dims)
    if hasattr(encoder, "output_dim"):
        return int(encoder.output_dim)
    raise AttributeError("Encoder must expose either n_output_dims or output_dim.")


def _resolve_mlp_otype(mlp_otype: str | None, hidden_dim: int, n_layers: int) -> str:
    if mlp_otype is None:
        if hidden_dim <= 128 and n_layers >= 2:
            return "FullyFusedMLP"
        return "CutlassMLP"
    text = str(mlp_otype).strip()
    if not text or text.lower() == "auto":
        if hidden_dim <= 128 and n_layers >= 2:
            return "FullyFusedMLP"
        return "CutlassMLP"
    return text


def _make_tcnn_mlp(
    in_dim: int,
    out_dim: int,
    hidden_dim: int,
    n_layers: int,
    *,
    mlp_otype: str | None,
):
    _require_tcnn()
    otype = _resolve_mlp_otype(mlp_otype, hidden_dim, n_layers)
    config = {
        "otype": otype,
        "activation": "LeakyReLU",
        "output_activation": "None",
        "n_neurons": int(hidden_dim),
        "n_hidden_layers": max(int(n_layers) - 1, 0),
    }
    return tcnn.Network(int(in_dim), int(out_dim), config)


def _make_tcnn_fused(
    in_dim: int,
    out_dim: int,
    *,
    encoding_cfg: dict,
    hidden_dim: int,
    n_layers: int,
    mlp_otype: str | None,
):
    _require_tcnn()
    otype = _resolve_mlp_otype(mlp_otype, hidden_dim, n_layers)
    net_cfg = {
        "otype": otype,
        "activation": "LeakyReLU",
        "output_activation": "None",
        "n_neurons": int(hidden_dim),
        "n_hidden_layers": max(int(n_layers) - 1, 0),
    }
    return tcnn.NetworkWithInputEncoding(
        int(in_dim),
        int(out_dim),
        encoding_config=encoding_cfg,
        network_config=net_cfg,
    )


class SinEncoding(torch.nn.Module):
    def __init__(self, input_dim: int, octaves: int):
        super().__init__()
        freqs = (2.0 ** torch.arange(octaves)) * torch.pi
        self.register_buffer("freqs", freqs)
        self.input_dim = int(input_dim)
        self.octaves = int(octaves)
        self.output_dim = int(input_dim * octaves * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(-1)
        angles = x * self.freqs.view(1, 1, -1)
        sin = torch.sin(angles)
        cos = torch.cos(angles)
        out = torch.cat([sin, cos], dim=-1)
        return out.reshape(x.shape[0], -1)


class PositionalEncoding(torch.nn.Module):
    def __init__(self, input_dim: int, octaves: int):
        super().__init__()
        self.input_dim = int(input_dim)
        self.octaves = int(octaves)
        self.output_dim = int(input_dim * octaves * 2)

    def forward(self, x: torch.Tensor, include_identity: bool = False) -> torch.Tensor:
        x = x * 2.0 - 1.0
        outs = [x] if include_identity else []
        for i in range(self.octaves):
            freq = (2.0 ** i) * torch.pi
            outs.append(torch.sin(x * freq))
            outs.append(torch.cos(x * freq))
        return torch.cat(outs, dim=-1)


class ResidualBlock(torch.nn.Module):
    def __init__(self, dim: int, activation=torch.nn.LeakyReLU):
        super().__init__()
        self.linear1 = torch.nn.Linear(dim, dim)
        self.linear2 = torch.nn.Linear(dim, dim)
        self.activation = activation()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.linear1(x)
        out = self.linear2(out)
        out = out + identity
        return self.activation(out)


class LinearBlock(torch.nn.Module):
    def __init__(self, input_dim: int, output_dim: int, activation=torch.nn.LeakyReLU):
        super().__init__()
        self.linear = torch.nn.Linear(input_dim, output_dim)
        self.activation = activation()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.linear(x)
        return self.activation(out)


class TorchDistillNetwork(torch.nn.Module):
    _ENCODING_ALIASES = {
        "densegrid_7d_onblob": "densegrid_7d_oneblob",
        "densegrid_onblob_7d": "densegrid_7d_oneblob",
        "densegrid_oneblob_7d": "densegrid_7d_oneblob",
        "appearance_7d": "densegrid_7d_oneblob",
        "densegrid_9d_sh": "appearance_9d",
    }

    def __init__(
        self,
        *,
        encoding: str,
        n_levels: int,
        n_features: int,
        pos_octaves: int,
        dir_octaves: int,
        hidden_dim: int,
        n_layers: int,
    ):
        super().__init__()
        self.encoding_type = self._canonical_encoding(encoding)
        self.expects_normal_input = self.encoding_type in {"densegrid_7d_oneblob", "appearance_9d"}
        self.normal_input_mode = "none"
        self.normal_input_dim = 0
        self.dir_input_dim = 3
        self._combine_normal_dir = False
        self._separate_normal_dir = False
        self._offset_pos = False
        self._offset_dir = False

        self._configure_encoders(
            n_levels=n_levels,
            n_features=n_features,
            pos_octaves=pos_octaves,
            dir_octaves=dir_octaves,
        )

        if self._separate_normal_dir:
            self._build_separate_normal_head(hidden_dim=hidden_dim, n_layers=n_layers)
        else:
            self._build_shared_head(hidden_dim=hidden_dim, n_layers=n_layers)

    @classmethod
    def _canonical_encoding(cls, encoding: str) -> str:
        key = str(encoding).lower()
        return cls._ENCODING_ALIASES.get(key, key)

    @staticmethod
    def _require_tcnn_for(message_token: str) -> None:
        if not _HAS_TCNN:
            raise RuntimeError(f"tinycudann is required for {message_token} but is not installed.")

    @staticmethod
    def _densegrid_pos_cfg() -> dict:
        return {
            "otype": "DenseGrid",
            "n_levels": 8,
            "n_features_per_level": 4,
            "base_resolution": 8,
            "per_level_scale": 1.405,
            "interpolation": "Smoothstep",
        }

    @staticmethod
    def _hashgrid_cfg(n_levels: int, n_features: int) -> dict:
        return {
            "otype": "HashGrid",
            "n_levels": int(n_levels),
            "n_features_per_level": int(n_features),
            "log2_hashmap_size": 19,
            "base_resolution": 16,
        }

    def _configure_encoders(
        self,
        *,
        n_levels: int,
        n_features: int,
        pos_octaves: int,
        dir_octaves: int,
    ) -> None:
        encoding = self.encoding_type
        if encoding == "densegrid_7d_oneblob":
            self._setup_densegrid_7d_oneblob()
        elif encoding == "appearance_9d":
            self._setup_appearance_9d()
        elif encoding == "hashgrid":
            self._setup_hashgrid(n_levels=n_levels, n_features=n_features)
        elif encoding == "sin":
            self._setup_sin(pos_octaves=pos_octaves, dir_octaves=dir_octaves)
        elif encoding == "hashpos_sindir":
            self._setup_hashpos_sindir(n_levels=n_levels, n_features=n_features)
        else:
            raise ValueError(f"Unsupported encoding: {encoding}")

    def _setup_densegrid_7d_oneblob(self) -> None:
        self._require_tcnn_for("densegrid_7d_oneblob")
        # Matches configs/distill/appearance_net_7d.json:
        # position: DenseGrid(3), normal+direction: OneBlob(4)
        self.enc_pos = tcnn.Encoding(3, self._densegrid_pos_cfg(), dtype=torch.float32)
        self.enc_dir = tcnn.Encoding(4, {"otype": "OneBlob", "n_bins": 4}, dtype=torch.float32)
        self._combine_normal_dir = True
        self.normal_input_mode = "uv2"
        self.normal_input_dim = 2
        self.dir_input_dim = 2

    def _setup_appearance_9d(self) -> None:
        self._require_tcnn_for("appearance_9d")
        # Matches configs/distill/appearance_net_9d.json:
        # position: DenseGrid(3), normal: SH(3), direction: SH(3)
        sh_cfg = {"otype": "SphericalHarmonics", "degree": 8}
        self.enc_pos = tcnn.Encoding(3, self._densegrid_pos_cfg(), dtype=torch.float32)
        self.enc_normal = tcnn.Encoding(3, sh_cfg, dtype=torch.float32)
        self.enc_dir = tcnn.Encoding(3, sh_cfg, dtype=torch.float32)
        self._separate_normal_dir = True
        self.normal_input_mode = "xyz3"
        self.normal_input_dim = 3
        self.dir_input_dim = 3

    def _setup_hashgrid(self, *, n_levels: int, n_features: int) -> None:
        self._require_tcnn_for("hashgrid encoding")
        enc_cfg = self._hashgrid_cfg(n_levels=n_levels, n_features=n_features)
        self.enc_pos = tcnn.Encoding(3, enc_cfg, dtype=torch.float32)
        self.enc_dir = tcnn.Encoding(3, enc_cfg, dtype=torch.float32)
        self._offset_pos = True
        self._offset_dir = True

    def _setup_sin(self, *, pos_octaves: int, dir_octaves: int) -> None:
        self.enc_pos = SinEncoding(3, int(pos_octaves))
        self.enc_dir = SinEncoding(3, int(dir_octaves))

    def _setup_hashpos_sindir(self, *, n_levels: int, n_features: int) -> None:
        self._require_tcnn_for("hashpos_sindir encoding")
        enc_cfg = self._hashgrid_cfg(n_levels=n_levels, n_features=n_features)
        dir_encoding_cfg = {
            "n_dims_to_encode": 3,
            "otype": "SphericalHarmonics",
            "degree": 8,
        }
        self.enc_pos = tcnn.Encoding(3, enc_cfg, dtype=torch.float32)
        self.enc_dir = tcnn.Encoding(3, dir_encoding_cfg, dtype=torch.float32)
        self._offset_pos = True
        self._offset_dir = False

    def _build_separate_normal_head(self, *, hidden_dim: int, n_layers: int) -> None:
        enc_pos_dim = _encoder_output_dim(self.enc_pos)
        enc_normal_dim = _encoder_output_dim(self.enc_normal)
        enc_dir_dim = _encoder_output_dim(self.enc_dir)
        n_hidden_layers = max(int(n_layers), 1)
        layers = [
            torch.nn.Linear(enc_pos_dim + enc_normal_dim + enc_dir_dim, hidden_dim),
            torch.nn.ReLU(),
        ]
        for _ in range(n_hidden_layers - 1):
            layers.append(torch.nn.Linear(hidden_dim, hidden_dim))
            layers.append(torch.nn.ReLU())
        layers.append(torch.nn.Linear(hidden_dim, 3))
        self.mlp_head = torch.nn.Sequential(*layers)

    def _build_shared_head(self, *, hidden_dim: int, n_layers: int) -> None:
        enc_pos_dim = _encoder_output_dim(self.enc_pos)
        enc_dir_dim = _encoder_output_dim(self.enc_dir)
        self.act = torch.nn.LeakyReLU()
        self.feature_pos = torch.nn.Linear(enc_pos_dim, hidden_dim // 2)
        self.feature_dir = torch.nn.Linear(enc_dir_dim, hidden_dim // 2)

        layer_count = max(int(n_layers) - 1, 0)
        layers = []
        for _ in range(layer_count):
            layers.append(torch.nn.Linear(hidden_dim, hidden_dim))
            layers.append(torch.nn.LeakyReLU())
        self.mlp = torch.nn.Sequential(*layers)
        self.output_layer = torch.nn.Linear(hidden_dim, 3)

    @staticmethod
    def _validate_last_dim(x: torch.Tensor, expected_dim: int, tensor_name: str, suffix: str = "") -> None:
        if x.shape[-1] != expected_dim:
            detail = f"Expected {tensor_name} with shape (N,{expected_dim})"
            if suffix:
                detail += f" {suffix}"
            raise ValueError(f"{detail}, got {tuple(x.shape)}")

    def _prepare_combined_direction_input(
        self,
        pos_3d: torch.Tensor,
        dir_3d: torch.Tensor,
        normal_2d: torch.Tensor | None,
    ) -> torch.Tensor:
        if normal_2d is None:
            raise ValueError(
                "TorchDistillNetwork(encoding='densegrid_7d_oneblob') requires normal_2d input (N,2)."
            )
        self._validate_last_dim(pos_3d, 3, "pos_3d")
        self._validate_last_dim(normal_2d, 2, "normal_2d")
        self._validate_last_dim(dir_3d, 2, "dir_3d", "for 7D mode")
        return torch.cat([normal_2d, dir_3d], dim=-1)

    def _forward_with_separate_normal(
        self,
        pos_3d: torch.Tensor,
        dir_3d: torch.Tensor,
        normal_2d: torch.Tensor | None,
    ) -> torch.Tensor:
        normal_3d = normal_2d
        if normal_3d is None:
            raise ValueError(
                "TorchDistillNetwork(encoding='appearance_9d') requires normal_3d input (N,3)."
            )
        self._validate_last_dim(pos_3d, 3, "pos_3d")
        self._validate_last_dim(normal_3d, 3, "normal_3d")
        self._validate_last_dim(dir_3d, 3, "dir_3d", "for appearance_9d mode")

        if self._offset_pos:
            pos_3d = _offset_hashgrid_inputs(pos_3d)
        feat_pos = self.enc_pos(pos_3d).float()
        feat_normal = self.enc_normal(normal_3d).float()
        feat_dir = self.enc_dir(dir_3d).float()
        fused = torch.cat([feat_pos, feat_normal, feat_dir], dim=-1)
        return self.mlp_head(fused)

    def forward(
        self,
        pos_3d: torch.Tensor,
        dir_3d: torch.Tensor,
        normal_2d: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._combine_normal_dir:
            dir_input = self._prepare_combined_direction_input(pos_3d, dir_3d, normal_2d)
        elif self._separate_normal_dir:
            return self._forward_with_separate_normal(pos_3d, dir_3d, normal_2d)
        else:
            dir_input = dir_3d

        if self._offset_pos:
            pos_3d = _offset_hashgrid_inputs(pos_3d)
        if self._offset_dir:
            dir_input = _offset_hashgrid_inputs(dir_input)

        feat_pos = self.enc_pos(pos_3d).float()
        feat_dir = self.enc_dir(dir_input).float()

        feat_pos = self.act(self.feature_pos(feat_pos))
        feat_dir = self.act(self.feature_dir(feat_dir))

        features = torch.cat([feat_pos, feat_dir], dim=-1)
        return self.output_layer(self.mlp(features) + features)


class TorchDistillNetworkTCNN(torch.nn.Module):
    def __init__(
        self,
        *,
        encoding: str,
        n_levels: int,
        n_features: int,
        pos_octaves: int,
        dir_octaves: int,
        hidden_dim: int,
        n_layers: int,
        mlp_otype: str = "auto",
    ):
        super().__init__()
        _require_tcnn()
        encoding = str(encoding).lower()
        self.encoding_type = encoding

        if encoding == "hashgrid":
            enc_cfg = {
                "otype": "HashGrid",
                "n_levels": int(n_levels),
                "n_features_per_level": int(n_features),
                "log2_hashmap_size": 19,
                "base_resolution": 16,
            }
            pos_cfg = enc_cfg
            dir_cfg = enc_cfg
        elif encoding == "sin":
            freq_cfg = {
                "otype": "Frequency",
                "n_frequencies": int(pos_octaves),
            }
            pos_cfg = freq_cfg
            freq_cfg_dir = {
                "otype": "Frequency",
                "n_frequencies": int(dir_octaves),
            }
            dir_cfg = freq_cfg_dir
        elif encoding == "hashpos_sindir":
            enc_cfg = {
                "otype": "HashGrid",
                "n_levels": int(n_levels),
                "n_features_per_level": int(n_features),
                "log2_hashmap_size": 19,
                "base_resolution": 16,
            }
            dir_encoding_cfg = {
                "n_dims_to_encode": 3,
                "otype": "SphericalHarmonics",
                "degree": 8,
            }
            pos_cfg = enc_cfg
            dir_cfg = dir_encoding_cfg
        else:
            raise ValueError(f"Unsupported encoding: {encoding}")

        self._offset_pos = encoding in {"hashgrid", "hashpos_sindir"}
        self._offset_dir = encoding == "hashgrid"

        self.feature_pos = _make_tcnn_fused(
            3,
            hidden_dim // 2,
            encoding_cfg=pos_cfg,
            hidden_dim=hidden_dim // 2,
            n_layers=1,
            mlp_otype=mlp_otype,
        )
        self.feature_dir = _make_tcnn_fused(
            3,
            hidden_dim // 2,
            encoding_cfg=dir_cfg,
            hidden_dim=hidden_dim // 2,
            n_layers=1,
            mlp_otype=mlp_otype,
        )
        self.mlp = _make_tcnn_mlp(
            hidden_dim,
            hidden_dim,
            hidden_dim,
            int(n_layers),
            mlp_otype=mlp_otype,
        )
        self.output_layer = _make_tcnn_mlp(
            hidden_dim,
            3,
            hidden_dim,
            1,
            mlp_otype=mlp_otype,
        )

    def forward(self, pos_3d: torch.Tensor, dir_3d: torch.Tensor) -> torch.Tensor:
        if self._offset_pos:
            pos_3d = _offset_hashgrid_inputs(pos_3d)
        if self._offset_dir:
            dir_3d = _offset_hashgrid_inputs(dir_3d)

        feat_pos = self.feature_pos(pos_3d)
        feat_dir = self.feature_dir(dir_3d)
        features = torch.cat([feat_pos, feat_dir], dim=-1)
        features = self.mlp(features) + features
        return self.output_layer(features)


class NCPNetwork(torch.nn.Module):
    def __init__(self, *, hidden_dim: int = 512, octaves: int = 10):
        super().__init__()
        self.enc_omega = PositionalEncoding(3, octaves)
        self.enc_x = PositionalEncoding(3, octaves)

        self.l1_omega = LinearBlock(self.enc_omega.output_dim, hidden_dim // 2)
        self.l1_x = LinearBlock(self.enc_x.output_dim, hidden_dim // 2)
        self.cat_block = LinearBlock(hidden_dim, hidden_dim)

        self.res_core = torch.nn.Sequential(
            *[ResidualBlock(hidden_dim) for _ in range(3)]
        )

        self.down_block = LinearBlock(hidden_dim, hidden_dim // 2)
        self.output_block = torch.nn.Linear(hidden_dim // 2, 3)

    def forward(self, pos_3d: torch.Tensor, dir_3d: torch.Tensor) -> torch.Tensor:
        feat_omega = self.enc_omega(dir_3d)
        feat_x = self.enc_x(pos_3d)

        feat_omega = self.l1_omega(feat_omega)
        feat_x = self.l1_x(feat_x)

        features_cat = torch.cat([feat_omega, feat_x], dim=-1)
        features = self.cat_block(features_cat)

        features = self.res_core(features)
        features += features_cat
        features = self.down_block(features)
        return self.output_block(features)
    

class NCPHashNetwork(NCPNetwork):
    def __init__(self, *, n_levels: int = 8, n_features: int = 4, hidden_dim: int = 512):
        super().__init__()

        enc_cfg = {
            "otype": "HashGrid",
            "n_levels": int(n_levels),
            "n_features_per_level": int(n_features),
            "log2_hashmap_size": 19,
            "base_resolution": 16,
        }
        dir_encoding_cfg = {
            "n_dims_to_encode": 3,
            "otype": "SphericalHarmonics",
            "degree": 8,
        }
        self.enc_x = tcnn.Encoding(3, enc_cfg)
        self.enc_omega = tcnn.Encoding(3, dir_encoding_cfg)

        self.l1_omega = LinearBlock(self.enc_omega.n_output_dims, hidden_dim // 2)
        self.l1_x = LinearBlock(self.enc_x.n_output_dims, hidden_dim // 2)
        self.cat_block = LinearBlock(hidden_dim, hidden_dim)

        self.res_core = torch.nn.Sequential(
            *[ResidualBlock(hidden_dim) for _ in range(3)]
        )

        self.down_block = LinearBlock(hidden_dim, hidden_dim // 2)
        self.output_block = torch.nn.Linear(hidden_dim // 2, 3)

    def forward(self, pos_3d: torch.Tensor, dir_3d: torch.Tensor) -> torch.Tensor:
        pos_3d = _offset_hashgrid_inputs(pos_3d)
        
        feat_omega = self.enc_omega(dir_3d).float()
        feat_x = self.enc_x(pos_3d).float()

        feat_omega = self.l1_omega(feat_omega)
        feat_x = self.l1_x(feat_x)

        features_cat = torch.cat([feat_omega, feat_x], dim=-1)
        features = self.cat_block(features_cat)

        features = self.res_core(features)
        features += features_cat
        features = self.down_block(features)
        return self.output_block(features)


class _TCNNLinear(torch.nn.Module):
    def __init__(self, in_dim: int, out_dim: int, *, mlp_otype: str = "auto"):
        super().__init__()
        self.linear = _make_tcnn_mlp(
            in_dim,
            out_dim,
            max(in_dim, out_dim),
            1,
            mlp_otype=mlp_otype,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class _TCNNLinearBlock(torch.nn.Module):
    def __init__(self, in_dim: int, out_dim: int, *, mlp_otype: str = "auto"):
        super().__init__()
        self.linear = _make_tcnn_mlp(
            in_dim,
            out_dim,
            max(in_dim, out_dim),
            1,
            mlp_otype=mlp_otype,
        )
        self.activation = torch.nn.LeakyReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.linear(x))


class _TCNNFusedLinearBlock(torch.nn.Module):
    def __init__(self, in_dim: int, out_dim: int, *, encoding_cfg: dict, mlp_otype: str = "auto"):
        super().__init__()
        self.linear = _make_tcnn_fused(
            in_dim,
            out_dim,
            encoding_cfg=encoding_cfg,
            hidden_dim=out_dim,
            n_layers=1,
            mlp_otype=mlp_otype,
        )
        self.activation = torch.nn.LeakyReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.linear(x))


class _TCNNResidualBlock(torch.nn.Module):
    def __init__(self, dim: int, *, mlp_otype: str = "auto"):
        super().__init__()
        self.linear1 = _make_tcnn_mlp(dim, dim, dim, 1, mlp_otype=mlp_otype)
        self.linear2 = _make_tcnn_mlp(dim, dim, dim, 1, mlp_otype=mlp_otype)
        self.activation = torch.nn.LeakyReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.linear2(self.linear1(x))
        out = out + x
        return self.activation(out)


class NCPNetworkTCNN(torch.nn.Module):
    def __init__(
        self,
        *,
        hidden_dim: int = 512,
        octaves: int = 10,
        mlp_otype: str = "auto",
    ):
        super().__init__()
        _require_tcnn()
        freq_cfg = {
            "otype": "Frequency",
            "n_frequencies": int(octaves),
        }
        self.l1_omega = _TCNNFusedLinearBlock(
            3,
            hidden_dim // 2,
            encoding_cfg=freq_cfg,
            mlp_otype=mlp_otype,
        )
        self.l1_x = _TCNNFusedLinearBlock(
            3,
            hidden_dim // 2,
            encoding_cfg=freq_cfg,
            mlp_otype=mlp_otype,
        )
        self.cat_block = _TCNNLinearBlock(hidden_dim, hidden_dim, mlp_otype=mlp_otype)
        self.res_core = torch.nn.Sequential(
            *[_TCNNResidualBlock(hidden_dim, mlp_otype=mlp_otype) for _ in range(3)]
        )
        self.down_block = _TCNNLinearBlock(hidden_dim, hidden_dim // 2, mlp_otype=mlp_otype)
        self.output_block = _TCNNLinear(hidden_dim // 2, 3, mlp_otype=mlp_otype)

    def forward(self, pos_3d: torch.Tensor, dir_3d: torch.Tensor) -> torch.Tensor:
        feat_omega = self.l1_omega(dir_3d)
        feat_x = self.l1_x(pos_3d)
        features_cat = torch.cat([feat_omega, feat_x], dim=-1)
        features = self.cat_block(features_cat)

        features = self.res_core(features)
        features = features + features_cat
        features = self.down_block(features)
        return self.output_block(features)
