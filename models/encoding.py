from abc import abstractmethod
import torch
import torch.nn as nn
import math

try:
    import tinycudann as tcnn
    _has_tcnn = True
except ImportError:
    _has_tcnn = False
    print("tinycudann is not installed")


class Encoding(nn.Module):
    def __init__(self, include_input=False):
        super().__init__()
        self.input_dim = 0
        self.output_dim = 0
        self.include_input = include_input
        self.name = self.__class__.__name__

    @abstractmethod
    def forward(self, x, **kwargs):
        raise NotImplementedError("Subclasses should implement this method.")

    def __str__(self):
        return f"{self.name}(input_dim={self.input_dim}, output_dim={self.output_dim})"


class IdentityEncoding(Encoding):
    def __init__(self, input_dims, convertTo01: bool = False):
        super().__init__(include_input=False)
        self.input_dim = input_dims
        self.output_dim = input_dims
        self.convertTo01 = convertTo01
        self.name = self.__class__.__name__

    def forward(self, input, **kwargs):
        if self.convertTo01:
            input = (input + 1) * 0.5
        return input


class OneBlobEncoding(Encoding):
    def __init__(self, input_dims: int, num_bins: int, convertTo01: bool = False, include_input: bool = False):
        super().__init__(include_input=include_input)
        if num_bins & (num_bins - 1) != 0:
            raise ValueError("num_bins must be a power of two")
        self.input_dim = input_dims
        self.num_bins   = num_bins
        self.output_dim = input_dims * num_bins
        self.convertTo01 = convertTo01

        if include_input:
            self.output_dim += input_dims
        
        self.name = self.__class__.__name__

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        B, C = x.shape
        k    = float(self.num_bins)

        if self.convertTo01:
            x = (x + 1) * 0.5

        # Use simpler Gaussian-like encoding for stability
        idx = torch.arange(self.num_bins, device=x.device, dtype=x.dtype)
        centers = (idx + 0.5) / k  # Center of each bin
        width = 1.0 / k
        
        x_exp = x.view(B, C, 1)
        centers = centers.view(1, 1, -1)
        
        # Gaussian-like kernel (more stable than quartic)
        sigma = width / 3.0  # 3-sigma rule
        w = torch.exp(-0.5 * ((x_exp - centers) / sigma) ** 2)
        
        # Normalize to ensure sum = 1 per channel
        w = w / (w.sum(dim=-1, keepdim=True) + 1e-8)
        
        w = w.reshape(B, C * self.num_bins)

        if self.include_input:
            w = torch.cat([x, w], dim=1)

        return w
    

class OneBlobEncodingTCNN(Encoding):
    def __init__(self, input_dims: int, num_bins: int, convertTo01: bool = False, include_input: bool = False):
        assert _has_tcnn, "tinycudann is not installed. Please install it to use OneBlobEncodingTCNN."
        super().__init__(include_input=include_input)

        config = {
            "encoding": {
                "otype": "OneBlob",
                "n_bins": num_bins
            }
        }
        self.convertTo01 = convertTo01
        self.input_dim = input_dims
        self.encoding = tcnn.Encoding(input_dims, config["encoding"], dtype=torch.float32)
        self.output_dim = self.encoding.n_output_dims

        if include_input:
            self.output_dim += input_dims

        self.name = self.__class__.__name__

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        if self.convertTo01:
            x = (x + 1) * 0.5
        
        out = self.encoding(x).float()

        if self.include_input:
            out = torch.cat([x, out], dim=1)
        
        return out
    
class Learnable2DFeatureEncoding(Encoding):
    def __init__(self, input_dims: int, num_features: int = 32, img_res: int = 256,
                 convertTo01: bool = False, include_input: bool = False):
        super().__init__(include_input=include_input)
        
        assert input_dims == 2, "LearnableFeatureEncoding requires 2D input (x, y coordinates)"
        
        # Learnable feature grid: (1, num_features, H, W)
        self.feature_img = nn.Parameter(torch.randn((1, num_features, img_res, img_res)) * 0.01)
        
        self.input_dim = input_dims
        self.output_dim = num_features  # Output is the interpolated features
        self.convertTo01 = convertTo01

        if include_input:
            self.output_dim += input_dims
        
        self.name = self.__class__.__name__

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        # x: (B, 2) coordinates in [0,1] or [-1,1]
        
        if not self.convertTo01:
            x = x * 2.0 - 1.0  # Convert from [0,1] to [-1,1] for grid_sample

        b, c = x.shape
        assert c == 2, f"Expected 2D coordinates, got {c}D"
        
        # grid_sample expects grid of shape (N, H_out, W_out, 2)
        # Use batch size 1 for the feature image and reshape grid to sample all points at once
        # Grid shape: (1, B, 1, 2) - treating B as H_out dimension
        grid = x.view(1, b, 1, 2).to(dtype=self.feature_img.dtype)
        
        out = torch.nn.functional.grid_sample(
            self.feature_img,  # (1, num_features, H, W)
            grid,              # (1, B, 1, 2)
            align_corners=True,
            mode='bilinear',
            padding_mode='border'
        )  # (1, num_features, B, 1)
        
        # Reshape to (B, num_features)
        out = out.squeeze(0).squeeze(-1).permute(1, 0)  # (B, num_features)

        if self.include_input:
            out = torch.cat([x, out], dim=1)
        
        return out

class DenseGridEncoding(Encoding):
    def __init__(self, input_dims: int,convertTo01: bool = False, include_input: bool = False):
        assert _has_tcnn, "tinycudann is not installed. Please install it to use this encoding."
        super().__init__(include_input=include_input)

        # image config
        config = self.get_config(input_dims)
        
        self.input_dim = input_dims
        self.encoding = tcnn.Encoding(input_dims, config["encoding"], dtype=torch.float32)
        self.output_dim = self.encoding.n_output_dims
        self.convertTo01 = convertTo01

        if include_input:
            self.output_dim += input_dims
        
        self.name = self.__class__.__name__

    def get_config(self, input_dims: int):
        if input_dims > 2: # Avoids running out of memory for 3D
            config = {
                "encoding": {
                    "otype": "DenseGrid",
                    "n_levels": 8,
                    "n_features_per_level": 8,
                    "base_resolution": 8,
                    "per_level_scale": 1.405,
                    "interpolation": "Smoothstep",
                }
            }
        else:
            config = {
                "encoding": {
                    "otype": "Grid",         
                    "type": "Dense",           
                    "n_levels": 8,
                    "n_features_per_level": 8, 
                    "base_resolution": 16,    
                    "per_level_scale": 2.0,  
                    "interpolation": "Linear",
                }
            }
    
        return config

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        if self.convertTo01:
            x = (x + 1) * 0.5

        out = self.encoding(x).float()

        if self.include_input:
            out = torch.cat([x, out], dim=1)
        
        return out


class HashGridEncoding(DenseGridEncoding):
    def get_config(self, input_dims: int):
        config = {
            "encoding": {
                "otype": "Grid",
                "type": "Hash",
                "n_levels": 8,
                "n_features_per_level": 8,
                "log2_hashmap_size": 20,
                "base_resolution": 16,
                "per_level_scale": 2.0,
                "interpolation": "Smoothstep"
            }
        }
        return config


class AlternatingDenseGridEncoding(Encoding):
    def __init__(self, input_dims: int, convertTo01: bool = False, include_input: bool = False):
        assert _has_tcnn, "tinycudann is not installed."
        super().__init__(include_input=include_input)

        self.input_dim = input_dims
        self.convertTo01 = convertTo01
        
        config = {
            "encoding": {
                "otype": "Grid",
                "type": "Dense",
                "n_levels": 16,
                "n_features_per_level": 2,
                "base_resolution": 16,
                "per_level_scale": 1.405,
                "interpolation": "Smoothstep",
            }
        }
        
        # Create TWO separate encodings
        # Grid 0: Spatial Features
        # Grid 1: Directional Features
        self.encodings = nn.ModuleList([
            tcnn.Encoding(input_dims, config["encoding"], dtype=torch.float32),
            tcnn.Encoding(input_dims, config["encoding"], dtype=torch.float32)
        ])
        
        # Use metadata from the first one
        self.output_dim = self.encodings[0].n_output_dims
        if include_input:
            self.output_dim += input_dims

    def forward(self, x: torch.Tensor, net_index: int, **kwargs) -> torch.Tensor:
        if self.convertTo01:
            x = (x + 1) * 0.5
        
        encoding_idx = net_index % 2
        encoder = self.encodings[encoding_idx]
        out = encoder(x).float()

        if self.include_input:
            out = torch.cat([x, out], dim=1)
        
        return out

class FrequencyEncoding(Encoding):
    def __init__(self, input_dims, num_frequencies, include_input=False):
        super().__init__(include_input=include_input)
        self.num_frequencies = num_frequencies
        self.output_dim = input_dims * (2 * num_frequencies)

        if include_input:
            self.output_dim += input_dims

        self.input_dim = input_dims
        self.name = self.__class__.__name__

    def forward(self, input, **kwargs):
        b, c = input.shape
        
        assert c * 2 * self.num_frequencies == self.output_dim, \
            f"Output dimension {self.output_dim} does not match expected {c * 2 * self.num_frequencies}"
        
        device = input.device
        freqs = torch.linspace(0, 1, self.num_frequencies, device=device)
        freqs = freqs.view(1, 1, self.num_frequencies)
        m = input.unsqueeze(-1)
        out = torch.cat([torch.sin(m * (2 * torch.pi * freqs)), torch.cos(m * (2 * torch.pi * freqs))], dim=-1).reshape(b, self.output_dim)

        if self.include_input:
            out = torch.cat([input, out], dim=1)

        return out


class FrequencyEncodingNERF(Encoding):
    def __init__(self, input_dims: int, num_frequencies: int, convertTo01: bool = False, include_input: bool = False):
        super().__init__(include_input=include_input)
        self.input_dim      = input_dims
        self.num_frequencies = num_frequencies
        self.output_dim      = input_dims * (num_frequencies * 2 + 1) # +1 for identity

        if include_input:
            self.output_dim += input_dims

        self.convertTo01     = convertTo01
        self.name = self.__class__.__name__

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        x: (B, C) tensor in [0,1)
        returns: (B, C * num_frequencies * 2) [sin,cos] features
        """
        B, C     = x.shape
        device   = x.device
        dtype    = x.dtype

        if self.convertTo01:
            x = (x + 1) * 0.5 # Converts from [-1, 1] to [0, 1]

        # shape (1,1,num_freqs,1): [2^0, 2^1, …, 2^(L-1)]
        freqs = (2 ** torch.arange(self.num_frequencies, device=device, dtype=dtype))\
                    .view(1, 1, self.num_frequencies, 1)

        # shape (1,1,1,2): [0, π/2] to turn sin into cos via phase shift
        phases = torch.tensor([0.0, torch.pi/2], device=device, dtype=dtype)\
                     .view(1, 1, 1, 2)

        # shape (B,C,1,1)
        m = x.view(B, C, 1, 1)

        # compute sin(m * 2^i * π + phase) for both phases
        inp = m * freqs * torch.pi + phases    # (B,C,num_freqs,2)
        enc = torch.sin(inp)                  # (B,C,num_freqs,2)
        enc = enc.reshape(B, C, self.num_frequencies * 2)  # (B,C,num_freqs*2)
        out = torch.cat([x.unsqueeze(-1), enc], dim=-1)

        # flatten to (B, C * num_freqs * 2)
        out = out.reshape(B, C * (self.num_frequencies * 2 + 1))

        if self.include_input:
            out = torch.cat([x, out], dim=1)

        return out


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-8, affine=False):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.scale = nn.Parameter(torch.ones(d))
    def forward(self, x, **kwargs):
        # x: (B, d)
        rms = x.norm(dim=-1, keepdim=True) * (x.shape[-1] ** -0.5)
        y = x / (rms + self.eps)
        return y * self.scale if self.affine else y

class GaussianRFF(Encoding):
    def __init__(self, input_dims: int, m: int,
                 init_sigma: float = 2*math.pi*8, learnable_sigma: bool = False,
                 include_input: bool = False):
        super().__init__(include_input=include_input)
        self.input_dim = input_dims
        B0 = torch.randn(m, input_dims)
        self.register_buffer("B0", B0)
        if learnable_sigma:
            self.log_sigma = nn.Parameter(torch.tensor(math.log(init_sigma)))
        else:
            self.log_sigma = torch.tensor(math.log(init_sigma))
        self.out_rff_dim = 2 * m
        self.output_dim = self.out_rff_dim + (self.input_dim if self.include_input else 0)
        self.rff_norm = RMSNorm(self.out_rff_dim, affine=False)
        self.name = self.__class__.__name__

    def forward(self, x, **kwargs):  # x: (B,C) in [-1,1]
        sigma = self.log_sigma.exp()
        xb = x @ (sigma * self.B0).T
        rff = torch.cat([torch.sin(xb), torch.cos(xb)], dim=-1)  # (B, 2m)
        rff = self.rff_norm(rff)

        return torch.cat([x, rff], dim=-1) if self.include_input else rff


class SphericalHarmonicsTCNN(Encoding):
    """
    Spherical Harmonics encoding using tiny-cuda-nn.

    Expects 3D inputs that represent normalized vectors v transformed into [0,1]^3 as (v + 1) / 2.
    Output dimension is degree^2.
    """
    def __init__(self, input_dims: int = 3, degree: int = 4, convertTo01: bool = False, include_input: bool = False):
        assert _has_tcnn, "tinycudann is not installed. Please install it to use SphericalHarmonicsTCNN."
        super().__init__(include_input=include_input)
        if input_dims != 3:
            raise ValueError("SphericalHarmonicsTCNN expects 3D input.")
        if degree <= 0:
            raise ValueError("SphericalHarmonicsTCNN requires degree > 0.")

        config = {
            "encoding": {
                "otype": "SphericalHarmonics",
                "degree": int(degree),
            }
        }
        self.convertTo01 = convertTo01
        self.input_dim = input_dims
        self.encoding = tcnn.Encoding(input_dims, config["encoding"], dtype=torch.float32)
        self.output_dim = self.encoding.n_output_dims

        if include_input:
            self.output_dim += input_dims

        self.degree = int(degree)
        self.name = self.__class__.__name__

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        if self.convertTo01:
            x = (x + 1) * 0.5

        out = self.encoding(x).float()

        if self.include_input:
            out = torch.cat([x, out], dim=1)

        return out


class DiskLambertianSphereIdentityUnwrapped(Encoding):
    """
    Spherical Harmonics encoding using e3nn.

    Tiny-cuda-nn parity:
      - degree = number of bands N  (max ℓ = N-1)
      - output_dim = N^2
      - ordering: band-major; for each ℓ in [0..N-1], coefficients for m=-ℓ..+ℓ
      - basis: real, orthonormal SH (4π convention)
      - input: x in [-1,1]^2  -> d = normalize(2*x - 1)
    """
    def __init__(self, include_input: bool = False):
        super().__init__(include_input=include_input)
        
        self.input_dim = 2
        self.output_dim = 4 # 2 for lower hemisphere, 2 for upper hemisphere
        if include_input:
            self.output_dim += self.input_dim
        self.name = self.__class__.__name__

    def forward(self, x, **kwargs):
        lower_hemisphere = x < -1.0
        twodisks = torch.zeros((x.shape[0], 4), device=x.device, dtype=x.dtype)
        twodisks[lower_hemisphere, 0:2] = x[lower_hemisphere] + 5.0
        twodisks[~lower_hemisphere, 2:4] = x[~lower_hemisphere]

        if self.include_input:
            twodisks = torch.cat([x, twodisks], dim=1)

        return twodisks


# Works as small MLP for encoding inputs
class LearnableEncoding(Encoding):
    def __init__(self, input_dim: int, output_dim: int, include_input: bool = False):
        super().__init__(include_input=include_input)
        self.input_dim = input_dim
        self.output_dim = output_dim
        if include_input:
            self.output_dim += input_dim
        self.name = self.__class__.__name__

        self.fc = nn.Linear(input_dim, output_dim)

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        out = self.fc(x)
        if self.include_input:
            out = torch.cat([x, out], dim=1)
        return out


class TimestepEncoding(Encoding):
    def __init__(self, input_dim: int, output_dim: int, max_period: int = 10000, include_input: bool = False):
        """
        Sinusoidal timestep embedding similar to the positional encodings in transformers.
        
        Args:
            input_dim: The dimension of the input timesteps (e.g., 1 for single timestep, 2 for two time variables)
            output_dim: The dimension of the output embedding (should be divisible by input_dim)
            max_period: Controls the minimum frequency of the embeddings
        """
        super().__init__(include_input=include_input)
        if output_dim % input_dim != 0:
            raise ValueError(f"output_dim ({output_dim}) must be divisible by input_dim ({input_dim})")
        
        self.input_dim = input_dim
        self.output_dim = output_dim

        if include_input:
            self.output_dim += input_dim

        self.max_period = max_period
        self.name = self.__class__.__name__

    def forward(self, timesteps: torch.Tensor, **kwargs) -> torch.Tensor:
        B, C = timesteps.shape
        
        if C != self.input_dim:
            raise ValueError(f"Expected input dimension {self.input_dim}, got {C}")
        
        dim_per_channel = self.output_dim // self.input_dim
        half = dim_per_channel // 2
        
        freqs = torch.exp(
            -math.log(self.max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=timesteps.device)
        
        embeddings = []
        for i in range(self.input_dim):
            t = timesteps[:, i]
            args = t[:, None].float() * freqs[None]
            embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
            
            if dim_per_channel % 2:
                embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
            
            embeddings.append(embedding)
        
        out = torch.cat(embeddings, dim=-1)

        if self.include_input:
            out = torch.cat([timesteps, out], dim=1)

        return out


class FourierEncoding(Encoding):
    def __init__(self, input_dims: int, start: int = 0, stop: int = 8, step: int = 1, include_input: bool = False):
        super().__init__(include_input=include_input)
        self.input_dim = input_dims
        self.start = start
        self.stop = stop
        self.step = step
        self.num_frequencies = len(range(start, stop, step))
        identity_dim = input_dims if include_input else 0
        self.output_dim = input_dims * self.num_frequencies * 2 + identity_dim
        self.name = self.__class__.__name__

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        _, C = x.shape
        device = x.device
        dtype = x.dtype

        freqs = torch.arange(self.start, self.stop, self.step, device=device, dtype=dtype)
        w = 2.0**freqs * 2 * torch.pi
        w = w.unsqueeze(0).repeat(1, C)
        
        h = x.repeat_interleave(len(freqs), dim=1)
        
        h = w * h
        fourier_features = torch.cat([torch.sin(h), torch.cos(h)], dim=1)

        if self.include_input:
            return torch.cat([x, fourier_features], dim=1)
        else:
            return fourier_features


class OneHotEncoding(Encoding):
    def __init__(self, input_dims: int, num_classes: int, include_input: bool = False):
        super().__init__(include_input=include_input)
        self.input_dim = input_dims
        self.num_classes = num_classes
        self.output_dim = input_dims * num_classes
        if include_input:
            self.output_dim += input_dims
        self.name = self.__class__.__name__

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        b, c = x.shape
        onehot = torch.zeros((b, c * self.num_classes), device=x.device, dtype=x.dtype)
        for i in range(c):
            indices = x[:, i].long()
            onehot[torch.arange(b), i * self.num_classes + indices] = 1.0

        if self.include_input:
            onehot = torch.cat([x, onehot], dim=1)

        return onehot


class EncodingConcat(Encoding):
    def __init__(self, encodings: list[Encoding]):
        super().__init__()
        self.encodings = nn.ModuleList(encodings)  # Use ModuleList for proper device handling
        self.input_dim = sum(enc.input_dim for enc in encodings)
        self.output_dim = sum(enc.output_dim for enc in encodings)
        self.n_encodings = len(encodings)
        self.input_dims = [enc.input_dim for enc in encodings]
        self.name = self.__class__.__name__
    def forward(self, cat_input, **kwargs):
        i_dim = 0
        output = []
        for enc in self.encodings:
            enc_input = cat_input[:, i_dim:i_dim+enc.input_dim]
            enc_output = enc(enc_input, **kwargs)
            output.append(enc_output)
            i_dim += enc.input_dim
        return torch.cat(output, dim=-1)
    
    def __str__(self):
        return f"{self.name}(input_dim={self.input_dim}, output_dim={self.output_dim})\n\t└-> [{', '.join(str(enc) for enc in self.encodings)}]"


class EncodingComposite(Encoding):
    def __init__(self, samples_encoding: Encoding, time_encoding: Encoding = None, condition_encoding: Encoding = None, channel_encoding: Encoding = None):
        super().__init__()

        encodings_list = [samples_encoding]
        if time_encoding is not None:
            encodings_list.append(time_encoding)
        if condition_encoding is not None:
            encodings_list.append(condition_encoding)
        if channel_encoding is not None:
            encodings_list.append(channel_encoding)
        self.encodings = nn.ModuleList(encodings_list)  # Use ModuleList for proper device handling

        self.input_dim = sum(enc.input_dim for enc in self.encodings)
        self.output_dim = sum(enc.output_dim for enc in self.encodings)
        self.n_encodings = len(self.encodings)
        self.name = self.__class__.__name__

    # Order -> samples, time, condition (skips any if not present)
    def forward(self, inputs, **kwargs):
        assert len(self.encodings) == len(inputs), f"Number of inputs {len(inputs)} must match number of encodings {len(self.encodings)}"
        encoded_inputs = []
        for i, enc in enumerate(self.encodings):
            encoded_inputs.append(enc(inputs[i], **kwargs))
        return torch.cat(encoded_inputs, dim=-1)

    def __str__(self):
        return f"{self.name}(input_dim={self.input_dim}, output_dim={self.output_dim})\n\t└-> [{', '.join(str(enc) for enc in self.encodings)}]"

