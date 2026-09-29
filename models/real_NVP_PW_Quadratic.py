import re
import torch
from torch import nn
import numpy as np

from models.encoding import AlternatingDenseGridEncoding, EncodingComposite, EncodingConcat, FrequencyEncodingNERF, HashGridEncoding, DenseGridEncoding, IdentityEncoding, Learnable2DFeatureEncoding, OneBlobEncodingTCNN, OneHotEncoding, SphericalHarmonicsTCNN

class RealNVP_PW_Quadratic(nn.Module):
    def __init__(self, 
                 samples_dim, 
                 condition_dim=0, 
                 L=4, 
                 n_layers=5, 
                 h_dim=64, 
                 activation="silu", 
                 num_bins=128, 
                 samples_enc="OneBlob",
                 condition_enc="OneBlob",
                 channel_conditioning=False,
                 hemisphere_conditioning=False,
                 **kwargs):
        super().__init__()

        assert L % 2 == 0, "Number of coupling layers L must be even."
        assert samples_dim % 2 == 0, "Sample dimension must be even."

        mask = torch.tensor([0, 1] * (L // 2))
        self.mask = nn.Parameter(mask, requires_grad=False)

        self.activation = activation
        self.h_dim = h_dim
        self.n_layers = n_layers
        self.num_bins = num_bins
        
        def _parse_encoding_parts(enc_spec):
            if enc_spec is None:
                return []
            if isinstance(enc_spec, (list, tuple)):
                return [str(item).strip() for item in enc_spec if str(item).strip()]
            enc_spec = str(enc_spec).strip()
            if not enc_spec:
                return []
            if "+" in enc_spec or "," in enc_spec:
                parts = re.split(r"[+,]", enc_spec)
                return [p.strip() for p in parts if p.strip()]
            return [enc_spec]

        def _parse_name_dim(part):
            match = re.fullmatch(r"\s*([A-Za-z0-9_]+)\s*(?:[:(]\s*(\d+)\s*\)?)?\s*", part)
            if not match:
                raise ValueError(f"Invalid encoding spec: '{part}'")
            name = match.group(1)
            dim = match.group(2)
            return name, (int(dim) if dim is not None else None)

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

        def _build_composite_encoding(enc_spec, input_dim, convert_to_01=False):
            parts = _parse_encoding_parts(enc_spec)
            if not parts:
                return None
            if len(parts) == 1:
                name, dim = _parse_name_dim(parts[0])
                if dim is not None and dim != input_dim:
                    raise ValueError(f"{name} expects input_dim {dim}, got {input_dim}")
                return _build_encoding(name, input_dim, convert_to_01=convert_to_01)

            encs = []
            dims = []
            for part in parts:
                name, dim = _parse_name_dim(part)
                if dim is None:
                    raise ValueError(
                        f"Composite encoding requires explicit dims, e.g. 'DenseGrid(3)+OneBlob(1)'. Got '{enc_spec}'."
                    )
                dims.append(dim)
                encs.append(_build_encoding(name, dim, convert_to_01=convert_to_01))

            if sum(dims) != input_dim:
                raise ValueError(
                    f"Composite encoding dims {dims} sum to {sum(dims)} but input_dim is {input_dim}"
                )
            return EncodingConcat(encs)

        # Build samples encoding (stored as local var, not self attribute, to avoid duplicate state_dict keys)
        samples_encoding = _build_composite_encoding(samples_enc, samples_dim // 2, convert_to_01=False)
        if samples_encoding is None:
            raise ValueError(f"Unknown samples encoding: {samples_enc}")

        self.samples_dim = samples_dim

        # Build condition encoding (stored as local var to avoid duplicate state_dict keys)
        condition_encoding = None
        if condition_dim > 0:
            condition_encoding = _build_composite_encoding(condition_enc, condition_dim, convert_to_01=True)
            if condition_encoding is None:
                raise ValueError(f"Unknown condition encoding: {condition_enc}")

        if hemisphere_conditioning:
            cond_list = []
            if condition_encoding is not None:
                if isinstance(condition_encoding, EncodingConcat):
                    cond_list.extend(list(condition_encoding.encodings))
                else:
                    cond_list.append(condition_encoding)

            cond_list.append(OneHotEncoding(1, num_classes=2))
            condition_encoding = EncodingConcat(cond_list)

        if channel_conditioning:
            cond_list = []
            if condition_encoding is not None:
                if isinstance(condition_encoding, EncodingConcat):
                    cond_list.extend(list(condition_encoding.encodings))
                else:
                    cond_list.append(condition_encoding)

            cond_list.append(OneHotEncoding(1, num_classes=3))
            condition_encoding = EncodingConcat(cond_list)

        self._hemisphere_conditioning = bool(hemisphere_conditioning)
        self._channel_conditioning = bool(channel_conditioning)
        # Store condition_dim for __str__ method (don't store module ref to avoid duplicate state_dict keys)
        self._condition_dim = condition_encoding.input_dim if condition_encoding is not None else 0
        
        # EncodingComposite owns both encodings - this is the single source of truth for state_dict
        self.encoding = EncodingComposite(samples_encoding, condition_encoding=condition_encoding)
        self._condition_idx = 1 if condition_encoding is not None else None
        
        self.net = nn.ModuleList([self.create_network(self.h_dim, self.n_layers, self.activation) for _ in range(len(mask))])

        for i in range(len(self.mask)):
            self.net[i].apply(self._init_layer)

    def __str__(self):
        return f"RealNVP_PW_Quadratic(net={self.net}, samples_dim={self.samples_dim}, condition_dim={self._condition_dim}), \
            encoding={self.encoding}"
    
    def create_network(self, h_dim, n_layers, activation):
        if activation == "silu":
            act = nn.SiLU()
        elif activation == "relu":
            act = nn.ReLU()
        elif activation == "elu":
            act = nn.ELU()
        elif activation == "leaky_relu":
            act = nn.LeakyReLU(negative_slope=0.2)
        else:
            raise ValueError(f"Unknown activation function: {activation}")
        
        layers = []
        layers.append(nn.Linear(self.encoding.output_dim, h_dim))  # Input layer with time and radius
        layers.append(act)
        for _ in range(n_layers):
            layers.append(nn.Linear(h_dim, h_dim))
            layers.append(act)
        layers.append(nn.Linear(h_dim, 2 * self.num_bins + 1))  # Output layer
        layers.append(nn.Tanh())
        return nn.Sequential(*layers)

    def _init_layer(self, m):
        if isinstance(m, nn.Linear):
            if self.activation in ("silu","elu"):
                nn.init.xavier_uniform_(m.weight, gain=1.0)
            elif self.activation == "leaky_relu":
                nn.init.kaiming_uniform_(m.weight, nonlinearity='leaky_relu')
            else:  # relu
                nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
            nn.init.zeros_(m.bias)

    def initialize(self):
        for i in range(len(self.mask)):
            self.net[i].apply(RealNVP_PW_Quadratic.init_weights)   

    def init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight, gain=0.5)
            nn.init.zeros_(m.bias)


    def _encode_condition(self, c):
        if c is None or self._condition_idx is None:
            return None
        return self.encoding.encodings[self._condition_idx](c)

    def forward_step(self, x, net_index, c_encoded=None):
        assert net_index >= 0 and net_index < len(self.net), "net_index out of range"
        x_enc = self.encoding.encodings[0](x, net_index=net_index)
        if c_encoded is not None:
            x_enc = torch.cat([x_enc, c_encoded], dim=-1)
        return self.net[net_index](x_enc).float() 


    def f(self, x, c=None):
        log_det_J = x.new_zeros(x.shape[0])
        z = x
        
        c_encoded = self._encode_condition(c)
        for i in range(len(self.net)):
            _, C = z.size()
            if self.mask[i]:
                (on, off) = z.split(C//2, dim=1)
            else:
                (off, on) = z.split(C//2, dim=1)

            q_tilde = self.forward_step(off, i, c_encoded)
            q_tilde = q_tilde.unsqueeze(1).repeat(1, on.shape[1], 1)
            on, current_log_det_J = RealNVP_PW_Quadratic.piecewise_quadratic_transform(on, q_tilde)
            if self.mask[i]:
                z = torch.cat([on, off], dim = 1)
            else:
                z = torch.cat([off, on], dim = 1)
            log_det_J += current_log_det_J

        return z, log_det_J

    def g(self, z, c=None):
        x = z
        c_encoded = self._encode_condition(c)
        for i in reversed(range(len(self.net))):
            _, C = z.size()
            if self.mask[i]:
                (on, off) = x.split(C//2, dim=1)
            else:
                (off, on) = x.split(C//2, dim=1)

            q_tilde = self.forward_step(off, i, c_encoded)
            q_tilde = q_tilde.unsqueeze(1).repeat(1, on.shape[1], 1)
            on, _ = RealNVP_PW_Quadratic.piecewise_quadratic_inverse_transform(
                on, q_tilde, compute_jacobian=False
            )
            if self.mask[i]:
                x = torch.cat([on, off], dim = 1)
            else:
                x = torch.cat([off, on], dim = 1)
        return x

    def g_log_prob(self, z, c=None):
        x = z
        log_det_J = x.new_zeros(x.shape[0])
        c_encoded = self._encode_condition(c)
        for i in reversed(range(len(self.net))):
            _, C = z.size()
            if self.mask[i]:
                (on, off) = x.split(C//2, dim=1)
            else:
                (off, on) = x.split(C//2, dim=1)

            q_tilde = self.forward_step(off, i, c_encoded)
            q_tilde = q_tilde.unsqueeze(1).repeat(1, on.shape[1], 1)
            on, current_log_det_J = RealNVP_PW_Quadratic.piecewise_quadratic_inverse_transform(
                on, q_tilde, compute_jacobian=True
            )
            log_det_J += current_log_det_J
            if self.mask[i]:
                x = torch.cat([on, off], dim = 1)
            else:
                x = torch.cat([off, on], dim = 1)
        return x, log_det_J

    def forward(self, x, c=None):
        return self.log_prob(x, c)

    def log_prob(self, x, c=None):
        z, logp = self.f(x, c)
        return logp
    
    def sample(self, num_samples, c=None, device="cpu"):
        z = torch.rand(num_samples, self.samples_dim, device=device)
        x = self.g(z, c)
        return x

    def sample_logprob(self, num_samples, c=None, device="cpu"):
        z = torch.rand(num_samples, self.samples_dim, device=device)
        x, log_prob = self.g_log_prob(z, c)
        return x, -log_prob # negative because the log prob of the prior is zero, so the log prob of the sample is just the negative log det of the jacobian of the inverse transform

    """Implementation of the piecewise quadratic coupling cell
    This means that the *variable transform* is piecewise-linear.
    """


    def modified_softmax (v,w):
        v=torch.exp(v)
        vnorms=torch.cumsum(torch.mul((v[:,:,:-1]+v[:,:,1:])/2,w),axis=-1)
        vnorms_tot=vnorms[:, :, -1].clone() 
        return torch.div(v,torch.unsqueeze(vnorms_tot,axis=-1)) 


    def piecewise_quadratic_transform(x, wv_tilde, compute_jacobian=True):
        """Apply an element-wise piecewise-quadratic transformation to some variables
        Parameters
        ----------
        x : torch.Tensor
            a tensor with shape (N,k) where N is the batch dimension while k is the
            dimension of the variable space. This variable spans the k-dimensional unit
            hypercube
        wv_tilde: torch.Tensor
            is a tensor with shape (N,k,2b+1) where b is the number of bins.
            This contains the un-normalized widths and heights of the bins of the piecewise-constant 
            PDF for dimension k,
            i.e. q_tilde lives in all of R and we don't impose a constraint on their sum yet.
            Normalization is imposed in this function using a modified softmax.
        compute_jacobian : bool, optional
            determines whether the jacobian should be compute or None is returned
        Returns
        -------
        tuple of torch.Tensor
            pair `(y,j)`.
            - `y` is a tensor with shape (N,k) living in the k-dimensional unit hypercube
            - `j` is the jacobian of the transformation with shape (N,) if compute_jacobian==True, else None.
        """
        logj = None

        v_tilde=wv_tilde[:,:,:int(np.ceil(wv_tilde.shape[2]/2))]
        w_tilde=wv_tilde[:,:,v_tilde.shape[2]:]
        N, k, b = w_tilde.shape
        Nx, kx = x.shape
        assert N == Nx and k == kx, f"Shape mismatch between x {x.shape} and wv_tilde {wv_tilde.shape}"
        
        w=torch.exp(w_tilde)
        wsum = torch.cumsum(w, axis=-1) 
        wnorms = torch.unsqueeze(wsum[:, :, -1], axis=-1) 
        w = w/wnorms
        wsum=wsum/wnorms
        wsum_shift=torch.cat((torch.zeros([wsum.shape[0],wsum.shape[1],1]).to(wsum.device, wsum.dtype),wsum),axis=-1)
        
        v=RealNVP_PW_Quadratic.modified_softmax(v_tilde, w)
        
        #tensor of shape (N,k,b+1) with 0 entry if x is smaller than the cumulated w and 1 if it is bigger
        #this is used to find the bin with the number mx in which x lies; for this, the sum of the bin 
        #widths w has to be smaller to the left and bigger to the right
        finder=torch.where(wsum>torch.unsqueeze(x,axis=-1),torch.zeros_like(wsum),torch.ones_like(wsum))
        eps = torch.finfo(wsum.dtype).eps
        #the bin number can be extracted by finding the last index for which finder is nonzero. As wsum 
        #is increasing, this can be found by searching for the maximum entry of finder*wsum. In order to 
        #get the right result when x is in the first bin and finder is everywhere zero, a small first entry 
        #is added
        mx=torch.unsqueeze(  #we need to unsqueeze for later operations
            torch.argmax( #we search for the maximum in order to find the last bin for which x was greater than wsum
                torch.cat((torch.ones([wsum.shape[0],wsum.shape[1],1]).to(wsum.device, wsum.dtype)*eps,finder*wsum),
                        axis=-1),  #we add an offset to ensure that if x is in the first bin, a maximal argument is found 
                axis=-1), 
            axis=-1)
    
        # x is in the mx-th bin: x \in [0,1],
        # mx \in [[0,b-1]], so we clamp away the case x == 1
        mx = torch.clamp(mx, 0, b - 1).to(torch.long)
        # Need special error handling because trying to index with mx
        # alpha (element of [0.,1], the position of x in its bin)
        # gather collects the cumulated with of all bins until the one in which x lies
        # alpha=(x- Sum_(k=0)^(i-1) w_k)/w_b for x in bin b
        alphas=torch.div((x-torch.squeeze(torch.gather(wsum_shift,-1,mx),axis=-1)),
                            torch.squeeze(torch.gather(w,-1,mx),axis=-1))
        
        #vw_i= (v_i+1 - v_i)w_i/2 where i is the bin index
        vw=torch.cat((torch.zeros([v.shape[0],v.shape[1],1]).to(wsum.device, wsum.dtype),
                                    torch.cumsum(torch.mul((v[:,:,:-1]+v[:,:,1:])/2,w),axis=-1)),axis=-1)
        
        #quadratic term
        out_1=torch.mul((alphas**2)/2,torch.squeeze(torch.mul(torch.gather(v,-1, mx+1)-torch.gather(v,-1, mx),
                                                            torch.gather(w,-1,mx)),axis=-1))
        
        #linear term
        out_2=torch.mul(torch.mul(alphas,torch.squeeze(torch.gather(v,-1,mx),axis=-1)),
                                torch.squeeze(torch.gather(w,-1,mx),axis=-1))
        
        #constant
        out_3= torch.squeeze(torch.gather(vw,-1,mx),axis=-1)
        
        
        out=out_1+out_2+out_3
        
        #the derivative of this transformation is the linear interpolation between v_i-1 and v_i at alpha
        #the jacobian is the product of all linear interpolations
        if compute_jacobian:
            # Compute interpolated values with numerical stability
            eps = torch.finfo(v.dtype).eps
            interpolated = torch.lerp(
                torch.squeeze(torch.gather(v,-1,mx),axis=-1),
                torch.squeeze(torch.gather(v,-1,mx+1),axis=-1),
                alphas
            )
            # Clamp to ensure values are in a stable range before taking log
            # Prevent both underflow (→ NaN) and overflow (→ +inf)
            interpolated = torch.clamp(interpolated, min=eps, max=1e6)
            
            # Use log-sum instead of log-prod for better numerical stability
            # log(prod(x)) = sum(log(x))
            logj = torch.sum(torch.log(interpolated), axis=-1)
        
        # Regularization: points must be strictly within the unit hypercube
        # Use the dtype information from pytorch
        eps = torch.finfo(out.dtype).eps
        out = out.clamp(
            min=eps,
            max=1. - eps
        )
        return out, logj


    def piecewise_quadratic_inverse_transform(y, wv_tilde, compute_jacobian=True):
        """
        Apply the inverse of an element-wise piecewise-linear transformation to some variables
        Parameters
        ----------
        y : torch.Tensor
            a tensor with shape (N,k) where N is the batch dimension while k is the
            dimension of the variable space. This variable span the k-dimensional unit
            hypercube
        wv_tilde: torch.Tensor
            is a tensor with shape (N,k,2b+1) where b is the number of bins.
            This contains the un-normalized widths and heights of the bins of the piecewise-constant PDF for dimension k,
            i.e. q_tilde lives in all of R and we don't impose a constraint on their sum yet.
            Normalization is imposed in this function using a modified softmax.
            
        compute_jacobian : bool, optional
            determines whether the jacobian should be compute or None is returned
        Returns
        -------
        tuple of torch.Tensor
            pair `(x,j)`.
            - `x` is a tensor with shape (N,k) living in the k-dimensional unit hypercube
            - `j` is the jacobian of the transformation with shape (N,) if compute_jacobian==True, else None.
        """
        
        logj = None

        # TODO do a bottom-up assesment of how we handle the differentiability of variables
        
        v_tilde=wv_tilde[:,:,:int(np.ceil(wv_tilde.shape[2]/2))]
        w_tilde=wv_tilde[:,:,v_tilde.shape[2]:]
        N, k, b = w_tilde.shape
        
        Nx, kx = y.shape
        assert N == Nx and k == kx, "Shape mismatch"
        
        w=torch.exp(w_tilde)
        wsum = torch.cumsum(w, axis=-1) 
        wnorms = torch.unsqueeze(wsum[:, :, -1], axis=-1) 
        w = w/wnorms
        wsum=wsum/wnorms
        wsum_shift=torch.cat((torch.zeros([wsum.shape[0],wsum.shape[1],1]).to(wsum.device, wsum.dtype),wsum),axis=-1)
        
        v=RealNVP_PW_Quadratic.modified_softmax(v_tilde, w)
        
        #need to find the bin number for each of the y/x
        #-> find the last bin such that y is greater than the constant of the quadratic equation
        
        #vw_i= (v_i+1 - v_i)w_i/2 where i is the bin index. VW is the constant of the quadratic equation
        vw=torch.cat((torch.zeros([v.shape[0],v.shape[1],1]).to(wsum.device, wsum.dtype),
                                    torch.cumsum(torch.mul((v[:,:,:-1]+v[:,:,1:])/2,w),axis=-1)),axis=-1)
        # finder is contains 1 where y is smaller then the constant and 0 if it is greater
        finder=torch.where(vw>torch.unsqueeze(y,axis=-1),torch.zeros_like(vw),torch.ones_like(vw))
        eps = torch.finfo(vw.dtype).eps
        #the bin number can be extracted by finding the last index for which finder is nonzero. As vw 
        #is increasing, this can be found by searching for the maximum entry of finder*vw. In order to 
        #get the right result when y is in the first bin and finder is everywhere zero, a small first entry 
        #is added and mx is reduced by one to account for the shift.
        mx=torch.unsqueeze(
            torch.argmax(#we search for the maximum in order to find the last bin for which y was greater than vw
                torch.cat((torch.ones([vw.shape[0],vw.shape[1],1]).to(vw.device, vw.dtype)*eps,finder*(vw+1)),axis=-1),
                axis=-1), #we add an offset to ensure that if x is in the first bin, a maximal argument is found
            axis=-1)-1 # we substract -1 to account for the offset
        
        # x is in the mx-th bin: x \in [0,1],
        # mx \in [[0,b-1]], so we clamp away the case x == 1
        edges = torch.clamp(mx, 0, b - 1).to(torch.long)
        
        # Need special error handling because trying to index with mx
        #solve quadratic equation
        
        #prefactor of quadratic term
        a=torch.squeeze(torch.mul(torch.gather(v,-1, edges+1)-torch.gather(v,-1, edges),
                                                            torch.gather(w,-1,edges)),axis=-1)
        #prefactor of linear term
        b=torch.mul(torch.squeeze(torch.gather(v,-1,edges),axis=-1),torch.squeeze(torch.gather(w,-1,edges),axis=-1))
        #constant - y
        c= torch.squeeze(torch.gather(vw,-1,edges),axis=-1)-y
        
        #ensure that division by zero is taken care of
        eps = torch.finfo(a.dtype).eps
        a=torch.where(torch.abs(a)<eps,eps*torch.ones_like(a),a)
        
        d = (b**2) - (2*a*c)
        # Numerical safeguard: very small negative discriminants can appear in
        # large batched inverse calls due to floating-point error.
        d = torch.clamp(d, min=0.0)
        
        # find two solutions
        sol1 = (-b-torch.sqrt(d))/(a)
        sol2 = (-b+torch.sqrt(d))/(a)
        
        # choose solution which is in the allowed range
    
        sol=torch.where((sol1>=0)&(sol1<1), sol1, sol2)
        
        eps = torch.finfo(sol.dtype).eps
        
        
        sol = sol.clamp(
            min=eps,
            max=1. - eps
        )
        
        #the solution is the relative position inside the bin. This can be
        #converted to the absolute position by adding the sum of the bin widths up to this bin
        x=torch.mul(torch.squeeze(torch.gather(w,-1,edges),axis=-1), sol)+torch.squeeze(torch.gather(wsum_shift,-1,edges),axis=-1)
        
        eps = torch.finfo(x.dtype).eps
        
        x = x.clamp(
            min=eps,
            max=1. - eps
        )
        
        if compute_jacobian:
            logj =-torch.squeeze(torch.log(
                torch.unsqueeze(torch.prod(#we have to take the product of the jacobian of all dimensions
                    torch.lerp(torch.squeeze(torch.gather(v,-1,edges),axis=-1),torch.squeeze(torch.gather(v,-1,edges+1),
                                                                                            axis=-1),sol),
                    axis=-1), #linear extrapolation between sol, edges and edges+1 gives the jacobian of the forward transformation. The prefactor of -1 is the log of the jacobian of the inverse
                axis=-1)),
            axis=-1)
        
        return x.detach(), logj


class RealNVP_PW_Quadratic_TCNN(RealNVP_PW_Quadratic):
    def __str__(self):
        return f"RealNVP_PW_Quadratic_TCNN(net={self.net}, samples_dim={self.samples_dim}, condition_dim={self._condition_dim}), \
            encoding={self.encoding}"
    
    def create_network(self, h_dim, n_layers, activation):
        import tinycudann as tcnn
        network_dict = {
            "otype": "FullyFusedMLP" if h_dim <= 128 else "CutlassMLP",
            "activation": activation,
            "n_neurons": h_dim,
            "n_hidden_layers": n_layers,
            "output_activation": "Tanh",
        }

        return tcnn.Network(
            n_input_dims=self.encoding.output_dim,
            n_output_dims=2 * self.num_bins + 1,
            network_config=network_dict
        )
