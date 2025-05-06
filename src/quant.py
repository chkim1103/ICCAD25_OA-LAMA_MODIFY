from sympy import Q
import torch
from torch import nn
from functools import partial
from bitsandbytes.functional import quantize_fp4, dequantize_fp4
import matplotlib.pyplot as plt
plt.ion()

# Fake round from S1E5M10 to S1E5M2
# Direct Cast into FP8 instead of affine mapping
@torch.no_grad()
def fake_quantize_quarter_E5M2(w: torch.tensor) -> torch.tensor:
    # Sign:     1000 0000 0000 0000 HEX: 0x8000
    # Exponent: 0111 1100 0000 0000 HEX: 0x7C00
    # Mantissa: 0000 0011 1111 1111 HEX: 0x03FF
    assert w.dtype == torch.float16
    w = w.view(torch.int16).cuda()
    # FP16: S1E5M10
    # FP8 : S1E5M2
    mantissa = w & 0x03FF
    roundFloat = (((mantissa << 2) & 0x03FF) + 0x3C00).clone().view(torch.float16).cuda()
    roundingBits = (torch.round(roundFloat) - 1).to(dtype=torch.int16)
    mantissa = ((mantissa >> 8) + roundingBits) << 8

    w = (w & 0xFC00) + mantissa
    return w.view(torch.float16)

# Fake round from S1E5M10 to S1E4M3
# Direct Cast into FP8 instead of affine mapping
def fake_quantize_quarter_E4M3(w: torch.tensor) -> torch.tensor:
    # Ref: https://www.h-schmidt.net/FloatConverter/IEEE754.html
    # Sign:     1000 0000 0000 0000 HEX: 0x8000
    # Exponent: 0111 1100 0000 0000 HEX: 0x7C00
    # Mantissa: 0000 0011 1111 1111 HEX: 0x03FF
    assert w.dtype == torch.float16
    # Maximum number of FP8 E4M3 should be (0 1111 111) = 480
    w = w.cuda()
    w = torch.clamp(w, -480, 480)

    # Manipulate bits
    w = w.view(torch.int16)
    # print in hex
    # First round mantissa
    # Need consider rounding case
    # Just construct a float16 to see whether to round 1 bits
    mantissa = w & 0x03FF
    roundFloat = (((mantissa << 3) & 0x03FF) + 0x3C00).clone().view(torch.float16).cuda()
    roundingBits = (torch.round(roundFloat) - 1).to(dtype=torch.int16)
    mantissa = ((mantissa >> 7) + roundingBits) << 7

    # Deal with subnormal value
    # Round exponent in [-6, 8] + 15 = [9, 23]
    # Ref: https://arxiv.org/pdf/2209.05433.pdf
    # Min normal value:     0 0001 000 = 2^-6
    # Min Submormal Value:  0 0000 001 = 2^-9
    exponent = (w & 0x7C00) >> 10
    subNormalMask = (exponent - 15) < -6
    subNormal_min = torch.tensor(2**(-9), dtype=torch.float16, device='cuda')
    w = w.view(torch.float16)
    w[subNormalMask] = torch.round(w[subNormalMask] / subNormal_min).to(dtype=torch.int16) * subNormal_min
    
    # Deal with normal value
    w = w.view(torch.int16)
    exponent = torch.clamp(exponent, 9, 23)
    exponent = exponent << 10
    w[~subNormalMask] = (w[~subNormalMask] & 0x8000) + mantissa[~subNormalMask] + exponent[~subNormalMask]
    return w.view(torch.float16)

# Wrapper function for weight quantization
# Continous number of channel_group channels share the same quantization setup
@torch.no_grad()
def quantize_tensor_channel_group(W: torch.tensor, n_bits, group_size, tiling, sym, channel_group=1, clip_ratio=1.0, exponential=False, scale = None, threshold = None, quant_type="int") -> torch.tensor:
    assert W.is_contiguous(), "Input tensor is not contiguous"
    assert n_bits < 16

    if group_size > 0:
        assert W.shape[-1] % group_size == 0

    # group_size = 0 is per-channel quantization.
    if group_size == 0:
        W = quantize_tensor(W, n_bits=n_bits, group_size=0, tiling=tiling, sym=sym, exponential=exponential)
    else:
        W = quantize_tensor(W, n_bits=n_bits, group_size=group_size, tiling=tiling, sym=sym, exponential=exponential, scale = scale, threshold = threshold)


    return W.contiguous()

# Basic tool function for quantization
# w: input tensor. should be either grouped with group_size = 0 or group_size > 0
# n_bits: mapped data format width
# group_size: quantization granularity
# tiling: abandoned options for block-wise (e.g., 16x16) granularity
# sym: symmetric quantization
# clip_ratio: clip the maximum value of absmax. Not used in bitsandbytes kernels.
# exponential: exponent-only data format, not used in Atom
# quant_type: ["int", "fp"] choosing from uniform/non-uniform quantization
@torch.no_grad()
def quantize_tensor(w: torch.tensor, n_bits, group_size, tiling, sym, clip_ratio=1.0, exponential=False, scale = None, threshold = None, quant_type="int") -> torch.tensor:
    savedShape = w.shape
    w = w.squeeze()

    assert quant_type == "int", "Options should be in [int, fp]"

    if exponential:            
        group_num = savedShape[-1] // group_size

        w = w.view(-1,group_num,group_size)

        #W4A4
        if threshold > 0:# outlier group
            w[:,-threshold:,-1] *= (torch.tensor(.5).bfloat16() ** (2))
            grouped_max_data = w[:,-threshold:].abs().amax(dim=-1)
            shared_exponent = 13 - (grouped_max_data.view(torch.int16) >> 10).unsqueeze(-1)
            group_shift = (shared_exponent.clamp(min=scale,max=scale + 15))

            w[:,-threshold:, 8:-1] *= (torch.tensor(2.).bfloat16() ** (group_shift + 4))
            w[:,-threshold:,:8   ] *= (torch.tensor(2.).bfloat16() ** (group_shift + 3))
            w[:,-threshold:,-1:  ] *= (torch.tensor(2.).bfloat16() ** (group_shift + 8))
            
            w[:,-threshold:      ] = w[:,-threshold:].round()
            w[:,-threshold:, 8:-1] = w[:,-threshold:, 8:-1].clamp((-2**(4-1)),(2**(4-1)-1))
            w[:,-threshold:,:8   ] = w[:,-threshold:,:8   ].clamp((-2**(3-1)),(2**(3-1)-1))
            w[:,-threshold:,-1:  ] = w[:,-threshold:,-1:  ].clamp((-2**(8-1)),(2**(8-1)-1))
            
            w[:,-threshold:, 8:-1] *= (torch.tensor(.5).bfloat16() ** (group_shift + 4))
            w[:,-threshold:,:8   ] *= (torch.tensor(.5).bfloat16() ** (group_shift + 3))
            w[:,-threshold:,-1:  ] *= (torch.tensor(.5).bfloat16() ** (group_shift + 6))
        if threshold == 0:
            grouped_max_data = w.abs().amax(dim=-1)
            shared_exponent = 13 - (grouped_max_data.view(torch.int16) >> 10)
            group_shift = (shared_exponent.clamp(min=scale,max=scale + 15)).unsqueeze(-1)
            
            w[:,:, 4:] *= (torch.tensor(2.).bfloat16() ** (group_shift + 4))
            w[:,:,:4 ] *= (torch.tensor(2.).bfloat16() ** (group_shift + 3))
            w[:,:    ]  = w[:,:].round()
            w[:,:, 4:]  = w[:,:, 4:].clamp((-2**(4-1)),(2**(4-1)-1))
            w[:,:,:4 ]  = w[:,:,:4 ].clamp((-2**(3-1)),(2**(3-1)-1)) 
            w[:,:, 4:] *= (torch.tensor(.5).bfloat16() ** (group_shift + 4))
            w[:,:,:4 ] *= (torch.tensor(.5).bfloat16() ** (group_shift + 3))
        if threshold < group_num and threshold != 0:# normal group
            grouped_max_data = w[:,:-threshold].abs().amax(dim=-1)
            shared_exponent = 13 - (grouped_max_data.view(torch.int16) >> 10)
            group_shift = (shared_exponent.clamp(min=scale,max=scale + 15)).unsqueeze(-1)
            
            w[:,:-threshold, 4:] *= (torch.tensor(2.).bfloat16() ** (group_shift + 4))
            w[:,:-threshold,:4 ] *= (torch.tensor(2.).bfloat16() ** (group_shift + 3))
            w[:,:-threshold    ]  = w[:,:-threshold].round()
            w[:,:-threshold, 4:]  = w[:,:-threshold, 4:].clamp((-2**(4-1)),(2**(4-1)-1))
            w[:,:-threshold,:4 ]  = w[:,:-threshold,:4 ].clamp((-2**(3-1)),(2**(3-1)-1)) 
            w[:,:-threshold, 4:] *= (torch.tensor(.5).bfloat16() ** (group_shift + 4))
            w[:,:-threshold,:4 ] *= (torch.tensor(.5).bfloat16() ** (group_shift + 3))

    return w.reshape(savedShape)

# Wrapper function for activation quantization
# Simulate mixed-precision by decomposing input
@torch.no_grad()
def quantize_activation_wrapper(x: torch.tensor, args, scale=None, threshold = None) -> torch.tensor:
    if args.abits >= 16:
        return x 
    
    qFunction = partial(
        quantize_tensor, 
        n_bits=args.abits, 
        group_size=args.act_group_size, 
        tiling=args.tiling, 
        sym=args.a_sym,
        clip_ratio=args.a_clip_ratio,
        exponential=True,
        scale=scale,
        threshold=threshold,
        quant_type=args.quant_type
    )

    savedShape = x.shape
    # x = x.view(-1, savedShape[-1])

    assert args.act_group_size == 0 or (savedShape[-1]) % args.act_group_size == 0, "Group size should be divisible by (dim - keeper)."
    
    x = qFunction(x)

    return x.view(savedShape)

@torch.no_grad()
def quantize_attn_v_wrapper(w: torch.tensor, args, scale=None, threshold = None) -> torch.tensor:
    # Input shape: [bsz, self.num_heads, seq_len, self.head_dim]
    # Quantize on head_dim
    assert w.shape[-1] == 128, "KV Cache Quantization is per head granularity."
    
    saved_shape = w.shape
    w = w.squeeze(0)
    for i in range(saved_shape[0]):
        quantize_tensor(w[i], n_bits=args.abits, group_size=args.act_group_size, tiling=0, sym=False, clip_ratio=args.kv_clip_ratio, exponential=True, scale=scale, threshold = threshold[i])   
    return w.view(saved_shape)

@torch.no_grad()
def quantize_attn_k_wrapper(w: torch.tensor, args, scale=None, threshold = None) -> torch.tensor:
    # Input shape: [bsz, self.num_heads, seq_len, self.head_dim]
    # Quantize on head_dim
    assert w.shape[-1] == 128, "KV Cache Quantization is per head granularity."
    
    saved_shape = w.shape
    w = w.squeeze(0)
    for i in range(saved_shape[0]):
        w[i] = quantize_tensor(w[i], n_bits=args.abits, group_size=args.act_group_size, tiling=0, sym=False, clip_ratio=args.kv_clip_ratio, exponential=True, scale=scale, threshold = threshold[i])
    return w.view(saved_shape)

class Quantizer(nn.Module):
    def __init__(self, args) -> None:
        super().__init__()
        self.register_buffer("threshold", None)
        self.scale = None
        self.init = True
        self.args = args
        # act_quant are configured outside.
        self.act_quant = lambda x: x

    @torch.no_grad()
    def forward(self, hidden_states):
        if self.init:
            self.scale = 13 - (hidden_states.abs().max().view(torch.int16) >> 10)
            self.init = False
        return self.act_quant(hidden_states, scale = self.scale, threshold=self.threshold)
    
    def to(self, *args, **kwargs):
        super(Quantizer, self).to(*args, **kwargs)
        if self.threshold is not None:
            self.threshold = self.threshold.to(*args, **kwargs)
        return self

    def configure(self, func, scales):
        self.act_quant = func
