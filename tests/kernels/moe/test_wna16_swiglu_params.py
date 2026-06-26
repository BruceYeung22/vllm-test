"""Test that CompressedTensorsWNA16MoEMethod plumbs swiglu params into
the MoE quant config."""

import pytest
import torch

from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    RoutedExperts,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_wna16 import (
    CompressedTensorsWNA16MoEMethod,
)


class _MockLayer(RoutedExperts):
    """Minimal layer carrying swiglu params + weight scales for the WNA16 path."""

    def __init__(self, swiglu_limit, swiglu_alpha, swiglu_beta):
        E, N, K = 8, 64, 32  # 8 experts, intermediate=64, hidden=32
        moe_config = FusedMoEConfig(
            num_experts=E,
            top_k=2,
            hidden_size=K,
            intermediate_size=N,
            activation="swigluoai_uninterleave",
        )
        super().__init__(
            E,
            K,
            N,
            scoring_func="sigmoid",
            e_score_correction_bias=None,
            moe_config=moe_config,
            quant_config=None,
            prefix="mock",
        )
        self.swiglu_limit = swiglu_limit
        self.swiglu_alpha = swiglu_alpha
        self.swiglu_beta = swiglu_beta
        pack_shape = (E, N, K // 2)
        self.w13_weight_packed = torch.randn(pack_shape, dtype=torch.int32)
        self.w2_weight_packed = torch.randn((E, K, N), dtype=torch.int32)
        self.w13_weight_scale = torch.randn((E, 1, N), dtype=torch.float16)
        self.w2_weight_scale = torch.randn((E, 1, K), dtype=torch.float16)
        self.expert_map = None
        self.apply_router_weight_on_input = False
        self.global_num_experts = E


def test_wna16_quant_config_carries_swiglu_params():
    """get_fused_moe_quant_config must forward swiglu params from the layer."""
    method = CompressedTensorsWNA16MoEMethod(num_bits=4, group_size=32)
    layer = _MockLayer(swiglu_limit=7.0, swiglu_alpha=1.702, swiglu_beta=1.0)

    config = method.get_fused_moe_quant_config(layer)
    assert config is not None
    assert config.gemm1_clamp_limit == 7.0
    assert config.gemm1_alpha == 1.702
    assert config.gemm1_beta == pytest.approx(1.0)


def test_wna16_quant_config_no_swiglu_params_is_none():
    """When the layer lacks swiglu params, gemm1 fields must be None."""
    method = CompressedTensorsWNA16MoEMethod(num_bits=4, group_size=32)
    layer = _MockLayer(swiglu_limit=None, swiglu_alpha=None, swiglu_beta=None)

    config = method.get_fused_moe_quant_config(layer)
    assert config is not None
    assert config.gemm1_clamp_limit is None
    assert config.gemm1_alpha is None
    assert config.gemm1_beta is None
