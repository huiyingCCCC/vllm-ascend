# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import MagicMock

import torch
from vllm.model_executor.models.extract_hidden_states import (
    CacheOnlyAttentionBackend,
    CacheOnlyAttentionLayer,
)
from vllm.v1.kv_cache_interface import (
    HiddenStateCacheSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.worker.gpu.attn_utils import AttentionGroup

import vllm_ascend.patch.platform.patch_kv_cache_utils as kv_cache_utils_patch
import vllm_ascend.worker.v2.attn_utils as attn_utils
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.distributed.kv_transfer.deepspec_mooncake_connector import (
    DeepSpecMooncakeConnector,
)
from vllm_ascend.models.deepseek_v4.cache_config import (
    bind_deepseek_v4_kv_caches,
    get_deepseek_v4_hidden_state_kv_cache_config,
    get_deepseek_v4_hidden_state_max_memory_usage,
    get_deepseek_v4_hidden_state_pool_bytes_per_block,
    is_deepseek_v4_hidden_state_groups,
)
from vllm_ascend.worker.model_runner_v1 import NPUModelRunner


def _make_vllm_config(max_model_len: int = 512) -> SimpleNamespace:
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=None,
            cache_dtype="auto",
        ),
        model_config=SimpleNamespace(
            max_model_len=max_model_len,
            hf_config=SimpleNamespace(compress_ratios=[1]),
            hf_text_config=SimpleNamespace(model_type="deepseek_v4", num_hidden_layers=2),
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        max_in_flight_tokens=1,
        additional_config={},
        kv_transfer_config=None,
        quant_config=None,
    )


def _make_dsv4_attention_and_hidden_groups(
    *,
    wrap_hidden: bool = False,
    hidden_layer_names: list[str] | None = None,
) -> tuple[list[KVCacheGroupSpec], AscendMLAAttentionSpec, AscendMLAAttentionSpec, HiddenStateCacheSpec]:
    small_name = "model.layers.0.self_attn.attn"
    large_name = "model.layers.1.self_attn.attn"
    hidden_names = ["cache_only_layers.2"] if hidden_layer_names is None else hidden_layer_names

    small_spec = AscendMLAAttentionSpec(
        block_size=8,
        num_kv_heads=1,
        head_size=4,
        dtype=torch.float16,
        model_version="deepseek_v4",
        tokens_per_state=1,
    )
    large_spec = AscendMLAAttentionSpec(
        block_size=8,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float16,
        model_version="deepseek_v4",
        tokens_per_state=1,
    )
    hidden_spec = HiddenStateCacheSpec(
        block_size=8,
        num_kv_heads=4,
        head_size=6,
        dtype=torch.bfloat16,
        cache_dtype_str="auto",
    )

    full_group_spec = UniformTypeKVCacheSpecs.from_specs({small_name: small_spec, large_name: large_spec})
    assert full_group_spec is not None
    if wrap_hidden:
        hidden_group_spec = UniformTypeKVCacheSpecs.from_specs({name: hidden_spec for name in hidden_names})
        assert hidden_group_spec is not None
    else:
        hidden_group_spec = hidden_spec

    groups = [
        KVCacheGroupSpec(layer_names=[small_name, large_name], kv_cache_spec=full_group_spec),
        KVCacheGroupSpec(layer_names=hidden_names, kv_cache_spec=hidden_group_spec),
    ]
    return groups, small_spec, large_spec, hidden_spec


def _build_mrv1_runner() -> NPUModelRunner:
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.device = torch.device("cpu")
    runner.ascend_config = SimpleNamespace(
        kvpp_config=SimpleNamespace(size=1),
        xlite_graph_config=SimpleNamespace(enabled=False),
    )
    runner.use_sparse = False
    runner.enable_sparse_sfa_c8 = False
    runner.enable_sparse_li_c8 = False
    runner.use_compress = True
    runner.use_hybrid_blocks = False
    runner.hybrid_with_attn_and_mamba = False
    runner.sfa_dcp_replicated_indexer_size = 1
    runner.dcp_size = 1
    runner.runner_only_attn_layers = set()
    runner.is_kv_consumer = False
    runner.sparse_kv_offload_enabled = False
    runner.sparse_kv_offload_config = MagicMock()
    runner.tp_rank = 0
    runner.vllm_config = MagicMock()
    runner.vllm_config.kv_transfer_config = None
    runner.model_config = MagicMock()
    runner.model_config.use_mla = True
    runner.model_config.hf_text_config = SimpleNamespace(model_type="deepseek_v4", num_hidden_layers=2)
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    runner.dtype = torch.bfloat16
    runner.attn_groups = []
    runner.kv_caches = []
    runner.shared_kv_cache_layers = {}
    runner.kv_cache_config = KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[])
    runner.attn_backend = MagicMock()
    runner.attn_backend.is_sparse.return_value = False
    return runner


def test_deepseek_v4_hidden_state_planner_and_replan() -> None:
    c4_spec = MLAAttentionSpec(
        block_size=128 * 4,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float16,
        tokens_per_state=4,
        model_version="deepseek_v4",
    )
    c128_spec = MLAAttentionSpec(
        block_size=128 * 128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float16,
        tokens_per_state=128,
        model_version="deepseek_v4",
    )
    swa_spec = SlidingWindowMLASpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float16,
        sliding_window=512,
    )
    hidden_spec = HiddenStateCacheSpec(
        block_size=128,
        num_kv_heads=4,
        head_size=64,
        dtype=torch.bfloat16,
        cache_dtype_str="auto",
    )
    hidden_name = "cache_only_layers.43"

    grouped_specs = kv_cache_utils_patch.group_and_unify_kv_cache_specs(
        {
            "c128_attn": c128_spec,
            "swa_attn": swa_spec,
            "c4_attn": c4_spec,
        }
    )
    assert grouped_specs is not None
    base_groups = kv_cache_utils_patch._get_kv_cache_groups_uniform_groups(grouped_specs)
    assert not is_deepseek_v4_hidden_state_groups(base_groups)

    # Upstream get_kv_cache_groups appends bare HiddenStateCacheSpec groups.
    bare_groups = [*base_groups, KVCacheGroupSpec(layer_names=[hidden_name], kv_cache_spec=hidden_spec)]
    wrapped_hidden = UniformTypeKVCacheSpecs.from_specs({hidden_name: hidden_spec})
    assert wrapped_hidden is not None
    wrapped_groups = [*base_groups, KVCacheGroupSpec(layer_names=[hidden_name], kv_cache_spec=wrapped_hidden)]

    vllm_config = _make_vllm_config(max_model_len=512)
    expected_pool_bytes = c4_spec.page_size_bytes + hidden_spec.page_size_bytes
    expected_num_blocks = 5

    for groups in (bare_groups, wrapped_groups):
        assert is_deepseek_v4_hidden_state_groups(groups)
        pool_bytes = kv_cache_utils_patch._ascend_pool_bytes_per_block(groups)
        assert pool_bytes == expected_pool_bytes

        kv_cache_config = kv_cache_utils_patch._ascend_get_kv_cache_config_from_groups(
            vllm_config,
            groups,
            expected_num_blocks * pool_bytes,
        )
        assert kv_cache_config.num_blocks == expected_num_blocks
        assert DeepSpecMooncakeConnector._find_cache_kv_group_id(kv_cache_config) == len(groups) - 1

        dsv4_backing_size = expected_num_blocks * c4_spec.page_size_bytes
        total_backing_size = expected_num_blocks * expected_pool_bytes
        tensors_by_layers = {tuple(tensor.layers): tensor for tensor in kv_cache_config.kv_cache_tensors}
        assert {tensor.size for tensor in kv_cache_config.kv_cache_tensors} == {total_backing_size}

        hidden_tensor = tensors_by_layers[(hidden_name,)]
        assert hidden_tensor.offset == dsv4_backing_size
        assert hidden_tensor.layer_stride == 0
        assert hidden_tensor.block_stride == hidden_spec.page_size_bytes

    assert kv_cache_utils_patch._ascend_max_memory_usage_bytes_from_groups(
        vllm_config, bare_groups
    ) == kv_cache_utils_patch._ascend_max_memory_usage_bytes_from_groups(vllm_config, wrapped_groups)


def test_deepseek_v4_hidden_state_pp_rank_without_hidden_layer() -> None:
    groups, small_spec, large_spec, _ = _make_dsv4_attention_and_hidden_groups(
        wrap_hidden=False,
        hidden_layer_names=[],
    )
    vllm_config = _make_vllm_config(max_model_len=32)

    assert is_deepseek_v4_hidden_state_groups(groups)
    pool_bytes = get_deepseek_v4_hidden_state_pool_bytes_per_block(groups)
    assert pool_bytes == small_spec.page_size_bytes + large_spec.page_size_bytes
    assert get_deepseek_v4_hidden_state_max_memory_usage(vllm_config, groups) > 0

    num_blocks = 4
    kv_cache_config = get_deepseek_v4_hidden_state_kv_cache_config(
        vllm_config,
        groups,
        num_blocks * pool_bytes,
    )
    assert kv_cache_config.num_blocks == num_blocks
    assert {name for tensor in kv_cache_config.kv_cache_tensors for name in tensor.layers} == {
        "model.layers.0.self_attn.attn",
        "model.layers.1.self_attn.attn",
    }


def test_mrv1_allocates_reshapes_and_binds_dsv4_hidden_state_cache() -> None:
    groups, small_spec, large_spec, hidden_spec = _make_dsv4_attention_and_hidden_groups(wrap_hidden=False)
    vllm_config = _make_vllm_config(max_model_len=32)
    num_blocks = 3
    dsv4_backing_size = (small_spec.page_size_bytes + large_spec.page_size_bytes) * num_blocks
    hidden_size = hidden_spec.page_size_bytes * num_blocks
    total_backing_size = dsv4_backing_size + hidden_size

    kv_cache_config = get_deepseek_v4_hidden_state_kv_cache_config(
        vllm_config,
        groups,
        total_backing_size,
    )
    assert kv_cache_config.num_blocks == num_blocks

    runner = _build_mrv1_runner()
    allocations: list[int] = []

    def fake_allocate(numel: int, _alignment: int) -> torch.Tensor:
        allocations.append(numel)
        return torch.zeros(numel, dtype=torch.int8)

    runner._allocate_int8_cache_tensor = MagicMock(side_effect=fake_allocate)
    raw_caches = runner._allocate_kv_cache_tensors(kv_cache_config)

    assert allocations == [total_backing_size]
    hidden_name = "cache_only_layers.2"
    small_name = "model.layers.0.self_attn.attn"
    large_name = "model.layers.1.self_attn.attn"
    assert raw_caches[hidden_name].numel() == hidden_size
    # Hidden-state slice must be disjoint from the DSV4 attention backing.
    raw_caches[small_name].fill_(1)
    raw_caches[large_name].fill_(2)
    assert torch.count_nonzero(raw_caches[hidden_name]) == 0

    runner._kv_cache_spec_attn_group_iterator = lambda: [
        SimpleNamespace(
            kv_cache_group_id=1,
            kv_cache_spec=hidden_spec,
            backend=CacheOnlyAttentionBackend,
            layer_names=[hidden_name],
        )
    ]
    reshaped = runner._reshape_kv_cache_tensors(kv_cache_config, raw_caches, [8, 8])
    hidden_cache = reshaped[hidden_name]
    assert isinstance(hidden_cache, torch.Tensor)
    assert hidden_cache.shape == (num_blocks, 4, 8, 6)
    assert hidden_cache.dtype == torch.bfloat16

    dsv4_layer = SimpleNamespace(kv_cache=None)
    cache_only_layer = CacheOnlyAttentionLayer.__new__(CacheOnlyAttentionLayer)
    cache_only_layer.kv_cache = None
    context = {small_name: dsv4_layer, "extract_hidden_states_cache": cache_only_layer}
    runner_kv_caches: list[torch.Tensor] = []
    dsv4_tensor = torch.zeros((num_blocks, 8, 1, 4), dtype=torch.float16)

    bind_deepseek_v4_kv_caches(
        {small_name: dsv4_tensor, "extract_hidden_states_cache": hidden_cache},
        context,
        runner_kv_caches,
        vllm_config.model_config.hf_text_config,
    )
    assert dsv4_layer.kv_cache == [dsv4_tensor]
    assert cache_only_layer.kv_cache is hidden_cache
    assert len(runner_kv_caches) == 2


def test_mrv2_allocates_and_reshapes_dsv4_hidden_state_cache(monkeypatch) -> None:
    groups, small_spec, large_spec, hidden_spec = _make_dsv4_attention_and_hidden_groups(wrap_hidden=False)
    vllm_config = _make_vllm_config(max_model_len=32)
    num_blocks = 3
    dsv4_backing_size = (small_spec.page_size_bytes + large_spec.page_size_bytes) * num_blocks
    hidden_size = hidden_spec.page_size_bytes * num_blocks
    total_backing_size = dsv4_backing_size + hidden_size

    kv_cache_config = get_deepseek_v4_hidden_state_kv_cache_config(
        vllm_config,
        groups,
        total_backing_size,
    )
    assert kv_cache_config.num_blocks == num_blocks

    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: vllm_config)
    allocations: list[int] = []

    def allocate_once(numel: int, _alignment: int, _device) -> torch.Tensor:
        allocations.append(numel)
        return torch.zeros(numel, dtype=torch.int8)

    monkeypatch.setattr(attn_utils, "_allocate_int8_cache_tensor", allocate_once)
    raw_caches = attn_utils._allocate_kv_cache(
        kv_cache_config,
        shared_layers={},
        device=torch.device("cpu"),
    )
    assert allocations == [total_backing_size]

    hidden_name = "cache_only_layers.2"
    raw_caches["model.layers.0.self_attn.attn"].fill_(1)
    raw_caches["model.layers.1.self_attn.attn"].fill_(2)
    assert torch.count_nonzero(raw_caches[hidden_name]) == 0

    attn_groups = [
        AttentionGroup(
            backend=CacheOnlyAttentionBackend,
            layer_names=[hidden_name],
            kv_cache_spec=hidden_spec,
            kv_cache_group_id=1,
        )
    ]
    reshaped = attn_utils._reshape_kv_cache_v2(
        attn_groups=attn_groups,
        kv_cache_raw_tensors=raw_caches,
        cache_dtype="auto",
        kernel_block_sizes=[8, 8],
        shared_kv_cache_layers={},
        kv_cache_config=kv_cache_config,
    )
    cache = reshaped[hidden_name]
    assert isinstance(cache, torch.Tensor)
    assert cache.shape == (num_blocks, 4, 8, 6)
    assert cache.dtype == torch.bfloat16
