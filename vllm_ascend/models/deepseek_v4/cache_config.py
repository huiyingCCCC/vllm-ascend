# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4 KV cache planning and binding helpers for hidden-state extraction."""

from collections import defaultdict
from typing import Any

from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import may_override_num_blocks
from vllm.v1.kv_cache_interface import (
    HiddenStateCacheSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheSpec,
    KVCacheTensor,
    UniformTypeKVCacheSpecs,
)

from vllm_ascend.models.deepseek_v41.cache_config import is_deepseek_v41_cache
from vllm_ascend.quantization.methods.kv_cache.turboquant.cache import uses_turboquant_groups
from vllm_ascend.utils import extract_dsv4_layer_index


def _is_hidden_state_group(group: KVCacheGroupSpec) -> bool:
    group_spec = group.kv_cache_spec
    if isinstance(group_spec, HiddenStateCacheSpec):
        return True
    if isinstance(group_spec, UniformTypeKVCacheSpecs):
        specs = group_spec.kv_cache_specs.values()
        return bool(specs) and all(isinstance(spec, HiddenStateCacheSpec) for spec in specs)
    return False


def _get_hidden_state_specs(kv_cache_groups: list[KVCacheGroupSpec]) -> dict[str, HiddenStateCacheSpec]:
    hidden_specs: dict[str, HiddenStateCacheSpec] = {}
    for group in kv_cache_groups:
        group_spec = group.kv_cache_spec
        if isinstance(group_spec, UniformTypeKVCacheSpecs):
            for name in group.layer_names:
                spec = group_spec.kv_cache_specs[name]
                if isinstance(spec, HiddenStateCacheSpec):
                    hidden_specs[name] = spec
        elif isinstance(group_spec, HiddenStateCacheSpec):
            # Upstream get_kv_cache_groups appends cache-only hidden-state layers
            # as direct HiddenStateCacheSpec groups rather than wrapping them.
            for name in group.layer_names:
                hidden_specs[name] = group_spec
    return hidden_specs


def is_deepseek_v4_hidden_state_groups(kv_cache_groups: list[KVCacheGroupSpec]) -> bool:
    """Whether groups represent a DeepSeek-V4 model with hidden-state extraction."""
    if not kv_cache_groups or is_deepseek_v41_cache(kv_cache_groups) or uses_turboquant_groups(kv_cache_groups):
        return False
    if not all(
        isinstance(group.kv_cache_spec, (UniformTypeKVCacheSpecs, HiddenStateCacheSpec))
        for group in kv_cache_groups
    ):
        return False
    has_dsv4 = False
    has_hidden = False
    for group in kv_cache_groups:
        if _is_hidden_state_group(group):
            has_hidden = True
            continue
        group_spec = group.kv_cache_spec
        assert isinstance(group_spec, UniformTypeKVCacheSpecs)
        if any(getattr(spec, "model_version", None) == "deepseek_v4" for spec in group_spec.kv_cache_specs.values()):
            has_dsv4 = True
    return has_dsv4 and has_hidden


def _get_dsv4_attention_layout(
    kv_cache_groups: list[KVCacheGroupSpec],
) -> tuple[list[int], list[dict[int, list[str]]], list[str], int, int]:
    non_hidden_groups = [group for group in kv_cache_groups if not _is_hidden_state_group(group)]
    assert non_hidden_groups
    full_mla_spec = non_hidden_groups[0].kv_cache_spec
    assert isinstance(full_mla_spec, UniformTypeKVCacheSpecs)
    page_sizes = sorted({spec.page_size_bytes for spec in full_mla_spec.kv_cache_specs.values()})

    mtp_layer_names: list[str] = []
    mtp_page_size = 0
    bucketed: list[dict[int, list[str]]] = []
    for group in non_hidden_groups:
        assert isinstance(group.kv_cache_spec, UniformTypeKVCacheSpecs)
        specs = group.kv_cache_spec.kv_cache_specs
        b: dict[int, list[str]] = defaultdict(list)
        for name in group.layer_names:
            if "mtp" not in name:
                b[specs[name].page_size_bytes].append(name)
            else:
                mtp_layer_names.append(name)
                mtp_page_size = specs[name].page_size_bytes
        bucketed.append(b)

    num_layer_tuples = max(len(layers) for b in bucketed for layers in b.values()) + len(mtp_layer_names)
    return page_sizes, bucketed, mtp_layer_names, mtp_page_size, num_layer_tuples


def _max_memory_usage_pages(spec: KVCacheSpec, vllm_config: VllmConfig) -> int:
    if isinstance(spec, UniformTypeKVCacheSpecs):
        return spec.max_memory_usage_pages(vllm_config)
    return cdiv(spec.max_memory_usage_bytes(vllm_config), spec.page_size_bytes)


def get_deepseek_v4_hidden_state_pool_bytes_per_block(kv_cache_groups: list[KVCacheGroupSpec]) -> int:
    """Return bytes per global block for DeepSeek-V4 plus hidden-state extraction."""
    page_sizes, _, _, _, num_layer_tuples = _get_dsv4_attention_layout(kv_cache_groups)
    hidden_bytes = sum(spec.page_size_bytes for spec in _get_hidden_state_specs(kv_cache_groups).values())
    return sum(page_sizes) * num_layer_tuples + hidden_bytes


def get_deepseek_v4_hidden_state_max_memory_usage(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroupSpec],
) -> int:
    """Return admission memory requirement for DeepSeek-V4 plus hidden-state extraction."""
    non_hidden_groups = [group for group in kv_cache_groups if not _is_hidden_state_group(group)]
    assert non_hidden_groups
    full_mla_spec = non_hidden_groups[0].kv_cache_spec
    assert isinstance(full_mla_spec, UniformTypeKVCacheSpecs)
    layer_tuple_bytes = sum({spec.page_size_bytes for spec in full_mla_spec.kv_cache_specs.values()})
    num_layer_tuples = max(
        group.kv_cache_spec.get_max_layers_per_page_size()
        for group in non_hidden_groups
        if isinstance(group.kv_cache_spec, UniformTypeKVCacheSpecs)
    )
    hidden_bytes = sum(spec.page_size_bytes for spec in _get_hidden_state_specs(kv_cache_groups).values())
    bytes_per_block = num_layer_tuples * layer_tuple_bytes + hidden_bytes
    return sum(
        _max_memory_usage_pages(group.kv_cache_spec, vllm_config) * bytes_per_block for group in kv_cache_groups
    )


def get_deepseek_v4_hidden_state_kv_cache_config(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroupSpec],
    available_memory: int,
) -> KVCacheConfig:
    """Build DeepSeek-V4 shared-tuple KV tensors plus trailing hidden-state slices.

    Placing hidden-state layers in disjoint trailing regions of the single
    backing allocation keeps MRv1 and MRv2's existing DeepSeek-V4 backing
    allocators untouched while preventing any aliasing with attention pages.
    """
    page_sizes, bucketed, mtp_layer_names, mtp_page_size, num_tuple_slots = _get_dsv4_attention_layout(kv_cache_groups)
    hidden_specs = _get_hidden_state_specs(kv_cache_groups)

    bytes_per_tuple = sum(page_sizes)
    hidden_bytes_per_block = sum(spec.page_size_bytes for spec in hidden_specs.values())
    bytes_per_block = bytes_per_tuple * num_tuple_slots + hidden_bytes_per_block
    num_blocks = available_memory // bytes_per_block
    num_blocks = may_override_num_blocks(vllm_config, num_blocks)

    tuple_stride = bytes_per_tuple * num_blocks
    dsv4_backing_size = tuple_stride * num_tuple_slots
    total_backing_size = dsv4_backing_size + hidden_bytes_per_block * num_blocks

    page_offsets: dict[int, int] = {}
    page_prefix = 0
    for page_size in page_sizes:
        page_offsets[page_size] = page_prefix * num_blocks
        page_prefix += page_size

    tensors: list[KVCacheTensor] = []
    for group_buckets in bucketed:
        for page_size in page_sizes:
            layer_names = group_buckets.get(page_size)
            if not layer_names:
                continue
            tensors.append(
                KVCacheTensor(
                    size=total_backing_size,
                    layers=list(layer_names),
                    offset=page_offsets[page_size],
                    layer_stride=tuple_stride,
                    block_stride=page_size,
                )
            )

    normal_tuple_slots = num_tuple_slots - len(mtp_layer_names)
    for index, layer_name in enumerate(mtp_layer_names):
        slot = normal_tuple_slots + index
        tensors.append(
            KVCacheTensor(
                size=total_backing_size,
                layers=[layer_name],
                offset=slot * tuple_stride + page_offsets[mtp_page_size],
                layer_stride=0,
                block_stride=mtp_page_size,
            )
        )

    hidden_offset = dsv4_backing_size
    for name, spec in hidden_specs.items():
        tensors.append(
            KVCacheTensor(
                size=total_backing_size,
                layers=[name],
                offset=hidden_offset,
                layer_stride=0,
                block_stride=spec.page_size_bytes,
            )
        )
        hidden_offset += num_blocks * spec.page_size_bytes

    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=kv_cache_groups,
        prefix_cache_retention_interval=vllm_config.cache_config.prefix_cache_retention_interval,
    )


def bind_deepseek_v4_kv_caches(
    kv_caches: dict[str, Any],
    static_forward_context: dict[str, Any],
    runner_kv_caches: list[Any],
    hf_text_config: Any,
) -> None:
    """Bind DeepSeek-V4 attention caches as lists and cache-only layers as tensors."""
    # Lazy worker-only import: this module is also imported during early platform patching.
    from vllm.model_executor.models.extract_hidden_states import CacheOnlyAttentionLayer

    assert len(runner_kv_caches) == 0
    for layer_name in sorted(
        kv_caches,
        key=lambda name: (
            isinstance(static_forward_context[name], CacheOnlyAttentionLayer),
            0
            if isinstance(static_forward_context[name], CacheOnlyAttentionLayer)
            else extract_dsv4_layer_index(hf_text_config, name),
            name,
        ),
    ):
        runner_kv_caches.append(kv_caches[layer_name])
    for layer_name, kv_cache in kv_caches.items():
        layer = static_forward_context[layer_name]
        # DSV4 attention layers consume the historical one-element cache list.
        # The extract_hidden_states cache layer uses CacheOnlyAttentionImpl,
        # whose upstream update path expects the cache itself to be a Tensor.
        if isinstance(layer, CacheOnlyAttentionLayer):
            layer.kv_cache = kv_cache
        else:
            layer.kv_cache = [kv_cache]
