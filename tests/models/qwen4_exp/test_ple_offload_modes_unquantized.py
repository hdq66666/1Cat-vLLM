# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``--ple-offload {auto,disk,ram}`` for a checkpoint with an unquantized PLE.

The disk tier maps raw E4M3 or packed GGUF rows; an unquantized (BF16/FP16)
table is served from the device and pinned-host tiers only. Resolved at
configuration time on SM70, without weights:

- ``auto`` leaves such a table where it is (no dual-compile lane, no offload
  worker, no derived budget), with or without host KV;
- ``ram`` pins the whole table, sized from the checkpoint's own bytes;
- ``disk`` is refused with the storage dtype and the modes that do work,
  before any offload default is written.

An E4M3 table keeps upstream's behaviour for all three.
"""

import json
import os
from types import MethodType
from types import SimpleNamespace as NS

import pytest
import torch

# The storage guard imports the PLE layer and the quantization configs it
# classifies while these tests replace the platform; import them first so they
# bind the real one.
import vllm.model_executor.layers.quantization.gguf  # noqa: F401
import vllm.model_executor.layers.quantization.modelopt  # noqa: F401
import vllm.models.qwen4_exp.common.ple as common_ple
import vllm.models.qwen4_exp.nvidia.ple_layer  # noqa: F401
from vllm import envs
from vllm.config import (
    AttentionConfig,
    CacheConfig,
    CompilationConfig,
    DeviceConfig,
    KernelConfig,
    ObservabilityConfig,
    OffloadConfig,
    ParallelConfig,
    VllmConfig,
)
from vllm.config.execution_policy import GraphPolicy
from vllm.config.policy_defaults import finalize_runtime_policy_hashes
from vllm.config.sm70_dflash2 import Sm70DFlash2Config
from vllm.platforms import runtime_defaults
from vllm.platforms.interface import DeviceCapability

GIB = 1 << 30
TABLE_GIB = 8


@pytest.fixture(autouse=True)
def clean_legacy(monkeypatch):
    for name in tuple(os.environ):
        if name.startswith("VLLM_"):
            monkeypatch.delenv(name)
    envs.disable_envs_cache()


def _checkpoint(tmp_path) -> str:
    name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {name: "ple.safetensors"}})
    )
    with open(tmp_path / "ple.safetensors", "wb") as f:
        f.truncate(TABLE_GIB * GIB)  # sparse: only the size matters
    return str(tmp_path)


def _engine(tmp_path, *, ple_embedding_dtype: str, mode: str, host_kv: bool = False):
    """The engine double of tests/config/test_runtime_default_ownership.py,
    with the PLE storage the checkpoint declares and its quantization config."""
    parallel = ParallelConfig(
        tensor_parallel_size=4,
        pipeline_parallel_size=1,
        distributed_executor_backend="mp",
    )
    text = NS(
        model_type="qwen4_exp",
        num_hidden_layers=45,
        num_attention_heads=24,
        num_key_value_heads=4,
        head_dim=256,
        hidden_size=5120,
        ple_layer_ids=[2],
        ple_embedding_dtype=ple_embedding_dtype,
    )
    model_cfg = NS(
        model=_checkpoint(tmp_path),
        architecture="Qwen4ExpForCausalLM",
        architectures=["Qwen4ExpForCausalLM"],
        hf_text_config=text,
        multimodal_config=None,
        enforce_eager=False,
        dtype=torch.float16,
        quantization=None,
        is_nvfp4_quantized=lambda: False,
    )
    spec = NS(
        method="mtp",
        draft_sample_method="probabilistic",
        num_speculative_tokens=7,
        num_speculative_state_tokens=lambda: 7,
        sm70_dflash2=Sm70DFlash2Config(),
        draft_model_config=NS(hf_config=NS(dflash_config={"selector_top_k": 16})),
    )
    cfg = NS(
        model_config=model_cfg,
        # No FP8/GGUF/ModelOpt metadata: the table's storage is what the text
        # config declares.
        quant_config=None,
        speculative_config=spec,
        parallel_config=parallel,
        kernel_config=KernelConfig(),
        offload_config=OffloadConfig(),
        compilation_config=CompilationConfig(runtime=GraphPolicy()),
        attention_config=AttentionConfig(),
        observability_config=ObservabilityConfig(),
        cache_config=CacheConfig(),
        device_config=DeviceConfig(device="cuda"),
        runtime_default_sources={},
        scheduler_config=NS(
            enable_chunked_prefill=True, max_num_seqs=8, max_num_batched_tokens=2048
        ),
        use_v2_model_runner=True,
    )
    cfg.apply_model_runtime_defaults = MethodType(
        VllmConfig.apply_model_runtime_defaults, cfg
    )
    cfg.offload_config.ple_offload = mode
    cfg.kernel_config.qsa_host_kv = host_kv
    return cfg


def _apply(cfg, monkeypatch) -> None:
    import vllm.platforms

    cap = DeviceCapability(7, 0)
    monkeypatch.setattr(
        vllm.platforms,
        "current_platform",
        NS(
            is_cuda=lambda: True,
            uses_host_device_handling=lambda: False,
            device_count=lambda: 8,
            get_device_capability=lambda: cap,
            is_device_capability=lambda value, device_id=0: value == tuple(cap),
        ),
    )
    # A host that holds the whole table in pinned memory with room to spare.
    monkeypatch.setattr(common_ple, "total_host_bytes", lambda: 64 * GIB)
    monkeypatch.setattr(common_ple, "available_host_bytes", lambda: 56 * GIB)
    monkeypatch.setattr(common_ple, "memlock_limit_bytes", lambda: None)
    runtime_defaults.apply_runtime_policy_defaults(cfg)
    finalize_runtime_policy_hashes(cfg)


@pytest.mark.parametrize("host_kv", [False, True])
def test_auto_leaves_an_unquantized_table_on_its_resident_tiers(
    monkeypatch, tmp_path, host_kv
):
    cfg = _engine(tmp_path, ple_embedding_dtype="float16", mode="auto", host_kv=host_kv)
    _apply(cfg, monkeypatch)
    ple = cfg.offload_config.ple
    assert not cfg.compilation_config.runtime.dual_compile
    assert not ple.cpu and not ple.disk and not ple.hybrid
    # No budget is derived either: VLLM_QWEN4EXP_PLE_HOST_GIB, or the measured
    # device/host split without it, stays in charge of the placement.
    assert ple.host_gib is None


def test_explicit_ram_pins_the_whole_unquantized_table(monkeypatch, tmp_path):
    cfg = _engine(tmp_path, ple_embedding_dtype="float16", mode="ram")
    _apply(cfg, monkeypatch)
    ple = cfg.offload_config.ple
    assert not cfg.compilation_config.runtime.dual_compile
    assert not ple.cpu and not ple.disk and not ple.hybrid
    # Sized from the checkpoint's bytes, so two bytes per element count as two.
    assert ple.host_gib == TABLE_GIB / 4


@pytest.mark.parametrize("declared", ["float16", "torch.bfloat16", ""])
def test_explicit_disk_is_refused_for_an_unquantized_table(
    monkeypatch, tmp_path, declared
):
    cfg = _engine(tmp_path, ple_embedding_dtype=declared, mode="disk")
    with pytest.raises(ValueError) as refusal:
        _apply(cfg, monkeypatch)
    message = str(refusal.value)
    assert "--ple-offload disk is not supported" in message
    # Names what the table is stored as and the modes that serve it.
    assert f"ple_embedding_dtype={declared.removeprefix('torch.')!r}" in message
    assert "held unquantized as float16" in message
    assert "ram" in message and "auto" in message
    # Refused before any offload default was written.
    ple = cfg.offload_config.ple
    assert not ple.cpu and not ple.disk


@pytest.mark.parametrize(
    ("mode", "host_kv", "disk"),
    [
        ("auto", False, False),
        # With host KV, auto keeps an E4M3 table on disk.
        ("auto", True, True),
        ("ram", True, False),
        ("disk", False, True),
    ],
)
def test_e4m3_table_keeps_every_offload_mode(
    monkeypatch, tmp_path, mode, host_kv, disk
):
    cfg = _engine(
        tmp_path, ple_embedding_dtype="float8_e4m3fn", mode=mode, host_kv=host_kv
    )
    _apply(cfg, monkeypatch)
    ple = cfg.offload_config.ple
    assert cfg.compilation_config.runtime.dual_compile
    assert bool(ple.disk) is disk
    assert bool(ple.cpu) is disk
    if not disk:
        assert ple.host_gib == TABLE_GIB / 4
