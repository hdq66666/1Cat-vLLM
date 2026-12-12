# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM70 auto-profile and preflight admission with a KV connector configured.

QSA host KV is never active next to a KV connector (``resolve_qsa_host_kv``),
so the zero-config profile must not apply the host-KV recipe (DCP=2, bounded
state pool, hot caches) and admission must budget the connector's pinned CPU
tier instead of a host-KV pool that is never allocated. The reference case is
the 4x V100-32GB Flash-Next deployment that serves SimpleCPUOffloadConnector.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import TypeAdapter

from vllm.config import KVTransferConfig
from vllm.config.kernel import KernelConfig
from vllm.sm70_profiles.admission import (
    _estimate_simple_cpu_tier_bytes,
    format_admission_message,
    run_sm70_preflight_admission,
)
from vllm.sm70_profiles.auto_profile import (
    kv_connector_blocking_qsa_host_kv,
    resolve_sm70_auto_profile,
)
from vllm.sm70_profiles.hardware import (
    GpuDeviceSnapshot,
    HardwareSnapshot,
    HostMemorySnapshot,
)
from vllm.sm70_profiles.summary import format_sm70_ready_banner

_GIB = 1024**3

_SERVER = SimpleNamespace(name="OPENAI_API_SERVER")

# The production launch line (API key and media flags omitted).
_PROD_SPECULATIVE = {
    "method": "mtp",
    "num_speculative_tokens": 4,
    "use_local_argmax_reduction": True,
}
_PROD_KERNEL_CONFIG = {
    "layer_execution": {"ple_prefill_conv": True},
    "sm70_sparse": {"qsa_prefill_tp_rows": True},
}
_PROD_CPU_TIER_BYTES = 45097156608  # 42 GiB over the four ranks
_PROD_KV_TRANSFER = {
    "kv_connector": "SimpleCPUOffloadConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
        "cpu_bytes_to_use": _PROD_CPU_TIER_BYTES,
        "lazy_offload": True,
        "min_host_mem_available_gib": 10,
        "fingerprint": True,
        "protect_hits": 20,
        "protect_window_s": 600,
        "protect_ttl_s": 86400,
        "protect_max_fraction": 0.25,
    },
    "kv_load_failure_policy": "recompute",
}
# The unquantized FP16 PLE table: 23.84 GiB of pinned host memory per rank.
_PROD_PLE_TABLE_GIB = 4 * 23.84
_PROD_WORKERS_GIB = 1.4 * 4 + 1.0

_CONNECTOR_NOTE = (
    "kv_connector=SimpleCPUOffloadConnector: skipped "
    "decode_context_parallel_size=2 and QSA host KV defaults "
    "(QSA host KV is not qualified with KV connectors)"
)


def _prod_argv(
    *, kv_transfer: bool = True, kernel_config: dict | None = None
) -> list[str]:
    argv = [
        "--model",
        "/data2/models/affect_c2",
        "--dtype",
        "float16",
        "--attention-backend",
        "FLASH_ATTN_V100",
        "--tensor-parallel-size",
        "4",
        "--speculative-config",
        json.dumps(_PROD_SPECULATIVE),
        "--max-model-len",
        "262144",
        "--gpu-memory-utilization",
        "0.917",
        "--max-num-batched-tokens",
        "8192",
        "--long-prefill-token-threshold",
        "4896",
        "--max-num-seqs",
        "5",
        "--split-mtp-phase-pure",
        "--no-partial-prefix-cache",
        "--kernel-config",
        json.dumps(kernel_config or _PROD_KERNEL_CONFIG),
        "--enable-prefix-caching",
        "--prefix-caching-hash-algo",
        "xxhash_cbor",
        "--mamba-cache-mode",
        "align",
        "--mamba-block-size",
        "1632",
        "--mm-processor-cache-gb",
        "4",
        "--mm-processor-cache-type",
        "shm",
        "--encoder-cache-size",
        "16384",
        "--reasoning-parser",
        "qwen3",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen3_coder",
    ]
    if kv_transfer:
        argv += ["--kv-transfer-config", json.dumps(_PROD_KV_TRANSFER)]
    return argv


def _prod_engine_args(model_dir: Path | str, **overrides) -> SimpleNamespace:
    """Engine args as the CLI parser hands them over for ``_prod_argv()``."""
    fields = {
        "model": str(model_dir),
        "dtype": "float16",
        "attention_backend": "FLASH_ATTN_V100",
        "kv_cache_dtype": "auto",
        "enable_prefix_caching": True,
        "partial_prefix_cache": False,
        "mamba_cache_mode": "align",
        "mamba_ssm_cache_dtype": "auto",
        "block_size": None,
        "mamba_block_size": 1632,
        "max_model_len": 262144,
        "max_num_batched_tokens": 8192,
        "max_num_seqs": 5,
        "gpu_memory_utilization": 0.917,
        "tensor_parallel_size": 4,
        "pipeline_parallel_size": 1,
        "data_parallel_size_local": None,
        "decode_context_parallel_size": 1,
        "disable_custom_all_reduce": False,
        "mixed_prefill_step_latency_ms": 0,
        "split_mtp_phase_pure": True,
        "enforce_eager": False,
        "reasoning_parser": "qwen3",
        "speculative_config": dict(_PROD_SPECULATIVE),
        # --kernel-config and --kv-transfer-config are parsed this way.
        "kernel_config": TypeAdapter(KernelConfig).validate_json(
            json.dumps(_PROD_KERNEL_CONFIG)
        ),
        "kv_transfer_config": TypeAdapter(KVTransferConfig).validate_json(
            json.dumps(_PROD_KV_TRANSFER)
        ),
        "kv_offloading_size": None,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _prod_model_config(model_dir: Path | str) -> SimpleNamespace:
    """config.json facts of the served Qwen4Exp (Flash-Next) checkpoint."""
    return SimpleNamespace(
        model=str(model_dir),
        architectures=["Qwen4ExpForConditionalGeneration"],
        is_moe=True,
        max_model_len=262144,
        hf_text_config=SimpleNamespace(
            model_type="qwen4_exp_text",
            hidden_size=2560,
            hc_count=4,
            hc_lowrank=320,
            indexer_n_heads=4,
            num_hidden_layers=48,
            # 36 GDN and 12 QSA layers (their order is not read here).
            layer_types=(["linear_attention"] * 3 + ["qwen_sparse_attention"]) * 12,
            mamba_ssm_dtype="float32",
            mtp_num_hidden_layers=1,
            ple_layer_ids=[2],
            ple_embed_dim=2560,
            ple_conv_kernel_size=4,
        ),
    )


def _prod_model_dir(tmp_path: Path) -> Path:
    """A checkpoint directory with sparse shards of the production sizes."""
    model_dir = tmp_path / "affect_c2"
    model_dir.mkdir()
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {
                    "model.language_model.layers.2.ple.ple_embedding."
                    "ngram_embedding.shard_0.weight": "ple.safetensors",
                    "model.language_model.layers.0.mlp.weight": "body.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )
    with open(model_dir / "ple.safetensors", "wb") as f:
        f.truncate(int(_PROD_PLE_TABLE_GIB * _GIB))
    # GPU-resident weights: not a fact of the deployment notes, admission's own
    # figure for Qwen4Exp NVFP4. Only the VRAM estimate reads it.
    with open(model_dir / "body.safetensors", "wb") as f:
        f.truncate(45 * _GIB)
    return model_dir


def _make_hw(
    *,
    host_total_gib: float = 181.0,
    host_avail_gib: float = 170.0,
    free_gib: float = 31.5,
) -> HardwareSnapshot:
    """4x Tesla V100-SXM2-32GB over NVLink with about 181 GiB of host RAM."""
    gpus = [
        GpuDeviceSnapshot(
            index=i,
            name="Tesla V100-SXM2-32GB",
            compute_capability=(7, 0),
            total_mib=32.0 * 1024.0,
            used_mib=(32.0 - free_gib) * 1024.0,
            free_mib=free_gib * 1024.0,
            nvlink_active_links=6,
        )
        for i in range(4)
    ]
    headroom = max(4.0, min(12.0, host_total_gib * 0.08))
    return HardwareSnapshot(
        is_sm70=True,
        gpu_count=4,
        visible_gpu_indices=[0, 1, 2, 3],
        gpus=gpus,
        min_gpu_vram_gib=32.0,
        min_gpu_free_vram_gib=free_gib,
        vram_tier="32gb",
        interconnect="nvlink",
        has_nvlink=True,
        has_p2p=True,
        host_memory=HostMemorySnapshot(
            total_bytes=int(host_total_gib * _GIB),
            available_bytes=int(host_avail_gib * _GIB),
            swap_total_bytes=0,
            effective_total_bytes=int(host_total_gib * _GIB),
            effective_available_bytes=int(host_avail_gib * _GIB),
            os_headroom_bytes=int(headroom * _GIB),
            usable_bytes=int(max(0.0, host_avail_gib - headroom) * _GIB),
        ),
    )


@pytest.fixture(autouse=True)
def _profile_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """The profile writes environment defaults: start without them and let
    monkeypatch restore the environment afterwards."""
    for name in (
        "OMP_NUM_THREADS",
        "CUDA_DEVICE_ORDER",
        "VLLM_USE_SPINLOOP_EXT",
        "VLLM_WORKER_MULTIPROC_METHOD",
    ):
        # setenv first: monkeypatch only restores what it has recorded, and
        # deleting a variable that is not set records nothing.
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    for name in ("VLLM_PLE_DISK_OFFLOAD", "VLLM_USE_SIMPLE_KV_OFFLOAD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        "vllm.sm70_profiles.auto_profile._cpu_supports_mwaitx", lambda: False
    )
    # Part of the deployment: the whole PLE table stays in pinned host memory.
    monkeypatch.setenv("VLLM_QWEN4EXP_PLE_HOST_GIB", "24")


def test_production_launch_line_keeps_its_kv_setup_and_is_admitted(
    tmp_path: Path,
):
    model_dir = _prod_model_dir(tmp_path)
    args = _prod_engine_args(model_dir)
    model_cfg = _prod_model_config(model_dir)
    hw = _make_hw()

    rep = resolve_sm70_auto_profile(
        args, model_cfg, usage_context=_SERVER, hardware=hw, argv=_prod_argv()
    )
    assert rep.enabled is True
    assert rep.family == "qwen38_flash_next"
    assert rep.host_ram_tier == "high"

    # The tier copies whole raw blocks per rank: DCP stays 1, main KV FP16.
    assert args.decode_context_parallel_size == 1
    assert args.kv_cache_dtype == "float16"
    assert args.mamba_ssm_cache_dtype == "float32"
    # No host-KV recipe: a bounded state pool without host owners fails KV
    # sizing ("A bounded state pool requires all main KV owners on host").
    kc = args.kernel_config
    assert kc.qsa_host_kv is False
    assert kc.qsa_host_kv_state_blocks == 0
    assert kc.qsa_host_kv_history_blocks == 0
    assert kc.qsa_host_kv_hot_tokens == 8192
    assert kc.qsa_host_kv_draft_hot_tokens is None
    assert kc.qsa_host_kv_prefill_stage_tokens == 0
    assert kc.qsa_host_kv_draft_dtype == "float16"
    assert kc.qsa_host_kv_hot_dtype == "auto"
    assert kc.qsa_host_kv_trim_warmup_cache is None
    assert not any(
        key == "decode_context_parallel_size"
        or key.startswith("kernel_config.qsa_host")
        for key in rep.applied_defaults
    )
    # The rest of the family profile is upstream's.
    assert kc.hc_weight_storage == "sharded"
    assert rep.applied_defaults["kv_cache_dtype"] == "float16"
    assert rep.applied_defaults["mamba_ssm_cache_dtype"] == "float32"
    # Explicit flags of the launch line win.
    assert args.mamba_block_size == 1632
    assert args.block_size is None
    assert args.speculative_config["method"] == "mtp"
    assert args.speculative_config["num_speculative_tokens"] == 4
    assert args.partial_prefix_cache is False
    assert args.mamba_cache_mode == "align"
    assert args.max_num_batched_tokens == 8192
    assert args.max_num_seqs == 5
    assert args.gpu_memory_utilization == 0.917
    assert args.split_mtp_phase_pure is True
    assert kc.layer_execution.ple_prefill_conv is True
    assert kc.sm70_sparse.qsa_prefill_tp_rows is True

    # The startup summary says why DCP 2 and host KV were left off.
    assert rep.degradations[0] == _CONNECTOR_NOTE
    banner = format_sm70_ready_banner(
        SimpleNamespace(sm70_auto_profile_report=rep.to_dict()), hardware=hw
    )
    assert f"CompatMode : {_CONNECTOR_NOTE}" in banner

    adm = run_sm70_preflight_admission(args, model_cfg, hardware=hw, mode="enforce")
    assert adm.status == "admit"
    assert adm.issues == []
    assert adm.estimated_cpu_kv_tier_gib == pytest.approx(42.0)
    # Workers + the pinned PLE table + the pinned CPU tier, no host-KV pool.
    assert adm.estimated_host_ram_gib == pytest.approx(
        _PROD_WORKERS_GIB + _PROD_PLE_TABLE_GIB + 42.0, abs=0.05
    )
    assert (
        "CPU KV tier (SimpleCPUOffloadConnector, pinned): 42.0 GiB"
        in format_admission_message(adm)
    )


def test_production_launch_line_without_a_connector_keeps_upstream_profile(
    tmp_path: Path,
):
    model_dir = _prod_model_dir(tmp_path)
    args = _prod_engine_args(model_dir, kv_transfer_config=None)
    model_cfg = _prod_model_config(model_dir)
    hw = _make_hw()

    rep = resolve_sm70_auto_profile(
        args,
        model_cfg,
        usage_context=_SERVER,
        hardware=hw,
        argv=_prod_argv(kv_transfer=False),
    )
    assert rep.family == "qwen38_flash_next"
    assert args.decode_context_parallel_size == 2
    assert args.kv_cache_dtype == "float16"
    assert args.mamba_ssm_cache_dtype == "float32"
    kc = args.kernel_config
    assert kc.qsa_host_kv is True
    assert kc.qsa_host_kv_dtype == "int8_per_token_head"
    assert kc.qsa_host_kv_draft_dtype == "int8_per_token_head"
    assert kc.qsa_host_kv_hot_tokens == 262144
    assert kc.qsa_host_kv_draft_hot_tokens == 65536
    assert kc.qsa_host_kv_prefill_stage_tokens == 262144
    assert kc.qsa_host_kv_state_blocks == 176
    assert kc.qsa_host_kv_history_blocks == 768
    assert kc.qsa_host_kv_trim_warmup_cache is True
    assert kc.hc_weight_storage == "sharded"
    assert rep.applied_defaults["decode_context_parallel_size"] == 2
    assert rep.applied_defaults["kernel_config.qsa_host_kv"] is True
    assert not any("kv_connector" in note for note in rep.degradations)
    # Explicit flags still win.
    assert args.mamba_block_size == 1632
    assert args.speculative_config["num_speculative_tokens"] == 4
    assert args.partial_prefix_cache is False

    adm = run_sm70_preflight_admission(args, model_cfg, hardware=hw, mode="warn")
    assert adm.estimated_cpu_kv_tier_gib == 0.0
    # The host-KV pool is budgeted as before.
    assert adm.estimated_host_ram_gib > _PROD_WORKERS_GIB + _PROD_PLE_TABLE_GIB + 1.0
    assert "CPU KV tier" not in format_admission_message(adm)


@pytest.mark.parametrize(
    ("avail_gib", "status", "code"),
    [
        # 6.6 + 95.36 + 42 = 143.96 GiB against MemAvailable less 12 GiB of OS
        # headroom: admitted from about 156 GiB of MemAvailable.
        (156.5, "admit", None),
        # Without the tier (101.96 GiB) both of these would be admitted.
        (150.0, "warn", "tight_host_ram"),
        (120.0, "reject", "insufficient_host_ram"),
    ],
)
def test_production_admission_counts_the_cpu_tier(
    tmp_path: Path, avail_gib: float, status: str, code: str | None
):
    model_dir = _prod_model_dir(tmp_path)
    args = _prod_engine_args(model_dir)
    model_cfg = _prod_model_config(model_dir)
    hw = _make_hw(host_avail_gib=avail_gib)
    resolve_sm70_auto_profile(
        args, model_cfg, usage_context=_SERVER, hardware=hw, argv=_prod_argv()
    )

    adm = run_sm70_preflight_admission(args, model_cfg, hardware=hw, mode="warn")
    assert adm.status == status
    assert [issue.code for issue in adm.issues] == ([code] if code else [])
    if status == "reject":
        assert "QSA_host_KV=0.0, PLE_cache=95.4, CPU_KV_tier=42.0" in (
            adm.issues[0].message
        )
        assert "cpu_bytes_to_use" in adm.issues[0].suggestion
        with pytest.raises(RuntimeError, match="CPU_KV_tier=42.0"):
            run_sm70_preflight_admission(args, model_cfg, hardware=hw, mode="enforce")


@pytest.mark.parametrize(
    "overrides",
    [
        {"kv_transfer_config": dict(_PROD_KV_TRANSFER)},
        {"kv_transfer_config": json.dumps(_PROD_KV_TRANSFER)},
        {"kv_transfer_config": None, "kv_offloading_size": 42.0},
    ],
    ids=["dict", "json-string", "kv-offloading-size"],
)
def test_profile_skips_host_kv_for_every_form_of_kv_offload(overrides: dict):
    args = _prod_engine_args("/models/affect_c2", **overrides)
    rep = resolve_sm70_auto_profile(
        args,
        _prod_model_config("/models/affect_c2"),
        usage_context=_SERVER,
        hardware=_make_hw(),
        argv=_prod_argv(kv_transfer=False),
    )
    assert args.decode_context_parallel_size == 1
    assert args.kernel_config.qsa_host_kv is False
    assert args.kernel_config.qsa_host_kv_state_blocks == 0
    assert args.kv_cache_dtype == "float16"
    blocker = kv_connector_blocking_qsa_host_kv(args)
    assert blocker is not None
    assert rep.degradations[0].startswith(f"{blocker}: skipped ")


def test_kv_connector_blocking_qsa_host_kv_follows_the_kv_policy():
    def blocker(**fields) -> str | None:
        return kv_connector_blocking_qsa_host_kv(SimpleNamespace(**fields))

    # resolve_qsa_host_kv(): kv_offloading_size or any kv_connector.
    assert blocker() is None
    assert blocker(kv_transfer_config=None, kv_offloading_size=None) is None
    assert blocker(kv_transfer_config={}) is None
    assert blocker(kv_transfer_config="not json") is None
    assert blocker(kv_transfer_config=KVTransferConfig()) is None
    connector = KVTransferConfig(kv_connector="NixlConnector", kv_role="kv_both")
    assert blocker(kv_transfer_config=connector) == "kv_connector=NixlConnector"
    assert (
        blocker(kv_transfer_config='{"kv_connector": "LMCacheConnectorV1"}')
        == "kv_connector=LMCacheConnectorV1"
    )
    assert blocker(kv_offloading_size=8.0) == "kv_offloading_size=8.0"
    assert (
        blocker(kv_transfer_config=connector, kv_offloading_size=8.0)
        == "kv_offloading_size=8.0"
    )


def test_explicit_dcp_and_host_kv_flags_still_win_with_a_connector():
    kernel_config = dict(_PROD_KERNEL_CONFIG, qsa_host_kv=True)
    args = _prod_engine_args(
        "/models/affect_c2",
        decode_context_parallel_size=2,
        kernel_config=TypeAdapter(KernelConfig).validate_json(
            json.dumps(kernel_config)
        ),
    )
    rep = resolve_sm70_auto_profile(
        args,
        _prod_model_config("/models/affect_c2"),
        usage_context=_SERVER,
        hardware=_make_hw(),
        argv=_prod_argv(kernel_config=kernel_config) + ["-dcp", "2"],
    )
    # The user's values are kept; the profile adds no host-KV sizes to them.
    assert args.decode_context_parallel_size == 2
    assert args.kernel_config.qsa_host_kv is True
    assert args.kernel_config.qsa_host_kv_state_blocks == 0
    assert args.kernel_config.qsa_host_kv_history_blocks == 0
    assert rep.degradations[0] == (
        "kv_connector=SimpleCPUOffloadConnector: skipped QSA host KV defaults "
        "(QSA host KV is not qualified with KV connectors)"
    )


def _small_model(tmp_path: Path) -> tuple[SimpleNamespace, str]:
    model_dir = tmp_path / "small-model"
    model_dir.mkdir()
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 20 * _GIB}, "weight_map": {}}),
        encoding="utf-8",
    )
    model_cfg = SimpleNamespace(
        model=str(model_dir),
        architectures=["Qwen3ForCausalLM"],
        max_model_len=32768,
        hf_text_config=SimpleNamespace(layer_types=[], num_hidden_layers=32),
    )
    return model_cfg, str(model_dir)


def _generic_engine_args(model: str, **overrides) -> SimpleNamespace:
    fields = {
        "model": model,
        "tensor_parallel_size": 4,
        "pipeline_parallel_size": 1,
        "data_parallel_size_local": None,
        "decode_context_parallel_size": 1,
        "block_size": None,
        "max_num_seqs": None,
        "enforce_eager": False,
        "speculative_config": None,
        "enable_prefix_caching": None,
        "kernel_config": KernelConfig(),
        "kv_transfer_config": None,
        "kv_offloading_size": None,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def test_admission_does_not_budget_host_kv_that_a_connector_blocks(tmp_path: Path):
    model_cfg, model = _small_model(tmp_path)
    hw = _make_hw()
    workers_gib = 1.4 * 4 + 1.0

    def admit(**overrides):
        args = _generic_engine_args(
            model,
            kernel_config=KernelConfig(
                qsa_host_kv=True, qsa_host_kv_history_blocks=768
            ),
            **overrides,
        )
        return run_sm70_preflight_admission(args, model_cfg, hardware=hw, mode="warn")

    # Explicit kernel_config.qsa_host_kv without a connector: the pool counts
    # (8 layers x 2 heads x K+V x D256 x 1.05 B over 768 blocks of 2048).
    pool_gib = 768 * 2048 * (2 * 8 * 2 * 256 * 1.05) / _GIB
    host_kv = admit()
    assert host_kv.estimated_host_ram_gib == pytest.approx(
        workers_gib + pool_gib, abs=0.05
    )
    assert host_kv.estimated_cpu_kv_tier_gib == 0.0

    # Any connector keeps host KV inactive: neither the host pool nor its GPU
    # hot cache is budgeted, and another connector's memory is not guessed.
    other = admit(
        kv_transfer_config=KVTransferConfig(
            kv_connector="NixlConnector", kv_role="kv_both"
        )
    )
    assert other.estimated_host_ram_gib == pytest.approx(workers_gib, abs=0.05)
    assert other.estimated_cpu_kv_tier_gib == 0.0
    assert (
        other.estimated_total_vram_per_rank_gib
        < host_kv.estimated_total_vram_per_rank_gib
    )

    # The SimpleCPUOffload tier replaces it in the budget.
    tier = admit(kv_transfer_config=dict(_PROD_KV_TRANSFER))
    assert tier.estimated_cpu_kv_tier_gib == pytest.approx(42.0)
    assert tier.estimated_host_ram_gib == pytest.approx(workers_gib + 42.0, abs=0.05)
    assert tier.status == "admit"


def test_simple_cpu_tier_bytes(monkeypatch: pytest.MonkeyPatch):
    def tier_bytes(world_size: int = 4, local_engines: int = 1, **fields) -> int:
        return _estimate_simple_cpu_tier_bytes(
            SimpleNamespace(**fields), world_size, local_engines
        )

    def simple_cpu(extra: dict) -> dict:
        return {
            "kv_connector": "SimpleCPUOffloadConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": extra,
        }

    prod = simple_cpu(_PROD_KV_TRANSFER["kv_connector_extra_config"])
    # A parsed KVTransferConfig, a dict and the raw JSON string agree.
    for form in (
        TypeAdapter(KVTransferConfig).validate_json(json.dumps(prod)),
        prod,
        json.dumps(prod),
    ):
        assert tier_bytes(kv_transfer_config=form) == _PROD_CPU_TIER_BYTES

    # cpu_bytes_to_use is server-wide and split evenly over the ranks.
    odd = simple_cpu({"cpu_bytes_to_use": 10 * _GIB + 3})
    assert tier_bytes(kv_transfer_config=odd) == 10 * _GIB
    # cpu_bytes_to_use_per_rank wins over it.
    per_rank = simple_cpu(
        {"cpu_bytes_to_use": 64 * _GIB, "cpu_bytes_to_use_per_rank": 8 * _GIB}
    )
    assert tier_bytes(kv_transfer_config=per_rank) == 32 * _GIB
    assert tier_bytes(world_size=8, kv_transfer_config=per_rank) == 64 * _GIB
    # The connector's default capacity.
    assert tier_bytes(kv_transfer_config=simple_cpu({})) == 8 * _GIB
    # Every local data-parallel engine pins its own tier.
    assert tier_bytes(local_engines=2, kv_transfer_config=prod) == (
        2 * _PROD_CPU_TIER_BYTES
    )
    # Options the size does not depend on are left to the connector.
    assert (
        tier_bytes(kv_transfer_config=simple_cpu({"lazy_offload": "maybe"})) == 8 * _GIB
    )

    # No tier without prefix caching, without a connector or with another one.
    assert tier_bytes(kv_transfer_config=prod, enable_prefix_caching=False) == 0
    assert tier_bytes(kv_transfer_config=prod, enable_prefix_caching=None) > 0
    assert tier_bytes() == 0
    assert tier_bytes(kv_transfer_config={"kv_connector": "NixlConnector"}) == 0

    # --kv-offloading-size selects this connector only for the native backend
    # with VLLM_USE_SIMPLE_KV_OFFLOAD=1, and then sets its size.
    assert tier_bytes(kv_offloading_size=16.0) == 0
    monkeypatch.setenv("VLLM_USE_SIMPLE_KV_OFFLOAD", "1")
    assert tier_bytes(kv_offloading_size=16.0) == 16 * _GIB
    assert tier_bytes(kv_offloading_size=16.0, kv_transfer_config=prod) == 16 * _GIB
    assert tier_bytes(kv_offloading_size=16.0, kv_offloading_backend="lmcache") == 0


def test_admission_warns_about_a_tier_size_the_connector_refuses(tmp_path: Path):
    model_cfg, model = _small_model(tmp_path)
    args = _generic_engine_args(
        model,
        kv_transfer_config={
            "kv_connector": "SimpleCPUOffloadConnector",
            "kv_connector_extra_config": {"cpu_bytes_to_use": 0},
        },
    )
    adm = run_sm70_preflight_admission(
        args, model_cfg, hardware=_make_hw(), mode="enforce"
    )
    assert adm.status == "warn"
    assert [issue.code for issue in adm.issues] == ["invalid_cpu_kv_tier_size"]
    assert "cpu_bytes_to_use" in adm.issues[0].message
    assert adm.estimated_cpu_kv_tier_gib == 0.0
