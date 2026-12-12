# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU admission regressions for the FP8-shared fused MoE decode.

Recording stand-ins replace every native operator. These tests state which
block is admitted and why another is not; they make no arithmetic claim.
"""

import itertools
from types import SimpleNamespace as NS

import pytest
import torch

from vllm import _custom_ops as custom_ops
from vllm import envs
from vllm.logger import init_logger
from vllm.models.qwen4_exp.nvidia import sm70_fp16_gemv as gemv
from vllm.models.qwen4_exp.nvidia import sm70_hcx as hcx
from vllm.sm70_profiles.acceleration import loaded_sm70_preparations

HD = 2560
RAW_OPS = (
    "nvfp4_grouped_w13_raw_preplanned_sm70_out",
    "nvfp4_grouped_w2_batch_reduce_raw_shared_sm70_out",
)
PREPARED_OPS = (
    "nvfp4_grouped_w13_preplanned_sm70_out",
    "nvfp4_grouped_w2_batch_reduce_shared_sm70_out",
)
NATIVE_OPS = (
    *hcx._FP8_SHARED_GATE_OPS,
    *PREPARED_OPS,
    "qwen38_router_shared_up_batch_sm70_out",
    "nvfp4_grouped_w2_batch_reduce_sm70_out",
    "nvfp4_grouped_w2_batch_reduce_raw_sm70_out",
)
# Production TP4 shapes. The stand-ins never read them, so blocks share them.
ROUTER_W = torch.zeros(512, HD, dtype=torch.float16)
GATE_UP_CODES = torch.zeros(HD, 320, dtype=torch.uint8)
GATE_UP_SCALES = torch.ones(1, 320, dtype=torch.float16)
DOWN_W = torch.zeros(HD, 160, dtype=torch.float16)
GATE_W = torch.zeros(1, HD, dtype=torch.float16)
_LOGGER_IDS = itertools.count()


@pytest.fixture(autouse=True)
def restore_precision():
    backend = torch.backends.cuda.matmul
    names = (
        "allow_fp16_reduced_precision_reduction",
        "allow_fp16_accumulation",
    )
    before = [getattr(backend, name) for name in names]
    # The loader requires FP32 accumulation and reductions for this model.
    for name in names:
        setattr(backend, name, False)
    envs.disable_envs_cache()
    yield
    for name, value in zip(names, before):
        setattr(backend, name, value)
    envs.disable_envs_cache()


class Recorder:
    """Callable stand-in that records its name and arguments."""

    def __init__(self, calls, name, result, **attributes):
        self.calls, self.name, self.result = calls, name, result
        vars(self).update(attributes)

    def __call__(self, *args):
        self.calls.append((self.name, args))
        return self.result(*args)


def install_ops(monkeypatch, calls, missing=(), effects=None):
    """Replace ``torch.ops._C`` by recording stand-ins for the named operators."""
    effects = effects or {}
    monkeypatch.setattr(
        torch.ops,
        "_C",
        NS(
            **{
                name: Recorder(calls, name, effects.get(name, lambda *args: None))
                for name in NATIVE_OPS
                if name not in missing
            }
        ),
    )


def make_block(calls, *, raw=True):
    """A MoE block as the loader leaves it for the production checkpoint."""
    gate_up = NS(
        sm70_fp8_qpn8=True,
        sm70_fp8_gated_silu=True,
        weight=GATE_UP_CODES,
        weight_scale_inv=GATE_UP_SCALES,
        bias=None,
        gather_output=False,
        quant_method=NS(apply_fused_silu_and_mul=lambda layer, x: None),
        forward_fused_silu_and_mul=Recorder(
            calls,
            "fused_silu",
            lambda x: torch.zeros(x.shape[0], 160, dtype=torch.float16),
        ),
    )
    runner = NS(
        router=NS(top_k=10, renormalize=True, scoring_func="softmax", eplb_state=None),
        routed_scaling_factor=1.0,
        _forward_outputs=Recorder(
            calls,
            "forward_outputs",
            lambda x, logits: (torch.ones_like(x), torch.full_like(x, 2.0), HD),
        ),
    )
    experts = NS(
        is_internal_router=False,
        runner=runner,
        sm70_nvfp4_grouped_batch=True,
        sm70_nvfp4_num_experts=512,
        sm70_nvfp4_hidden_size=HD,
        sm70_nvfp4_intermediate_size=160,
        sm70_nvfp4_top_k=10,
        sm70_nvfp4_qwen38_fused_swiglu_prefill=False,
        sm70_fp4_codec=NS(raw_scale=raw, raw_fast_qpn=True),
        sm70_fp4_decode_gemv=None,
        _nvfp4_grouped_rows=torch.empty(640, 8, dtype=torch.int32),
        _nvfp4_grouped_experts=torch.empty(640, dtype=torch.int32),
        _nvfp4_grouped_sizes=torch.empty(640, dtype=torch.int32),
        _nvfp4_grouped_total=torch.empty(1, dtype=torch.int32),
    )
    return NS(
        _sm70_hcx_fused_moe_name="layer0",
        gate=Recorder(
            calls,
            "gate",
            lambda x: (torch.zeros(x.shape[0], 512, dtype=torch.float16), None),
            weight=ROUTER_W,
        ),
        shared_expert=NS(
            gate_up_proj=gate_up,
            down_proj=NS(weight=DOWN_W, bias=None),
            expert_gate=NS(weight=GATE_W, bias=None),
        ),
        experts=experts,
    )


def make_config(switch=True):
    return NS(
        kernel_config=NS(
            sm70_hcx=True,
            layer_execution=NS(fused_moe_decode_fp8_shared=switch, batch_fastpath=True),
            sm70_moe=NS(routing=NS(value=lambda field: True)),
        )
    )


def capture_logs(monkeypatch):
    # A dedicated logger exercises the real once-deduplication without
    # depending on earlier tests or an initialized distributed group.
    logger = init_logger(f"test_fused_decode_fp8_shared.{next(_LOGGER_IDS)}")
    logs: dict[str, list[str]] = {"info": [], "warning": []}
    for level, sink in logs.items():
        monkeypatch.setattr(
            logger,
            level,
            lambda msg, *args, _sink=sink, **kwargs: _sink.append(msg % args),
        )
    monkeypatch.setattr(hcx, "logger", logger)
    return logs


@pytest.fixture
def calls(monkeypatch):
    """Engine facts admission reads: contract, native router and operators."""
    recorded: list[tuple] = []
    install_ops(monkeypatch, recorded)
    monkeypatch.setattr(gemv, "_batch_runtime_contract", lambda cfg=None: True)
    monkeypatch.setattr(custom_ops, "_load_native_sm70_router", lambda: True)
    return recorded


def _set(path, value):
    def mutate(block, cfg, monkeypatch):
        owner, *names, field = path.split(".")
        target = {"block": block, "cfg": cfg}[owner]
        for name in names:
            target = getattr(target, name)
        setattr(target, field, value)

    return mutate


def _without_ops(*names):
    return lambda block, cfg, monkeypatch: install_ops(monkeypatch, [], missing=names)


def _prepared_scales_without_their_ops(block, cfg, monkeypatch):
    block.experts.sm70_fp4_codec = NS(raw_scale=False, raw_fast_qpn=True)
    install_ops(monkeypatch, [], missing=PREPARED_OPS[:1])


_GATE_UP = "block.shared_expert.gate_up_proj."
# Facts of the engine or the binary: they reject every block alike.
ENGINE_WIDE = {
    "sm70_hcx_disabled": _set("cfg.kernel_config.sm70_hcx", False),
    "batch_fastpath_disabled": _set(
        "cfg.kernel_config.layer_execution.batch_fastpath", False
    ),
    "batch_runtime_contract": lambda block, cfg, monkeypatch: monkeypatch.setattr(
        gemv, "_batch_runtime_contract", lambda cfg=None: False
    ),
    "fp16_accumulation_enabled": lambda block, cfg, monkeypatch: setattr(
        torch.backends.cuda.matmul, "allow_fp16_accumulation", True
    ),
    "router_exact_topk_disabled": _set(
        "cfg.kernel_config.sm70_moe.routing.value", lambda field: False
    ),
    "native_router_missing": lambda block, cfg, monkeypatch: monkeypatch.setattr(
        custom_ops, "_load_native_sm70_router", lambda: False
    ),
    "fused_decode_ops_missing": _without_ops("nvfp4_select_and_plan_sm70_out"),
    "batch_reduce_dispatch_missing": _without_ops(
        "nvfp4_grouped_w2_batch_reduce_sm70_out"
    ),
}
# Facts of one block: its neighbors are still admitted.
PER_BLOCK = {
    "gate_up_not_channel_fp8_qpn8": _set(_GATE_UP + "sm70_fp8_gated_silu", False),
    "gate_up_code_layout": _set(
        _GATE_UP + "weight", torch.zeros(320, HD, dtype=torch.float16)
    ),
    "gate_up_scale_layout": _set(_GATE_UP + "weight_scale_inv", torch.ones(1, 320)),
    "gate_up_bias": _set(_GATE_UP + "bias", torch.zeros(320, dtype=torch.float16)),
    "gate_up_gather_output": _set(_GATE_UP + "gather_output", True),
    "gate_up_fused_silu_missing": _set(_GATE_UP + "quant_method", NS()),
    "fp16_shared_pack_present": _set(
        _GATE_UP + "_sm70_mtp_shared_packed",
        torch.zeros(10, 160, 2, 32, 8, dtype=torch.float16),
    ),
    "shared_down_layout": _set(
        "block.shared_expert.down_proj.weight", torch.zeros(HD, 160)
    ),
    "shared_down_bias": _set(
        "block.shared_expert.down_proj.bias", torch.zeros(HD, dtype=torch.float16)
    ),
    "shared_gate_layout": _set(
        "block.shared_expert.expert_gate.weight", torch.zeros(HD, dtype=torch.float16)
    ),
    "shared_gate_bias": _set(
        "block.shared_expert.expert_gate.bias", torch.zeros(1, dtype=torch.float16)
    ),
    "internal_router": _set("block.experts.is_internal_router", True),
    "router_weight_layout": _set(
        "block.gate.weight", torch.zeros(256, 2048, dtype=torch.float16)
    ),
    "router_not_softmax_top10": _set(
        "block.experts.runner.router.scoring_func", "sigmoid"
    ),
    "router_eplb": _set("block.experts.runner.router.eplb_state", NS()),
    "routed_scaling_factor": _set("block.experts.runner.routed_scaling_factor", 2.0),
    "experts_not_grouped_batch": _set("block.experts.sm70_nvfp4_grouped_batch", False),
    "experts_shape": _set("block.experts.sm70_nvfp4_intermediate_size", 320),
    "experts_codec_missing": _set("block.experts.sm70_fp4_codec", None),
    "experts_route_plan_missing": _set("block.experts._nvfp4_grouped_rows", None),
    "experts_decode_gemv_route": _set("block.experts.sm70_fp4_decode_gemv", object()),
    "experts_raw_scale_without_fast_qpn": _set(
        "block.experts.sm70_fp4_codec", NS(raw_scale=True, raw_fast_qpn=False)
    ),
    "fused_w13_w2_ops_missing": _prepared_scales_without_their_ops,
}


def stamps(block):
    return {
        key: value
        for key, value in vars(block).items()
        if key.startswith("_sm70_fused_decode_fp8_shared")
    }


@pytest.mark.parametrize("raw", [True, False])
def test_well_formed_blocks_are_admitted(raw, calls, monkeypatch):
    logs = capture_logs(monkeypatch)
    blocks = [make_block(calls, raw=raw) for _ in range(3)]
    unrelated = NS()
    no_shared = make_block(calls)
    no_shared.shared_expert = None
    model = NS(modules=lambda: [unrelated, *blocks, no_shared])
    assert hcx.attach_sm70_fused_decode_fp8_shared(model, make_config()) == 3
    for block in blocks:
        assert stamps(block) == {"_sm70_fused_decode_fp8_shared": True}
    assert vars(unrelated) == {} and stamps(no_shared) == {}
    assert len(logs["info"]) == 1
    assert "admitted for 3 layers" in logs["info"][0]
    assert "bounded-difference, not bit-identical" in logs["info"][0]
    assert logs["warning"] == []
    # Admission reads static facts only; it executes no operator or forward.
    assert calls == []


@pytest.mark.parametrize("reason", sorted({**ENGINE_WIDE, **PER_BLOCK}))
def test_each_violation_has_its_own_reason(reason, calls, monkeypatch):
    logs = capture_logs(monkeypatch)
    good, bad = make_block(calls), make_block(calls)
    cfg = make_config()
    {**ENGINE_WIDE, **PER_BLOCK}[reason](bad, cfg, monkeypatch)
    model = NS(modules=lambda: [good, bad])
    rejected = 2 if reason in ENGINE_WIDE else 1
    admitted = hcx.attach_sm70_fused_decode_fp8_shared(model, cfg)
    assert admitted == 2 - rejected
    assert stamps(bad) == {
        "_sm70_fused_decode_fp8_shared": False,
        "_sm70_fused_decode_fp8_shared_reason": reason,
    }
    if reason in ENGINE_WIDE:
        assert stamps(good) == stamps(bad)
    else:
        assert stamps(good) == {"_sm70_fused_decode_fp8_shared": True}
    assert len(logs["info"]) == admitted
    assert len(logs["warning"]) == 1
    assert f"{rejected} layers keep the unfused path" in logs["warning"][0]
    assert f"({reason}={rejected})" in logs["warning"][0]
    assert calls == []


@pytest.mark.parametrize("switch", [None, False])
def test_switch_off_reads_and_writes_nothing(switch, calls, monkeypatch):
    logs = capture_logs(monkeypatch)

    def unread(*args, **kwargs):
        raise AssertionError("admission ran with the switch off")

    monkeypatch.setattr(gemv, "_batch_runtime_contract", unread)
    monkeypatch.setattr(custom_ops, "_load_native_sm70_router", unread)
    block = make_block(calls)
    before = set(vars(block))
    model = NS(modules=lambda: [block])
    assert hcx.attach_sm70_fused_decode_fp8_shared(model, make_config(switch)) == 0
    assert set(vars(block)) == before
    assert logs == {"info": [], "warning": []}
    assert calls == []


def test_48_rejections_produce_one_warning(calls, monkeypatch):
    logs = capture_logs(monkeypatch)
    blocks = [make_block(calls) for _ in range(48)]
    for block in blocks:
        block.shared_expert.gate_up_proj.sm70_fp8_qpn8 = False
    blocks[0].shared_expert.down_proj.weight = torch.zeros(HD, 160)
    blocks[0].shared_expert.gate_up_proj.sm70_fp8_qpn8 = True
    model = NS(modules=lambda: blocks)
    assert hcx.attach_sm70_fused_decode_fp8_shared(model, make_config()) == 0
    assert all(block._sm70_fused_decode_fp8_shared is False for block in blocks)
    assert logs["info"] == []
    assert len(logs["warning"]) == 1
    assert "48 layers keep the unfused path" in logs["warning"][0]
    assert (
        "(gate_up_not_channel_fp8_qpn8=47, shared_down_layout=1)" in logs["warning"][0]
    )


def test_switch_without_a_registered_block_is_reported(calls, monkeypatch):
    logs = capture_logs(monkeypatch)
    model = NS(modules=lambda: [NS(), NS(shared_expert=NS())])
    assert hcx.attach_sm70_fused_decode_fp8_shared(model, make_config()) == 0
    assert logs["info"] == []
    assert len(logs["warning"]) == 1
    assert "no fused MoE decode block is registered" in logs["warning"][0]
    assert "the unfused path is retained" in logs["warning"][0]


def test_reattach_replaces_a_stale_reason(calls, monkeypatch):
    capture_logs(monkeypatch)
    block = make_block(calls)
    block.experts.sm70_nvfp4_grouped_batch = False
    model = NS(modules=lambda: [block])
    assert hcx.attach_sm70_fused_decode_fp8_shared(model, make_config()) == 0
    assert block._sm70_fused_decode_fp8_shared_reason == "experts_not_grouped_batch"
    block.experts.sm70_nvfp4_grouped_batch = True
    assert hcx.attach_sm70_fused_decode_fp8_shared(model, make_config()) == 1
    assert stamps(block) == {"_sm70_fused_decode_fp8_shared": True}


def test_admission_is_visible_in_the_loaded_route_report(calls, monkeypatch):
    capture_logs(monkeypatch)
    model = torch.nn.Module()
    for index in range(2):
        block = torch.nn.Module()
        vars(block).update(vars(make_block(calls)))
        model.add_module(f"layer{index}", block)
    model.layer1.experts.sm70_nvfp4_grouped_batch = False
    assert hcx.attach_sm70_fused_decode_fp8_shared(model, make_config()) == 1
    report = loaded_sm70_preparations(model)["variants"]
    assert report["layer0"]["flags"] == {"_sm70_fused_decode_fp8_shared": True}
    assert report["layer0"]["reasons"] == {}
    assert report["layer1"]["flags"] == {"_sm70_fused_decode_fp8_shared": False}
    assert report["layer1"]["reasons"] == {
        "_sm70_fused_decode_fp8_shared_reason": "experts_not_grouped_batch"
    }
