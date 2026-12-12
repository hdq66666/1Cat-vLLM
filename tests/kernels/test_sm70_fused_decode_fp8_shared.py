# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM70 kernel checks for the FP8-shared fused MoE decode.

Synthetic weights of the production TP4 shapes. The stages the handoff reuses
from the unfused path are compared bit for bit; the fused shared down
projection, gate and add are compared with today's operators within the
stated bound, because their FP32 summation order differs.
"""

from types import SimpleNamespace as NS

import pytest
import torch
import torch.nn.functional as F

import vllm.envs as envs
from vllm import _sm70_ops as sm70_ops
from vllm._sm70_flashnext_prefill_ops import has_sm70_flashnext_prefill_ops
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExpertsOrder,
)
from vllm.models.qwen4_exp.nvidia import sm70_fp16_gemv as gemv
from vllm.models.qwen4_exp.nvidia import sm70_hcx as hcx

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
    reason="requires SM70",
)

HD, EXPERTS, INTER, TOP_K = 2560, 512, 160, 10
ROWS = (2, 5, 6, 8)
BLOCK = "fp8_shared_kernel_test"
# Packed NVFP4 expert banks and their scales for the TP4 shard.
W13_SHAPE, S13_SHAPE = (EXPERTS, HD, INTER // 4), (EXPERTS, HD // 16, 2 * INTER)
W2_SHAPE, S2_SHAPE = (EXPERTS, INTER, HD // 8), (EXPERTS, INTER // 16, HD)
# Fused launches and the unfused operators they repeat, by scale storage.
FUSED_OPS = {
    False: (
        "nvfp4_grouped_w13_preplanned_sm70_out",
        "nvfp4_grouped_w2_batch_reduce_shared_sm70_out",
    ),
    True: (
        "nvfp4_grouped_w13_raw_preplanned_sm70_out",
        "nvfp4_grouped_w2_batch_reduce_raw_shared_sm70_out",
    ),
}
TODAY_OPS = {
    False: ("nvfp4_grouped_w13_sm70_out", "nvfp4_grouped_w2_batch_reduce_sm70_out"),
    True: (
        "nvfp4_grouped_w13_raw_sm70_out",
        "nvfp4_grouped_w2_batch_reduce_raw_sm70_out",
    ),
}


def _require(namespace, *names):
    for name in names:
        if not hasattr(namespace, name):
            pytest.skip(f"{name} unavailable")


def _bits(tensor):
    return tensor.contiguous().view(torch.int16)


def _ordinal(tensor):
    """FP16 bit patterns as integers ordered like the values (+0 == -0)."""
    bits = _bits(tensor).to(torch.int32)
    return torch.where(bits < 0, -(bits & 0x7FFF), bits)


@pytest.fixture(autouse=True)
def production_precision(monkeypatch):
    # The loader requires FP32 accumulation and reductions for this model.
    # cuBLASModule serves these flags through __getattr__/__setattr__, so
    # monkeypatch.setattr would record them as absent and delete them on undo.
    backend = torch.backends.cuda.matmul
    names = (
        "allow_fp16_reduced_precision_reduction",
        "allow_fp16_accumulation",
    )
    before = [getattr(backend, name) for name in names]
    for name in names:
        setattr(backend, name, False)
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    envs.disable_envs_cache()
    yield
    for name, value in zip(names, before):
        setattr(backend, name, value)
    envs.disable_envs_cache()


@pytest.fixture(scope="module")
def weights():
    import vllm._C  # noqa: F401

    _require(
        torch.ops._C,
        "fp8_qpn8_prepare_sm70",
        "fp8_qpn8_dispatch_sm70_out",
        "fp8_qpn8_gated_pair_sm70_out",
        "qwen38_router_batch_sm70_out",
        *hcx._FP8_SHARED_GATE_OPS,
    )
    torch.manual_seed(20261212)
    dev = torch.device("cuda")
    # Channel-FP8 gate/up: E4M3 codes and FP32 channel scales, packed the way
    # the loader keeps them.
    gate_up = (torch.randn(2 * INTER, HD, device=dev) * 16).to(torch.float8_e4m3fn)
    gate_up_scale = torch.rand(2 * INTER, 1, device=dev) * 0.005 + 0.002
    codes, scales = torch.ops._C.fp8_qpn8_prepare_sm70(gate_up, gate_up_scale)
    # The (2560, 160) down projection has partial packing tiles, so the loader
    # unpacks it: FP32 product of code and channel scale, rounded once.
    down = (torch.randn(HD, INTER, device=dev) * 16).to(torch.float8_e4m3fn)
    down_scale = torch.rand(HD, 1, device=dev) * 0.005 + 0.002
    value = NS(
        router=torch.randn(EXPERTS, HD, device=dev, dtype=torch.float16) * 0.02,
        codes=codes,
        scales=scales,
        down=(down.float() * down_scale).to(torch.float16),
        gate=torch.randn(1, HD, device=dev, dtype=torch.float16) * 0.05,
        w13=torch.randint(
            -(2**31), 2**31 - 1, W13_SHAPE, device=dev, dtype=torch.int32
        ),
        w2=torch.randint(-(2**31), 2**31 - 1, W2_SHAPE, device=dev, dtype=torch.int32),
        # Prepared FP16 scales, small enough to keep every stage finite.
        s13=torch.rand(S13_SHAPE, device=dev, dtype=torch.float16) * 0.05,
        s2=torch.rand(S2_SHAPE, device=dev, dtype=torch.float16) * 0.05,
        # Raw storage: E4M3 scale codes in [0.5, 2) times an FP32 global scale.
        c13=torch.randint(0x30, 0x40, S13_SHAPE, device=dev, dtype=torch.uint8),
        c2=torch.randint(0x30, 0x40, S2_SHAPE, device=dev, dtype=torch.uint8),
        g13=torch.rand(EXPERTS, 2, device=dev) * 0.02 + 0.005,
        g2=torch.rand(EXPERTS, device=dev) * 0.02 + 0.005,
    )
    yield value
    del value
    torch.cuda.empty_cache()


class Router:
    """The FP16 router as the loader leaves it: weight plus batch pack."""

    def __init__(self, weight):
        self.weight = weight
        self._sm70_mtp_router_packed = gemv._pack_router_batch_weight(weight)
        self.logits = None

    def __call__(self, x):
        # The operator today's projection dispatch selects for M=2..16.
        self.logits = x.new_empty((x.shape[0], EXPERTS))
        torch.ops._C.qwen38_router_batch_sm70_out(
            self.logits, x, self._sm70_mtp_router_packed
        )
        return self.logits, None


class SharedGateUp:
    """The channel-FP8 shared gate/up projection in its packed QPN8 layout."""

    sm70_fp8_qpn8 = sm70_fp8_gated_silu = True
    bias = None
    gather_output = False
    quant_method = NS(apply_fused_silu_and_mul=lambda layer, x: None)

    def __init__(self, codes, scales):
        self.weight, self.weight_scale_inv = codes, scales
        self.act = None

    def forward_fused_silu_and_mul(self, x):
        # What the gated-SiLU route reaches through its opaque dispatch for
        # M <= 32: split 8, two accumulator chains, no code prefetch.
        self.act = x.new_empty((x.shape[0], INTER))
        torch.ops._C.fp8_qpn8_dispatch_sm70_out(
            self.act, 0, x, self.weight, self.weight_scale_inv, 8, 2, False, True
        )
        return self.act


def make_block(w, *, raw=False, interleaved=False, down=None):
    """A MoE block in the state admission accepts for the production layout."""
    dev = w.router.device

    def plan(*shape):
        return torch.empty(*shape, dtype=torch.int32, device=dev)

    def half(*shape):
        return torch.empty(*shape, dtype=torch.float16, device=dev)

    experts = NS(
        is_internal_router=False,
        # No ``_forward_outputs``: reaching the fallback fails the test.
        runner=NS(
            router=NS(
                top_k=TOP_K, renormalize=True, scoring_func="softmax", eplb_state=None
            ),
            routed_scaling_factor=1.0,
        ),
        sm70_nvfp4_grouped_batch=True,
        sm70_nvfp4_num_experts=EXPERTS,
        sm70_nvfp4_hidden_size=HD,
        sm70_nvfp4_intermediate_size=INTER,
        sm70_nvfp4_top_k=TOP_K,
        sm70_nvfp4_qwen38_fused_swiglu_prefill=interleaved,
        sm70_fp4_codec=NS(raw_scale=raw, raw_fast_qpn=True),
        sm70_fp4_decode_gemv=None,
        w13_tm_weight=w.w13,
        w13_tm_scales=w.s13,
        w13_raw_scale_codes=w.c13,
        w13_raw_global_scales=w.g13,
        w2_tm_weight=w.w2,
        w2_tm_scales=w.s2,
        w2_raw_scale_codes=w.c2,
        w2_raw_global_scales=w.g2,
        _nvfp4_grouped_rows=plan(640, 8),
        _nvfp4_grouped_experts=plan(640),
        _nvfp4_grouped_sizes=plan(640),
        _nvfp4_grouped_total=plan(1),
        _nvfp4_sm70_output=half(18, HD),
        _nvfp4_sm70_gate_up=half(1, 2 * INTER),
        _nvfp4_sm70_intermediate=half(18 * TOP_K, INTER),
        _nvfp4_sm70_sorted_output=half(1, HD),
    )
    shared_expert = NS(
        gate_up_proj=SharedGateUp(w.codes, w.scales),
        down_proj=NS(weight=w.down if down is None else down, bias=None),
        expert_gate=NS(weight=w.gate, bias=None),
    )
    # The runner's shared-expert wrapper, without an auxiliary stream: the
    # handoff then runs the gate/up inline.
    experts.runner.shared_experts = NS(
        _layer=shared_expert,
        _stream=None,
        maybe_sync_shared_experts_stream=lambda x: None,
        _determine_shared_experts_order=lambda x: SharedExpertsOrder.NO_OVERLAP,
    )
    return NS(
        _sm70_fused_decode_fp8_shared=True,
        gate=Router(w.router),
        shared_expert=shared_expert,
        experts=experts,
    )


def bank(w, stage, raw):
    """Weight and scale arguments of one expert stage, as the codec binds them."""
    if raw:
        return (
            getattr(w, stage),
            getattr(w, "c" + stage[1:]),
            getattr(w, "g" + stage[1:]),
        )
    return getattr(w, stage), getattr(w, "s" + stage[1:])


def new_plan(dev):
    return (
        torch.empty(640, 8, dtype=torch.int32, device=dev),
        torch.empty(640, dtype=torch.int32, device=dev),
        torch.empty(640, dtype=torch.int32, device=dev),
        torch.empty(1, dtype=torch.int32, device=dev),
    )


def hidden(rows, seed):
    torch.manual_seed(seed)
    return torch.randn(rows, HD, device="cuda", dtype=torch.float16) * 0.25


@pytest.fixture
def decode(monkeypatch):
    def run(block, x):
        monkeypatch.setitem(hcx._FUSED_MOE_BLOCKS, BLOCK, block)
        return hcx._fused_moe_decode(x, BLOCK)

    return run


@pytest.fixture
def selection(monkeypatch):
    """Keep the top-k tensors the fused select+plan launch writes."""
    seen = {}
    native = torch.ops._C.nvfp4_select_and_plan_sm70_out

    def spy(weights, ids, source, rows, experts, sizes, total, logits):
        native(weights, ids, source, rows, experts, sizes, total, logits)
        seen.update(weights=weights, ids=ids, source=source, logits=logits)

    monkeypatch.setattr(torch.ops._C, "nvfp4_select_and_plan_sm70_out", spy)
    return seen


@pytest.mark.parametrize("raw", [False, True])
def test_prepared_layouts_pass_block_admission(raw, weights):
    _require(torch.ops._C, *FUSED_OPS[raw])
    if not sm70_ops.has_nvfp4_grouped_batch_reduce_dispatch():
        pytest.skip("grouped batch-reduce dispatch unavailable")
    block = make_block(weights, raw=raw)
    assert tuple(weights.codes.shape) == (HD, 2 * INTER)
    assert tuple(weights.scales.shape) == (1, 2 * INTER)
    assert hcx._fp8_shared_block_reason(block) is None


@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("rows", ROWS)
def test_reused_stages_are_bit_identical_to_the_unfused_operators(
    rows, interleaved, raw, weights, decode, selection
):
    pytest.importorskip("vllm._sm70_router_C")
    _require(torch.ops.vllm_sm70_router, "top10_batch")
    _require(torch.ops._C, *FUSED_OPS[raw], *TODAY_OPS[raw])
    w13_today, w2_today = (getattr(torch.ops._C, name) for name in TODAY_OPS[raw])
    dev = weights.router.device
    x = hidden(rows, 100 * rows + 10 * interleaved + raw)
    # A zero shared down projection leaves the routed half alone in the output.
    block = make_block(
        weights, raw=raw, interleaved=interleaved, down=torch.zeros_like(weights.down)
    )
    out = decode(block, x)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()

    # Stage 1: the router and the channel-FP8 gate/up of the unfused path.
    logits = torch.empty(rows, EXPERTS, dtype=torch.float16, device=dev)
    torch.ops._C.qwen38_router_batch_sm70_out(
        logits, x, block.gate._sm70_mtp_router_packed
    )
    assert selection["logits"] is block.gate.logits
    assert torch.equal(_bits(block.gate.logits), _bits(logits))
    act = torch.empty(rows, INTER, dtype=torch.float16, device=dev)
    torch.ops._C.fp8_qpn8_gated_pair_sm70_out(
        act, x, weights.codes, weights.scales, 8, 2, True, False
    )
    assert torch.equal(_bits(block.shared_expert.gate_up_proj.act), _bits(act))

    # Stage 2: the native top-10 the unfused router calls.
    topk = torch.empty(rows, TOP_K, dtype=torch.float32, device=dev)
    ids = torch.empty(rows, TOP_K, dtype=torch.int32, device=dev)
    source = torch.empty(rows, TOP_K, dtype=torch.int32, device=dev)
    torch.ops.vllm_sm70_router.top10_batch(topk, ids, source, logits)
    assert torch.equal(selection["ids"], ids)
    assert torch.equal(selection["source"], source)
    assert torch.equal(selection["weights"].view(torch.int32), topk.view(torch.int32))

    # Stage 3: grouped W13 with the split the unfused path uses for this M.
    plan = new_plan(dev)
    mid = torch.empty(rows * TOP_K, INTER, dtype=torch.float16, device=dev)
    w13_today(
        mid,
        x,
        *bank(weights, "w13", raw),
        ids.view(-1),
        *plan,
        8 if 6 <= rows <= 8 else 4,
        interleaved,
    )
    fused_mid = block.experts._nvfp4_sm70_intermediate[: rows * TOP_K]
    assert torch.equal(_bits(fused_mid), _bits(mid))

    # Stage 4, routed half: grouped W2 with the batch reduction. The fused
    # launch adds a zero shared term, as the unfused ``routed + shared`` does,
    # which turns a negative zero into a positive one.
    routed = torch.empty(rows, HD, dtype=torch.float16, device=dev)
    w2_today(
        routed,
        torch.empty(0, HD, dtype=torch.float16, device=dev),
        mid,
        *bank(weights, "w2", raw),
        topk,
        *plan,
    )
    assert torch.equal(_bits(out), _bits(routed + torch.zeros_like(routed)))


def today_shared(gate_op, x, act, down_w, gate_w):
    """The unfused shared expert after its activation, by gate operator."""
    down = F.linear(act, down_w)
    if gate_op == "exact":
        if not sm70_ops.has_qwen38_shared_gate_exact():
            pytest.skip("qwen38_shared_gate_exact_out unavailable")
        sm70_ops.qwen38_shared_gate_exact_out(down, x, gate_w)
        return down
    if gate_op == "sigmoid_mul":
        if not sm70_ops.has_qwen38_shared_gate_sigmoid_mul():
            pytest.skip("qwen38_shared_gate_sigmoid_mul_out unavailable")
        sm70_ops.qwen38_shared_gate_sigmoid_mul_out(down, F.linear(x, gate_w))
        return down
    if gate_op in ("fn_dot_mul", "fn_mul"):
        if not has_sm70_flashnext_prefill_ops():
            pytest.skip("Flash-Next prefill extension unavailable")
        if gate_op == "fn_dot_mul":
            return torch.ops.vllm.qwen38_fn_shared_gate_dot_mul(down, x, gate_w)
        return torch.ops.vllm.qwen38_fn_shared_gate_mul(down, F.linear(x, gate_w))
    # What both Flash-Next operators compute while a CUDA graph is captured.
    return torch.sigmoid(F.linear(x, gate_w)) * down


@pytest.mark.parametrize(
    "gate_op", ["exact", "sigmoid_mul", "fn_dot_mul", "fn_mul", "torch"]
)
def test_fused_shared_down_gate_add_is_within_the_stated_bound(gate_op, weights):
    _require(torch.ops._C, *FUSED_OPS[False])
    w13_fused, w2_fused = (getattr(torch.ops._C, name) for name in FUSED_OPS[False])
    dev = weights.router.device
    differing = total = 0
    for rows in ROWS:
        x = hidden(rows, 7000 + rows)
        act = torch.empty(rows, INTER, dtype=torch.float16, device=dev)
        torch.ops._C.fp8_qpn8_gated_pair_sm70_out(
            act, x, weights.codes, weights.scales, 8, 2, True, False
        )
        # A real route plan and intermediate keep the W2 warps busy, while
        # zero routing weights leave only the shared term in the output.
        logits = torch.empty(rows, EXPERTS, dtype=torch.float16, device=dev)
        torch.ops._C.qwen38_router_batch_sm70_out(
            logits, x, gemv._pack_router_batch_weight(weights.router)
        )
        topk = torch.empty(rows, TOP_K, dtype=torch.float32, device=dev)
        ids = torch.empty(rows, TOP_K, dtype=torch.int32, device=dev)
        source = torch.empty(rows, TOP_K, dtype=torch.int32, device=dev)
        plan = new_plan(dev)
        torch.ops._C.nvfp4_select_and_plan_sm70_out(topk, ids, source, *plan, logits)
        mid = torch.empty(rows * TOP_K, INTER, dtype=torch.float16, device=dev)
        w13_fused(
            mid,
            x,
            *bank(weights, "w13", False),
            ids.view(-1),
            *plan,
            8 if 6 <= rows <= 8 else 4,
            False,
        )
        assert torch.isfinite(mid).all()
        out = torch.empty(rows, HD, dtype=torch.float16, device=dev)
        w2_fused(
            out,
            mid,
            *bank(weights, "w2", False),
            torch.zeros_like(topk),
            *plan,
            x,
            act,
            weights.down,
            weights.gate,
        )
        ref = today_shared(gate_op, x, act, weights.down, weights.gate)
        torch.cuda.synchronize()
        ulps = (_ordinal(out) - _ordinal(ref)).abs()
        # Printed before any threshold so a failure still reports the data.
        print(
            f"{gate_op} m={rows}: FP16 ulp distance histogram (last bin is >= 8) "
            f"{torch.bincount(ulps.flatten().clamp(max=8), minlength=9).tolist()}"
        )
        assert torch.isfinite(out).all()
        torch.testing.assert_close(out, ref, rtol=2e-3, atol=2e-3)
        large = ref.abs() >= 2**-10
        assert int(ulps[large].max()) <= 2
        differing += int((ulps != 0).sum())
        total += ulps.numel()
    # One FP16 gate that rounds the other way moves a whole row, so the
    # fraction is taken over every row of the four batch sizes.
    assert differing / total < 0.05


@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("rows", ROWS)
def test_handoff_cudagraph_replay_is_bit_equal_to_eager(rows, raw, weights, decode):
    _require(torch.ops._C, *FUSED_OPS[raw])
    block = make_block(weights, raw=raw)
    x = hidden(rows, 9000 + 10 * rows + raw)
    for _ in range(3):
        decode(block, x)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = decode(block, x)
    for scale in (0.0, 0.01, 0.25, 3.0):
        x.normal_(0, scale)
        captured.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        replayed = captured.clone()
        eager = decode(block, x)
        torch.cuda.synchronize()
        assert torch.isfinite(replayed).all()
        assert torch.equal(_bits(replayed), _bits(eager))


def test_select_and_plan_rejects_nine_rows():
    # The fused range ends at M=8 because this launch does.
    import vllm._C  # noqa: F401

    _require(torch.ops._C, "nvfp4_select_and_plan_sm70_out")
    dev = torch.device("cuda")
    logits = torch.zeros(9, EXPERTS, dtype=torch.float16, device=dev)
    topk = torch.empty(9, TOP_K, dtype=torch.float32, device=dev)
    ids = torch.empty(9, TOP_K, dtype=torch.int32, device=dev)
    source = torch.empty(9, TOP_K, dtype=torch.int32, device=dev)
    with pytest.raises(RuntimeError, match=r"\[1\.\.8, 512\]"):
        torch.ops._C.nvfp4_select_and_plan_sm70_out(
            topk, ids, source, *new_plan(dev), logits
        )
