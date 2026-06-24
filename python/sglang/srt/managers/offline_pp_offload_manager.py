from __future__ import annotations

"""Offline PP state offload manager.

Implements prefill-side asynchronous state offload and decode-side asynchronous
prefetch for throughput-oriented offline Pipeline-Parallel serving.

Design (see plan §3.2/3.3/3.3.1):
  - After a wave finishes prefill, its state (KV cache + mamba state for hybrid
    models) is offloaded to host (CPU) and its GPU slots are freed, so prefill
    can keep advancing and accumulate decode waves.
  - During decode, the next wave is prefetched back wave-by-wave ("drip"): as
    soon as free slots appear (released by the finishing DECODING wave) they are
    used to bring back part of the next wave's state, until the whole wave is
    resident and re-mapped, at which point it becomes DECODE_READY.
  - GPU holds at most two waves at a time (double-buffer). This is a structural
    constant, not a tunable.
  - Deadlock avoidance: admission budget check (+ wave splitting), no-progress
    timeout rollback (host keeps the authoritative copy, so dropping the partial
    device copy is lossless), and aging / exclusive-mode fallback.

This module deliberately reuses the pool-level ``get_cpu_copy`` /
``load_cpu_copy`` primitives as the device<->host transfer engine and runs them
on a dedicated stream, rather than coupling to the radix/HiCache prefix-reuse
machinery.
"""

import enum
import contextlib
import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Set

import torch

from sglang.srt.utils.common import get_device_module

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)

# Number of resident waves on GPU. Structural constant of the double-buffer
# scheme (current DECODING wave + next PREFETCHING/DECODE_READY wave), NOT a knob.
RESIDENT_WAVES = 2

# Fraction of the total allocatable slots a single wave may use, leaving margin
# for fragmentation. Combined with the /RESIDENT_WAVES split for admission.
ADMISSION_ALPHA = 0.95


class WaveState(enum.Enum):
    PREFILLING = "prefilling"
    OFFLOADED = "offloaded"
    PREFETCHING = "prefetching"
    DECODE_READY = "decode_ready"
    DECODING = "decoding"


class StateCodec:
    """Hook for compressing/decompressing state on the offload<->prefetch path.

    v1 uses identity (no compression). A future codec (e.g. FP8/INT4 quant) can
    subclass and reduce transfer volume when ``T_decode_wave < T_prefetch_wave``.
    """

    def encode_on_offload(self, cpu_state):
        return cpu_state

    def decode_on_prefetch(self, cpu_state):
        return cpu_state


@dataclass
class _ReqStateEntry:
    """Per-request host-resident state handle within a wave."""

    rid: str
    token_len: int
    # Number of committed KV tokens that actually exist and must be moved
    # (== prompt length at prefill completion). Distinct from token_len, which
    # is the prompt+gen demand used only for the admission budget.
    committed_len: int = 0
    # Host state keyed by global model layer id.
    cpu_state: Dict[int, object] = field(default_factory=dict)
    # Stable device mappings captured before prefill starts. They remain valid
    # until the wave completion event is synchronized and GPU state is freed.
    offload_kv_indices: object = None
    offload_mamba_indices: object = None
    # Device KV slot indices allocated during prefetch (for exact rollback free).
    # With paged allocators this can be longer than committed_len because the
    # allocator works in whole pages. Only the first committed_len entries are
    # written into req_to_token / loaded from the CPU snapshot.
    device_kv_indices: object = None
    # Whether this request's state has been brought back to device (drip unit).
    prefetched: bool = False


@dataclass
class WaveStateHandle:
    wave_id: int
    state: WaveState
    reqs: List["Req"]
    entries: Dict[str, _ReqStateEntry] = field(default_factory=dict)

    # Estimated total device slot demand for decode (KV tokens). Used by the
    # admission budget check.
    d_wave_slots: int = 0

    # Offload bookkeeping (layer-wise).
    offload_done_layers: int = 0
    offload_submitted_layers: Set[int] = field(default_factory=set)
    offload_event: object = None
    offload_copies_complete: bool = False
    offload_start_time: float = 0.0
    first_layer_submit_time: float = 0.0
    last_layer_submit_time: float = 0.0
    offload_ready: bool = False

    # Prefetch (drip) bookkeeping: number of requests brought back so far.
    prefetch_done_units: int = 0
    prefetch_ready: bool = False
    prefetch_event: object = None

    # Deadlock-avoidance bookkeeping.
    last_progress_tick: int = 0
    retry_count: int = 0
    exclusive_mode: bool = False


class OfflinePPStateOffloadManager:
    """Manage offline-PP state offload (prefill) and prefetch (decode)."""

    def __init__(
        self,
        req_to_token_pool: "ReqToTokenPool",
        token_to_kv_pool_allocator: "BaseTokenToKVPoolAllocator",
        server_args: "ServerArgs",
        codec: Optional[StateCodec] = None,
    ) -> None:
        self.req_to_token_pool = req_to_token_pool
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        self.kv_cache = token_to_kv_pool_allocator.get_kvcache()
        self.server_args = server_args
        self.codec = codec or StateCodec()

        self.stall_ticks = server_args.offline_pp_prefetch_stall_ticks
        self.enable_nvtx = getattr(server_args, "enable_layerwise_nvtx_marker", False)

        # Whether this model is hybrid (KV + mamba). HybridReqToTokenPool exposes
        # get_mamba_indices; the kv_cache get_cpu_copy then accepts mamba_indices.
        self.is_hybrid = hasattr(self.req_to_token_pool, "get_mamba_indices")

        device_module = get_device_module()
        # Dedicated transfer streams so offload/prefetch overlap with the main
        # compute stream (full-duplex PCIe: offload=D2H, prefetch=H2D).
        self.offload_stream = device_module.Stream()
        self.prefetch_stream = device_module.Stream()
        self.device_module = device_module

        self.layer_num = self._infer_layer_num()
        self.offload_layer_ids = self._infer_offload_layer_ids()
        if not hasattr(self.kv_cache, "get_cpu_copy_for_layer") or not hasattr(
            self.kv_cache, "load_cpu_copy_for_layer"
        ):
            raise ValueError(
                "--enable-offline-pp-offload requires a cache pool with "
                "layer-wise copy support."
            )

        # Wave registry.
        self._next_wave_id = 0
        self.waves: Dict[int, WaveStateHandle] = {}
        # Queue of OFFLOADED waves waiting for their decode turn (wave_ids).
        self.offloaded_queue: List[int] = []

        self._tick = 0

        logger.info(
            "OfflinePPStateOffloadManager enabled (hybrid=%s, layers=%d, "
            "resident_waves=%d).",
            self.is_hybrid,
            self.layer_num,
            RESIDENT_WAVES,
        )

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _infer_layer_num(self) -> int:
        """Best-effort layer count for logging and future layer-wise hooks.

        Most KV pools expose ``layer_num`` directly. Hybrid linear pools compose
        full-attention KV layers with mamba state layers and expose the counts on
        their sub-pools instead.
        """
        layer_num = getattr(self.kv_cache, "layer_num", None)
        if layer_num is not None:
            return layer_num

        transfer_layer_num = getattr(self.kv_cache, "transfer_layer_num", None)
        if transfer_layer_num is not None:
            return transfer_layer_num

        full_layer_num = getattr(self.kv_cache, "full_layer_nums", None)
        mamba_pool = getattr(self.kv_cache, "mamba_pool", None)
        mamba_layer_num = getattr(mamba_pool, "num_mamba_layers", None)
        if full_layer_num is not None or mamba_layer_num is not None:
            return (full_layer_num or 0) + (mamba_layer_num or 0)

        full_kv_pool = getattr(self.kv_cache, "full_kv_pool", None)
        layer_num = getattr(full_kv_pool, "layer_num", None)
        if layer_num is not None:
            return layer_num

        logger.warning(
            "Unable to infer KV cache layer count for offline PP offload "
            "(kv_cache=%s); continuing with layer_num=0.",
            type(self.kv_cache).__name__,
        )
        return 0

    def _infer_offload_layer_ids(self) -> Set[int]:
        layer_ids = getattr(self.kv_cache, "offload_layer_ids", None)
        if layer_ids is not None:
            return set(layer_ids)
        start_layer = getattr(self.kv_cache, "start_layer", 0) or 0
        return set(range(start_layer, start_layer + self.layer_num))

    @contextlib.contextmanager
    def _nvtx_range(self, message: str):
        if not getattr(self, "enable_nvtx", False):
            yield
            return
        pushed = False
        try:
            torch.cuda.nvtx.range_push(message)
            pushed = True
        except Exception:
            pass
        try:
            yield
        finally:
            if pushed:
                torch.cuda.nvtx.range_pop()

    def tick(self) -> None:
        """Advance the logical scheduler clock (called once per scheduler loop)."""
        self._tick += 1

    def new_wave(self, reqs: List["Req"]) -> WaveStateHandle:
        wave_id = self._next_wave_id
        self._next_wave_id += 1
        d_wave = sum(self._req_slot_demand(r) for r in reqs)
        handle = WaveStateHandle(
            wave_id=wave_id,
            state=WaveState.PREFILLING,
            reqs=list(reqs),
            d_wave_slots=d_wave,
            last_progress_tick=self._tick,
        )
        for r in reqs:
            handle.entries[r.rid] = _ReqStateEntry(
                rid=r.rid,
                token_len=self._req_slot_demand(r),
                committed_len=self._req_committed_len(r),
            )
        self.waves[wave_id] = handle
        logger.info(
            "[offline-pp] wave=%d created state=%s reqs=%d "
            "committed_slots=%d decode_demand_slots=%d active_waves=%d",
            wave_id,
            handle.state.value,
            len(handle.reqs),
            sum(entry.committed_len for entry in handle.entries.values()),
            handle.d_wave_slots,
            len(self.waves),
        )
        return handle

    def begin_prefill_wave(self, reqs: List["Req"]) -> WaveStateHandle:
        """Create a provisional wave and capture its stable device mappings."""
        wave = self.new_wave(reqs)
        wave.offload_start_time = time.perf_counter()
        for req in wave.reqs:
            entry = wave.entries[req.rid]
            entry.offload_kv_indices = self._req_device_indices(
                req, entry.committed_len
            ).clone()
            mamba_indices = self._req_mamba_indices(req)
            entry.offload_mamba_indices = (
                mamba_indices.clone() if mamba_indices is not None else None
            )
        logger.info(
            "[offline-pp] wave=%d offload_start reqs=%d committed_slots=%d "
            "hybrid=%s layers=%d",
            wave.wave_id,
            len(wave.reqs),
            sum(entry.committed_len for entry in wave.entries.values()),
            self.is_hybrid,
            len(self.offload_layer_ids),
        )
        return wave

    def _req_slot_demand(self, req: "Req") -> int:
        """Estimate decode-time device KV slot demand (in tokens) for a req."""
        prompt = len(req.origin_input_ids)
        # max_new_tokens is the upper bound on generated tokens for this req.
        gen = getattr(req.sampling_params, "max_new_tokens", 0) or 0
        return self._align_slot_count(prompt + gen)

    def _align_slot_count(self, token_count: int) -> int:
        page_size = getattr(self.token_to_kv_pool_allocator, "page_size", 1) or 1
        if page_size <= 1 or token_count == 0:
            return token_count
        return ((token_count + page_size - 1) // page_size) * page_size

    def _req_committed_len(self, req: "Req") -> int:
        """Number of KV tokens that actually exist for this req right now.

        At prefill completion this is the committed prompt length; this is what
        must be physically moved device<->host (not the prompt+gen demand).
        """
        committed = getattr(req, "kv_committed_len", 0) or 0
        if committed > 0:
            return committed
        return len(req.origin_input_ids)

    def _req_device_indices(self, req: "Req", length: int) -> torch.Tensor:
        """First ``length`` KV slot indices currently mapped to this request."""
        idx = self.req_to_token_pool.req_to_token[req.req_pool_idx]
        return idx[:length]

    def _req_mamba_indices(self, req: "Req") -> Optional[torch.Tensor]:
        if not self.is_hybrid:
            return None
        return self.req_to_token_pool.get_mamba_indices(
            torch.tensor([req.req_pool_idx], device=self.req_to_token_pool.device)
        )

    # ------------------------------------------------------------------ #
    # Prefill-side: layer-wise offload
    # ------------------------------------------------------------------ #
    def offload_wave_layer(
        self,
        wave: WaveStateHandle,
        layer_id: int,
        layer_mask: Optional[set] = None,
    ) -> None:
        """Asynchronously offload one prefill layer's state for the wave.

        ``layer_mask`` defaults to all layers; reserved for the future
        "keep some layers resident on GPU" balancing extension.
        """
        if layer_mask is not None and layer_id not in layer_mask:
            return
        if wave.state != WaveState.PREFILLING:
            raise RuntimeError(
                f"Layer offload for wave={wave.wave_id} in state={wave.state.value}"
            )
        if layer_id not in self.offload_layer_ids:
            raise ValueError(
                f"Unknown offline-PP {layer_id=}; "
                f"expected={sorted(self.offload_layer_ids)}"
            )
        if layer_id in wave.offload_submitted_layers:
            raise RuntimeError(
                "Duplicate offline-PP layer submission "
                f"wave={wave.wave_id}, {layer_id=}"
            )

        # The hook runs on the compute stream immediately after a decoder layer.
        # This dependency lets the D2H stream consume that layer's state while
        # later layers continue computing.
        self.offload_stream.wait_stream(self.device_module.current_stream())
        with self.device_module.stream(self.offload_stream):
            committed_slots = sum(
                wave.entries[req.rid].committed_len for req in wave.reqs
            )
            with self._nvtx_range(
                "offline-pp d2h "
                f"wave={wave.wave_id} layer={layer_id} "
                f"reqs={len(wave.reqs)} slots={committed_slots}"
            ):
                for req in wave.reqs:
                    entry = wave.entries[req.rid]
                    cpu_state = self.kv_cache.get_cpu_copy_for_layer(
                        layer_id,
                        entry.offload_kv_indices,
                        entry.offload_mamba_indices,
                    )
                    entry.cpu_state[layer_id] = self.codec.encode_on_offload(
                        cpu_state
                    )

            now = time.perf_counter()
            if not wave.offload_submitted_layers:
                wave.first_layer_submit_time = now
            wave.last_layer_submit_time = now
            wave.offload_submitted_layers.add(layer_id)
            wave.offload_done_layers = len(wave.offload_submitted_layers)
            if wave.offload_submitted_layers == self.offload_layer_ids:
                wave.offload_event = self.device_module.Event()
                wave.offload_event.record(self.offload_stream)

        logger.debug(
            "[offline-pp] wave=%d layer_copy_submitted layer=%d progress=%d/%d",
            wave.wave_id,
            layer_id,
            wave.offload_done_layers,
            len(self.offload_layer_ids),
        )

    def offload_wave_layer_by_id(self, wave_id: int, layer_id: int) -> None:
        wave = self.waves.get(wave_id)
        if wave is None:
            raise RuntimeError(f"Unknown offline-PP wave={wave_id}")
        self.offload_wave_layer(wave, layer_id)

    def wait_for_offload_copies(self, wave_id: int) -> None:
        """Wave-tail correctness boundary, called before result processing."""
        wave = self.waves.get(wave_id)
        if wave is None:
            raise RuntimeError(f"Unknown offline-PP wave={wave_id}")
        missing = self.offload_layer_ids - wave.offload_submitted_layers
        if missing:
            raise RuntimeError(
                f"Incomplete offline-PP wave={wave_id}; "
                f"missing layers={sorted(missing)}"
            )
        if wave.offload_event is None:
            raise RuntimeError(f"Offline-PP wave={wave_id} has no completion event")
        wait_start = time.perf_counter()
        wave.offload_event.synchronize()
        wave.offload_copies_complete = True
        logger.info(
            "[offline-pp] wave=%d offload_done elapsed_ms=%.3f "
            "submit_span_ms=%.3f tail_wait_ms=%.3f",
            wave.wave_id,
            (time.perf_counter() - wave.offload_start_time) * 1000,
            (wave.last_layer_submit_time - wave.first_layer_submit_time) * 1000,
            (time.perf_counter() - wait_start) * 1000,
        )

    def complete_prefilled_wave(
        self, wave_id: int, surviving_reqs: List["Req"]
    ) -> Optional[WaveStateHandle]:
        """Prune completed requests and release surviving GPU state."""
        wave = self.waves.get(wave_id)
        if wave is None:
            raise RuntimeError(f"Unknown offline-PP wave={wave_id}")
        if not wave.offload_copies_complete:
            raise RuntimeError(
                f"Offline-PP wave={wave_id} completed before D2H event"
            )
        surviving_rids = {req.rid for req in surviving_reqs}
        wave.reqs = [req for req in wave.reqs if req.rid in surviving_rids]
        wave.entries = {
            rid: entry
            for rid, entry in wave.entries.items()
            if rid in surviving_rids
        }
        wave.d_wave_slots = sum(
            entry.token_len for entry in wave.entries.values()
        )
        if not wave.reqs:
            self.retire_wave(wave)
            return None
        wave.offload_ready = True
        self.mark_wave_offloaded(wave)
        return wave

    def mark_wave_offloaded(self, wave: WaveStateHandle) -> None:
        """Free the wave's device slots and move it to the OFFLOADED queue.

        Must be called only after ``offload_ready`` (state is safely on host).
        """
        assert wave.offload_ready, "mark_wave_offloaded before offload completed"
        for req in wave.reqs:
            entry = wave.entries[req.rid]
            self._free_req_device_slots(req, entry)
        wave.state = WaveState.OFFLOADED
        wave.last_progress_tick = self._tick
        self.offloaded_queue.append(wave.wave_id)
        logger.info(
            "[offline-pp] wave=%d state=%s gpu_state_released=true "
            "offloaded_queue=%d available_slots=%d",
            wave.wave_id,
            wave.state.value,
            len(self.offloaded_queue),
            self.token_to_kv_pool_allocator.available_size(),
        )

    def _free_req_device_slots(self, req: "Req", entry: _ReqStateEntry) -> None:
        self.token_to_kv_pool_allocator.free(entry.offload_kv_indices)
        if self.is_hybrid and hasattr(self.req_to_token_pool, "free_mamba_cache"):
            # Free the mamba slot; it will be re-allocated on prefetch.
            self.req_to_token_pool.free_mamba_cache(req)
        # Release the req_to_token row; re-allocated when prefetched back.
        self.req_to_token_pool.free(req)

    # ------------------------------------------------------------------ #
    # Decode-side: admission + drip prefetch
    # ------------------------------------------------------------------ #
    def admit_wave(self, wave: WaveStateHandle) -> bool:
        """Budget check before a wave enters PREFETCHING.

        Returns True if admitted. If the wave's demand exceeds the per-wave
        budget it is split in place (reqs trimmed, remainder re-queued as a new
        wave). The kept half stays schedulable in this tick.
        """
        total = self.token_to_kv_pool_allocator.size
        budget = int(total * ADMISSION_ALPHA / RESIDENT_WAVES)
        if wave.d_wave_slots <= budget:
            logger.info(
                "[offline-pp] wave=%d admitted demand_slots=%d budget_slots=%d",
                wave.wave_id,
                wave.d_wave_slots,
                budget,
            )
            return True

        # Split: keep as many leading reqs as fit, re-queue the rest.
        kept: List["Req"] = []
        acc = 0
        for req in wave.reqs:
            d = wave.entries[req.rid].token_len
            if acc + d > budget:
                if not kept:
                    raise ValueError(
                        f"Single request demand {d} exceeds per-wave budget "
                        f"{budget}; cannot schedule under offline-pp-offload. "
                        "Reduce sequence length or pp memory."
                    )
                break
            acc += d
            kept.append(req)

        original_entries = wave.entries
        remainder = [r for r in wave.reqs if r not in kept]
        wave.reqs = kept
        wave.entries = {r.rid: original_entries[r.rid] for r in kept}
        wave.d_wave_slots = acc
        if remainder:
            self._requeue_remainder(remainder, original_entries)
        logger.info(
            "[offline-pp] wave=%d split admitted_reqs=%d remainder_reqs=%d "
            "demand_slots=%d budget_slots=%d",
            wave.wave_id,
            len(kept),
            len(remainder),
            wave.d_wave_slots,
            budget,
        )
        return True

    def _requeue_remainder(
        self, reqs: List["Req"], source_entries: Dict[str, _ReqStateEntry]
    ) -> None:
        rem = self.new_wave(reqs)
        # The remainder's state is still on host from the original offload;
        # carry the cpu_state handles over so it does not need re-prefill.
        rem.state = WaveState.OFFLOADED
        rem.offload_ready = True
        for r in reqs:
            entry = source_entries[r.rid]
            entry.device_kv_indices = None
            entry.prefetched = False
            rem.entries[r.rid] = entry
        rem.d_wave_slots = sum(rem.entries[r.rid].token_len for r in reqs)
        self.offloaded_queue.append(rem.wave_id)

    def prefetch_step(self, wave: WaveStateHandle, free_slots: int) -> int:
        """Drip-prefetch: bring back as many of the wave's requests as the
        currently available ``free_slots`` budget allows.

        Returns the number of slots consumed this step. Reallocates device
        slots, loads host state back, and rebuilds the req_to_token mapping for
        each brought-back request. The wave only becomes DECODE_READY once all
        requests are resident (hard gate in ``is_wave_decode_ready``).
        """
        consumed = 0
        progressed = False
        with self.device_module.stream(self.prefetch_stream):
            for req in wave.reqs:
                entry = wave.entries[req.rid]
                if entry.prefetched:
                    continue
                # Only the committed prefix exists and needs slots now; with a
                # paged allocator the actual allocation must still be page
                # aligned, while req_to_token maps only committed tokens.
                committed = entry.committed_len
                alloc_len = self._align_slot_count(committed)
                if alloc_len > free_slots - consumed:
                    # Not enough budget yet for this request; drip continues
                    # next tick as more slots are freed by the DECODING wave.
                    break
                if not entry.cpu_state:
                    raise RuntimeError(
                        "Offline-PP prefetch missing host state for "
                        f"wave={wave.wave_id}, req={req.rid}."
                    )

                # Re-allocate device slots for this request and restore mapping.
                kv_indices = self.token_to_kv_pool_allocator.alloc(alloc_len)
                if kv_indices is None:
                    break

                req.req_pool_idx = None
                if self.is_hybrid:
                    req.mamba_pool_idx = None
                entry.device_kv_indices = kv_indices
                try:
                    req_pool_indices = self.req_to_token_pool.alloc([req])
                    if req_pool_indices is None:
                        self.token_to_kv_pool_allocator.free(kv_indices)
                        entry.device_kv_indices = None
                        break

                    restore_indices = kv_indices[:committed]
                    self.req_to_token_pool.write(
                        (req.req_pool_idx, slice(0, committed)), restore_indices
                    )
                    mamba_indices = self._req_mamba_indices(req)
                    with self._nvtx_range(
                        "offline-pp h2d "
                        f"wave={wave.wave_id} req={req.rid} "
                        f"layers={len(entry.cpu_state)} slots={committed}"
                    ):
                        for layer_id in sorted(entry.cpu_state):
                            with self._nvtx_range(
                                "offline-pp h2d-layer "
                                f"wave={wave.wave_id} req={req.rid} "
                                f"layer={layer_id} slots={committed}"
                            ):
                                cpu_state = self.codec.decode_on_prefetch(
                                    entry.cpu_state[layer_id]
                                )
                                self.kv_cache.load_cpu_copy_for_layer(
                                    layer_id,
                                    cpu_state,
                                    restore_indices,
                                    mamba_indices,
                                )
                except Exception:
                    self._release_prefetched_req(req, entry)
                    raise
                entry.prefetched = True
                wave.prefetch_done_units += 1
                consumed += alloc_len
                progressed = True
                logger.debug(
                    "[offline-pp] wave=%d prefetch_req rid=%s committed=%d "
                    "allocated=%d progress=%d/%d",
                    wave.wave_id,
                    req.rid,
                    committed,
                    alloc_len,
                    wave.prefetch_done_units,
                    len(wave.entries),
                )
        if progressed:
            wave.last_progress_tick = self._tick
            logger.info(
                "[offline-pp] wave=%d prefetch_progress consumed_slots=%d "
                "requests=%d/%d available_slots_after=%d",
                wave.wave_id,
                consumed,
                wave.prefetch_done_units,
                len(wave.entries),
                self.token_to_kv_pool_allocator.available_size(),
            )
        if (
            all(e.prefetched for e in wave.entries.values())
            and wave.prefetch_event is None
        ):
            with self.device_module.stream(self.prefetch_stream):
                wave.prefetch_event = self.device_module.Event()
                wave.prefetch_event.record(self.prefetch_stream)
        return consumed

    def is_wave_decode_ready(self, wave: WaveStateHandle) -> bool:
        was_ready = wave.prefetch_ready
        ready = (
            all(e.prefetched for e in wave.entries.values())
            and wave.prefetch_event is not None
        )
        wave.prefetch_ready = ready
        if ready:
            wave.state = WaveState.DECODE_READY
            if not was_ready:
                logger.info(
                    "[offline-pp] wave=%d state=%s requests=%d",
                    wave.wave_id,
                    wave.state.value,
                    len(wave.reqs),
                )
        return ready

    def _release_prefetched_req(self, req: "Req", entry: _ReqStateEntry) -> None:
        """Release a partially/fully prefetched request back to host-only state."""
        if entry.device_kv_indices is not None:
            self.token_to_kv_pool_allocator.free(entry.device_kv_indices)
            entry.device_kv_indices = None
        if req.req_pool_idx is not None:
            if (
                self.is_hybrid
                and hasattr(self.req_to_token_pool, "free_mamba_cache")
                and req.mamba_pool_idx is not None
            ):
                self.req_to_token_pool.free_mamba_cache(req)
            self.req_to_token_pool.free(req)
        if self.is_hybrid:
            req.mamba_pool_idx = None
        entry.prefetched = False

    # ------------------------------------------------------------------ #
    # Deadlock avoidance
    # ------------------------------------------------------------------ #
    def is_stalled(self, wave: WaveStateHandle) -> bool:
        return (self._tick - wave.last_progress_tick) >= self.stall_ticks

    def rollback_wave(self, wave: WaveStateHandle) -> None:
        """Drop the partially prefetched device copy and return wave to queue.

        Safe because the authoritative state copy remains on host; only the
        in-progress device replica (and its slots) is discarded.
        """
        self.prefetch_stream.synchronize()
        for req in wave.reqs:
            entry = wave.entries[req.rid]
            if (
                entry.prefetched
                or entry.device_kv_indices is not None
                or req.req_pool_idx is not None
            ):
                self._release_prefetched_req(req, entry)
            req.req_pool_idx = None
            if self.is_hybrid:
                req.mamba_pool_idx = None
        wave.prefetch_done_units = 0
        wave.prefetch_ready = False
        wave.prefetch_event = None
        wave.retry_count += 1
        wave.last_progress_tick = self._tick
        wave.state = WaveState.OFFLOADED
        # Aging: re-queue at the front so it is retried before newer waves.
        self.offloaded_queue.insert(0, wave.wave_id)
        # Escalate to exclusive mode after repeated stalls to guarantee
        # forward progress (run alone once the GPU is fully drained).
        if wave.retry_count >= RESIDENT_WAVES:
            wave.exclusive_mode = True
        logger.warning(
            "[offline-pp] wave=%d prefetch_stalled rolled_back=true "
            "(retry=%d, exclusive=%s).",
            wave.wave_id,
            wave.retry_count,
            wave.exclusive_mode,
        )

    def pop_next_offloaded(self) -> Optional[WaveStateHandle]:
        """Return the next wave to start prefetching, or None if queue empty."""
        if not self.offloaded_queue:
            return None
        wave_id = self.offloaded_queue.pop(0)
        return self.waves.get(wave_id)

    def retire_wave(self, wave: WaveStateHandle) -> None:
        """Drop a fully-decoded wave's bookkeeping."""
        self.waves.pop(wave.wave_id, None)
        self.offloaded_queue = [
            wid for wid in self.offloaded_queue if wid != wave.wave_id
        ]
        logger.info(
            "[offline-pp] wave=%d retired active_waves=%d",
            wave.wave_id,
            len(self.waves),
        )

    def retire_wave_by_id(self, wave_id: int) -> None:
        wave = self.waves.get(wave_id)
        if wave is not None:
            self.retire_wave(wave)

    def has_active_waves(self) -> bool:
        return bool(self.waves)

    # ------------------------------------------------------------------ #
    # High-level hooks used by batch formation
    # ------------------------------------------------------------------ #
    def take_decode_ready_wave(self) -> Optional[WaveStateHandle]:
        """Return a DECODE_READY wave and transition it to DECODING, or None."""
        for wave in self.waves.values():
            if wave.state == WaveState.DECODE_READY:
                wave.state = WaveState.DECODING
                logger.info(
                    "[offline-pp] wave=%d state=%s requests=%d",
                    wave.wave_id,
                    wave.state.value,
                    len(wave.reqs),
                )
                return wave
        return None
