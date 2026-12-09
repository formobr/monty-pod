"""Execute an OpChain: one box, one job, local-disk handoff, parallel where the DAG allows.

THE PERFORMANCE CONTRACT, because this file is where it is either kept or lost:

  * R2 is crossed ONCE IN and ONCE OUT of the chain, not per op. A binding that names `from_step` is a
    path lookup in the workspace — no upload, no download, no round trip. Only a binding that names a
    `url` costs transport, and the control plane only emits one where the artifact genuinely has to
    outlive the job (a deliverable, or something a later job reads after a human approve-gate).
  * Independent steps run CONCURRENTLY. The orchestrator already knows the dependency graph, so the
    transport must not be what serialises it.

`podagent.render.render_spec` is the existing proof this works: it downloads inputs into one tmpdir,
chains several ffmpeg passes rebinding a local Path each time, and uploads once at the end. This is that
pattern, generalised and made declarative.
"""
from __future__ import annotations

import concurrent.futures as cf
import contextvars
import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Final
from urllib.parse import urlparse

from ..artifact import log
from ..cp import download, put_trace, retry, upload
from ..identity import worker_identity
from ..infer_cliprank import _free_vram_mb
from ..sanitize import safe_error
from . import dry, gpu_admission, inputcache, pack, registry, resultcache

MAX_PARALLEL_ENV = "OPS_MAX_PARALLEL"

# Only a handler call outliving this many seconds ever ticks (RUN_SILENCE_WHY) — tunable so a test can shrink it.
_RUN_HEARTBEAT_S: Final = float(os.environ.get("POD_RUN_HEARTBEAT_S") or 30.0)

RUN_SILENCE_WHY = """
A CLAIMED LANE THAT SAYS NOTHING IS NOT DISTINGUISHABLE FROM A DEAD ONE.

Incident 2026-08-25, run c7cf9947, job img8009c-3: `cut.apply` announced `run_started` and then said nothing
for the rest of the render — not a step_finished, not a run_error, nothing — while the box's own 600s ceiling
for this op ran out, declared the chain lost, and failed the run with no retry (this op's budget sits above
`_OPS_RETRY_MAX_BUDGET_S`). The provisioner's own telemetry showed the pod alive and still holding the claim
the whole time. Every exception path in this file was already sound — `run_error`/`bind_error`/`upload_error`
all fire before the exception leaves this function — so the silence was not a swallowed raise. It was the
designed shape of a SUCCEEDING (or still-working) call: `live()` fires once at `run_started` and once more at
`step_finished`, and nothing between them by construction, so a step legitimately mid-encode and a step whose
process died look byte-for-byte identical to the box for the whole handler call.

A heartbeat beside the call (never inside it — the handler thread is not touched, exactly as
`patience._narrate` beats beside a subprocess rather than polling it) turns that identical shape into two
different ones: a live handler ticks, a dead one does not. It does not change what the box DOES about a slow
op — the engine's op backend budget and retry policy are unchanged — it only removes the false choice between
"assume dead" and "wait blind" that a pod which is neither erroring nor finishing forced on every reader of
this incident.
"""


INFRA_FAULT_WHY = """
TRK-123: a pod whose op ends in an INFRASTRUCTURE-class run_error stops claiming at once and says so.

The control plane's pool condemns a worker on the first infrastructure-class `run_error` it classifies (engine
the engine pool's infra-error classifier over its own pod-defect class registry), but until that
fence lands this process kept claiming, and the next job went onto the same broken card. So the pod decides
the SAME question on the SAME text at run_error time: a match emits one `infra_fault` event (class in
`timings.error_class`, the open dict the pool already honours by name) and trips the process-wide sink main
installs, which stops the claim loop. A non-infra run_error changes nothing. The heavy-slot admission error
is classified too: `GpuAdmissionTimeout` (the registry's `gpu_admission_timeout`, sourced from this package's
own gpu_admission.py) is raised by the admission wait, before any run_started, so it never reaches run_error.
The pod does not idle after a fault either way: main drains in-flight work and exits (code 5).

The patterns are the pool's own, not a pod invention — copied from the engine's pod-defect class registry `classes:`
(engine a5350d3a8). Encoder errors and CUDA OOM sit under that file's `not_infrastructure:` (MISC-209, owner
2026-09-30: an encoder error is OUR argv/driver parameters, never the rented card; an OOM is job-caused), so
they never classify here either. Fencing on a text the pool does not condemn would leave a pod alive,
unfenced and never claiming — the very latch MISC-200 forbids. Change these rows only with the registry.
"""

# the engine's pod-defect class registry `classes:` — (name, patterns). `GpuAdmissionTimeout` is this package's own
# class (podagent/ops/gpu_admission.py); the second is the boot capability verdict's defect name.
_INFRA_CLASSES: Final = (
    ("gpu_admission_timeout", (re.compile(r"\bGpuAdmissionTimeout\b"),)),
    (
        "vulkan_false",
        (
            re.compile(r"\bvulkan_false\b"),
            re.compile(r"Instance creation failure: VK_ERROR_INCOMPATIBLE_DRIVER\b"),
            re.compile(r"Device creation failure: VK_ERROR_DEVICE_LOST\b"),
            re.compile(r"Device creation failure: VK_ERROR_INITIALIZATION_FAILED\b"),
        ),
    ),
    # The engine's pod-defect class registry row for this class lands in the paired engine slice (MISC-843)
    # before this image is pinned; until then a stopped pod would be an unknown class to the pool.
    ("origin_egress_failed", (re.compile(r"\bOriginEgressFailed\b"),)),
)

# Installed by main's ops lane for the chain it runs (contextvars reach every step thread: run_chain submits
# each step under `contextvars.copy_context()`); called with the class name on an infra-class run_error.
infra_fault_sink: contextvars.ContextVar[Any] = contextvars.ContextVar("infra_fault_sink", default=None)


def infra_class(exc: BaseException) -> str | None:
    """The infrastructure class this error names, or None (INFRA_FAULT_WHY). Matched on `safe_error(exc)` —
    byte for byte the `error` text the run_error frame carries to the pool."""
    text = safe_error(exc)
    for name, patterns in _INFRA_CLASSES:
        if any(p.search(text) for p in patterns):
            return name
    return None


def _report_infra_fault(live: Any, exc: BaseException) -> None:
    """After a run_error: an infra-class one stops this pod's claiming (the sink) and says so on the wire
    (INFRA_FAULT_WHY). Sink first — a refused report must not leave the pod claiming onto the broken card."""
    klass = infra_class(exc)
    if klass is None:
        return
    sink = infra_fault_sink.get()
    if sink is not None:
        sink(klass)
    live("infra_fault", exc=exc, error_class=klass)


def _run_heartbeat(live: Any, t0: float, stop: threading.Event, tick: float) -> None:
    """Beside the handler call, never inside it: a step whose handler blocks for minutes must still say it is
    alive (RUN_SILENCE_WHY). `stop` is set in the caller's `finally`, so this thread never outlives the call
    it is reporting on — a leaked heartbeat would itself become a second silent thing to explain."""
    while not stop.wait(tick):
        live("run_progress", timings={"elapsed_s": round(time.monotonic() - t0, 3)})


VRAM_LEG_WHY: Final[str] = """
THE M4 VRAM BUDGET NEEDS WHAT EACH HEAVY OP ACTUALLY COSTS ON THE CARD, and only this box can see the card.

Every heavy op (gpu_admission.HEAVY_GPU_OPS) books three additive keys into its `timing.legs`:
  · `vram_free_before_mib` — free VRAM the moment exclusive GPU admission is GRANTED. Not before the park:
                             a parked heavy is by definition waiting on another heavy that still holds the
                             card, so a pre-park read would book THAT op's footprint as this one's baseline.
  · `vram_free_after_mib`  — free VRAM once the handler has returned.
  · `vram_peak_used_mib`   — before minus the LOWEST free reading sampled while the handler ran (clamped at
                             0). Sampled every _VRAM_SAMPLE_S, so a spike shorter than that can be missed: it
                             is a floor on the true peak, never an invented one (main.CAPACITY_VRAM_WHY).
                             Card-wide: a clip_rank lane allocating beside the heavy op lands in it too.

One reader, the one the pod already has: infer_cliprank._free_vram_mb (nvidia-smi memory.free, bounded).
Every read happens on a daemon sampler thread, never on the step's own thread, so the measurement adds no
wait to admission, the handler or the put. An unreadable card (None, a raise, a hung nvidia-smi still in
flight when the terminal is built) means the three keys are simply ABSENT and the op ran exactly as before —
the same "a stopwatch may not break the work it times" rule as the handler legs (STEP_TIMING_WHY).
"""

HEAVY_PARK_WHY: Final[str] = """
A HEAVY OP WAITING FOR VRAM IS A PARK, AND A PARK IS ITS OWN LEG — never folded into slot_wait.

slot_ready is stamped before admission, so the old slot_wait (step-slot acquire minus slot_ready) CONTAINED
the whole park; a reader adding a park leg beside it would count the same seconds twice. The runner
therefore books `heavy_park` = admission granted − slot_ready and `slot_wait` = the remainder (the step-slot
acquire after admission), so slot_wait + heavy_park + bind + run + put is the step wall, exactly once.

A park that actually waits is announced as a `heavy_park` event (timings: position, ahead, admitted,
budget_mib, request_mib, deadline_s) the moment it parks — the deadline is the one gpu_admission priced
ONCE at entry (GPU_ADMISSION_WHY), so the event says how long this op may sit before it fails loud.
"""

_VRAM_SAMPLE_S: Final[float] = 1.0
# how long the terminal waits for an after-read still in flight — only ever paid when nvidia-smi is hung
_VRAM_SETTLE_S: Final[float] = 0.2
_read_vram_free_mib = _free_vram_mb


class _VramWatch:
    """Samples free VRAM beside one heavy handler call (VRAM_LEG_WHY). `stop()` never blocks; `legs()`
    returns {} unless every read it needs landed."""

    def __init__(self, name: str) -> None:
        self._stop = threading.Event()
        self._result: dict[str, float] = {}
        self._thread = threading.Thread(target=self._sample, daemon=True, name=f"vram-{name}"[:63])
        self._thread.start()

    def _sample(self) -> None:
        try:
            before = _read_vram_free_mib()
            if before is None:
                return
            lowest = before
            while not self._stop.wait(_VRAM_SAMPLE_S):
                now = _read_vram_free_mib()
                if now is None:
                    return
                lowest = min(lowest, now)
            after = _read_vram_free_mib()
            if after is None:
                return
            lowest = min(lowest, after)
            self._result = {"vram_free_before_mib": float(before), "vram_free_after_mib": float(after),
                            "vram_peak_used_mib": max(0.0, float(before) - float(lowest))}
        except Exception as e:  # noqa: BLE001 — announced; a VRAM reading may not break the op it measures
            log(f"ops: vram reader failed ({type(e).__name__}: {e}) — heavy op booked without vram legs")

    def stop(self) -> None:
        self._stop.set()

    def legs(self) -> dict[str, float]:
        self._thread.join(timeout=_VRAM_SETTLE_S)
        return dict(self._result)


# ── how wide the chain runs ──────────────────────────────────────────────────────────────────────
#
# A fan-out stage is ~51 independent `media.scale` steps, so the cap IS the wall clock: a flat 8 left
# most of a rented 32-core box idle. But cores alone is the wrong bound — measured on a 12-thread /
# 31 GB dev box, five concurrent 4K ffmpeg encodes sat at ~1 GB RSS EACH and pushed the machine into
# 11 GB of swap, and swapping encodes finish later than fewer non-swapping ones. So the cap is the
# smaller of what the cores can schedule and what the RAM can hold.

# Bytes of resident memory to reserve per concurrent step. Gates how many steps may run at once when
# memory, not cores, is the scarce side. Anchored on the ~1 GB RSS a 4K ffmpeg encode was measured to
# hold on the dev box above, rounded up to 1.5 GiB so the arithmetic leaves room for the decode-side
# buffers and page cache that made that box swap rather than merely fill.
MEM_PER_STEP_BYTES = 1536 * 1024 * 1024

# Cores per concurrent step. Not 1: ffmpeg is internally multithreaded, so one process per core
# oversubscribes the scheduler and each encode gets slower without the box doing more work.
CORES_PER_STEP = 2

_CPU_FALLBACK = 4  # os.cpu_count() may return None in a container with no affinity mask

TRANSPORT_BUDGET_WHY = """
ONE BUDGET WAS SIZED BY CORES AND SPENT ON THE NETWORK.

The step slot used to cover the WHOLE step — bind, run and put — and the reason given for that was the DISK:
"letting N chains bind concurrently outside the budget is how the disk, not the CPU, becomes the bound nobody
sized". That reason is real and it is not the CPU's. Two different physical limits were being rationed by one
counter, and the counter was derived from `cores // 2`.

WHAT IT COST, MEASURED. On the b-roll fan-out of a warm prod run: `put 208.1 s` of `375.7 s` of total step
time across `media.fetch` + `media.filmstrip` + `media.sheet`. More than half the budget of a 32-core pod was
held by objects being uploaded to R2 — work that burns no core and finishes no sooner for having one. The
visible consequence was a ONE-step `media.fetch` (the opener's photo) submitted at run-offset 64.7 s that
never got a slot before its caller's 120 s subprocess timeout killed it, while fifteen-step chains held the
budget for 192 and 199 seconds.

SO THERE ARE TWO COUNTERS, EACH DERIVED FROM THE THING IT ACTUALLY PROTECTS. The CPU budget wraps the HANDLER
CALL only — that is where ffmpeg runs and where `MEM_PER_STEP_BYTES` and `CORES_PER_STEP` mean something.
Transport gets its own, wider counter: bind and put are bounded so a fan-out cannot open unlimited sockets
and unlimited partial files, but they no longer consume a slot sized for an encode.

WHY THE TRANSPORT WIDTH IS A MULTIPLE AND NOT A CONSTANT. It has to scale with the box like the CPU one does,
and it is bounded by sockets and disk head, not by cores — a transfer spends its time waiting. The multiple
is deliberately modest: the failure it still has to prevent is the one the original comment names, N chains
binding at once and filling the disk.
"""

# Concurrent transfers per CPU slot (TRANSPORT_BUDGET_WHY). 4x: a transfer measured at 0.3 s of latency for
# ~170 KB is ~90% wait, so four of them overlap inside one slot's worth of wall without contending for it.
TRANSFERS_PER_STEP = 4
TRANSPORT_MAX_ENV = "OPS_MAX_TRANSFERS"


def _mem_available_bytes() -> int | None:
    """Memory the box can hand out RIGHT NOW, or None if this kernel will not say.

    MemAvailable is the honest number (it counts reclaimable page cache, which MemFree does not); the
    sysconf pair is the portable fallback. Unreadable is not fatal — the cap just falls back to cores.
    """
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError, AttributeError):
        return None


def _cap_from(cores: int | None, mem_avail: int | None, env_raw: str | None) -> tuple[int, str]:
    """Pure cap arithmetic, so the decision is testable without a box to introspect.

    Returns (cap, reason) — the reason is logged, because a scheduling choice nobody can see is how a
    rented box ends up half idle for months.
    """
    env_cap = 0
    if env_raw:
        try:
            env_cap = int(env_raw)
        except ValueError:
            env_cap = 0

    n = cores if cores and cores > 0 else _CPU_FALLBACK
    core_bound = max(1, n // CORES_PER_STEP)
    mem_bound = max(1, mem_avail // MEM_PER_STEP_BYTES) if mem_avail and mem_avail > 0 else None

    derived = core_bound if mem_bound is None else min(core_bound, mem_bound)
    cap = env_cap if env_cap > 0 else derived
    cap = max(1, cap)
    reason = (f"cores={n}, core-bound={core_bound}, "
              f"mem-bound={'unknown' if mem_bound is None else mem_bound}, "
              f"env={env_cap if env_cap > 0 else 'unset'}")
    return cap, reason


def parallel_cap() -> tuple[int, str]:
    """The cap this box gets, read from this box."""
    return _cap_from(os.cpu_count(), _mem_available_bytes(), os.environ.get(MAX_PARALLEL_ENV))


_slots: threading.Semaphore | None = None
_slots_lock = threading.Lock()
_xfer: threading.Semaphore | None = None
_uploader: cf.ThreadPoolExecutor | None = None


def step_slots() -> threading.Semaphore:
    """ONE box-wide budget of concurrently RUNNING steps, shared by every chain in flight.

    parallel_cap() answers "how wide may this box go", and a per-chain executor sized by it is right for one
    chain and wrong for four: the agent now drains several ops envelopes at once, and four chains × cap 8 is
    how a 16-core box ends up 32 ffmpegs deep and swapping — the exact failure MEM_PER_STEP_BYTES exists to
    prevent. One chain alone still gets the whole cap, so nothing about single-chain behaviour moves."""
    global _slots
    with _slots_lock:
        if _slots is None:
            _slots = threading.Semaphore(parallel_cap()[0])
        return _slots


def transport_cap() -> tuple[int, str]:
    """How many BINDS and PUTS may be in flight at once (TRANSPORT_BUDGET_WHY)."""
    raw = (os.environ.get(TRANSPORT_MAX_ENV) or "").strip()
    if raw:
        try:
            if (n := int(raw)) > 0:
                return n, f"{TRANSPORT_MAX_ENV}={n}"
        except ValueError:
            pass                       # an unreadable knob is not a bound; the derivation stands and says so
    cap, why = parallel_cap()
    return max(1, cap * TRANSFERS_PER_STEP), f"{TRANSFERS_PER_STEP}x the step cap ({why})"


def transport_slots() -> threading.Semaphore:
    """The transfer budget, separate from the CPU one because it protects a different thing."""
    global _xfer
    with _slots_lock:
        if _xfer is None:
            _xfer = threading.Semaphore(transport_cap()[0])
        return _xfer


# Generous: `transport_slots()`, not this count, is the real budget a submitted put blocks on (PUT_DRAIN_WHY).
_UPLOAD_POOL_MULTIPLIER = 4
_UPLOAD_POOL_FLOOR = 8


def _uploader_pool() -> cf.ThreadPoolExecutor:
    """The box-wide put queue every chain's drain enqueues onto (PUT_DRAIN_WHY) — one pool per process."""
    global _uploader
    with _slots_lock:
        if _uploader is None:
            cap = transport_cap()[0]
            workers = max(_UPLOAD_POOL_FLOOR, cap * _UPLOAD_POOL_MULTIPLIER)
            _uploader = cf.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ops-put-drain")
        return _uploader


def handler_slots(op: Any) -> threading.Semaphore:
    """The permit for the handler's actual work.

    Most handlers hold the CPU/RAM permit because they decode or encode pixels. A declared transport
    handler is different: its bounded network/remux work may be wider, but it still takes the same
    transport semaphore that protects sockets and disk. The declaration is explicit so a future op
    cannot accidentally become wide merely because it happens to mention ``net``.
    """
    return transport_slots() if op.budget == "transport" else step_slots()


def executor_workers(step_cap: int, transfer_cap: int) -> int:
    """Threads needed to expose both budgets; semaphores remain the actual global bounds."""
    return max(1, int(step_cap), int(transfer_cap))


def _reset_step_slots() -> None:
    """Tests only: re-derive every budget after monkeypatching the cap."""
    global _slots, _xfer, _uploader
    with _slots_lock:
        _slots = None
        _xfer = None
        if _uploader is not None:
            _uploader.shutdown(wait=False)
            _uploader = None


@contextmanager
def _null_permit():
    """The no-op arm of the heavy/light permit pair, so ONE `with` spells both paths."""
    yield


def _bake_ceiling_s(op: Any, inputs: dict[str, Any]) -> float | None:
    """camera.apply's own sanctioned run time, asked of the engine handler module (the ONE owner of the bake
    budget; the pod keeps no copy of its floor). ANY failure — a pack built before the budget existed, a stub
    that cannot take the size — is logged once and means None: admit on the default ceiling, never fail the op."""
    try:
        budget_fn = pack.resolve(op.handler.split(":")[0] + ":bake_budget_s")
        return float(budget_fn(os.path.getsize(inputs["src"])))
    except Exception as exc:  # noqa: BLE001 - a missing refinement must never fail the op
        logging.getLogger(__name__).warning(
            "camera.apply bake budget unavailable (%s: %s); admitting on the default heavy ceiling",
            type(exc).__name__, exc)
        return None


class ChainError(RuntimeError):
    pass


RETAIN_WHY: Final[str] = """
THE PREVIEW MASTER WAS PUT SO THAT THE SAME BOX COULD GET IT BACK.

`cut.apply` writes <slug>.cut.mp4 and five later chains bind it by R2 address. On the preview tier every one
of those chains lands on the worker that produced it, so the PUT buys nothing but latency — and the pod's own
input cache proves it: `upload_and_adopt` immediately turns the uploaded snapshot into the local entry those
same chains then hit. The upload is the round trip; the adoption is the part that was load-bearing.

`retain: "local"` keeps the adoption and drops the upload. What makes it safe is that the loss is NAMED. The
object exists on exactly ONE box, so a chain that binds it declares `retained_on`, and this runner answers
before it fetches anything:

  · same worker, entry present  — a cache hit, which is what the chain would have got after the PUT anyway.
  · DIFFERENT worker            — refused by name, at PREFLIGHT, before a byte moves or a frame decodes.
  · same worker, entry gone     — refused by name too. Retained slots are exempt from pruning, so this means
                                  the pod restarted or the cache was wiped; either way there is no remote
                                  copy, and a silent re-render would be paid work nobody asked for.

THE TWO FAILURES THIS REPLACES ARE BOTH SILENT. A plain bind of a never-uploaded key is a 404 several minutes
and one rented box away from its cause; a "helpful" fallback that re-derives the master is the same money
spent twice with nothing in the log to say so. Neither is a state this transport is allowed to reach.

IT IS THE CALLER'S CLAIM, NOT AN INFERENCE. Nothing here decides which tier may retain — the flag arrives on
the binding, and a final-tier step that does not carry it uploads exactly as it always did.
"""


class Workspace:
    """The chain's shared local disk. One directory, removed when the chain ends.

    Step outputs live at `<root>/<step_id>/<port>`, which is what makes `from_step` a pure path lookup:
    the producer writes there and the consumer reads there, on the same filesystem, with no copy and no
    network. Downloads are memoised by URL so a fan-out of steps reading the same source input pays one
    transfer, not one per step.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self._downloads: dict[str, Path] = {}
        self._lock = threading.Lock()

    def step_dir(self, step_id: str) -> Path:
        d = self.root / step_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def fetch(self, url: str) -> Path:
        """Download once per distinct OBJECT, however many steps — or chains — bind it."""
        with self._lock:
            hit = self._downloads.get(url)
        if hit is not None:
            return hit
        dest = self.root / "_in" / f"{abs(hash(url)):016x}"
        # keyed by the object, so it survives the chain and a re-minted presign. The returned path is an
        # independent workspace lease: cache eviction cannot unlink a file while ffmpeg reads it.
        shared = inputcache.get(url, download, lease=dest, log=log)
        if shared is not None:
            with self._lock:
                return self._downloads.setdefault(url, shared)
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Two steps racing the same URL both download; the loser's copy is byte-identical and discarded.
        # Holding the lock across a multi-hundred-MB transfer would serialise the whole chain, which is
        # the exact opposite of this module's job.
        download(url, dest)
        with self._lock:
            return self._downloads.setdefault(url, dest)

    def fetch_retained(self, url: str, holder: str) -> Path:
        """An object that was never uploaded, read back on the box that kept it (RETAIN_WHY).

        There is no remote fallback by construction, so every way this can fail is raised with the worker
        names in it. A lease is still taken, exactly as `fetch` does: the persistent payload is never handed
        to a handler that might outlive its slot.
        """
        assert_retained_here(url, holder)
        with self._lock:
            hit = self._downloads.get(url)
        if hit is not None:
            return hit
        dest = self.root / "_in" / f"{abs(hash(url)):016x}"
        dest.parent.mkdir(parents=True, exist_ok=True)

        def _never(_url: str, _dest: Path) -> None:      # a retained object has nowhere to be fetched from
            raise ChainError(f"retained object {inputcache.object_key(_url)} was about to be DOWNLOADED; "
                             f"nothing ever uploaded it, so that request could only 404")

        lease = inputcache.get(url, _never, lease=dest, log=log)
        if lease is None:
            raise ChainError(
                f"input binds an object retained on worker {holder}, but this pod's input cache is disabled "
                f"({inputcache.DISABLE_ENV}) — retention has no other store. Re-run without retain.")
        with self._lock:
            return self._downloads.setdefault(url, lease)


def assert_retained_here(url: str, holder: str, *, check_entry: bool = True) -> None:
    """Refuse a retained bind this box cannot serve, by NAME (RETAIN_WHY). Pure identity check when
    `check_entry` is false, which is what lets preflight refuse a mis-routed chain before it costs a claim."""
    me = worker_identity()
    if holder != me:
        raise ChainError(
            f"retained on worker {holder}, claimed on worker {me} — re-run without retain or route to the "
            f"same worker. This object was deliberately NOT uploaded, so there is no address to fall back "
            f"to; nothing was re-rendered and nothing 404'd silently.")
    if check_entry and inputcache.retained_holder(url) is None:
        raise ChainError(
            f"retained on worker {holder}, which IS this worker, but its input cache no longer holds "
            f"{inputcache.object_key(url)} — the agent restarted or the cache was wiped. Nothing uploaded "
            f"this object, so it exists nowhere: re-run the producing chain without retain.")


# A workspace path needs a real extension: ffmpeg picks its MUXER from the output suffix and fails with
# "Unable to choose an output format" on a bare name. Prefer the extension the binding's destination
# already implies (…/x.proxy.mp4 → .mp4, …/y.mov → .mov) so the intra-workspace file and the artifact that
# eventually lands are the same container; fall back to the port kind's default.
_KIND_EXT = {"video": ".mp4", "audio": ".m4a", "image": ".png", "font": ".ttf", "code": ".txt",
             "json": ".json", "dir": ""}


def _ext(binding: Any, port: registry.Port) -> str:
    for cand in (getattr(binding, "url", None), getattr(binding, "path", None)):
        if cand:
            suffix = PurePosixPath(urlparse(str(cand)).path).suffix
            if suffix:
                return suffix
    return _KIND_EXT.get(port.kind, "")


ARITY_WHY: Final[str] = """
ONE STEP MAY PRODUCE N ADDRESSABLE FILES. A port the registry declares `many` is bound with `urls` — one
address per element — and the handler is handed a LIST of destination paths under the step's directory
instead of a single one. Everything else about that port is unchanged: the same existence check, the same
uploads, the same first-failure-raises polarity a step with two ports already had.

WHY IT IS THE PORT, NOT THE STEP, THAT GREW. The step is the unit of scheduling and of failure, and neither
of those wants to be N — a fan-out of N steps is already expressible and is the right shape when the N pieces
of work are independent. This is the other case: N results that one pass over one input produces together,
where splitting them into N steps means N passes. Reading the same input N times to write N files is a cost
the transport was imposing on the work.

A `many` PORT IS WRITE-ONLY WITHIN THE CHAIN: `from_step` may not read one, because "which of the N" is a
question a binding cannot ask today, and guessing is how a later step silently composites the wrong file.

THE FAILURE POLARITY IS THE ONE A TWO-PORT STEP ALREADY HAD. `upload` retries three times per object and
then raises, and the raise ends the STEP — exactly as a step whose second port will not move loses its
first. Elements past the failure are not attempted: an address the store has refused three times with
backoff will refuse the next one too, and a rented box may not spend its lease proving that. What already
landed STAYS landed, so a caller that addresses its files by content re-cuts only the holes. An element the
handler chose not to write is not a failure at all — the port carries its own `optional`, and a missing
element simply has nothing to move.
"""


def _many_dir(out_dir: Path, port: str) -> Path:
    return out_dir / f"_{port}"


def _bind_inputs(step: Any, op: registry.Op, ws: Workspace,
                 produced: dict[str, dict[str, Any]]) -> dict[str, Path]:
    declared = {p.id: p for p in op.inputs}
    bound: dict[str, Path] = {}
    for b in step.inputs:
        if b.port not in declared:
            raise ChainError(f"step {step.id!r}: op {op.op} declares no input port {b.port!r}")
        if b.from_step is not None:
            src = produced.get(b.from_step, {})
            want = b.from_port or b.port
            if b.from_port is None and want not in src and len(src) == 1:
                # single-output producer: bind it positionally, the common chain shape
                only = next(iter(src.values()))
                if isinstance(only, list):
                    raise ChainError(f"step {step.id!r}: {b.from_step!r} produced a LIST port; a binding "
                                     f"cannot say which of its {len(only)} files to read (ARITY_WHY)")
                bound[b.port] = only
                continue
            if want not in src:
                raise ChainError(
                    f"step {step.id!r}: {b.from_step!r} produced {sorted(src)}, not {want!r}")
            if isinstance(src[want], list):
                raise ChainError(f"step {step.id!r}: {b.from_step!r}.{want!r} is a LIST port; a binding "
                                 f"cannot say which of its {len(src[want])} files to read (ARITY_WHY)")
            bound[b.port] = src[want]
        elif b.path is not None:
            p = Path(b.path)
            if not p.exists():
                raise ChainError(f"step {step.id!r}: input {b.port!r} path {p} does not exist")
            bound[b.port] = p
        else:
            assert b.url is not None
            held = getattr(b, "retained_on", None)
            bound[b.port] = ws.fetch_retained(b.url, str(held)) if held else ws.fetch(b.url)
    missing = [p.id for p in op.inputs if not p.optional and p.id not in bound]
    if missing:
        raise ChainError(f"step {step.id!r}: op {op.op} requires inputs {missing}")
    return bound


def assert_output_arity(step: Any, op: registry.Op) -> None:
    """Do the step's output bindings agree with the arity the op declares (ARITY_WHY)? Pure — no disk."""
    declared = {p.id: p for p in op.outputs}
    bound = {b.port for b in step.outputs}
    for b in step.outputs:
        if b.port not in declared:
            raise ChainError(f"step {step.id!r}: op {op.op} declares no output port {b.port!r}")
        if declared[b.port].many and b.urls is None:
            raise ChainError(f"step {step.id!r}: output {b.port!r} is a LIST port and must bind `urls`; "
                             f"a single `url` cannot address its files")
        if b.urls is not None and not declared[b.port].many:
            raise ChainError(f"step {step.id!r}: output {b.port!r} binds `urls`, but {op.op} declares it as "
                             f"ONE file — the addresses would have nothing to name")
    for p in op.outputs:
        # Unbound, so nobody said how many. A LIST port nothing addresses is a decode nothing reads.
        if p.many and p.id not in bound:
            raise ChainError(f"step {step.id!r}: op {op.op} declares LIST output {p.id!r}, which must be "
                             f"bound with `urls` — its arity is the binding's, not the handler's")


def _bind_outputs(step: Any, op: registry.Op, out_dir: Path) -> dict[str, Any]:
    """Destination paths per declared output port: one Path, or a LIST of them for a `many` port."""
    assert_output_arity(step, op)
    declared = {p.id: p for p in op.outputs}
    outputs: dict[str, Any] = {}
    for b in step.outputs:
        port = declared[b.port]
        if port.many:
            d = _many_dir(out_dir, b.port)
            d.mkdir(parents=True, exist_ok=True)
            outputs[b.port] = [d / f"{i:04d}{_ext(b, port)}" for i in range(len(b.urls))]
        else:
            outputs[b.port] = out_dir / (b.port + _ext(b, port))
    for p in op.outputs:
        if not p.many:
            outputs.setdefault(p.id, out_dir / (p.id + _ext(None, p)))
    return outputs


STEP_TIMING_WHY: Final[str] = """
THE BOX BOOKED ONE NUMBER PER CHAIN AND COULD NOT SAY WHAT IT BOUGHT.

Measured 2026-08-04/05: a b-roll fetch leg cost 4.13 s at the median and 33.61 s at the slowest one that
DELIVERED, for the same ~5-7 MB interior window of a 4K master. 7 MB in 33 s is 0.2 MB/s, which no CDN does.
The box could not tell a slow origin from a long GOP walk from its own transport losing the terminal over
finished work, because one span covered the enqueue, the claim, every step and the trip home.

THIS BOX IS THE ONLY PLACE THE SPLIT EXISTS, so this is where it is measured and it rides home on the
terminal. Four legs the runner itself can always see, for EVERY op:

  · `slot_wait` — ready-to-run time spent behind the box-wide handler semaphore. This is not handler work:
                  booking it as `run` made a saturated box look like a slow ffmpeg/CDN.

  · `bind`  — pulling this step's inputs into the workspace. Real transport, paid before any frame decodes,
              and free on a `from_step` hand-off (which is the whole point of the local-disk chain).
  · `run`   — the handler call. What the op actually costs on this hardware.
  · `put`   — the outputs leaving for their durable address. The other half of the transport.

...plus whatever the HANDLER can see inside `run`, through the pack's optional recorder (pack.LEGS_MODULE).
`media.fetch` is the case that motivated all of this: its origin GET happens INSIDE the handler, so the
runner's own legs would place the whole 33 s in `run` and answer nothing.

ADDITIVE IN BOTH DIRECTIONS. An older pack has no recorder and the handler legs are simply absent; an older
control plane drops the whole `timings` key and answers 202. Nothing here may ever be load-bearing for the
work — a measurement that can fail the job it measures is worse than no measurement.
"""


@dataclass
class StepTiming:
    """What one step cost, split the four ways this process can always see it (STEP_TIMING_WHY)."""
    step_id: str
    op: str
    slot_wait_s: float = 0.0
    # heavy ops only: the VRAM park, a leg BESIDE slot_wait and subtracted from it, never inside (HEAVY_PARK_WHY)
    heavy_park_s: float = 0.0
    bind_s: float = 0.0
    run_s: float = 0.0
    put_s: float = 0.0
    # Inside put_s, never added to it: the phase's wall is still the four (PUT_FANOUT_WHY).
    put_wait_s: float = 0.0
    put_retry_s: float = 0.0
    nbytes: int = 0
    outputs: list[dict[str, Any]] = field(default_factory=list)
    legs: dict[str, float] = field(default_factory=dict)
    cache_hit: bool = False
    # additive, free-form: what the op's own handler chose to report (media.normalize's argv/ffmpeg facts today)
    instrument: dict[str, Any] | None = None
    intervals: dict[str, dict[str, int]] = field(default_factory=dict)
    handler_intervals: list[dict[str, Any]] = field(default_factory=list)
    puts: list[dict[str, Any]] = field(default_factory=list)
    incomplete_reasons: list[str] = field(default_factory=list)
    # ports this step kept on THIS worker instead of uploading (RETAIN_WHY) — the terminal names the
    # holder off these, because a reader on another worker can only be warned by a name it can bind
    retained_ports: list[str] = field(default_factory=list)
    # heavy ops only: harvested into `legs` when the terminal is built, never waited on earlier (VRAM_LEG_WHY)
    vram: _VramWatch | None = None

    @property
    def seconds(self) -> float:
        return round(self.slot_wait_s + self.heavy_park_s + self.bind_s + self.run_s + self.put_s, 3)

    def wire(self) -> dict[str, Any]:
        """The shape that crosses the seam. `legs` merges the runner's four with the handler's, and the
        runner's win a name collision: a handler cannot know what its own binding cost.

        The four are ALWAYS present, zero included. A `bind` of 0.0 is a measurement, not an absence — it
        says this step's input was a `from_step` hand-off on local disk and crossed no network, which is the
        performance contract at the top of this file being kept. Dropping it would make "free" and "never
        measured" the same reading, which is the class of error this whole change exists to remove."""
        legs = {**{k: round(v, 3) for k, v in self.legs.items()},
                **{k: round(v, 3) for k, v in (self.vram.legs() if self.vram is not None else {}).items()},
                "slot_wait": round(self.slot_wait_s, 3), "bind": round(self.bind_s, 3),
                "run": round(self.run_s, 3), "put": round(self.put_s, 3),
                "put_wait": round(self.put_wait_s, 3), "put_retry": round(self.put_retry_s, 3)}
        if "heavy_park" in self.intervals:  # heavy ops only; a light op's legs keep their old shape
            legs["heavy_park"] = round(self.heavy_park_s, 3)
        out: dict[str, Any] = {
            "id": self.step_id,
            "op": self.op,
            "seconds": self.seconds,
            "slot_wait_s": round(self.slot_wait_s, 3),
            "legs": legs,
            "outputs": list(self.outputs),
            "bytes": self.nbytes,
            "cache_hit": self.cache_hit,
        }
        if self.instrument:                # dropped when absent — an older control plane sees no new shape
            out["instrument"] = self.instrument
        return out

    def timeline_wire(self, *, job_id: str, corr_id: str) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        for put in self.puts:
            port, index = str(put["port"]), int(put["index"])
            semantic = json.dumps(
                [job_id, corr_id, self.step_id, "output", port, index],
                ensure_ascii=True, separators=(",", ":"),
            ).encode()
            rows.append({
                **put,
                "object_id": hashlib.sha256(semantic).hexdigest(),
            })
        return {
            "id": self.step_id,
            "op": self.op,
            "intervals": dict(self.intervals),
            "handler_legs": [dict(row) for row in self.handler_intervals],
            "puts": rows,
            "complete": not self.incomplete_reasons,
            "incomplete_reasons": sorted(set(self.incomplete_reasons)),
        }


def _collect_legs(recorder: Any) -> tuple[dict[str, float], list[dict[str, Any]], bool]:
    """Whatever the pack's recorder gathered for the call that just returned. Best-effort by contract: a
    recorder that raises loses its legs and never the step."""
    if recorder is None:
        return {}, [], False
    try:
        got = recorder.collect()
    except Exception as e:  # noqa: BLE001 — announced; a stopwatch may not break the work it times
        log(f"ops: leg recorder failed ({type(e).__name__}: {e}) — step timed without handler legs")
        return {}, [], False
    totals = {str(k): float(v) for k, v in dict(got or {}).items()}
    try:
        intervals = recorder.collect_intervals()
    except Exception as e:  # noqa: BLE001 - old/broken recorder only loses placement
        if not isinstance(e, AttributeError):
            log(f"ops: leg interval recorder failed ({type(e).__name__}: {e})")
        return totals, [], not totals
    checked: list[dict[str, Any]] = []
    for row in list(intervals or []):
        checked.append({
            "name": str(row["name"]),
            "start_mono_ns": int(row["start_mono_ns"]),
            "end_mono_ns": int(row["end_mono_ns"]),
        })
    observed = {str(row["name"]) for row in checked}
    return totals, checked, set(totals) <= observed


def _moved_outputs(outputs: dict[str, Any]) -> tuple[int, list[dict[str, Any]]]:
    """What this step actually wrote. Seconds without bytes name no defect — 33 s is a mood, 7 MB in 33 s is
    a diagnosis — and this box is the only side that can weigh the files."""
    total = 0
    rows: list[dict[str, Any]] = []
    for port, path in outputs.items():
        many = isinstance(path, list)
        for index, one in enumerate(path if many else [path]):
            row: dict[str, Any] = {"port": str(port)}
            if many:
                row["index"] = index
            try:
                nbytes = one.stat().st_size
            except OSError:
                nbytes = 0     # optional absent output remains visible, but weighs nothing
                row["present"] = False
            else:
                row["present"] = True
                total += nbytes
            row["bytes"] = nbytes
            rows.append(row)
    return total, rows


def _upload_with_affinity(url: str, path: Path) -> None:
    """One immutable snapshot is both PUT body and, after success, the warm input-cache entry."""
    inputcache.upload_and_adopt(url, path, upload, log=log)


PUT_FANOUT_WHY = """
A STEP'S OUTPUTS ARE INDEPENDENT OBJECTS AND WERE SENT ONE AFTER ANOTHER THROUGH ONE PERMIT.

`media.sheet` declares two durable outputs (the contact sheet and the cells sidecar that says which
cells drew); `media.range_filmstrip` declares two (the strip and its transport receipt). The put phase held
ONE `transport_slots()` permit and walked them serially, so a two-output step paid two full store latencies
end to end while the transport budget — `TRANSFERS_PER_STEP` times the step cap, twenty on a five-step rent
— sat idle. Measured on the b-roll rank wave of run img-8010: `media.sheet@put` 277.9 s over 29 calls for
0.58 MB of object each, `media.range_filmstrip@put` 132.5 s over 48. Neither is bandwidth: the same pod put
an 87 MB `cut.apply` master in 6.4 s.

SO THE PERMIT IS TAKEN PER OBJECT, which is what the budget already says it counts ("how many BINDS and PUTS
may be in flight at once"), and a step's objects go out together. The arms cannot exceed the budget, because
each takes a permit of its own from it. Nothing about WHICH objects cross, or their bytes, changes.

AND THE PHASE NOW SAYS WHICH HALF IT SPENT. `put` was permit-wait plus wire under one name, so a 9.6-second
put could be a saturated transport budget or a slow store and no reading could tell them apart. `put_wait`
(worst permit wait among the arms) and `put_retry` (seconds burned on attempts that failed and were re-sent
from byte zero) are sub-legs of `put`, the way `connect`/`body` are sub-legs of `run`.
"""


def _upload_one(url: str, path: Path) -> tuple[float, float, dict[str, Any]]:
    """ONE object under ONE permit → (permit wait, seconds lost to failed attempts). The acquire is the
    same unbounded one the serial phase had; the transfer inside carries `cp._XFER_DEADLINE_S` per attempt."""
    t0 = time.monotonic()
    wait_start_ns = time.monotonic_ns()
    with transport_slots():
        wait_end_ns = time.monotonic_ns()
        waited = time.monotonic() - t0
        retry.reset()
        put_trace.reset()
        try:
            _upload_with_affinity(url, path)
        finally:
            spent = retry.seconds()
            attempts = put_trace.collect()
    return waited, spent, {
        "wait": {"start_mono_ns": wait_start_ns, "end_mono_ns": wait_end_ns},
        "attempts": attempts,
    }


def _output_arms(step: Any, outputs: dict[str, Any]) -> list[list[tuple[str, Path, str, str, int]]]:
    """One arm per PORT — never per element (PUT_FANOUT_WHY). A binding with no url crosses nothing and an
    absent optional output weighs nothing; a LIST port's `what` names its index (ARITY_WHY), a single one
    stays unnamed so its refusal reaches the caller exactly as the serial phase raised it."""
    arms: list[list[tuple[str, Path, str, str, int]]] = []
    for b in step.outputs:
        if getattr(b, "retain", None) is not None:
            continue                      # kept on the box under this url's key instead (RETAIN_WHY)
        if b.url is not None:
            if outputs[b.port].exists():
                arms.append([(b.url, outputs[b.port], "", str(b.port), 0)])
        elif b.urls is not None:
            arms.append([(url, path, f"{str(b.port)!r}[{i}] of {len(b.urls)}", str(b.port), i)
                         for i, (path, url) in enumerate(zip(outputs[b.port], b.urls)) if path.exists()])
    return [arm for arm in arms if arm]


def _upload_arm(
        step_id: str, arm: list[tuple[str, Path, str, str, int]],
) -> tuple[float, float, list[dict[str, Any]]]:
    """A port's objects, in order, stopping at the first refusal: an address the store refused three times
    with backoff will refuse the next one too, and a rented box may not spend its lease proving it."""
    waited = retried = 0.0
    traces: list[dict[str, Any]] = []
    for i, (url, path, what, port, index) in enumerate(arm):
        try:
            one_wait, one_retry, trace = _upload_one(url, path)
        except Exception as exc:
            if not what:
                raise
            raise ChainError(f"step {step_id!r}: output {what} would not upload ({safe_error(exc)}); "
                             f"{i} element(s) before it did land") from exc
        waited, retried = max(waited, one_wait), retried + one_retry
        traces.append({"direction": "output", "port": port, "index": index, **trace})
    return waited, retried, traces


def terminal_retained_on(timings) -> str | None:
    """The holder the terminal must name when ANY step kept an output on this worker (RETAIN_WHY) — the
    engine's require_retained_worker refuses a preview cut whose terminal cannot say WHERE the bytes are."""
    return worker_identity() if any(getattr(t, "retained_ports", None) for t in timings) else None


def _retain_outputs(step: Any, outputs: dict[str, Any]) -> list[str]:
    """Adopt every `retain: local` output under its own url's key instead of PUTting it (RETAIN_WHY).

    Runs BEFORE the uploads: it is a local copy that fails in milliseconds, and a retention that cannot be
    made readable must not be discovered after a sibling port has already crossed the wire.
    """
    kept: list[str] = []
    for b in step.outputs:
        if getattr(b, "retain", None) is None:
            continue
        path = outputs[b.port]
        if isinstance(path, list):
            raise ChainError(f"step {step.id!r}: output {b.port!r} is a LIST port and cannot be retained — "
                             f"retention keys on ONE object address (ARITY_WHY)")
        if not path.exists():
            # An optional output the handler chose not to write has nothing to keep; the port's own
            # `optional` flag already ruled on whether that is legal.
            continue
        try:
            inputcache.adopt_local(str(b.url), path, holder=worker_identity(), log=log)
        except inputcache.RetentionUnavailable as exc:
            raise ChainError(f"step {step.id!r}: output {b.port!r} was not uploaded because it declares "
                             f"retain=local, and it could not be kept either ({safe_error(exc)})") from exc
        kept.append(str(b.port))
    return kept


def _upload_outputs(step: Any, outputs: dict[str, Any]) -> tuple[float, float, list[dict[str, Any]]]:
    """A step's PORTS out concurrently → (worst permit wait, retry seconds) (PUT_FANOUT_WHY). Every arm is
    joined, failure included: unwinding while a transfer still reads the workspace deletes it underneath."""
    arms = _output_arms(step, outputs)
    if not arms:
        return 0.0, 0.0, []
    if len(arms) == 1:
        return _upload_arm(str(step.id), arms[0])
    # One thread per PORT, and the permit is the only bound: sizing the pool by the budget too would
    # serialise arms without ever booking the queueing as `put_wait`.
    waits, retries, traces, failed = [0.0], [0.0], [], []
    with cf.ThreadPoolExecutor(max_workers=len(arms), thread_name_prefix="ops-put") as ex:
        futures = [ex.submit(_upload_arm, str(step.id), arm) for arm in arms]
        for fut in futures:
            try:
                waited, spent, rows = fut.result()
            except Exception as exc:
                failed.append(exc)
            else:
                waits.append(waited)
                retries.append(spent)
                traces.extend(rows)
    if failed:
        raise failed[0]
    return max(waits), sum(retries), traces


PUT_DRAIN_WHY = """
A STEP'S OWN PUT WAS ON THE DAG'S CRITICAL PATH FOR A HAND-OFF THAT NEVER READS IT.

Measured on a 145 s prod render: put legs summed to 73% of step time — `media.fetch`'s 61 single-port PUTs
serialised end to end (PUT_FANOUT_WHY's fanout is INSIDE one step; a fetch step has one output, so the
fanout inside it buys nothing) while every dependent step binds its input `from_step`, a workspace path
lookup that never reads the object the PUT is addressing (models.OpBinding: "from_step ... Costs a path
lookup"). The dependent was waiting on bytes it was structurally incapable of reading.

SO A STEP RETURNS THE MOMENT COMPUTE IS DONE, and its PUTs go on a box-wide queue bounded by the SAME
`transport_slots()` every bind/put already shares — no new budget, only a place to defer this one phase's
wait out of the DAG's critical path. What still gates on it is the CHAIN's own terminal: a step's PUT can
only ever be read by something OUTSIDE this chain (a deliverable, or a later job), so nothing INSIDE the
chain may observe a step "done" before its PUT lands — only the chain's own close may, and it does
(`_PutDrain.wait`, awaited before the terminal is built).

THE ONE SHAPE THIS WOULD BREAK: a sibling step reading THIS step's output by `url` instead of `from_step`,
inside the SAME chain — that read would then race the deferred PUT instead of finding it already landed.
`_sibling_url_readers` checks every chain for exactly that address collision and pins the producing step's
PUT back to the synchronous, pre-drain shape when it is found (none exist in this pod's own job-building
today — every same-chain hand-off in the wild uses `from_step` — but the runner does not get to assume it).

A DEFERRED PUT MAY NOT SPEND THE CHAIN'S OWN COMPUTE TIME OUT OF ITS BUDGET. `wait()`/`settle()` each open
their deadline window at THEIR OWN entry, never at chain construction — a long chain's DAG work must not
eat the seconds a genuinely-hung upload is judged against, and the `finally`-path join gets its OWN window
rather than whatever `wait()` already spent, because a compute failure that never reached `wait()` must
still bound how long teardown waits on someone else's PUT.

A DEFERRED PUT MAY NOT TURN AN OPTIONAL STEP'S FAILURE INTO THE WHOLE CHAIN'S. The sync scheduling loop
already tolerates a `media.fetch` fan-out arm whose candidate host 403s ("a 403 from one candidate's host
must not discard the twelve siblings that were fetching fine"); a failed PUT is the same kind of arm,
discovered later, so `wait()` RETURNS an optional step's failure instead of raising it — only a REQUIRED
step's failed or hung PUT still kills the chain.
"""

_PUT_DRAIN_DEADLINE_ENV = "OPS_PUT_DRAIN_DEADLINE_S"
# Above the worst wall ONE stalled object costs alone (cp.py's per-attempt deadline x its attempts).
_PUT_DRAIN_DEADLINE_DEFAULT_S: Final = 1200.0
# Real wall time a hermetic test ever pays, however far an injected clock jumps between polls.
_PUT_DRAIN_POLL_S: Final = 0.05


def _put_drain_deadline_s() -> float:
    raw = (os.environ.get(_PUT_DRAIN_DEADLINE_ENV) or "").strip()
    if raw:
        try:
            if (n := float(raw)) > 0:
                return n
        except ValueError:
            pass
    return _PUT_DRAIN_DEADLINE_DEFAULT_S


class _PutDrain:
    """Every PUT one chain enqueued onto the box-wide uploader (PUT_DRAIN_WHY), tracked so the CHAIN's own
    terminal — never a sibling step — waits for them. `deadline_s` is a WINDOW: `wait()`/`settle()` each
    open their OWN, at their OWN entry, never shared (PUT_DRAIN_WHY); `clock` lets a test prove that."""

    def __init__(self, pool: cf.ThreadPoolExecutor, deadline_s: float, *, clock: Any = time.monotonic) -> None:
        self._pool = pool
        self._clock = clock
        self._deadline_s = deadline_s
        self._lock = threading.Lock()
        self._entries: list[tuple[str, bool, cf.Future]] = []
        self._stuck: set[cf.Future] = set()   # futures a PRIOR window already gave up on (F1)

    def enqueue(self, step_id: str, fn: Any, *, optional: bool = False) -> None:
        fut = self._pool.submit(fn)
        with self._lock:
            self._entries.append((step_id, optional, fut))

    def _snapshot(self) -> list[tuple[str, bool, cf.Future]]:
        with self._lock:
            return list(self._entries)

    def _poll(self, *, skip_known_stuck: bool = False) -> dict[cf.Future, tuple[str, bool]]:
        """Every future still outstanding after a fresh window opened HERE, in short slices so an injected
        clock ends it without real sleep. `skip_known_stuck` never re-spends a window a PRIOR one already
        gave up on — that would only re-prove the same thing, at the rented box's expense."""
        entries = self._snapshot()
        if skip_known_stuck:
            with self._lock:
                known = set(self._stuck)
            entries = [(sid, optional, f) for sid, optional, f in entries if f not in known]
        pending = {f: (sid, optional) for sid, optional, f in entries}
        if not pending:
            return pending
        deadline = self._clock() + self._deadline_s
        while pending:
            remaining = deadline - self._clock()
            if remaining <= 0:
                break
            done, _ = cf.wait(list(pending), timeout=min(_PUT_DRAIN_POLL_S, remaining))
            for f in done:
                pending.pop(f, None)
        if pending:
            with self._lock:
                self._stuck.update(pending)
        return pending

    def settle(self) -> None:
        """Best-effort join on its OWN window, never raises — the `finally` calls this on EVERY exit so a
        workspace a future may still be reading is never removed under it. Skips what `wait()` already
        gave up on (F1): that window is for work `wait()` never saw, not a second try at the same future."""
        self._poll(skip_known_stuck=True)

    def wait(self) -> list[tuple[str, BaseException]]:
        """Block for every enqueued PUT, on THIS call's own window. A REQUIRED step's failed or hung PUT
        raises (the original exception, or a ChainError naming it on timeout); an OPTIONAL step's failure
        or timeout is returned as `(step_id, exception)` instead of raised (PUT_DRAIN_WHY)."""
        entries = self._snapshot()
        pending = self._poll()
        stuck_required = sorted(sid for sid, optional in pending.values() if not optional)
        if stuck_required:
            raise ChainError(
                f"put drain: step(s) {stuck_required} had not returned within {self._deadline_s:.0f}s of "
                f"the chain's put-drain deadline; a hung PUT may not outlive the chain")
        optional_failures: list[tuple[str, BaseException]] = []
        for sid, optional, fut in entries:
            if fut in pending:
                optional_failures.append((sid, TimeoutError(
                    f"put drain: step {sid!r} had not returned within {self._deadline_s:.0f}s")))
                continue
            try:
                fut.result()
            except BaseException as exc:
                if optional:
                    optional_failures.append((sid, exc))
                else:
                    raise
        return optional_failures


def _sibling_url_readers(chain: Any) -> set[str]:
    """Step ids whose PUT this chain's drain may NOT defer (PUT_DRAIN_WHY): a sibling in the SAME chain
    reads one of their output addresses by `url` rather than `from_step`, so that step keeps the old
    synchronous shape and `produced[sid]` is not set until its PUT actually lands."""
    produced_urls: dict[str, str] = {}
    for step in chain.steps:
        for b in step.outputs:
            if b.url is not None:
                produced_urls[b.url] = step.id
            for u in (b.urls or []):
                produced_urls[u] = step.id
    hazard: set[str] = set()
    for step in chain.steps:
        for b in step.inputs:
            if b.from_step is None and b.url is not None and b.url in produced_urls:
                hazard.add(produced_urls[b.url])
    return hazard


def _finish_step_uploads(step: Any, outputs: dict[str, Any], timing: StepTiming,
                          live: Any, sink: list[StepTiming] | None) -> None:
    """Retain + PUT a step's outputs and settle its timing row — what `_run_step_inner` always did inline,
    now also reachable from the box-wide put queue so a chain-scheduled run can return the moment compute
    is done. Every direct `_run_step` caller (no `drain`) still gets this synchronously, same call."""
    live("upload_started", timings={"run_s": timing.run_s})
    t_put = time.monotonic()
    put_start_ns = time.monotonic_ns()
    failure: BaseException | None = None
    try:
        if kept := _retain_outputs(step, outputs):
            timing.retained_ports = kept
            log(f"op {step.op} [{step.id}] kept {kept} on this worker — no PUT (RETAIN_WHY)")
        timing.put_wait_s, timing.put_retry_s, timing.puts = _upload_outputs(step, outputs)
    except BaseException as exc:
        live("upload_error", started=t_put, exc=exc)
        failure = exc
    timing.put_s = time.monotonic() - t_put
    timing.intervals["put"] = {
        "start_mono_ns": put_start_ns, "end_mono_ns": time.monotonic_ns()}
    if any(not row.get("attempts") for row in timing.puts):
        timing.incomplete_reasons.append("put_attempt_intervals_missing")
    # A REQUIRED step's failed put books NOTHING (old contract: a duration for work that did not land is
    # worse than none); an OPTIONAL one no longer kills the chain (PUT_DRAIN_WHY), so its row must still land.
    if failure is not None and step.optional:
        timing.incomplete_reasons.append(f"put_failed: {safe_error(failure)}"[:200])
    if sink is not None and (failure is None or step.optional):
        sink.append(timing)
    if failure is not None:
        raise failure
    live("step_finished", timings={
        "slot_wait_s": timing.slot_wait_s,
        "bind_s": timing.bind_s,
        "run_s": timing.run_s,
        "put_s": timing.put_s,
        "seconds": timing.seconds,
        "cache_hit": float(timing.cache_hit),
    }, outputs=timing.outputs, outcome="ok")


def _run_step(step: Any, ws: Workspace, produced: dict[str, dict[str, Any]],
              sink: list[StepTiming] | None = None, emit: Any = None,
              drain: _PutDrain | None = None) -> dict[str, Any]:
    # The CPU slot is taken around the HANDLER ONLY (TRANSPORT_BUDGET_WHY) — see `_run_step_inner`.
    return _run_step_inner(step, ws, produced, sink, emit, drain)


def _run_step_inner(step: Any, ws: Workspace, produced: dict[str, dict[str, Any]],
                    sink: list[StepTiming] | None = None, emit: Any = None,
                    drain: _PutDrain | None = None) -> dict[str, Any]:
    op = registry.get(step.op)
    # Refuse a judgement op HERE, on the executing box, before anything is fetched or run. Redundant with
    # the control plane's placement check by design: a check that lives only where the routing decision is
    # made is a check the routing bug turns off.
    registry.assert_pod_safe(step.op)
    registry.validate_params(step.op, step.params)

    timing = StepTiming(step_id=str(step.id), op=str(step.op))

    def live(phase: str, *, started: float | None = None,
             exc: BaseException | None = None, timings: dict[str, float] | None = None,
             outputs: list[dict[str, Any]] | None = None, outcome: str | None = None,
             worker: str | None = None, error_class: str | None = None) -> None:
        if emit is None:
            return
        payload: dict[str, Any] = {
            "status": "step",
            "step": str(step.id),
            "op": str(step.op),
            "phase": phase,
        }
        if timings:
            payload["timings"] = {k: round(v, 3) for k, v in timings.items()}
        if outputs is not None:
            payload["outputs"] = list(outputs)
        if outcome is not None:
            payload["outcome"] = outcome
        if worker is not None:
            # the wire event vocabulary is CLOSED (StreamEventFields extra="forbid"), so the worker name
            # rides inside `timings` — the one open dict the contract already carries end to end
            payload.setdefault("timings", {})["worker"] = worker
        if error_class is not None:
            # same closed-vocabulary reason as `worker`; the pool honours `timings.error_class` by name
            payload.setdefault("timings", {})["error_class"] = error_class
        if started is not None:
            payload.setdefault("timings", {})["phase_s"] = round(time.monotonic() - started, 3)
        if exc is not None:
            payload["outcome"] = "error"
            payload["error_type"] = type(exc).__name__
            payload["error"] = safe_error(exc)
        emit(**payload)

    # One START boundary per waitable phase plus one closure — every event fsyncs, so per-phase-finished would
    # tax wide chains — except the run phase, which also ticks while it runs (RUN_SILENCE_WHY below).
    live("bind_started")
    t_bind = time.monotonic()
    bind_start_ns = time.monotonic_ns()
    try:
        with transport_slots():
            inputs = _bind_inputs(step, op, ws, produced)
    except BaseException as exc:
        live("bind_error", started=t_bind, exc=exc)
        raise
    timing.bind_s = time.monotonic() - t_bind
    timing.intervals["bind"] = {
        "start_mono_ns": bind_start_ns, "end_mono_ns": time.monotonic_ns()}
    out_dir = ws.step_dir(step.id)
    declared_out = {p.id: p for p in op.outputs}
    outputs = _bind_outputs(step, op, out_dir)

    # dry.armed() is the ONLY other resolver this seam may reach — see dry.py's own docstring for the lock.
    fn = dry.resolve(op) if dry.armed() else pack.resolve(op.handler)
    # resultcache.execute() discards fn's return; a handler that hands back a dict (media.normalize's argv
    # facts) is caught here instead of widening resultcache's own signature, which ~14 tests pin as bool.
    handler_result: dict[str, Any] = {}

    def _fn_capturing(**kw: Any) -> None:
        handler_result["value"] = fn(**kw)

    recorder = pack.legs()
    # A heavy op takes exclusive GPU admission INSTEAD of the CPU/RAM permit (gpu_admission module docstring).
    heavy = op.op in gpu_admission.HEAVY_GPU_OPS and op.budget != "transport"
    live("slot_wait_started", timings={"bind_s": timing.bind_s})
    if heavy:
        live("heavy_slot_wait_started", timings={"bind_s": timing.bind_s}, worker=worker_identity())
    slot_ready = time.monotonic()
    slot_start_ns = time.monotonic_ns()
    park_end_ns = slot_start_ns

    def _on_park(*, position: int, ahead: int, admitted: int, budget_mib: float, need_mib: float,
                 deadline_s: float) -> None:
        live("heavy_park", timings={
            "position": position, "ahead": ahead, "admitted": admitted, "budget_mib": budget_mib,
            "request_mib": need_mib, "deadline_s": deadline_s}, worker=worker_identity())
    # THE handler call. `LocalBackend` makes this exact call in-process on the origin machine; here the
    # pod makes it. ONE handler, two transports — parity is structural, not tested into existence. Note
    # what the handler is NOT given: no URL, no credential, no control-plane handle. It sees typed params
    # and local paths, so it cannot depend on where it is running.
    # The op declaration selects the permit here. Pixel handlers take the CPU budget; the one transport
    # class (`media.fetch`) takes the wider socket/disk budget because its stream-copy/remux wait is not an
    # encode. Both are still bounded globally (TRANSPORT_BUDGET_WHY).
    run_announced = False
    try:
        # heavy: park holding NOTHING → admission → an ordinary step slot IN ADDITION (fixed lock order,
        # lights never take admission → no cycle); the step slot prices the running heavy's CPU/RAM
        ceiling_s = _bake_ceiling_s(op, inputs) if heavy and op.op == "camera.apply" else None
        with (gpu_admission.admission(op.op, on_park=_on_park, ceiling_s=ceiling_s)
              if heavy else _null_permit()):
            if heavy:
                # measured BEFORE the step-slot acquire, so GPU contention stays attributable
                park_end_ns = time.monotonic_ns()
                timing.heavy_park_s = (park_end_ns - slot_start_ns) / 1e9
                timing.intervals["heavy_park"] = {"start_mono_ns": slot_start_ns, "end_mono_ns": park_end_ns}
                live("heavy_slot_wait_ended",
                     timings={"heavy_slot_wait_s": timing.heavy_park_s},
                     worker=worker_identity())
                # infer_lanes.CARD_TURNS_WHY: on a card whose infer kinds take turns the encode is a turn too
                from ..infer_lanes import clear_card_for_render
                if dropped := clear_card_for_render():
                    log(f"{op.op}: dropped {'+'.join(dropped)} weights — this card holds one tenant at a time; "
                        f"ledger budget re-read at {gpu_admission.budget_mib():.0f} MiB")
                timing.vram = _VramWatch(str(step.id))
            with handler_slots(op):
                # the park is its own leg, SUBTRACTED from slot_wait, never inside it (HEAVY_PARK_WHY)
                slot_end_ns = time.monotonic_ns()
                timing.slot_wait_s = (slot_end_ns - slot_start_ns) / 1e9 - timing.heavy_park_s
                timing.intervals["slot_wait"] = {
                    "start_mono_ns": park_end_ns if heavy else slot_start_ns, "end_mono_ns": slot_end_ns}
                live("run_started", timings={"bind_s": timing.bind_s, "slot_wait_s": timing.slot_wait_s,
                                             **({"heavy_park_s": timing.heavy_park_s} if heavy else {})})
                run_announced = True
                t0 = time.monotonic()
                run_start_ns = time.monotonic_ns()
                heartbeat_stop = threading.Event()
                heartbeat = threading.Thread(
                    target=_run_heartbeat, args=(live, t0, heartbeat_stop, _RUN_HEARTBEAT_S),
                    daemon=True, name=f"heartbeat-{step.id}"[:63])
                heartbeat.start()
                try:
                    if recorder is not None:
                        with recorder.recording():
                            timing.cache_hit = resultcache.execute(
                                op, step.params, inputs, outputs, _fn_capturing, log)
                        timing.legs, timing.handler_intervals, placed = _collect_legs(recorder)
                        if not placed:
                            timing.incomplete_reasons.append("handler_leg_intervals_missing")
                    else:
                        timing.cache_hit = resultcache.execute(
                            op, step.params, inputs, outputs, _fn_capturing, log)
                        timing.incomplete_reasons.append("handler_recorder_missing")
                    if isinstance(handler_result.get("value"), dict):
                        timing.instrument = handler_result["value"]
                finally:
                    if timing.vram is not None:
                        timing.vram.stop()
                    heartbeat_stop.set()  # SET before waiting: a single tick left in flight is fine, a leaked thread is not
    except BaseException as exc:
        if timing.vram is not None:
            timing.vram.stop()  # a step-slot wait that raised never reached the handler's `finally`
        # If the durable `step_started` append itself failed, do not try another append and mask the transport
        # refusal; work has not started, and main must stop before paid work can go silent.
        if run_announced:
            live("run_error", started=t0, exc=exc,
                 timings={"bind_s": timing.bind_s, "slot_wait_s": timing.slot_wait_s})
            _report_infra_fault(live, exc)
        elif heavy:
            # a refused/timed-out admission must CLOSE the wait it announced, or the ledger reads a park
            # that never ended as a park still going
            live("heavy_slot_wait_error", started=slot_ready, exc=exc, worker=worker_identity())
            # GpuAdmissionTimeout — the registry's `gpu_admission_timeout` class — is raised HERE, by the
            # admission wait, never after run_started; classifying only at run_error would never see it.
            _report_infra_fault(live, exc)
        raise
    dt = time.monotonic() - t0
    timing.run_s = dt
    timing.intervals["run"] = {
        "start_mono_ns": run_start_ns, "end_mono_ns": time.monotonic_ns()}

    for port, path in outputs.items():
        for one in (path if isinstance(path, list) else [path]):
            if not one.exists() and not declared_out[port].optional:
                raise ChainError(f"step {step.id!r}: handler produced no {port!r} at {one}")
    log(f"op {step.op} [{step.id}] ok in {dt:.1f}s")
    timing.nbytes, timing.outputs = _moved_outputs(outputs)

    # Only NOW does anything leave the box, and only for bindings that named a url. A step with nothing
    # durable to move (every output is `from_step`-only within this chain) has nothing a drain buys it.
    durable = any(getattr(b, "url", None) is not None or getattr(b, "urls", None) is not None
                  or getattr(b, "retain", None) is not None for b in step.outputs)
    if drain is not None and durable:
        drain.enqueue(str(step.id), lambda: _finish_step_uploads(step, outputs, timing, live, sink),
                      optional=bool(step.optional))
        return outputs
    _finish_step_uploads(step, outputs, timing, live, sink)
    return outputs


def preflight_chain(chain: Any) -> None:
    """Refuse a chain this IMAGE cannot run — before the first step, not when the doomed step is reached.

    The pod's registry is the ground truth about what this build carries: the control plane pins a tag, but
    only the box that booted it knows what is actually in it. Checking per-step (which is where these same
    three checks also live, deliberately) means the chain runs until it REACHES the unknown op — a real run
    spent 236 s transcoding and then died on `unknown op 'media.audio'`, having paid the rent, the pull and
    the decode to learn a fact that was true before the first byte moved. Every step's op, placement and
    params are knowable at claim, so they are decided at claim.
    """
    known = registry.all_ops()
    missing = sorted({s.op for s in chain.steps} - set(known))
    if missing:
        raise ChainError(
            f"image {registry.image_tag()} does not carry op(s) {missing} named by this chain — refusing "
            f"the WHOLE chain before any step runs (nothing was fetched, decoded or encoded).\n"
            f"  this image's registry holds: {sorted(known)}\n"
            f"  the control plane is ahead of the image: ship the op, tag+build the image, bump the pin, "
            f"and restart the provisioner so it rents the new tag.")
    op_of = {s.id: s.op for s in chain.steps}
    for step in chain.steps:
        registry.assert_pod_safe(step.op)
        registry.validate_params(step.op, step.params)
        # arity is knowable now too: N addresses against a port that yields one file is a chain that cannot
        # be run, and learning it after the decode costs the decode
        assert_output_arity(step, registry.get(step.op))
        for b in step.inputs:
            # WHICH BOX holds a retained object is knowable at claim, and learning it after the chain has
            # rented, pulled and decoded costs all three for a fact that was true before the first byte
            # moved. Identity only — whether the ENTRY is still there is a disk question, asked at bind.
            if (held := getattr(b, "retained_on", None)) is not None:
                assert_retained_here(str(b.url), str(held), check_entry=False)
            if b.from_port is None:
                continue
            # a hand-off that names a port its producer does not declare is knowable now, and knowing it
            # after the producing encode has run costs that encode
            out_ports = {p.id: p for p in registry.get(op_of[b.from_step]).outputs}
            if b.from_port not in out_ports:
                raise ChainError(
                    f"step {step.id!r}: input {b.port!r} reads {b.from_step!r}.{b.from_port!r}, but "
                    f"{op_of[b.from_step]} declares outputs {sorted(out_ports)}")
            if out_ports[b.from_port].many:
                raise ChainError(
                    f"step {step.id!r}: input {b.port!r} reads {b.from_step!r}.{b.from_port!r}, which is a "
                    f"LIST port — a binding cannot say which of its files to read (ARITY_WHY)")


def _chain_digest(chain: Any) -> str:
    """Digest only DAG shape and semantic port names; never bindings, params, URLs, paths or query data."""
    shape = [{
        "id": str(step.id),
        "op": str(step.op),
        "needs": sorted(str(value) for value in step.needs),
        "inputs": [{
            "port": str(binding.port),
            "from_step": str(binding.from_step) if getattr(binding, "from_step", None) is not None else None,
            "from_port": str(binding.from_port) if getattr(binding, "from_port", None) is not None else None,
            "external": getattr(binding, "url", None) is not None or getattr(binding, "path", None) is not None,
        } for binding in step.inputs],
        "outputs": [{
            "port": str(binding.port),
            "many": binding.urls is not None,
            "durable": binding.url is not None or binding.urls is not None,
        } for binding in step.outputs],
    } for step in chain.steps]
    encoded = json.dumps(shape, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _timeline_spans(
        *, pod_clock_id: str | None, chain_start_ns: int, chain_end_ns: int,
        steps: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Flatten nested measurement into independently placeable, explicitly parented intervals."""
    clock = str(pod_clock_id or "")
    spans: list[dict[str, Any]] = [{
        "span_id": "chain",
        "scope": "chain",
        "lane": "pod",
        "op": "ops",
        "leg": "chain",
        "pod_clock_id": clock,
        "start_mono_ns": chain_start_ns,
        "end_mono_ns": chain_end_ns,
    }]
    handler_lanes = {
        "connect": "transport", "body": "transport",
        "seek_decode": "compute", "encode": "compute",
    }
    phase_lanes = {
        "bind": "transport", "heavy_park": "scheduler", "slot_wait": "scheduler", "run": "compute",
        "put": "transport"}
    for step in steps:
        sid, op = str(step["id"]), str(step["op"])
        for leg, interval in step["intervals"].items():
            spans.append({
                "span_id": f"step:{sid}:{leg}",
                "scope": "phase",
                "lane": phase_lanes[leg],
                "parent": "chain",
                "step": sid,
                "op": op,
                "leg": leg,
                "pod_clock_id": clock,
                **interval,
            })
        occurrences: dict[str, int] = {}
        for interval in step["handler_legs"]:
            leg = str(interval["name"])
            ordinal = occurrences.get(leg, 0)
            occurrences[leg] = ordinal + 1
            spans.append({
                "span_id": f"step:{sid}:handler:{leg}:{ordinal}",
                "scope": "handler_leg",
                "lane": handler_lanes.get(leg, "compute"),
                "parent": f"step:{sid}:run",
                "step": sid,
                "op": op,
                "leg": leg,
                "pod_clock_id": clock,
                "start_mono_ns": int(interval["start_mono_ns"]),
                "end_mono_ns": int(interval["end_mono_ns"]),
            })
        for put in step["puts"]:
            object_id = str(put["object_id"])
            object_fields = {
                "object_id": object_id,
                "direction": str(put["direction"]),
                "port": str(put["port"]),
                "index": int(put["index"]),
            }
            wait = put["wait"]
            spans.append({
                "span_id": f"step:{sid}:put:{object_id}:wait",
                "scope": "put_wait",
                "lane": "transport_wait",
                "parent": f"step:{sid}:put",
                "step": sid,
                "op": op,
                "leg": "wait",
                "pod_clock_id": clock,
                **object_fields,
                **wait,
            })
            for attempt in put["attempts"]:
                attempt_n = int(attempt["attempt"])
                wire = attempt["wire"]
                spans.append({
                    "span_id": f"step:{sid}:put:{object_id}:wire:{attempt_n}",
                    "scope": "put_wire",
                    "lane": "transport",
                    "parent": f"step:{sid}:put",
                    "step": sid,
                    "op": op,
                    "leg": "wire",
                    "pod_clock_id": clock,
                    **object_fields,
                    "attempt": attempt_n,
                    "outcome": str(attempt["outcome"]),
                    **wire,
                })
                if (retry_interval := attempt.get("retry")) is not None:
                    spans.append({
                        "span_id": f"step:{sid}:put:{object_id}:retry:{attempt_n}",
                        "scope": "put_retry",
                        "lane": "transport_retry",
                        "parent": f"step:{sid}:put",
                        "step": sid,
                        "op": op,
                        "leg": "retry",
                        "pod_clock_id": clock,
                        **object_fields,
                        "attempt": attempt_n,
                        **retry_interval,
                    })
    return spans


def _terminal_timeline_context(
        cp: Any, *, corr_id: str | None,
) -> tuple[dict[str, Any], list[str]]:
    """Take one terminal-near clock sample without making measurement part of the product result."""
    sync_event: dict[str, Any] = {
        "stage": "ops",
        "status": "step",
        "phase": "timeline_sync",
    }
    if corr_id is not None:
        sync_event["corr_id"] = corr_id

    reasons: list[str] = []
    try:
        if not cp.send_event(sync_event, wait=True):
            reasons.append("terminal_clock_sync_unavailable")
    except Exception as exc:  # noqa: BLE001 - measurement may not change a successful work result
        reasons.append("terminal_clock_sync_unavailable")
        log(f"ops: terminal clock sync unavailable ({type(exc).__name__})")
    try:
        context = cp.timeline_context(str(corr_id or ""))
    except Exception as exc:  # noqa: BLE001 - measurement may not change a successful work result
        context = {"complete": False, "incomplete_reasons": ["delivery_context_unavailable"]}
        log(f"ops: terminal timeline context unavailable ({type(exc).__name__})")
    return context, reasons


# A checked, non-exception signal: pack.activate() would raise on a second pack, turning a still-claimed
# chain into a lost result the box cannot afford — the caller must build no terminal for this sentinel.
RESTART_REQUIRED: Final[object] = object()


def run_chain(chain: Any, cp: Any, corr_id: str | None = None,
              session_id: str | None = None) -> dict[str, Any]:
    """Execute the whole chain. Returns {step_id: {port: str(path)}}, or RESTART_REQUIRED when this process
    activated a different ops-pack than the chain names. corr_id/session_id echo onto every event/terminal."""

    def _event(**payload: Any) -> None:
        payload.setdefault("job_id", chain.job_id)
        payload.setdefault("stage", "ops")
        if corr_id is not None:
            payload["corr_id"] = corr_id
        if session_id is not None:
            payload["session_id"] = session_id
        cp.send_event(payload)

    @contextmanager
    def chain_phase(name: str):
        started = time.monotonic()
        _event(status="step", op="ops", phase=f"{name}_started")
        try:
            yield
        except BaseException as exc:
            _event(
                status="step",
                op="ops",
                phase=f"{name}_error",
                outcome="error",
                error_type=type(exc).__name__,
                error=safe_error(exc),
                timings={"phase_s": round(time.monotonic() - started, 3)},
            )
            raise
        else:
            _event(
                status="step",
                op="ops",
                phase=f"{name}_finished",
                outcome="ok",
                timings={"phase_s": round(time.monotonic() - started, 3)},
            )

    # FIRST LINE: the chain-pool-to-worker admission edge the engine's own op-backend readiness check reads.
    _event(status="step", op="ops", phase="chain_admitted")

    # The clock the box cannot read, started BEFORE preflight/pack fetch on purpose (STEP_TIMING_WHY).
    # `timings.append` below is safe unlocked: atomic under the GIL, and a lock here has no statable deadline.
    t_chain = time.monotonic()
    chain_start_ns = time.monotonic_ns()
    timings: list[StepTiming] = []

    with chain_phase("preflight"):
        preflight_chain(chain)      # FIRST: an unrunnable chain must cost nothing but the claim
    with chain_phase("pack_activate"):
        activated = pack.activate_or_mismatch(chain.pack)
    if activated is None:
        # Still no terminal: the chain stays durably claimed, and a fresh incarnation of this same
        # process will see it replayed and run it under the pack it actually names.
        return RESTART_REQUIRED

    tmp = Path(tempfile.mkdtemp(prefix="opchain_"))
    ws = Workspace(tmp)
    drain = _PutDrain(_uploader_pool(), _put_drain_deadline_s())
    hazard_producers = _sibling_url_readers(chain)
    produced: dict[str, dict[str, Any]] = {}
    by_id = {s.id: s for s in chain.steps}
    deps = {s.id: set(s.needs) | {b.from_step for b in s.inputs if b.from_step} for s in chain.steps}
    pending = set(by_id)
    failed: set[str] = set()
    lock = threading.Lock()

    def _drop_dependents_of_failed() -> None:
        """A step whose producer failed can never run. If it is OPTIONAL it is dropped with a diagnostic; if
        it is not, the chain has lost work it was required to deliver and says so — the alternative is the
        runner sitting on an unrunnable step until the stall check calls it a deadlock."""
        while True:
            doomed = [sid for sid in sorted(pending) if deps[sid] & failed]
            if not doomed:
                return
            for sid in doomed:
                if not by_id[sid].optional:
                    raise ChainError(
                        f"step {sid!r} ({by_id[sid].op}) needs failed step(s) "
                        f"{sorted(deps[sid] & failed)} and is not optional")
                pending.discard(sid)
                failed.add(sid)
                _event(job_id=chain.job_id, stage="ops", status="step", step=sid, optional=True,
                       error=f"{by_id[sid].op}: skipped, needs failed step(s) {sorted(deps[sid] & failed)}")

    cap, why = parallel_cap()
    xcap, xwhy = transport_cap()
    log(f"ops parallel cap={cap} ({why}) · transport cap={xcap} ({xwhy})")
    _event(job_id=chain.job_id, stage="ops", status="step", phase="capacity", op="ops",
           capacity={"step_workers": cap, "transfer_workers": xcap})
    try:
        with cf.ThreadPoolExecutor(max_workers=executor_workers(cap, xcap)) as ex:
            running: dict[cf.Future[Any], str] = {}
            while pending or running:
                with lock:
                    done_ids = set(produced)
                    ready = [sid for sid in pending if not (deps[sid] - done_ids)]
                for sid in ready:
                    pending.discard(sid)
                    # ContextVars carry the claimed corr into an op's LLM call without a process-wide env
                    # race.  Each future gets its own snapshot because sibling steps may run concurrently.
                    ctx = contextvars.copy_context()
                    step_drain = None if sid in hazard_producers else drain
                    running[ex.submit(
                        ctx.run, _run_step, by_id[sid], ws, produced, timings, _event, step_drain)] = sid
                if not running:
                    # pending non-empty with nothing runnable cannot happen (OpChain rejects cycles at
                    # validation) — but a deadlock on a rented box is expensive enough to name explicitly.
                    raise ChainError(f"chain stalled with {sorted(pending)} unrunnable")
                fut = next(cf.as_completed(list(running)))
                sid = running.pop(fut)
                try:
                    outs = fut.result()
                except Exception as e:
                    if by_id[sid].optional:
                        # ONE arm of a fan-out, not the chain: a 403 from one candidate's host must not
                        # discard the twelve siblings that were fetching fine. Status stays inside the pod
                        # wire vocabulary (done|ok|step|error) and NON-terminal — an "error" here would be
                        # read as the chain's own, and a word outside it would 422 and abort the chain.
                        _event(job_id=chain.job_id, stage="ops", status="step", step=sid, optional=True,
                               error=f"{by_id[sid].op}: {safe_error(e)}"[:500])
                        failed.add(sid)
                        _drop_dependents_of_failed()
                        continue
                    _event(job_id=chain.job_id, stage="ops", status="error",
                           step=sid, error=f"{by_id[sid].op}: {safe_error(e)}"[:500])
                    raise
                with lock:
                    produced[sid] = outs
        try:
            optional_put_failures = drain.wait()
        except BaseException as exc:
            _event(job_id=chain.job_id, stage="ops", status="error", error=safe_error(exc)[:500])
            raise
        for sid, put_exc in optional_put_failures:
            # Same bookkeeping the sync loop gives an optional compute failure — arrives later because the
            # PUT that failed was deferred, not because it matters less (PUT_DRAIN_WHY).
            failed.add(sid)
            # Popped AFTER scheduling is done (every from_step reader already read the local file, F2) so
            # the terminal's `steps`/`skipped` do not both name a row the CP would read as contradictory.
            produced.pop(sid, None)
            _event(job_id=chain.job_id, stage="ops", status="step", step=sid, optional=True,
                   error=f"{by_id[sid].op}: {safe_error(put_exc)}"[:500])
        # PER-STEP SECONDS RIDE THE TERMINAL, in one additive key. Not folded into `steps` (a list of ids
        # that both sides already know the shape of) — a new key is dropped by an older control plane with a
        # 202 and ignored by an older box, while a changed element type would be a break on a field that
        # already crosses. `chain_s` is the pod's OWN wall: the box subtracts it from its own to get the
        # transport it has never been able to see (STEP_TIMING_WHY).
        chain_end_ns = time.monotonic_ns()
        terminal_timings = {
            "chain_s": round(time.monotonic() - t_chain, 3),
            "steps": [t.wire() for t in list(timings)],
        }
        context, timeline_reasons = _terminal_timeline_context(cp, corr_id=corr_id)
        timeline_reasons.extend(str(reason) for reason in context.get("incomplete_reasons", []))
        step_rows = [
            timing.timeline_wire(job_id=str(chain.job_id), corr_id=str(corr_id or ""))
            for timing in list(timings)
        ]
        for row in step_rows:
            timeline_reasons.extend(str(reason) for reason in row["incomplete_reasons"])
        pod_clock_id = context.get("pod_clock_id")
        terminal_timeline = {
            "schema_version": 1,
            "pod": {
                "complete": bool(context.get("complete")) and not timeline_reasons,
                "incomplete_reasons": sorted(set(timeline_reasons)),
                "pod_clock_id": pod_clock_id,
                "attempt_id": context.get("attempt_id"),
                "chain_digest": _chain_digest(chain),
                "delivery": context.get("delivery"),
                "sync": list(context.get("clock_sync", [])),
                "spans": _timeline_spans(
                    pod_clock_id=pod_clock_id,
                    chain_start_ns=chain_start_ns,
                    chain_end_ns=chain_end_ns,
                    steps=step_rows,
                ),
            },
        }
        _event(job_id=chain.job_id, stage="ops", status="ok", phase="work_finished",
               outcome="ok", steps=sorted(produced), skipped=sorted(failed), timings=terminal_timings,
               timeline=terminal_timeline)
        cp.send_result({
            "job_id": chain.job_id,
            "stage": "ops",
            "status": "ok",
            "corr_id": corr_id,
            "timings": terminal_timings,
            "timeline": terminal_timeline,
            # additive, like chain_s: an older control plane drops the key with a 202. Without it the box
            # KNOWS a retain happened but not WHERE — and the engine refuses the cut rather than letting
            # five later readers 404 (the engine's own op-chains retained-worker check).
            **({"retained_on": held} if (held := terminal_retained_on(timings)) else {}),
            **({"session_id": session_id} if session_id is not None else {}),
        })
        return {sid: {p: ([str(x) for x in v] if isinstance(v, list) else str(v))
                      for p, v in outs.items()} for sid, outs in produced.items()}
    finally:
        drain.settle()
        shutil.rmtree(tmp, ignore_errors=True)
