"""FlagBus: routes intra-core flags and inter-core cross_flags (mode=2 only).

Intra-core flag key: (aicore_id, core_type, core_idx, set_unit, wait_unit, eid)
    Set and wait happen between two units in the same core.
    One set → one wait, asyncio.Event signals completion.

Cross-flag mode=2 key: (eid, aicore_id, set_core_type, set_core_idx)
    Same-AICore CubeCore↔VectorCore sync. C→V broadcasts; V→C collects.
"""
import asyncio


class FlagBusError(Exception):
    pass


class UnsupportedModeError(FlagBusError):
    """Raised when agent uses cross_flag mode=0 or 1 (not yet supported)."""


def _is_cube(u: str) -> bool:
    return u == "CUBE" or u.startswith("CUBE.")


def _is_vec(u: str) -> bool:
    return u.startswith("VEC")  # VEC, VEC0, VEC1


def _is_complementary(set_unit: str, wait_unit: str) -> bool:
    """mode=2: CUBE↔VEC*. Either side can be the set or wait."""
    if _is_cube(set_unit) and _is_vec(wait_unit):
        return True
    if _is_vec(set_unit) and _is_cube(wait_unit):
        return True
    return False


def _unit_label(core_type: str, core_idx: int, unit: str) -> str:
    if core_type == "VEC":
        return f"VEC{core_idx}.{unit}"
    return f"CUBE.{unit}"


class FlagBus:
    """Routes intra-core flags and inter-core cross_flags.

    Intra flag key: (core_id, core_type, core_idx, set_unit, wait_unit, eid)
    — WITHOUT iter_ctx.
    iter_ctx is recorded in trace but NOT part of the matching key, because
    hardware flags are per-(src,dst,eid) state machines that span iters
    (outer-set/inner-wait, cross-iter prefetch, ping-pong overwrite).

    A set followed by wait consumes the flag (Event cleared). A second set
    before the first is consumed = overwrite (R16 catches from trace).

    Cross-flag mode=2 multi-VectorCore semantics:
      - C→V (CUBE set): broadcast to all VectorCores. Each VEC's wait consumes
        independently. The CUBE set event is NOT cleared by VEC waits
        (it persists; CUBE re-sets on next call after its own clear).
      - V→C (VEC set): each VEC sets its own event. CUBE wait collects
        all VectorCore sets before resuming, then clears all.
    """
    def __init__(self, vector_core_count: int = 2):
        # (aicore_id, core_type, core_idx, set_unit, wait_unit, eid) -> Event
        self.intra: dict = {}
        # (eid, aicore_id, set_core_type, set_core_idx) -> Event (mode=2)
        self.cross_mode2: dict = {}
        self.dangling_waits: list = []
        self._on_event = None
        self.vector_core_count = vector_core_count

    def set_trace_callback(self, cb):
        self._on_event = cb

    async def set_flag(self, core_id, core_type, core_idx,
                       set_unit, wait_unit, eid, iter_ctx, line):
        key = (core_id, core_type, core_idx, set_unit, wait_unit, eid)
        ev = self.intra.get(key)
        if ev is None:
            ev = asyncio.Event()
            self.intra[key] = ev
        # If already set (pending), this is overwrite — R16 will flag it.
        # For correctness we just set again (idempotent on asyncio.Event).
        ev.set()
        if self._on_event:
            self._on_event(core_id, _unit_label(core_type, core_idx, set_unit),
                           iter_ctx, "set_flag",
                           (set_unit, wait_unit, eid), line)
        # Yield so a waiting consumer gets a chance to be scheduled before
        # the producer issues another set on the same flag. Without this,
        # back-to-back sets on the same (src,dst,eid) collapse (the second
        # set is idempotent on an already-set Event, then the first wait
        # clears it, and the second wait blocks forever).
        await asyncio.sleep(0)

    async def wait_flag(self, core_id, core_type, core_idx,
                        set_unit, wait_unit, eid, iter_ctx, line):
        key = (core_id, core_type, core_idx, set_unit, wait_unit, eid)
        ev = self.intra.get(key)
        if ev is None:
            self.dangling_waits.append({
                "core_id": core_id, "core_type": core_type, "core_idx": core_idx,
                "wait_unit": wait_unit,
                "set_unit": set_unit, "eid": eid,
                "iter_ctx": iter_ctx, "line": line,
            })
            ev = asyncio.Event()
            self.intra[key] = ev
        await ev.wait()
        ev.clear()
        if self._on_event:
            self._on_event(core_id, _unit_label(core_type, core_idx, wait_unit),
                           iter_ctx, "wait_flag",
                           (set_unit, wait_unit, eid), line)

    async def set_cross_flag(self, core_id, core_type, core_idx,
                             eid, iter_ctx, mode, line):
        """mode=2 cross_flag set.

        Semantics (1 CubeCore + N VectorCores per AICore):
        - C→V (set_unit=CUBE): one set, hardware broadcasts to all VectorCores.
          Each VEC's wait_cross_flag consumes its own copy.
        - V→C (set_unit=VECx): one VEC sets. CUBE's wait must collect from
          ALL VectorCores before resuming.
        """
        if mode != 2:
            raise UnsupportedModeError(
                f"cross_flag mode={mode} not yet supported (use mode=2). "
                f"set_cross_flag at L{line}")

        if core_type == "CUBE":
            # C→V broadcast: set the canonical event; each VEC wait will consume
            key = (eid, core_id, "CUBE", 0)
            ev = self.cross_mode2.get(key)
            if ev is None:
                ev = asyncio.Event()
                self.cross_mode2[key] = ev
            ev.set()
            # Also wake any pending VEC waits (created when wait arrived before set)
            pending_key = (eid, core_id, "(pending-c2v)")
            pending_ev = self.cross_mode2.get(pending_key)
            if pending_ev is not None and not pending_ev.is_set():
                pending_ev.set()
        else:
            # V→C: each VEC sets its own event. CUBE wait collects all.
            key = (eid, core_id, "VEC", core_idx)
            ev = self.cross_mode2.get(key)
            if ev is None:
                ev = asyncio.Event()
                self.cross_mode2[key] = ev
            ev.set()
            # Wake any pending CUBE wait so it can re-scan for collected VEC sets
            pending_key = (eid, core_id, "(pending-v2c)")
            pending_ev = self.cross_mode2.get(pending_key)
            if pending_ev is not None and not pending_ev.is_set():
                pending_ev.set()

        if self._on_event:
            unit = "CUBE" if core_type == "CUBE" else "VEC"
            self._on_event(core_id, _unit_label(core_type, core_idx, unit),
                           iter_ctx, "set_cross_flag",
                           (None, eid, mode), line)
        await asyncio.sleep(0)

    async def wait_cross_flag(self, core_id, core_type, core_idx,
                              eid, iter_ctx, line):
        """mode=2 cross_flag wait.

        C→V (wait_unit=VECx): wait for CUBE's set. Each VEC consumes independently.
        V→C (wait_unit=CUBE): wait for ALL VECs to set, then clear all.
        """
        if core_type == "VEC":
            # C→V: look for CUBE's set event
            key = (eid, core_id, "CUBE", 0)
            ev = self.cross_mode2.get(key)
            if ev is not None:
                await ev.wait()
                # Note: do NOT clear — broadcast semantics, other VECs may also need it.
                # The set event persists; subsequent VEC waits also see it.
                # (Hardware: CUBE's set stays pending until all VECs have waited.
                # For simulation we just don't clear here; CUBE re-sets on next call.)
                if self._on_event:
                    self._on_event(core_id, _unit_label(core_type, core_idx, "VEC"),
                                   iter_ctx, "wait_cross_flag",
                                   ("CUBE", eid, 2), line)
                return
            # No matching set yet — register pending
            self.dangling_waits.append({
                "core_id": core_id, "core_type": core_type, "core_idx": core_idx,
                "wait_unit": "VEC",
                "set_unit": "(pending-c2v)", "eid": eid,
                "iter_ctx": iter_ctx, "line": line, "cross": True,
            })
            pending_key = (eid, core_id, "(pending-c2v)")
            pending_ev = self.cross_mode2.get(pending_key)
            if pending_ev is None:
                pending_ev = asyncio.Event()
                self.cross_mode2[pending_key] = pending_ev
            await pending_ev.wait()
            pending_ev.clear()
            # Now find the actual CUBE set event
            ev = self.cross_mode2.get(key)
            if ev is not None and ev.is_set():
                if self._on_event:
                    self._on_event(core_id, _unit_label(core_type, core_idx, "VEC"),
                                   iter_ctx, "wait_cross_flag",
                                   ("CUBE", eid, 2), line)
                return
        else:
            # V→C: CUBE waits for ALL VectorCores to set.
            while True:
                vec_sets = []
                for idx in range(self.vector_core_count):
                    key = (eid, core_id, "VEC", idx)
                    ev = self.cross_mode2.get(key)
                    if ev is not None:
                        vec_sets.append((key, ev))
                if len(vec_sets) < self.vector_core_count:
                    # Not all VECs have set yet — register pending and block
                    self.dangling_waits.append({
                        "core_id": core_id, "core_type": core_type, "core_idx": core_idx,
                        "wait_unit": "CUBE",
                        "set_unit": "(pending-v2c)", "eid": eid,
                        "iter_ctx": iter_ctx, "line": line, "cross": True,
                    })
                    pending_key = (eid, core_id, "(pending-v2c)")
                    pending_ev = self.cross_mode2.get(pending_key)
                    if pending_ev is None:
                        pending_ev = asyncio.Event()
                        self.cross_mode2[pending_key] = pending_ev
                    await pending_ev.wait()
                    pending_ev.clear()
                    continue  # re-scan
                # Have all N_vec VEC sets — wait for all to be set
                not_set = [ev for _, ev in vec_sets if not ev.is_set()]
                if not_set:
                    await not_set[0].wait()
                    continue  # re-scan
                # All set — clear all and record
                for key, ev in vec_sets:
                    ev.clear()
                set_units = [f"VEC{k[3]}" for k, _ in vec_sets]
                if self._on_event:
                    self._on_event(core_id, _unit_label(core_type, core_idx, "CUBE"),
                                   iter_ctx, "wait_cross_flag",
                                   (set_units, eid, 2), line)
                return
