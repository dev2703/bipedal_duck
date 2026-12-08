"""Pure-logic Pico 2 controller: antenna PWM, foot-switch debounce, heartbeat watchdog.

Runs unchanged on RP2350 MicroPython and CPython. Keep it free of ``typing``,
``dataclasses``, ``numpy`` and ``machine``; every time-dependent method takes a
monotonic millisecond counter (``now_ms``) so host tests can drive it directly.

Safety contract (ADR-0001 D2): the hardware E-stop cuts the 2S servo/antenna rail
directly. This controller has NO E-stop output and NO servo-bus control; the
``estop_sense`` input is read-only telemetry.
"""

PWM_FREQ_HZ = 50
PWM_MIN_US = 1000
PWM_MAX_US = 2000
PWM_NEUTRAL_US = 1500

DEBOUNCE_SAMPLES = 4
DEBOUNCE_PERIOD_MS = 5

HEARTBEAT_TIMEOUT_MS = 200
REARM_HEARTBEATS = 3

# MicroPython rp2 ``time.ticks_ms()`` wraps at 2**30. A modular difference with this
# period is also correct for any plain monotonic counter whose gaps stay < period / 2.
TICKS_PERIOD = 1 << 30

FAULT_NONE = ""
FAULT_HB_TIMEOUT = "hb_timeout"


def ticks_diff(a, b, period=TICKS_PERIOD):
    """Return signed ``a - b`` in ms, safe across counter wraparound."""
    half = period // 2
    d = (a - b) % period
    if d >= half:
        d -= period
    return d


def clamp_us(value, lo=PWM_MIN_US, hi=PWM_MAX_US):
    """Clamp a requested pulse width (microseconds) into the servo-safe range."""
    value = int(value)
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


class Debouncer:
    """Active-low input debouncer: 4 consecutive agreeing samples >= 5 ms apart.

    Raw level 1 = released (external pull-up), 0 = asserted. ``active`` is True when the
    debounced level is asserted. Samples arriving sooner than ``period_ms`` after the last
    accepted one are ignored.
    """

    def __init__(self, samples=DEBOUNCE_SAMPLES, period_ms=DEBOUNCE_PERIOD_MS):
        self.samples = samples
        self.period_ms = period_ms
        self.level = 1
        self._cand = 1
        self._count = 0
        self._last_ms = None

    @property
    def active(self):
        return self.level == 0

    def sample(self, now_ms, raw):
        """Feed one raw reading; return the debounced raw level (1 released / 0 asserted)."""
        if self._last_ms is not None and ticks_diff(now_ms, self._last_ms) < self.period_ms:
            return self.level
        self._last_ms = now_ms
        raw = 1 if raw else 0
        if raw == self.level:
            self._cand = raw
            self._count = 0
        else:
            if raw == self._cand:
                self._count += 1
            else:
                self._cand = raw
                self._count = 1
            if self._count >= self.samples:
                self.level = raw
                self._count = 0
        return self.level


class PicoController:
    """Heartbeat-guarded antenna/foot-switch state machine.

    At construction the watchdog baseline is ``now_ms`` (host has ``HEARTBEAT_TIMEOUT_MS``
    to start talking). After a timeout the controller latches ``fault``, forces both antennas
    to neutral and lights ``fault_led``; it clears only after ``REARM_HEARTBEATS``
    consecutive heartbeats, each within the timeout of the previous one. Antenna commands
    must be re-sent after re-arm (pending requests are dropped on fault).
    """

    def __init__(self, now_ms=0):
        self.last_hb_ms = now_ms
        self.fault = False
        self.fault_reason = FAULT_NONE
        self._rearm_count = 0
        self._req_left = PWM_NEUTRAL_US
        self._req_right = PWM_NEUTRAL_US
        self._left_foot = Debouncer()
        self._right_foot = Debouncer()
        self._estop = Debouncer()

    # -- outputs ---------------------------------------------------------------------
    @property
    def left_us(self):
        return PWM_NEUTRAL_US if self.fault else self._req_left

    @property
    def right_us(self):
        return PWM_NEUTRAL_US if self.fault else self._req_right

    @property
    def antenna_us(self):
        return (self.left_us, self.right_us)

    @property
    def fault_led(self):
        return self.fault

    # -- debounced inputs (read-only) -------------------------------------------------
    @property
    def left_foot(self):
        return self._left_foot.active

    @property
    def right_foot(self):
        return self._right_foot.active

    @property
    def estop_active(self):
        """Debounced E-stop contact sense. Telemetry only; the controller never drives it."""
        return self._estop.active

    # -- commands / events -----------------------------------------------------------
    def command_antennas(self, left_us, right_us):
        """Request antenna pulse widths; clamped to [1000, 2000] us. Ignored in fault."""
        left = clamp_us(left_us)
        right = clamp_us(right_us)
        if not self.fault:
            self._req_left = left
            self._req_right = right

    def sample_inputs(self, now_ms, left_raw, right_raw, estop_raw):
        """Feed raw pin levels (1 = released, 0 = asserted) for the three inputs."""
        self._left_foot.sample(now_ms, left_raw)
        self._right_foot.sample(now_ms, right_raw)
        self._estop.sample(now_ms, estop_raw)

    def update(self, now_ms):
        """Evaluate the heartbeat watchdog; call every loop iteration."""
        silence = ticks_diff(now_ms, self.last_hb_ms)
        if silence > HEARTBEAT_TIMEOUT_MS:
            if not self.fault:
                self.fault = True
                self.fault_reason = FAULT_HB_TIMEOUT
                self._req_left = PWM_NEUTRAL_US
                self._req_right = PWM_NEUTRAL_US
            self._rearm_count = 0
        return self.fault

    def on_heartbeat(self, now_ms):
        """Register a host heartbeat; returns True while still faulted."""
        self.update(now_ms)  # latch a late-arriving beat as a timeout first
        self.last_hb_ms = now_ms
        if not self.fault:
            return False
        self._rearm_count += 1
        if self._rearm_count >= REARM_HEARTBEATS:
            self.fault = False
            self.fault_reason = FAULT_NONE
            self._rearm_count = 0
        return self.fault
