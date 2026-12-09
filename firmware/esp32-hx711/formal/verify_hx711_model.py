#!/usr/bin/env python3
"""Enumerate finite timed executions of HX711SharedClock.tla (Python 3.10+).

Time is in 0.1 us ticks. See the audit for the fault model, coverage and proof
obligations. Each case fixes finite nondeterministic inputs at Init. Thereafter
Next is deterministic, including the ADC/IRQ/host ordering on a tie.
"""

from dataclasses import dataclass, field
from itertools import product
import argparse


T1, T2, T3_MIN, T3_MAX, T4 = 1, 1, 2, 500, 2
POWER_DOWN = 600
CONFIRM, EDGE_GAP, SAMPLE, HIGH, LOW, POST = 10, 2, 10, 13, 13, 10
REARM, DEFER_POLL, STALE, DEFER_LIMIT, WAIT_LIMIT = 200, 2000, 90000, 40000, 2500000
BURST_BUDGET, WINDOW_MAX, PERIOD_MARGIN = 660, 1200, 200
MODES = ("original", "patched", "improved")


@dataclass(frozen=True)
class Case:
    periods: tuple[int, ...]
    ages: tuple[int, ...]
    width: int = 1200
    unknown: frozenset[int] = frozenset()
    lost: frozenset[int] = frozenset()
    lag: int = 20
    irq: int = 0
    hold: bool = False
    stretch: int = 0
    goal: int = 3

    @property
    def horizon(self):
        return self.goal * (max(self.periods) + WAIT_LIMIT)


@dataclass
class State:
    case: Case
    mode: str
    trace: list[str] | None = None
    t: int = 0
    pc: str = "Arm"
    due: int = 0
    deadline: int = 0
    defer: int = -1
    armed: bool = False
    notify: bool = False
    pulse: int = 0
    rise: int = 0
    fall: int = -T4
    batches: int = 0
    flags: set[str] = field(default_factory=set)

    def __post_init__(self):
        self.last = [(-a if a >= 0 else -a - p) for p, a in zip(self.case.periods, self.case.ages)]
        self.phase_low = [0 <= a < p - self.case.width for p, a in zip(self.case.periods, self.case.ages)]
        self.available = self.phase_low.copy()
        # Stamp uses the actual tick and None for an unknown ready edge.
        self.stamp = [None if not low or i in self.case.unknown else t
                      for i, (low, t) in enumerate(zip(self.available, self.last))]
        self.seen = self.stamp.copy()
        self.bounds = [minimum_period(p) for p in self.case.periods]
        self.pending = [None] * len(self.last)
        self.generation = [0] * len(self.last)
        self.alive = [False] * len(self.last)
        self.expected = [0] * len(self.last)
        self.words = [0] * len(self.last)

    def log(self, message):
        if self.trace is not None:
            self.trace.append(f"{self.t / 10:10.1f} us  {message}")

    def mark(self, flag, detail):
        if flag not in self.flags:
            self.log(detail)
        self.flags.add(flag)

    def events(self):
        return [t + p - (self.case.width if low else 0)
                for t, p, low in zip(self.last, self.case.periods, self.phase_low)]

    def adc(self, edges):
        for i, when in enumerate(edges):
            if when != self.t:
                continue
            if self.phase_low[i]:
                self.phase_low[i] = self.available[i] = False
                self.log(f"CH{i + 1} refresh opens (DOUT high)")
                if 1 <= self.pulse < 25 and self.alive[i] and not self.case.hold:
                    self.alive[i] = False
                    self.mark("overwrite", f"CH{i + 1} invalidated during pulse {self.pulse}")
            else:
                self.phase_low[i] = self.available[i] = True
                self.last[i] = self.t
                self.generation[i] ^= 1
                if self.seen[i] is not None:
                    self.bounds[i] = max(minimum_period(self.case.periods[i]),
                                         self.t - self.seen[i] - PERIOD_MARGIN)
                self.seen[i] = self.t
                if self.armed and i not in self.case.lost and self.pending[i] is None:
                    self.pending[i] = self.t + self.case.irq
                    edge = "IRQ pending"
                else:
                    edge = "IRQ missed" if self.armed else "IRQ masked"
                self.log(f"CH{i + 1} DOUT falls ({edge})")
        if self.mode == "improved" and self.pc == "Sleep":
            self.due = min(self.due, self.t + self.case.irq)

    def isr(self):
        for i, when in enumerate(self.pending):
            if when == self.t:
                self.pending[i] = None
                if self.armed:
                    self.stamp[i] = self.t
                    if all(self.available):
                        self.notify = True
                        if self.pc == "Sleep":
                            self.due = min(self.due, self.t)
        if self.notify:
            self.log("NEGEDGE ISR sees all-low and gives notification")

    def safe(self, lead):
        first = self.t + lead
        finish = first + BURST_BUDGET
        return finish < self.deadline and all(
            t is not None and t + T1 <= first and finish < t + bound - WINDOW_MAX
            for t, bound in zip(self.seen, self.bounds)
        )

    def sleep(self):
        if self.notify and self.mode != "improved":
            self.pc, self.due, self.notify = "Wait", self.t, False
        else:
            self.pc, self.due = "Sleep", self.deadline

    def timeout(self):
        self.mark("wait-expired", "wait deadline expires; reread live levels")
        self.armed = False
        if self.mode != "improved" and all(self.available):
            self.pc, self.due = "Gate", self.t + self.case.lag
        else:
            self.pc = "Failed"

    def host(self):
        case = self.case
        if self.pc == "Arm":
            self.armed, self.notify, self.defer = True, False, -1
            self.deadline = self.t + WAIT_LIMIT
            self.pc, self.due = "Wait", self.t
        elif self.pc == "Wait":
            if all(self.available):
                stale = self.mode == "patched" and any(t is not None and self.t - t >= STALE for t in self.stamp)
                if stale:
                    if self.defer < 0:
                        self.defer = self.t
                        self.log("patched 9 ms age guard starts deferring")
                    if self.t - self.defer < DEFER_LIMIT:
                        self.due = self.t + DEFER_POLL
                        return
                    self.mark("fail-open", "patched 4 ms cap permits stale start")
                if self.mode != "improved" or self.safe(CONFIRM + case.lag + EDGE_GAP):
                    if self.mode == "patched" and any(t is None for t in self.stamp):
                        self.mark("unknown-admitted", "patched guard admits an unknown ready age")
                    self.armed = False
                    self.pc, self.due = "Confirm", self.t + CONFIRM
                    return
            if self.t >= self.deadline:
                self.timeout()
            else:
                self.sleep()
        elif self.pc == "Sleep":
            if self.t >= self.deadline:
                self.timeout()
            else:
                self.pc, self.due, self.notify = "Wait", self.t, False
        elif self.pc == "Confirm":
            if all(self.available):
                self.log("waitForReady returns all-low with GPIO ISR masked")
                self.pc, self.due = "Gate", self.t + case.lag
            else:
                self.armed = True
                self.pc, self.due = "Wait", self.t
        elif self.pc == "Gate":
            ready = all(self.available)
            if self.mode == "improved":
                ready = ready and self.safe(EDGE_GAP)
            if self.mode != "original" and not ready:
                self.mark("aborted", "pre-clock level/deadline guard aborts with zero pulses")
                if self.mode == "improved":
                    self.armed = True
                    self.pc, self.due = "Wait", self.t
                else:
                    self.pc, self.due = "Arm", self.t
            else:
                self.pc, self.due = "Rise", self.t + EDGE_GAP
        elif self.pc == "Rise":
            if self.t - self.fall < T4:
                self.mark("T4", "T4 low time too short")
            self.pulse += 1
            self.rise = self.t
            if self.pulse == 1:
                self.alive = self.available.copy()
                if not all(self.alive):
                    high = [str(i + 1) for i, ready in enumerate(self.alive) if not ready]
                    self.mark("pre-start", f"pulse 1 while DOUT high on CH{','.join(high)}")
                if any(ready and self.t - fall < T1 for ready, fall in zip(self.alive, self.last)):
                    self.mark("T1", "T1 ready-to-rise time too short")
                self.expected = [word(i, g) for i, g in enumerate(self.generation)]
                self.words = [0] * len(self.last)
                self.log("pulse 1 begins")
            if self.pulse == 25:
                self.available = [ready and not valid for ready, valid in zip(self.available, self.alive)]
                self.pc, self.due = "Fall", self.t + self.high_time()
            else:
                self.pc, self.due = "Sample", self.t + min(SAMPLE, self.high_time())
        elif self.pc == "Sample":
            if self.t - self.rise < T2:
                self.mark("T2", "DOUT sampled before T2 maximum")
            self.words = [2 * old + ((value >> (24 - self.pulse)) & 1 if valid else 1)
                          for old, value, valid in zip(self.words, self.expected, self.alive)]
            self.pc, self.due = "Fall", self.rise + self.high_time()
        elif self.pc == "Fall":
            high = self.t - self.rise
            if not T3_MIN <= high <= T3_MAX:
                self.mark("T3", f"T3 violated: high for {high / 10:.1f} us")
            if high > POWER_DOWN:
                self.mark("power-down", "unintended PD_SCK power-down threshold crossed; episode ends at recovery")
                self.pc = "Failed"
                return
            self.fall = self.t
            if self.pulse == 25:
                self.pc, self.due = "Finish", self.t + POST
            else:
                self.pc, self.due = "Rise", self.t + LOW
        elif self.pc == "Finish":
            self.pulse = 0
            if any(self.available):
                self.mark("protocol-error", "postcheck sees DOUT low; episode ends at recovery")
                self.pc = "Failed"
                return
            raw = " ".join(f"0x{value:06X}({value - (1 << 24) if value & (1 << 23) else value})"
                           for value in self.words)
            if not all(self.alive) or self.words != self.expected:
                self.mark("corrupt", f"postcheck accepts corrupt frame: {raw}")
            else:
                self.log(f"postcheck accepts valid frame: {raw}")
            self.batches += 1
            self.stamp = [None] * len(self.last)
            self.pc, self.due = ("Done" if self.batches == case.goal else "Arm"), self.t + REARM
        else:
            raise AssertionError(self.pc)

    def high_time(self):
        stretch = self.case.stretch if self.pulse == 1 and self.mode != "improved" else 0
        return HIGH + stretch


def minimum_period(period):
    # The simulated board knows its RATE strap. The actual period is only used
    # to select that class in the model. Bounds are sweep assumptions.
    return 113636 if period < 500000 else 909090


def word(channel, generation):
    if channel == 5:
        return 0xFFFFFF  # A genuine -1 must pass with intact provenance.
    return 0x800000 if generation else 0


def execute(case, mode, trace=None):
    state = State(case, mode, trace)
    steps = same_time_steps = 0
    while state.pc not in {"Done", "Failed"}:
        steps += 1
        same_time_steps += 1
        assert same_time_steps < 16, ("zero-time livelock", state.pc, state.t)
        edges = state.events()
        if state.t == case.horizon:
            state.mark("horizon", "global progress horizon reached")
            state.pc = "Failed"
        elif state.t in edges:
            state.adc(edges)
        elif state.t in state.pending:
            state.isr()
        elif state.t == state.due:
            state.host()
        else:
            target = min(state.due, case.horizon, *edges,
                         *(t for t in state.pending if t is not None))
            assert target > state.t, (state.pc, state.t, target)
            state.t = target
            same_time_steps = 0
    return state, steps


def witnesses():
    p, q = 113640, 137000
    return (
        ("original pre-burst all ones", "original",
         Case((p, q), (p - 1200 - 20, 10), goal=1), "corrupt"),
        ("patched guard catches pre-burst high", "patched",
         Case((p, q), (p - 1200 - 20, 10), unknown=frozenset({0}), goal=1), "aborted"),
        ("patched unknown age, refresh between guard and first rise", "patched",
         Case((p, q), (p - 1200 - 31, 10), unknown=frozenset({0}), goal=1), "corrupt"),
        ("patched unknown age, mid-burst refresh", "patched",
         Case((p, q), (p - 1200 - 250, 10), unknown=frozenset({0}), goal=1), "overwrite"),
        ("patched staggered refreshes exhaust shared defer budget", "patched",
         Case((131000, 134000, 137000), (91150, 92550, 10), goal=1), "overwrite"),
        ("patched 10 SPS guard delays a safe read", "patched",
         Case((925000, 1060000), (100000, 10), goal=1), "fail-open"),
        ("patched 10 SPS mid-burst refresh after defer cap", "patched",
         Case((925000, 1060000), (883550, 10), goal=1), "corrupt"),
        ("patched lost wake despite all DOUT low", "patched",
         Case((925000, 1060000), (100, -1000), lost=frozenset({0, 1}), goal=1), "wait-expired"),
        ("original T1 violation at tied ready and rise", "original",
         Case((p, q), (p - 112, 10), width=50, lag=100, goal=1), "T1"),
        ("patched overlong normal high pulse", "patched",
         Case((p, q), (100, 10), stretch=600, goal=1), "power-down"),
    )


def near_equal_cases():
    # Six almost equal, slow-end periods with evenly staggered phase. Using
    # only the full rate-bin lower bound can cover an entire group cycle.
    for p in (138889, 1111111):
        periods = tuple(p - 3 * i for i in range(6))
        ages = tuple(p * i // 6 for i in range(6))
        yield Case(periods, ages, unknown=frozenset(range(6)), lost=frozenset(range(6)), irq=80)


def smoke_cases():
    examples = witnesses()
    return (*(examples[i][2] for i in (0, 3, 4, 6, 7)), next(near_equal_cases()),
            Case((113636, 138889, 909090, 1111111, 125000, 1060000),
                 (112405, 20, -10000, 90000, 124000, 10), unknown=frozenset({0, 2}),
                 lost=frozenset({1, 5}), lag=100, irq=80, hold=True, stretch=600, goal=2))


def sweep():
    """Cartesian phase/rate/fault sweep plus all targeted witnesses and six-chip grids."""
    for _, _, case, _ in witnesses():
        yield case
    yield from near_equal_cases()
    rates = ((113636, 125000), (125000, 138889), (909090, 1000000),
             (1000000, 1111111), (113636, 1111111), (138889, 909090))
    for periods, width, unknown, lost, lag, irq, hold in product(
            rates, (50, 1200), (frozenset(), frozenset({0})),
            (frozenset(), frozenset({1})), (20, 100), (0, 80), (False, True)):
        p, q = periods
        for a, b in product((10, 89999, 90000, p - width - 250, p - width - 31),
                            (10, q - width - 31, -1000)):
            yield Case(periods, (a, b), width, unknown, lost, lag, irq, hold, goal=2)
    for periods, width, shift, hold in product(
            ((113636, 116279, 120000, 125000, 132000, 138889),
             (909090, 930232, 960000, 1000000, 1056000, 1111111),
             (113636, 116279, 125000, 909090, 1000000, 1111111)),
            (50, 1200), (0, 31, 250, 40000), (False, True)):
        for pattern in range(64):
            ages = tuple(p - width - shift - i * 29 - 1 if pattern & (1 << i) else i * 3
                         for i, p in enumerate(periods))
            unknown = frozenset(i for i in range(6) if pattern & (1 << i))
            yield Case(periods, ages, width, unknown, frozenset({5}), irq=80, hold=hold, goal=3)


def print_witness(name, mode, case, required):
    trace = []
    result, _ = execute(case, mode, trace)
    assert required in result.flags, (name, result.flags)
    def channels(indices):
        return tuple(i + 1 for i in sorted(indices))
    print(f"\n{name} [{mode}]")
    print(f"  ticks: periods={case.periods}, ages={case.ages}, width={case.width}, lag={case.lag}; "
          f"unknown={channels(case.unknown)}, lost={channels(case.lost)}, stretch={case.stretch}")
    print("\n".join(trace))
    print(f"  terminal={result.pc}, frames={result.batches}, flags={','.join(sorted(result.flags))}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--witnesses-only", action="store_true", help="print the targeted transition traces only")
    parser.add_argument("--smoke", action="store_true", help="cross-check the default TLC configuration's state count")
    args = parser.parse_args()
    if args.smoke:
        cases = smoke_cases()
        runs = [execute(case, "improved") for case in cases]
        for state, _ in runs:
            assert state.pc == "Done" and not state.flags
        assert any(state.words[5] == 0xFFFFFF for state, _ in runs if len(state.words) == 6)
        distinct = sum(steps + 1 for _, steps in runs)
        print(f"SmokeCases: {distinct + len(runs)} states generated, {distinct} distinct states, "
              f"maximum depth {max(steps + 1 for _, steps in runs)} (including terminal states).")
        return
    for witness in witnesses():
        print_witness(*witness)
    if args.witnesses_only:
        return
    cases = tuple(dict.fromkeys(sweep()))
    keys = ("corrupt", "overwrite", "pre-start", "wait-expired", "fail-open", "unknown-admitted",
            "aborted", "protocol-error", "T1", "T2", "T3", "T4", "power-down", "horizon")
    print(f"\nExhaustive finite sweep: {len(cases)} cases per mode; bins count cases, not events.", flush=True)
    for mode in MODES:
        counts = dict.fromkeys(keys, 0)
        failures = steps = frames = 0
        for case in cases:
            result, count = execute(case, mode)
            steps += count
            frames += result.batches
            failures += result.pc != "Done"
            for flag in result.flags:
                counts[flag] += 1
        print(f"{mode}: transitions={steps}, accepted={frames}, goal-not-reached={failures}, "
              f"strict-deadlocks=0; " + ", ".join(f"{key}={value}" for key, value in counts.items()), flush=True)
        if mode == "improved":
            assert failures == 0 and not any(counts.values()), (failures, counts)
    print("PASS: improved reaches its frame goal in every case with no violations or wait expiries.")


if __name__ == "__main__":
    main()
