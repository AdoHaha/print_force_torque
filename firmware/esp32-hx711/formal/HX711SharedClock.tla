-------------------------- MODULE HX711SharedClock ---------------------------
EXTENDS Integers, FiniteSets, Sequences

CONSTANT Scenarios, Mode
VARIABLES c, s
vars == <<c, s>>

(* One tick = 0.1 us. A scenario fixes periods, initial phases, interrupt loss,
   scheduler latency and the hypothesis about freezing the serial shifter.
   Negative initial ages encode the time to the first fall. Unknown initial
   edges represent DOUT already low when software arms. The oscillator phase
   advances independently of shared PD_SCK in every scenario. *)
NA == -999999999
ConfirmGap == 10
EdgeGap == 2
SampleAt == 10
HighWidth == 13
LowWidth == 13
PostGap == 10
RearmGap == 200
DeferPoll == 2000
StaleAge == 90000
DeferLimit == 40000
WaitLimit == 2500000
BurstBudget == 660
MaxWindow == 1200
PeriodMargin == 200
T1Min == 1
T2Max == 1
T3Min == 2
T3Max == 500
T4Min == 2
PowerDown == 600

Min(S) == CHOOSE x \in S : \A y \in S : x <= y
Max(S) == CHOOSE x \in S : \A y \in S : x >= y
SeqSet(seq) == {seq[i] : i \in DOMAIN seq}
Scenario(p, a, w, u, lost, lag, irq, hold, stretch, goal) ==
    [period |-> p, age |-> a, width |-> w, unknown |-> u, lost |-> lost,
     lag |-> lag, irq |-> irq, hold |-> hold, stretch |-> stretch, goal |-> goal]

PreBurst == Scenario(<<113640, 137000>>, <<112420, 10>>, 1200, {}, {}, 20, 0, FALSE, 0, 1)
UnknownMid == Scenario(<<113640, 137000>>, <<112190, 10>>, 1200, {1}, {}, 20, 0, FALSE, 0, 1)
Staggered == Scenario(<<131000, 134000, 137000>>, <<91150, 92550, 10>>, 1200, {}, {}, 20, 0, FALSE, 0, 1)
Slow == Scenario(<<925000, 1060000>>, <<883550, 10>>, 1200, {}, {}, 20, 0, FALSE, 0, 1)
LostWake == Scenario(<<925000, 1060000>>, <<100, -1000>>, 1200, {}, {1, 2}, 20, 0, FALSE, 0, 1)
NearEqual == Scenario(<<138889, 138886, 138883, 138880, 138877, 138874>>,
    <<0, 23148, 46296, 69444, 92592, 115740>>, 1200, 1..6, 1..6, 20, 80, FALSE, 0, 3)
SmokeCases == {PreBurst, UnknownMid, Staggered, Slow, LostWake, NearEqual,
    Scenario(<<113636, 138889, 909090, 1111111, 125000, 1060000>>,
             <<112405, 20, -10000, 90000, 124000, 10>>, 1200, {1, 3}, {2, 6}, 100, 80, TRUE, 600, 2)}
OriginalCase == {PreBurst}
PatchedCase == {Staggered}

CH == 1..Len(c.period)
Group(f) == \A i \in CH : f[i]
MinPeriod(i) == IF c.period[i] < 500000 THEN 113636 ELSE 909090
Horizon == c.goal * (Max(SeqSet(c.period)) + WaitLimit)
Done == s.pc \in {"Done", "Failed"}
Word(i, g) == IF i = 6 THEN 16777215 ELSE IF g = 0 THEN 0 ELSE 8388608
AllLow == Group(s.available)
AtHost == s.now = s.due

Init ==
    /\ Mode \in {"original", "patched", "improved"}
    /\ c \in Scenarios
    /\ LET low == [i \in CH |-> 0 <= c.age[i] /\ c.age[i] < c.period[i] - c.width]
           last == [i \in CH |-> IF c.age[i] >= 0 THEN -c.age[i] ELSE -c.age[i] - c.period[i]]
           known == [i \in CH |-> IF low[i] /\ i \notin c.unknown THEN last[i] ELSE NA]
       IN s = [now |-> 0, pc |-> "Arm", due |-> 0, deadline |-> 0, defer |-> -1,
               armed |-> FALSE, notify |-> FALSE, pulse |-> 0, rise |-> 0, fall |-> -T4Min,
               batches |-> 0, flags |-> {}, last |-> last, phaseLow |-> low, available |-> low,
               stamp |-> known, seen |-> known, bounds |-> [i \in CH |-> MinPeriod(i)],
               pending |-> [i \in CH |-> NA],
               generation |-> [i \in CH |-> 0], alive |-> [i \in CH |-> FALSE],
               expected |-> [i \in CH |-> 0], words |-> [i \in CH |-> 0]]

Edges == [i \in CH |-> s.last[i] + c.period[i] - (IF s.phaseLow[i] THEN c.width ELSE 0)]
AtAdc == {i \in CH : Edges[i] = s.now}
AtIrq == {i \in CH : s.pending[i] = s.now}
Opening == {i \in AtAdc : s.phaseLow[i]}
Falling == AtAdc \ Opening

(* Opening a refresh invalidates unread data. Under the overwrite hypothesis
   it can also poison an active transfer (silicon behavior to measure). A
   poisoned shifter presents ones to the reader for the rest of the burst.
   The hold hypothesis keeps a correctly started shifter intact. The optional
   observer of both edges runs independently of the GPIO notification path. *)
AdcEdges ==
    LET mid == 1 <= s.pulse /\ s.pulse < 25 /\ ~c.hold
        damaged == mid /\ (\E i \in Opening : s.alive[i])
    IN [s EXCEPT
        !.phaseLow = [i \in CH |-> IF i \in AtAdc THEN ~s.phaseLow[i] ELSE s.phaseLow[i]],
        !.available = [i \in CH |-> IF i \in AtAdc THEN i \in Falling ELSE s.available[i]],
        !.last = [i \in CH |-> IF i \in Falling THEN s.now ELSE s.last[i]],
        !.generation = [i \in CH |-> IF i \in Falling THEN 1 - s.generation[i] ELSE s.generation[i]],
        !.seen = [i \in CH |-> IF i \in Falling THEN s.now ELSE s.seen[i]],
        !.bounds = [i \in CH |-> IF i \in Falling /\ s.seen[i] # NA
            THEN Max({MinPeriod(i), s.now - s.seen[i] - PeriodMargin}) ELSE s.bounds[i]],
        !.pending = [i \in CH |-> IF i \in Falling /\ s.armed /\ i \notin c.lost /\ s.pending[i] = NA
                                      THEN s.now + c.irq ELSE s.pending[i]],
        !.alive = [i \in CH |-> IF mid /\ i \in Opening THEN FALSE ELSE s.alive[i]],
        !.flags = IF damaged THEN @ \cup {"overwrite"} ELSE @,
        !.due = IF Mode = "improved" /\ s.pc = "Sleep" THEN Min({@, s.now + c.irq}) ELSE @]

ReadyISR ==
    LET wake == s.armed /\ AllLow
    IN [s EXCEPT !.pending = [i \in CH |-> IF i \in AtIrq THEN NA ELSE s.pending[i]],
                 !.stamp = [i \in CH |-> IF i \in AtIrq /\ s.armed THEN s.now ELSE s.stamp[i]],
                 !.notify = @ \/ wake,
                 !.due = IF wake /\ s.pc = "Sleep" THEN Min({@, s.now}) ELSE @]

(* Timestamps in stamp represent ISR service time. seen is the improved
   observer's exact physical edge time in this abstraction. The footprint
   includes the gap from the check to pulse one and the entire 25-pulse burst. *)
Safe(lead) ==
    LET first == s.now + lead
        finish == first + BurstBudget
    IN /\ finish < s.deadline
       /\ \A i \in CH :
           /\ s.seen[i] # NA /\ s.seen[i] + T1Min <= first
           /\ finish < s.seen[i] + s.bounds[i] - MaxWindow
Stale == Mode = "patched" /\ (\E i \in CH : s.stamp[i] # NA /\ s.now - s.stamp[i] >= StaleAge)
StartDefer == IF s.defer < 0 THEN s.now ELSE s.defer
Arm == [s EXCEPT !.armed = TRUE, !.notify = FALSE, !.defer = -1,
                  !.deadline = s.now + WaitLimit, !.pc = "Wait", !.due = s.now]
Expire ==
    LET q == [s EXCEPT !.armed = FALSE, !.flags = @ \cup {"wait-expired"}]
    IN IF Mode # "improved" /\ AllLow THEN [q EXCEPT !.pc = "Gate", !.due = s.now + c.lag]
       ELSE [q EXCEPT !.pc = "Failed"]
Sleep == IF s.notify /\ Mode # "improved"
         THEN [s EXCEPT !.pc = "Wait", !.due = s.now, !.notify = FALSE]
         ELSE [s EXCEPT !.pc = "Sleep", !.due = s.deadline]
WaitForReady ==
    IF AllLow /\ Stale /\ s.now - StartDefer < DeferLimit
    THEN [s EXCEPT !.defer = StartDefer, !.due = s.now + DeferPoll]
    ELSE IF AllLow /\ (Mode # "improved" \/ Safe(ConfirmGap + c.lag + EdgeGap))
    THEN [s EXCEPT !.armed = FALSE, !.pc = "Confirm", !.due = s.now + ConfirmGap,
                   !.defer = IF Stale THEN StartDefer ELSE @,
                   !.flags = @ \cup (IF Stale THEN {"fail-open"} ELSE {})
                       \cup (IF Mode = "patched" /\ NA \in SeqSet(s.stamp) THEN {"unknown-admitted"} ELSE {})]
    ELSE IF s.now >= s.deadline THEN Expire ELSE Sleep
Confirm == IF AllLow THEN [s EXCEPT !.pc = "Gate", !.due = s.now + c.lag]
           ELSE [s EXCEPT !.pc = "Wait", !.due = s.now, !.armed = TRUE]
Gate == IF Mode = "original" \/ (AllLow /\ (Mode # "improved" \/ Safe(EdgeGap)))
        THEN [s EXCEPT !.pc = "Rise", !.due = s.now + EdgeGap]
        ELSE [s EXCEPT !.pc = IF Mode = "improved" THEN "Wait" ELSE "Arm",
                       !.armed = Mode = "improved", !.due = s.now, !.flags = @ \cup {"aborted"}]

(* Rising edge shifts one data bit. Pulse 25 consumes an intact word and
   selects A/128. As in the firmware, the terminal DOUT test alone can accept
   a poisoned read. Reference words plus shifter provenance make -1 a valid
   payload in principle, independent of corruption detection. *)
HighTime(p) == HighWidth + (IF p = 1 /\ Mode # "improved" THEN c.stretch ELSE 0)
ClockRise ==
    LET p == s.pulse + 1
        f == s.flags \cup (IF s.now - s.fall < T4Min THEN {"T4"} ELSE {})
        startBad == p = 1 /\ ~AllLow
        early == p = 1 /\ (\E i \in CH : s.available[i] /\ s.now - s.last[i] < T1Min)
        q == [s EXCEPT !.pulse = p, !.rise = s.now,
              !.flags = f \cup (IF startBad THEN {"pre-start"} ELSE {}) \cup (IF early THEN {"T1"} ELSE {})]
    IN CASE p = 1 -> [q EXCEPT !.alive = s.available, !.expected = [i \in CH |-> Word(i, s.generation[i])],
                               !.words = [i \in CH |-> 0], !.pc = "Sample", !.due = s.now + Min({SampleAt, HighTime(p)})]
         [] p = 25 -> [q EXCEPT !.available = [i \in CH |-> s.available[i] /\ ~s.alive[i]],
                                !.pc = "Fall", !.due = s.now + HighTime(p)]
         [] OTHER -> [q EXCEPT !.pc = "Sample", !.due = s.now + Min({SampleAt, HighTime(p)})]
ClockSample ==
    [s EXCEPT !.words = [i \in CH |-> 2 * s.words[i] +
                    (IF s.alive[i] THEN (s.expected[i] \div (2^(24 - s.pulse))) % 2 ELSE 1)],
              !.flags = IF s.now - s.rise < T2Max THEN @ \cup {"T2"} ELSE @,
              !.pc = "Fall", !.due = s.rise + HighTime(s.pulse)]
ClockFall ==
    LET h == s.now - s.rise
        f == s.flags \cup (IF h < T3Min \/ h > T3Max THEN {"T3"} ELSE {})
    IN IF h > PowerDown THEN [s EXCEPT !.pc = "Failed", !.flags = f \cup {"power-down"}]
       ELSE [s EXCEPT !.fall = s.now, !.flags = f,
                       !.pc = IF s.pulse = 25 THEN "Finish" ELSE "Rise",
                       !.due = s.now + (IF s.pulse = 25 THEN PostGap ELSE LowWidth)]
Finish == IF \E i \in CH : s.available[i]
    THEN [s EXCEPT !.pulse = 0, !.pc = "Failed", !.flags = @ \cup {"protocol-error"}]
    ELSE [s EXCEPT !.pulse = 0, !.batches = @ + 1, !.stamp = [i \in CH |-> NA],
                   !.flags = IF ~Group(s.alive) \/ s.words # s.expected THEN @ \cup {"corrupt"} ELSE @,
                   !.pc = IF s.batches + 1 = c.goal THEN "Done" ELSE "Arm", !.due = s.now + RearmGap]
Host == CASE s.pc = "Arm" -> Arm
    [] s.pc = "Wait" -> WaitForReady
    [] s.pc = "Sleep" -> IF s.now >= s.deadline THEN Expire
                        ELSE [s EXCEPT !.pc = "Wait", !.due = s.now, !.notify = FALSE]
    [] s.pc = "Confirm" -> Confirm
    [] s.pc = "Gate" -> Gate
    [] s.pc = "Rise" -> ClockRise
    [] s.pc = "Sample" -> ClockSample
    [] s.pc = "Fall" -> ClockFall
    [] s.pc = "Finish" -> Finish

(* Event-time quotient: jump over inert ticks. Ties process all physical
   edges, then due ISR(s), then the host. A terminal step is intentional. *)
NextTime == Min({s.due, Horizon} \cup SeqSet(Edges) \cup (SeqSet(s.pending) \ {NA}))
Next == /\ UNCHANGED c
        /\ s' = CASE Done -> s
               [] s.now = Horizon -> [s EXCEPT !.pc = "Failed", !.flags = @ \cup {"horizon"}]
               [] OTHER -> IF AtAdc # {} THEN AdcEdges
                           ELSE IF AtIrq # {} THEN ReadyISR
                           ELSE IF AtHost THEN Host
                           ELSE [s EXCEPT !.now = NextTime]
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

TypeOK == /\ Len(c.period) >= 2 /\ DOMAIN c.age = CH /\ c.goal \in Nat
          /\ c.width \in 1..MaxWindow /\ c.irq \in Nat /\ c.stretch \in Nat /\ c.lag \in Nat
          /\ c.unknown \subseteq CH /\ c.lost \subseteq CH
          /\ \A i \in CH : /\ c.period[i] \in (113636..138889) \cup (909090..1111111)
                           /\ s.bounds[i] \in MinPeriod(i)..c.period[i]
                           /\ c.age[i] < c.period[i]
                           /\ c.age[i] > -c.period[i]
                           /\ s.words[i] \in 0..16777215
          /\ s.pulse \in 0..25 /\ s.now \in 0..Horizon /\ s.batches \in 0..c.goal
ClockAdmissible == "pre-start" \notin s.flags
T1Safe == "T1" \notin s.flags
T2Safe == "T2" \notin s.flags
T3Safe == "T3" \notin s.flags
T4Safe == "T4" \notin s.flags
NoPowerDown == "power-down" \notin s.flags
NoCorruptRead == "corrupt" \notin s.flags
NoMidBurstOverwrite == "overwrite" \notin s.flags
NoWaitExpiry == "wait-expired" \notin s.flags
(* Native TLC checks structural deadlock. Also require useful progress under
   the bounded service contract, so an error terminal cannot pass liveness. *)
NoDeadlock == <>(s.pc = "Done" /\ s.batches = c.goal)
=============================================================================
