def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    tau = np.full(n, 100.0)
    leak = np.full(n, -65.0)
    theta = np.full(n, -40.0)
    beta = np.full(n, 0.3)
    gain = np.zeros(n)
    bias = np.zeros(n)
    used = np.zeros(n, dtype=np.bool_)
    chem = {}
    gapU = []
    gapV = []
    gapW = []

    salt = [int(c) for c in context['idx_salt']]
    anterior = [int(c) for c in context['idx_ant_touch']]
    posterior = [int(c) for c in context['idx_post_touch']]
    cue = [int(c) for c in context['idx_cue']]
    cueB = [int(c) for c in context['idx_cue_b']]
    forward = [int(c) for c in context['idx_motor_fwd']]
    backward = [int(c) for c in context['idx_motor_bwd']]
    dorsal = [int(c) for c in context['idx_motor_dorsal']]
    ventral = [int(c) for c in context['idx_motor_ventral']]
    for c in np.flatnonzero(context['input_mask']):
        used[int(c)] = True
    for c in forward + backward + dorsal + ventral:
        used[c] = True

    def setup(c, t=100.0, e=-65.0, th=-40.0, b=0.8, g=0.0, offset=0.0):
        tau[c] = t
        leak[c] = e
        theta[c] = th
        beta[c] = b
        gain[c] = g
        bias[c] = offset

    def neuron(kind=1, t=100.0, e=-65.0, th=-40.0, b=0.8):
        candidates = [c for c in range(n) if not used[c] and int(fixed[c]) == kind]
        if not candidates:
            candidates = [c for c in range(n) if not used[c] and int(fixed[c]) == 0]
        c = candidates[0]
        used[c] = True
        signs[c] = kind
        setup(c, t, e, th, b)
        return c

    def edge(a, b, w):
        a = int(a)
        b = int(b)
        if a != b and w > 0.0:
            key = (a, b)
            chem[key] = chem.get(key, 0.0) + float(w)

    def gap(a, b, w):
        if a != b:
            gapU.append(int(a))
            gapV.append(int(b))
            gapW.append(float(w))

    def drive(group, target, total):
        for c in group:
            edge(c, target, total / len(group))

    def latch():
        a = neuron(1, 150.0)
        b = neuron(1, 150.0)
        edge(a, b, 1.5)
        edge(b, a, 1.5)
        gap(a, b, 0.3)
        return [a, b]

    forwardLeak = -50.0 + float(np.log(0.75 / 0.25)) / 0.18
    for c in forward:
        setup(c, 60.0, forwardLeak, -50.0, 0.18)
    for c in backward:
        setup(c, 60.0, -65.0, -40.0, 0.3)
    for c in dorsal + ventral:
        setup(c, 80.0, -65.0, -40.0, 0.2)
    for c in salt:
        setup(c, 20.0, -55.0, -55.0, 0.05, 60.0, -6.0)
    for c in anterior + posterior + cue + cueB:
        setup(c, 20.0, -65.0, -40.0, 0.8, 60.0)
    for c in salt + anterior + posterior + cue + cueB:
        if int(fixed[c]) == 0:
            signs[c] = 1

    highMemory = latch()
    lowMemory = latch()
    swapMemory = latch()
    burstMemory = latch()
    for c in highMemory:
        edge(cue[0], c, 1.5)
    for c in lowMemory:
        edge(cue[1], c, 1.5)
    for c in swapMemory:
        edge(cueB[1], c, 1.5)

    lowMode = neuron(-1, 40.0)
    edge(lowMemory[0], lowMode, 1.5)
    edge(burstMemory[0], lowMode, 1.5)
    highMode = neuron(-1, 40.0, -35.0, -50.0)
    edge(lowMode, highMode, 1.0)
    swapBlock = neuron(-1, 40.0)
    edge(swapMemory[0], swapBlock, 1.5)

    ring = [neuron(-1, 250.0, -35.0, -50.0) for j in range(7)]
    leak[ring[0]] = -36.0
    for j in range(7):
        edge(ring[j], ring[(j + 1) % 7], 1.0)
    oppositePhase = neuron(-1, 20.0, -35.0, -50.0)
    edge(ring[0], oppositePhase, 1.0)
    for c in dorsal:
        edge(ring[0], c, 0.5)
    for c in ventral:
        edge(ring[1], c, 0.5)

    fastE = []
    fastI = []
    slowE = []
    slowI = []
    for sensor in salt:
        fe = neuron(1, 50.0, -65.0, -40.0, 0.2)
        fi = neuron(-1, 50.0, -65.0, -40.0, 0.2)
        se = neuron(1, 250.0, -65.0, -40.0, 0.2)
        si = neuron(-1, 250.0, -65.0, -40.0, 0.2)
        for c in [fe, fi, se, si]:
            edge(sensor, c, 1.25)
        gap(fe, fi, 0.5)
        gap(se, si, 0.5)
        fastE.append(fe)
        fastI.append(fi)
        slowE.append(se)
        slowI.append(si)

    def below(sensor, level, kind):
        release = 1.0 / (1.0 + np.exp(-0.05 * (-6.0 + 60.0 * level)))
        threshold = -65.0 / (1.0 + 1.25 * release)
        relay = neuron(-1, 90.0, -65.0, float(threshold), 0.8)
        edge(sensor, relay, 1.25)
        result = neuron(kind, 120.0, -35.0, -50.0, 0.8)
        edge(relay, result, 1.0)
        return result

    highArrival = below(salt[1], 0.20 * (1.0 - 0.89), 1)
    highReset = below(salt[0], 0.20 * 0.79, -1)
    lowArrival = below(salt[0], 0.20 * 0.125, 1)
    lowReset = below(salt[1], 0.20 * (1.0 - 0.225), -1)
    highGoal = latch()
    lowGoal = latch()
    for c in highGoal:
        edge(highArrival, c, 1.5)
        edge(highReset, c, 2.0)
    for c in lowGoal:
        edge(lowArrival, c, 1.5)
        edge(lowReset, c, 2.0)

    holdHigh = neuron(1, 40.0)
    edge(highGoal[0], holdHigh, 0.4)
    edge(highMemory[0], holdHigh, 0.4)
    edge(lowMode, holdHigh, 2.0)
    holdLow = neuron(1, 40.0)
    edge(lowGoal[0], holdLow, 1.2)
    edge(highMode, holdLow, 2.0)
    goalBlock = neuron(-1, 40.0)
    edge(holdHigh, goalBlock, 1.5)
    edge(holdLow, goalBlock, 1.5)
    for c in dorsal:
        edge(holdHigh, c, 2.0)
        edge(holdLow, c, 2.0)
    for c in ventral:
        edge(goalBlock, c, 2.0)

    blockers = [ring[0], oppositePhase]
    for mode in range(2):
        modeBlock = lowMode if mode == 0 else highMode
        for phase in range(2):
            for polarity in range(2):
                c = neuron(1, 50.0, -40.0, -40.0, 0.8)
                other = 1 - polarity
                edge(fastE[polarity], c, 1.3)
                edge(slowE[other], c, 1.3)
                edge(slowI[polarity], c, 1.3)
                edge(fastI[other], c, 1.3)
                edge(blockers[phase], c, 1.3)
                edge(modeBlock, c, 2.0)
                edge(goalBlock, c, 2.0)
                side = (polarity + phase + mode) % 2
                targets = dorsal if side == 0 else ventral
                for target in targets:
                    edge(c, target, 2.0)

    antKeep = neuron(1, 40.0)
    postKeep = neuron(1, 40.0)
    antSwap = neuron(1, 40.0)
    postSwap = neuron(1, 40.0)
    drive(anterior, antKeep, 1.2)
    drive(posterior, postKeep, 1.2)
    edge(swapBlock, antKeep, 2.0)
    edge(swapBlock, postKeep, 2.0)
    drive(anterior, antSwap, 0.4)
    drive(posterior, postSwap, 0.4)
    edge(swapMemory[0], antSwap, 0.4)
    edge(swapMemory[0], postSwap, 0.4)
    reversal = [antKeep, postSwap]
    acceleration = [postKeep, antSwap]
    reverseBlock = neuron(-1, 40.0)
    for source in reversal:
        edge(source, reverseBlock, 1.5)
        for c in backward:
            edge(source, c, 1.6)
    for c in forward:
        edge(reverseBlock, c, 1.8)
        for source in acceleration:
            edge(source, c, 0.8)

    delayed = []
    for j in range(10):
        c = neuron(1, 250.0)
        if j == 0:
            drive(anterior, c, 2.0)
        else:
            edge(delayed[j - 1], c, 2.0)
        delayed.append(c)
    coincidence = neuron(1, 50.0)
    drive(anterior, coincidence, 0.45)
    edge(delayed[9], coincidence, 0.45)
    for c in burstMemory:
        edge(coincidence, c, 1.5)
    posteriorReset = neuron(-1, 40.0)
    drive(posterior, posteriorReset, 1.5)
    for c in burstMemory:
        edge(posteriorReset, c, 4.0)

    memoryPresent = neuron(-1, 40.0)
    edge(highMemory[0], memoryPresent, 1.5)
    edge(lowMemory[0], memoryPresent, 1.5)
    uncuedDrive = neuron(1, 40.0, -35.0, -50.0)
    edge(memoryPresent, uncuedDrive, 2.0)
    for c in forward:
        edge(uncuedDrive, c, 0.35)

    peakArrival = below(salt[1], -0.002, 1)
    peakReset = below(salt[0], 0.10, -1)
    peakMemory = latch()
    for c in peakMemory:
        edge(peakArrival, c, 1.5)
        edge(peakReset, c, 2.0)
    peakGate = neuron(1, 40.0)
    edge(uncuedDrive, peakGate, 0.4)
    edge(peakMemory[0], peakGate, 0.4)
    peakBrake = neuron(-1, 40.0)
    edge(peakGate, peakBrake, 1.5)
    for c in forward:
        edge(peakBrake, c, 9.0)

    # Opponent sensory drive adds a turn when high-seeking motion loses salt.
    # Low-pass relays reject brief fluctuations; memory and goal gates select
    # when this corrective curvature can reach the head motors.
    downhillTurn = neuron(-1, 200.0, -40.0, -36.5, 0.8)
    edge(slowE[1], downhillTurn, 1.6)
    edge(slowI[0], downhillTurn, 1.6)
    edge(lowMode, downhillTurn, 4.0)
    edge(goalBlock, downhillTurn, 4.0)
    for c in ventral:
        edge(downhillTurn, c, 3.0)

    pairs = sorted(chem.keys())
    return {
        'parameters': {
            'tau_m': tau,
            'e_leak': leak,
            'theta': theta,
            'beta': beta,
            'input_gain': gain,
            'bias': bias
        },
        'signs': signs,
        'chem_sources': np.array([p[0] for p in pairs], dtype=np.int32),
        'chem_destinations': np.array([p[1] for p in pairs], dtype=np.int32),
        'chem_weights': np.array([chem[p] for p in pairs], dtype=np.float64),
        'gap_u': np.array(gapU, dtype=np.int32),
        'gap_v': np.array(gapV, dtype=np.int32),
        'gap_weights': np.array(gapW, dtype=np.float64)
    }
