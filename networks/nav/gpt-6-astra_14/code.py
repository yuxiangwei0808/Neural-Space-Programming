def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'])
    mask = np.asarray(context['input_mask'], dtype=np.bool_)
    signs = np.ones(n, dtype=np.int8)
    for i in range(n):
        if fixed[i] == -1:
            signs[i] = -1

    p = {
        'tau_m': np.full(n, 200.0),
        'e_leak': np.full(n, -65.0),
        'theta': np.full(n, -40.0),
        'beta': np.full(n, 0.4),
        'input_gain': np.zeros(n),
        'bias': np.zeros(n)
    }
    salt = [int(i) for i in context['idx_salt']]
    ant = [int(i) for i in context['idx_ant_touch']]
    post = [int(i) for i in context['idx_post_touch']]
    cue = [int(i) for i in context['idx_cue']]
    cueB = [int(i) for i in context['idx_cue_b']]
    fwd = [int(i) for i in context['idx_motor_fwd']]
    bwd = [int(i) for i in context['idx_motor_bwd']]
    dorsal = [int(i) for i in context['idx_motor_dorsal']]
    ventral = [int(i) for i in context['idx_motor_ventral']]
    used = np.zeros(n, dtype=np.bool_)
    for i in np.flatnonzero(mask):
        used[int(i)] = True
    for i in fwd + bwd + dorsal + ventral:
        used[i] = True
    free = [i for i in range(n) if fixed[i] != 1 and fixed[i] != -1]
    positivePool = [i for i in range(n) if fixed[i] == 1] + free
    negativePool = [i for i in range(n) if fixed[i] == -1] + free
    sources = []
    destinations = []
    weights = []

    def configure(i, leak, threshold, slope, tau, bias):
        p['e_leak'][i] = leak
        p['theta'][i] = threshold
        p['beta'][i] = slope
        p['tau_m'][i] = tau
        p['bias'][i] = bias

    def make(sign, leak=-65.0, threshold=-40.0, slope=0.8, tau=100.0, bias=0.0):
        pool = positivePool if sign == 1 else negativePool
        for i in pool:
            if not used[i]:
                used[i] = True
                signs[i] = sign
                configure(i, leak, threshold, slope, tau, bias)
                return i

    def connect(source, destination, weight):
        if source != destination and weight > 0.0:
            sources.append(int(source))
            destinations.append(int(destination))
            weights.append(float(weight))

    def pair(leak=-65.0, threshold=-40.0, slope=0.8, tau=100.0, bias=0.0):
        return (make(1, leak, threshold, slope, tau, bias),
                make(-1, leak, threshold, slope, tau, bias))

    tonicE = make(1, -35.0, -65.0, 0.8, 20.0, 15.0)
    tonicI = make(-1, -35.0, -65.0, 0.8, 20.0, 15.0)

    def positiveSignal(source, analog=False):
        if signs[source] == 1:
            return source
        if analog:
            first = make(-1, -35.0, -35.0 - np.log(2.0) / (2.0 / 15.0), 2.0 / 15.0, 250.0, 15.0)
            second = make(1, -35.0, -44.0 + np.log(2.0) / (5.0 / 24.0), 5.0 / 24.0, 250.0, 15.0)
            for cell in [first, second]:
                connect(tonicI, cell, 2.25)
                connect(tonicE, cell, 6.75)
            connect(source, first, 10.0)
            connect(first, second, 10.0)
            return second
        first = make(-1, -35.0, -40.0, 0.8, 20.0, 15.0)
        second = make(1, -35.0, -40.0, 0.8, 20.0, 15.0)
        connect(source, first, 3.0)
        connect(first, second, 3.0)
        return second

    def inhibitoryCopy(source):
        cell = make(-1)
        connect(source, cell, 2.0)
        return cell

    def latch(events, resets):
        first = make(1)
        second = make(1)
        negative = make(-1)
        cells = [first, second, negative]
        connect(second, first, 1.5)
        connect(first, second, 1.5)
        connect(first, negative, 1.5)
        for source, strength in events:
            for cell in cells:
                connect(source, cell, strength)
        for source in resets:
            for cell in cells:
                connect(source, cell, 5.0)
        return cells

    for i in fwd:
        configure(i, -45.0, -46.5, 0.4, 200.0, 0.0)
    for i in bwd:
        configure(i, -65.0, -40.0, 0.4, 200.0, 0.0)
    for i in dorsal + ventral:
        configure(i, -65.0, -40.0, 0.4, 150.0, 0.0)

    saltThreshold = -60.0 + 10.0 * np.log(2.0)
    saltE = []
    for i in salt:
        configure(i, -60.0, saltThreshold, 0.1, 250.0, 0.0)
        p['input_gain'][i] = 60.0
        connect(tonicI, i, 2.325)
        connect(tonicE, i, 0.675)
        saltE.append(positiveSignal(i, True))

    saltI = []
    for source in saltE:
        cell = make(-1, -65.0, saltThreshold, 0.1, 250.0, -15.0)
        connect(tonicI, cell, 9.0)
        connect(source, cell, 10.0)
        saltI.append(cell)

    for i in ant + post + cue + cueB:
        configure(i, -65.0, -40.0, 0.5, 80.0, 0.0)
        p['input_gain'][i] = 60.0
    antSignals = [positiveSignal(i) for i in ant]
    postSignals = [positiveSignal(i) for i in post]
    cueSignals = [positiveSignal(i) for i in cue]
    cueBSignals = [positiveSignal(i) for i in cueB]

    anterior = pair(tau=40.0)
    posterior = pair(tau=40.0)
    for source in antSignals:
        for cell in anterior:
            connect(source, cell, 2.0 / len(antSignals))
    for source in postSignals:
        for cell in posterior:
            connect(source, cell, 2.0 / len(postSignals))

    highCueI = inhibitoryCopy(cueSignals[0])
    keepCueI = inhibitoryCopy(cueBSignals[0])
    rememberedLow = latch([(cueSignals[1], 2.0)], [highCueI])
    rememberedCue = latch([(cueSignals[0], 2.0), (cueSignals[1], 2.0)], [])
    rememberedSwap = latch([(cueBSignals[1], 2.0)], [keepCueI])
    danger = latch([], [posterior[1]])

    keepI = make(-1, -35.0, -40.0, 0.8, 50.0, 15.0)
    connect(rememberedSwap[2], keepI, 3.0)
    highState = pair(-35.0, -40.0, 0.8, 50.0, 15.0)
    for cell in highState:
        connect(rememberedLow[2], cell, 3.0)
        connect(danger[2], cell, 3.0)
    lowState = pair(-35.0, -40.0, 0.8, 50.0, 15.0)
    for cell in lowState:
        connect(highState[1], cell, 3.0)
    noCueI = make(-1, -35.0, -40.0, 0.8, 50.0, 15.0)
    connect(rememberedCue[2], noCueI, 3.0)

    arrival = []
    for source in [saltI[1], saltI[0]]:
        cell = make(1, -35.0, -40.08, 0.8, 250.0, 15.0)
        connect(tonicI, cell, 2.25)
        connect(tonicE, cell, 6.75)
        connect(source, cell, 20.0)
        arrival.append(cell)
    highOrbit = latch([(arrival[0], 5.0)], [lowState[1], noCueI])
    lowOrbit = latch([(arrival[1], 5.0)], [highState[1], noCueI])

    traceThreshold = -45.0 + 7.5 * np.log(2.0)

    def standardNavigation(source):
        count = 16
        trace = [make(1, -45.0, traceThreshold, 2.0 / 15.0, 250.0, -15.0) for j in range(count)]
        for destination in trace:
            connect(source, destination, 0.1)
            for origin in trace:
                if origin != destination:
                    connect(origin, destination, 0.9 / (count - 1))
        delayedI = make(-1, -65.0, saltThreshold, 0.1, 250.0, -15.0)
        connect(tonicI, delayedI, 9.0)
        for origin in trace:
            connect(origin, delayedI, 10.0 / count)
        difference = make(1, -40.0, -39.9, 0.8, 250.0, 0.0)
        connect(source, difference, 50.0)
        connect(delayedI, difference, 50.0)
        turn = make(1, -65.0, -42.0, 0.8, 250.0, -15.0)
        connect(difference, turn, 1.5)
        connect(lowState[1], turn, 5.0)
        connect(rememberedCue[2], turn, 5.0)
        return turn

    standardTurn = standardNavigation(saltE[1])

    def directedNavigation(worse, better, blocker):
        difference = make(1, -40.0, -44.8, 0.8, 250.0, 0.0)
        connect(worse, difference, 50.0)
        connect(better, difference, 50.0)
        turn = make(1, -65.0, -42.0, 0.8, 250.0, -15.0)
        connect(difference, turn, 1.5)
        connect(blocker, turn, 5.0)
        connect(noCueI, turn, 5.0)
        return turn

    highTurn = directedNavigation(saltE[1], saltI[0], lowState[1])
    lowTurn = directedNavigation(saltE[0], saltI[1], highState[1])
    for i in dorsal:
        connect(standardTurn, i, 1.5)
        connect(highTurn, i, 0.60)
        connect(lowTurn, i, 0.60)
        connect(highOrbit[0], i, 2.5)
        connect(lowOrbit[0], i, 2.5)

    # Recurrent population retains tap history across the brief gaps.
    burstCount = 24
    burstRecurrence = 0.94
    burstTrace = [make(1, -45.0, traceThreshold, 2.0 / 15.0, 250.0, -15.0) for j in range(burstCount)]
    for destination in burstTrace:
        connect(tonicE, destination, (1.0 - burstRecurrence) / 3.0)
        connect(anterior[0], destination, 0.02)
        for origin in burstTrace:
            if origin != destination:
                connect(origin, destination, burstRecurrence / (burstCount - 1))
    # Increase burst ignition margin through the detector threshold alone.
    burstCut = 0.385
    burstThreshold = -80.0 / (1.0 + 2.0 * burstCut) - np.log(0.1 / 0.9) / 0.8
    burstDetector = make(1, -65.0, burstThreshold, 0.8, 250.0, -15.0)
    connect(tonicI, burstDetector, 3.0)
    for origin in burstTrace:
        connect(origin, burstDetector, 8.0 / burstCount)
    for destination in danger:
        connect(burstDetector, destination, 4.2)

    def touchGate(signal, blocker):
        result = pair(tau=50.0)
        for cell in result:
            connect(signal, cell, 2.0)
            connect(blocker, cell, 5.0)
        return result

    reverseAnterior = touchGate(anterior[0], rememberedSwap[2])
    reversePosterior = touchGate(posterior[0], keepI)
    accelerateAnterior = touchGate(anterior[0], keepI)
    acceleratePosterior = touchGate(posterior[0], rememberedSwap[2])
    for i in fwd:
        connect(reverseAnterior[1], i, 2.0)
        connect(reversePosterior[1], i, 2.0)
        connect(accelerateAnterior[0], i, 1.0)
        connect(acceleratePosterior[0], i, 1.0)
    for i in bwd:
        connect(reverseAnterior[0], i, 2.0)
        connect(reversePosterior[0], i, 2.0)

    p['input_gain'] = np.where(mask, p['input_gain'], 0.0)
    return {
        'parameters': p,
        'signs': signs,
        'chem_sources': np.asarray(sources, dtype=np.int32),
        'chem_destinations': np.asarray(destinations, dtype=np.int32),
        'chem_weights': np.asarray(weights, dtype=np.float64),
        'gap_u': np.zeros(0, dtype=np.int32),
        'gap_v': np.zeros(0, dtype=np.int32),
        'gap_weights': np.zeros(0, dtype=np.float64)
    }
