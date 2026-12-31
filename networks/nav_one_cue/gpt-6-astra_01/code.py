def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    tau = np.full(n, 100.0)
    leak = np.full(n, -65.0)
    theta = np.full(n, -40.0)
    beta = np.full(n, 0.8)
    gain = np.zeros(n)
    bias = np.zeros(n)
    sources = []
    destinations = []
    weights = []
    allocated = []
    groups = []
    interneurons = [int(j) for j in context['idx_interneurons']]

    def configure(j, equilibrium, threshold, steepness=0.8, timescale=100.0):
        rest = min(-35.0, max(-75.0, equilibrium))
        leak[j] = rest
        bias[j] = equilibrium - rest
        theta[j] = threshold
        beta[j] = steepness
        tau[j] = timescale

    def neuron(sign, equilibrium=-85.0, threshold=-45.0, steepness=0.8, timescale=60.0):
        candidates = [j for j in interneurons if j not in allocated and fixed[j] == sign]
        candidates = candidates + [j for j in interneurons if j not in allocated and fixed[j] == 0]
        j = candidates[0]
        allocated.append(j)
        signs[j] = sign
        configure(j, equilibrium, threshold, steepness, timescale)
        return j

    def connect(a, b, weight):
        if a != b and weight > 0.0:
            sources.append(int(a))
            destinations.append(int(b))
            weights.append(float(weight))

    def distribute(bank, destination, total):
        for a in bank:
            connect(a, destination, total / len(bank))

    def positiveGate(bank, sign=1, threshold=0.5, timescale=60.0):
        j = neuron(sign, -85.0, -45.0, 0.8, timescale)
        distribute(bank, j, (85.0 / 45.0 - 1.0) / threshold)
        return j

    def negativeGate(bank, sign=1, threshold=0.5, timescale=60.0):
        j = neuron(sign, -25.0, -55.0, 0.8, timescale)
        distribute(bank, j, 30.0 / (25.0 * threshold))
        return j

    def quorum(bank, sign=-1):
        first = positiveGate(bank, 1, 0.93, 40.0)
        return positiveGate([first], sign, 0.5, 40.0)

    def absence(inhibitorySignals):
        j = neuron(-1, -25.0, -55.0, 0.8, 40.0)
        for a in inhibitorySignals:
            connect(a, j, 4.0)
        return j

    def declaredBank(family, equilibrium, threshold, timescale):
        bank = [neuron(1, equilibrium, threshold, 0.8, timescale) for j in range(8)]
        groups.append({'family': family, 'cells': bank})
        return bank

    def recurrentLatch(bank):
        for destination in bank:
            for source in bank:
                if source != destination:
                    connect(source, destination, 2.0 / (len(bank) - 1))

    def branch(signal, blockers):
        j = positiveGate([signal], 1, 0.5, 40.0)
        for a in blockers:
            connect(a, j, 4.0)
        return j

    salt = [int(j) for j in context['idx_salt']]
    anterior = [int(j) for j in context['idx_ant_touch']]
    posterior = [int(j) for j in context['idx_post_touch']]
    cues = [int(j) for j in context['idx_cue']]
    forward = [int(j) for j in context['idx_motor_fwd']]
    backward = [int(j) for j in context['idx_motor_bwd']]
    dorsal = [int(j) for j in context['idx_motor_dorsal']]
    ventral = [int(j) for j in context['idx_motor_ventral']]

    for j in salt:
        configure(j, -55.0, -55.0, 0.05, 250.0)
        gain[j] = 60.0
        if fixed[j] == 0:
            signs[j] = 1
    for j in anterior + posterior + cues:
        configure(j, -70.0, -40.0, 0.8, 20.0)
        gain[j] = 60.0
        if fixed[j] == 0:
            signs[j] = 1

    for j in forward:
        configure(j, -50.0, -50.0 - float(np.log(0.82 / 0.18)) / 0.8, 0.8, 80.0)
    for j in backward:
        configure(j, -65.0, -65.0 - float(np.log(0.04 / 0.96)) / 0.8, 0.8, 80.0)
    for j in dorsal:
        configure(j, -65.0, -45.0, 0.8, 80.0)
    for j in ventral:
        configure(j, -70.0, -40.0, 0.8, 80.0)

    navigationBank = declaredBank('F1', -20.0, -50.0, 80.0)
    setpointBank = declaredBank('F2', -20.0, -50.0, 80.0)
    lowMemory = declaredBank('F3', -65.0, -40.0, 80.0)
    anteriorBank = declaredBank('F4', -85.0, -45.0, 40.0)
    posteriorBank = declaredBank('F4', -85.0, -45.0, 40.0)
    primingMemory = declaredBank('F5', -65.0, -40.0, 60.0)
    burstMemory = declaredBank('F5', -65.0, -40.0, 80.0)
    highMemory = declaredBank('F2', -65.0, -40.0, 80.0)

    for bank in [lowMemory, primingMemory, burstMemory, highMemory]:
        recurrentLatch(bank)
    for j in lowMemory:
        connect(cues[1], j, 1.7)
    for j in highMemory:
        connect(cues[0], j, 1.7)
    for j in primingMemory:
        distribute(anterior, j, 1.7)
    for j in anteriorBank:
        distribute(anterior, j, 16.0 / 9.0)
        distribute(posterior, j, 16.0 / 9.0)
    for j in posteriorBank:
        distribute(posterior, j, 16.0 / 9.0)

    navigationPermit = quorum(navigationBank, -1)
    setpointPermit = quorum(setpointBank, -1)
    lowFlag = quorum(lowMemory, -1)
    highFlag = quorum(highMemory, -1)
    burstFlag = quorum(burstMemory, -1)
    primingFlag = quorum(primingMemory, 1)
    anteriorCommand = quorum(anteriorBank, 1)
    posteriorSupport = positiveGate(anteriorBank + posteriorBank, 1, 0.975, 20.0)
    posteriorCommand = positiveGate([posteriorSupport], 1, 0.5, 20.0)

    posteriorVeto = neuron(-1, -85.0, -45.0, 0.8, 250.0)
    distribute(posterior, posteriorVeto, 8.0)
    connect(posteriorVeto, anteriorCommand, 4.0)

    noNavigation = absence([navigationPermit])
    noSetpoint = absence([setpointPermit])
    noHighCue = absence([highFlag])
    noLowMode = absence([lowFlag, burstFlag])

    anteriorBrake = positiveGate([anteriorCommand], -1, 0.5, 20.0)
    posteriorBrake = positiveGate([posteriorCommand], -1, 0.5, 20.0)
    connect(posteriorVeto, anteriorBrake, 4.0)
    for j in forward:
        connect(anteriorBrake, j, 2.5)
        connect(posteriorCommand, j, 0.65)
    for j in backward:
        connect(anteriorCommand, j, 1.0)
        connect(posteriorBrake, j, 0.6)
    for j in primingMemory + burstMemory:
        connect(posteriorBrake, j, 6.0)

    delayFirst = positiveGate([primingFlag], 1, 0.86, 250.0)
    restoreFirst = positiveGate([delayFirst], 1, 0.5, 20.0)
    delaySecond = positiveGate([restoreFirst], 1, 0.86, 250.0)
    lateWindow = positiveGate([delaySecond], 1, 0.5, 20.0)
    burstTrigger = neuron(1, -85.0, -45.0, 0.8, 20.0)
    distribute(anterior, burstTrigger, 0.62)
    connect(lateWindow, burstTrigger, 0.62)
    for j in burstMemory:
        connect(burstTrigger, j, 1.7)

    favorableInput = 0.34
    defaultFavorableInput = 0.48
    highTargetInput = 0.0555
    lowTargetInput = 0.05
    favorableRelease = 1.0 / (1.0 + float(np.exp(-3.0 * favorableInput)))
    defaultFavorableRelease = 1.0 / (1.0 + float(np.exp(-3.0 * defaultFavorableInput)))
    highTargetRelease = 1.0 / (1.0 + float(np.exp(-3.0 * highTargetInput)))
    lowTargetRelease = 1.0 / (1.0 + float(np.exp(-3.0 * lowTargetInput)))

    highFavorableSense = positiveGate([salt[0]], -1, favorableRelease, 100.0)
    highSearch = negativeGate([highFavorableSense], 1, 0.5, 40.0)
    defaultFavorableSense = positiveGate([salt[0]], -1, defaultFavorableRelease, 120.0)
    defaultSearch = negativeGate([defaultFavorableSense], 1, 0.5, 40.0)
    lowFavorableSense = positiveGate([salt[1]], -1, favorableRelease, 100.0)
    lowSearch = negativeGate([lowFavorableSense], 1, 0.5, 40.0)

    highBoundarySense = positiveGate([salt[1]], -1, highTargetRelease, 100.0)
    highBoundary = negativeGate([highBoundarySense], 1, 0.5, 40.0)
    lowBoundarySense = positiveGate([salt[0]], -1, lowTargetRelease, 100.0)
    lowBoundary = negativeGate([lowBoundarySense], 1, 0.5, 40.0)

    highNavigation = branch(highSearch, [noNavigation, noHighCue, lowFlag, burstFlag])
    defaultNavigation = branch(defaultSearch, [noNavigation, highFlag, lowFlag, burstFlag])
    highSetpoint = branch(highBoundary, [noSetpoint, noHighCue, lowFlag, burstFlag])
    lowNavigation = branch(lowSearch, [noLowMode])
    lowSetpoint = branch(lowBoundary, [noLowMode])
    for j in dorsal:
        for command in [highNavigation, defaultNavigation, highSetpoint, lowNavigation, lowSetpoint]:
            connect(command, j, 1.0)

    gain = np.where(np.asarray(context['input_mask'], dtype=np.bool_), gain, 0.0)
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
        'chem_sources': np.array(sources, dtype=np.int32),
        'chem_destinations': np.array(destinations, dtype=np.int32),
        'chem_weights': np.array(weights, dtype=np.float64),
        'gap_u': np.array([], dtype=np.int32),
        'gap_v': np.array([], dtype=np.int32),
        'gap_weights': np.array([], dtype=np.float64),
        'groups': groups
    }
