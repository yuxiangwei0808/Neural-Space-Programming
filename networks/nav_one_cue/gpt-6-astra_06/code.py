def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'])
    signs = np.where(fixed == -1, -1, 1).astype(np.int8)
    parameters = {
        'tau_m': np.full(n, 100.0),
        'e_leak': np.full(n, -60.0),
        'theta': np.full(n, -40.0),
        'beta': np.full(n, 0.8),
        'input_gain': np.zeros(n),
        'bias': np.zeros(n)
    }
    interneurons = [int(x) for x in context['idx_interneurons']]
    flexible = [x for x in interneurons if fixed[x] != 1 and fixed[x] != -1]
    positive = [x for x in interneurons if fixed[x] == 1] + flexible
    negative = [x for x in interneurons if fixed[x] == -1] + flexible
    allocated = []
    edges = {}

    def configure(j, tau=20.0, leak=-60.0, threshold=-40.0, slope=0.8, offset=0.0):
        parameters['tau_m'][j] = tau
        parameters['e_leak'][j] = leak
        parameters['theta'][j] = threshold
        parameters['beta'][j] = slope
        parameters['bias'][j] = offset

    def cell(polarity=1, tau=20.0, leak=-60.0, threshold=-40.0, slope=0.8, offset=0.0):
        pool = positive if polarity == 1 else negative
        j = [x for x in pool if x not in allocated][0]
        allocated.append(j)
        signs[j] = polarity
        configure(j, tau, leak, threshold, slope, offset)
        return j

    def connect(source, destination, weight):
        source = int(source)
        destination = int(destination)
        if source != destination and weight > 0.0:
            key = (source, destination)
            edges[key] = edges.get(key, 0.0) + float(weight)

    def relay(source, polarity=1, tau=20.0):
        destination = cell(polarity, tau)
        connect(source, destination, 1.2)
        return destination

    def conjunction(first, second, tau=20.0):
        destination = cell(1, tau, -60.0, -35.0)
        connect(first, destination, 0.5)
        connect(second, destination, 0.5)
        return destination

    def latch(source):
        first = cell()
        second = cell()
        connect(source, first, 1.2)
        connect(first, second, 1.2)
        connect(second, first, 1.2)
        return [first, second]

    salt = [int(x) for x in context['idx_salt']]
    anterior = [int(x) for x in context['idx_ant_touch']]
    posterior = [int(x) for x in context['idx_post_touch']]
    cues = [int(x) for x in context['idx_cue']]
    forward = [int(x) for x in context['idx_motor_fwd']]
    backward = [int(x) for x in context['idx_motor_bwd']]
    dorsal = [int(x) for x in context['idx_motor_dorsal']]
    ventral = [int(x) for x in context['idx_motor_ventral']]

    freeVoltage = -40.0 + np.log(0.96 / 0.04) / 0.35
    cuedVoltage = -40.0 + np.log(0.78 / 0.22) / 0.35
    brakeWeight = (freeVoltage - cuedVoltage) / (cuedVoltage + 80.0)
    for j in forward:
        configure(j, 20.0, -45.0, -40.0, 0.35, freeVoltage + 45.0)
    for j in backward + dorsal + ventral:
        configure(j)
    for j in salt:
        configure(j, 120.0, -60.0, -54.0, 0.15)
        parameters['input_gain'][j] = 60.0
    for j in anterior + posterior + cues:
        configure(j, 20.0, -65.0, -40.0, 0.8)
        parameters['input_gain'][j] = 60.0

    families = ['F2', 'F2', 'F3', 'F3', 'F4', 'F4', 'F5', 'F5']
    chains = []
    groups = []
    for index, family in enumerate(families):
        chainTau = 20.0
        if index == 0 or index == 2:
            chainTau = 200.0
        if index == 5:
            chainTau = 150.0
        chain = [cell(1, chainTau) for k in range(8)]
        for k in range(7):
            connect(chain[k], chain[k + 1], 1.2)
        chains.append(chain)
        groups.append({'family': family, 'cells': chain.copy()})
    for k in [0, 1, 2]:
        connect(chains[k][7], chains[k][0], 1.2)

    highMemory = chains[0][7]
    highCapture = chains[1][7]
    lowMemory = chains[2][7]
    lowRoute = chains[3][7]
    anteriorEscape = chains[4][7]
    posteriorEscape = chains[5][7]
    burstRoute = chains[6][7]
    resetRoute = chains[7][7]
    connect(cues[0], chains[0][0], 1.2)
    connect(cues[1], chains[2][0], 1.2)
    connect(lowMemory, chains[3][0], 1.2)

    cueInhibition = cell(-1)
    connect(highMemory, cueInhibition, 1.2)
    connect(lowMemory, cueInhibition, 1.2)
    for j in forward:
        connect(cueInhibition, j, brakeWeight)

    anteriorSignal = cell()
    posteriorSignal = cell()
    for j in anterior:
        connect(j, anteriorSignal, 0.5)
    for j in posterior:
        connect(j, posteriorSignal, 0.7)
    anteriorInhibition = relay(anteriorSignal, -1)
    connect(anteriorSignal, chains[4][0], 1.2)
    connect(posteriorSignal, chains[5][0], 1.2)
    connect(posteriorSignal, chains[7][0], 1.2)

    reversalInhibition = relay(anteriorEscape, -1)
    for j in forward:
        connect(reversalInhibition, j, 3.0)
        connect(posteriorEscape, j, 2.0)
    for j in backward:
        connect(anteriorEscape, j, 3.0)

    firstTap = latch(anteriorSignal)
    firstGapGate = relay(firstTap[1])
    connect(anteriorInhibition, firstGapGate, 3.0)
    firstGap = latch(firstGapGate)
    secondTapGate = conjunction(firstGap[1], anteriorSignal)
    secondTap = latch(secondTapGate)
    secondGapGate = relay(secondTap[1])
    connect(anteriorInhibition, secondGapGate, 3.0)
    secondGap = latch(secondGapGate)
    thirdTapGate = conjunction(secondGap[1], anteriorSignal)
    thirdTap = latch(thirdTapGate)
    connect(thirdTap[1], chains[6][0], 1.2)

    resetInhibition = relay(resetRoute, -1)
    for pair in [firstTap, firstGap, secondTap, secondGap, thirdTap]:
        for j in pair:
            connect(resetInhibition, j, 4.0)

    lowMode = cell()
    connect(lowRoute, lowMode, 1.2)
    connect(burstRoute, lowMode, 1.2)
    lowModeInhibition = relay(lowMode, -1)
    highModeInhibition = cell(-1, 20.0, -35.0, -40.0, 0.8, 15.0)
    connect(lowModeInhibition, highModeInhibition, 2.0)

    searchThreshold = 1.0 / (1.0 + np.exp(-0.15 * (60.0 * 0.34 - 6.0)))
    goodHigh = cell(1, 20.0, -75.0, -45.0, 0.8, -15.0)
    goodLow = cell(1, 20.0, -75.0, -45.0, 0.8, -15.0)
    connect(salt[0], goodHigh, 1.0 / searchThreshold)
    connect(salt[1], goodLow, 1.0 / searchThreshold)

    uncuedOpponent = relay(goodLow, -1)
    connect(cueInhibition, uncuedOpponent, 3.0)
    connect(uncuedOpponent, goodHigh, 0.12)

    selectedHigh = relay(goodHigh)
    connect(lowModeInhibition, selectedHigh, 3.0)
    selectedLow = conjunction(goodLow, lowMode)
    favorable = cell(-1)
    connect(selectedHigh, favorable, 1.2)
    connect(selectedLow, favorable, 1.2)
    searchTurn = cell(1, 20.0, -35.0, -40.0, 0.8, 15.0)
    connect(favorable, searchTurn, 2.0)

    captureThreshold = 1.0 / (1.0 + np.exp(-0.15 * (60.0 * 0.034 - 6.0)))
    lowSaltDetectors = []
    for source in salt:
        level = cell(-1, 80.0, -75.0, -45.0, 0.8, -15.0)
        connect(source, level, 1.0 / captureThreshold)
        detector = cell(1, 250.0, -35.0, -40.0, 0.8, 15.0)
        connect(level, detector, 1.0)
        lowSaltDetectors.append(detector)

    highCaptureGate = conjunction(highMemory, lowSaltDetectors[1], 100.0)
    connect(lowModeInhibition, highCaptureGate, 3.0)
    connect(highCaptureGate, chains[1][0], 1.2)
    for j in chains[1]:
        connect(lowModeInhibition, j, 4.0)
        connect(anteriorInhibition, j, 4.0)

    lowCaptureGate = conjunction(lowMode, lowSaltDetectors[0], 100.0)
    lowCapturePair = latch(lowCaptureGate)
    for j in lowCapturePair:
        connect(highModeInhibition, j, 4.0)
        connect(anteriorInhibition, j, 4.0)
    lowCapture = lowCapturePair[1]

    for j in dorsal:
        connect(searchTurn, j, 2.0)
        connect(highCapture, j, 2.0)
        connect(lowCapture, j, 2.0)

    parameters['input_gain'] = np.where(np.asarray(context['input_mask'], dtype=np.bool_), parameters['input_gain'], 0.0)
    edgeKeys = list(edges.keys())
    sources = np.array([key[0] for key in edgeKeys], dtype=np.int32)
    destinations = np.array([key[1] for key in edgeKeys], dtype=np.int32)
    weights = np.array([edges[key] for key in edgeKeys], dtype=np.float64)
    return {
        'parameters': parameters,
        'signs': signs,
        'chem_sources': sources,
        'chem_destinations': destinations,
        'chem_weights': weights,
        'gap_u': np.zeros(0, dtype=np.int32),
        'gap_v': np.zeros(0, dtype=np.int32),
        'gap_weights': np.zeros(0, dtype=np.float64),
        'groups': groups
    }
