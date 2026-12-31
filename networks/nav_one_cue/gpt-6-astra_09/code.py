def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'])
    signs = np.where(fixed == -1, -1, 1).astype(np.int8)
    parameters = {
        'tau_m': np.full(n, 20.0),
        'e_leak': np.full(n, -65.0),
        'theta': np.full(n, -30.0),
        'beta': np.full(n, 0.8),
        'input_gain': np.zeros(n),
        'bias': np.zeros(n)
    }
    sources = []
    destinations = []
    weights = []
    used = []
    interneurons = [int(i) for i in context['idx_interneurons']]

    def allocate(sign, count):
        candidates = [i for i in interneurons if i not in used and fixed[i] == sign]
        candidates = candidates + [i for i in interneurons if i not in used and fixed[i] == 0]
        result = candidates[:count]
        for i in result:
            used.append(i)
            signs[i] = sign
        return result

    def cell(indices, leak=-65.0, threshold=-45.0, slope=0.8, tau=20.0, bias=0.0, gain=0.0):
        for i in indices:
            parameters['e_leak'][i] = leak
            parameters['theta'][i] = threshold
            parameters['beta'][i] = slope
            parameters['tau_m'][i] = tau
            parameters['bias'][i] = bias
            parameters['input_gain'][i] = gain

    def edge(source, destination, weight):
        if source != destination and weight > 0.0:
            sources.append(int(source))
            destinations.append(int(destination))
            weights.append(float(weight))

    def chain(cells):
        cell(cells)
        for j in range(len(cells) - 1):
            edge(cells[j], cells[j + 1], 1.0)

    def ring(cells):
        cell(cells)
        for j in range(len(cells)):
            edge(cells[j], cells[(j + 1) % len(cells)], 0.8)

    def inhibitoryRelay(source):
        result = allocate(-1, 1)[0]
        cell([result])
        edge(source, result, 1.0)
        return result

    navigation = allocate(1, 8)
    highMemory = allocate(1, 8)
    lowMemory = allocate(1, 8)
    anteriorPath = allocate(1, 8)
    posteriorPath = allocate(1, 8)
    firstTapMemory = allocate(1, 8)
    burstMemory = allocate(1, 8)
    lowCalibration = allocate(1, 8)

    chain(navigation)
    cell([navigation[0]], leak=-35.0)
    ring(highMemory)
    ring(lowMemory)
    chain(anteriorPath)
    chain(posteriorPath)
    ring(firstTapMemory)
    ring(burstMemory)
    chain(lowCalibration)
    edge(lowMemory[-1], lowCalibration[0], 1.0)

    salt = [int(i) for i in context['idx_salt']]
    ant = [int(i) for i in context['idx_ant_touch']]
    post = [int(i) for i in context['idx_post_touch']]
    cue = [int(i) for i in context['idx_cue']]
    for i in salt + ant + post + cue:
        if fixed[i] == 0:
            signs[i] = 1
    cell(salt, leak=-65.0, threshold=-59.0, slope=0.12, tau=60.0, gain=60.0)
    cell(ant + post + cue, leak=-65.0, threshold=-40.0, slope=0.6, tau=20.0, gain=60.0)
    edge(cue[0], highMemory[0], 1.0)
    edge(cue[1], lowMemory[0], 1.0)
    for i in ant:
        edge(i, anteriorPath[0], 1.0 / len(ant))
    for i in post:
        edge(i, posteriorPath[0], 1.0 / len(post))

    highInhibition = inhibitoryRelay(highMemory[-1])
    lowInhibition = inhibitoryRelay(lowMemory[-1])
    burstInhibition = inhibitoryRelay(burstMemory[-1])
    anteriorInhibition = inhibitoryRelay(anteriorPath[-1])
    posteriorInhibition = inhibitoryRelay(posteriorPath[-1])

    saltInhibition = allocate(-1, 2)
    cell(saltInhibition, leak=-75.0, threshold=-75.0 / 1.4,
         slope=4.0 * 1.4 * 1.4 / 60.0, tau=20.0)
    edge(salt[0], saltInhibition[0], 0.8)
    edge(salt[1], saltInhibition[1], 0.8)

    edge(anteriorPath[-1], firstTapMemory[0], 1.0)
    offInterval = allocate(1, 1)[0]
    cell([offInterval])
    edge(firstTapMemory[-1], offInterval, 1.0)
    edge(anteriorInhibition, offInterval, 3.0)
    armedMemory = allocate(1, 2)
    ring(armedMemory)
    edge(offInterval, armedMemory[0], 1.0)
    secondTap = allocate(1, 1)[0]
    cell([secondTap], threshold=-40.0)
    edge(armedMemory[-1], secondTap, 0.4)
    edge(anteriorPath[-1], secondTap, 0.4)
    edge(secondTap, burstMemory[0], 1.0)
    for i in firstTapMemory + armedMemory + burstMemory + [offInterval, secondTap]:
        edge(posteriorInhibition, i, 3.0)

    forward = [int(i) for i in context['idx_motor_fwd']]
    backward = [int(i) for i in context['idx_motor_bwd']]
    dorsal = [int(i) for i in context['idx_motor_dorsal']]
    ventral = [int(i) for i in context['idx_motor_ventral']]
    forwardLeak = -52.0 + float(np.log(0.73 / 0.27)) / 0.4
    backwardLeak = -55.0 + float(np.log(0.03 / 0.97)) / 0.4
    cell(forward, leak=forwardLeak, threshold=-52.0, slope=0.4, tau=80.0)
    cell(backward, leak=backwardLeak, threshold=-55.0, slope=0.4, tau=80.0)
    for i in forward:
        edge(anteriorInhibition, i, 1.4)
        edge(posteriorPath[-1], i, 1.0)
    for i in backward:
        edge(anteriorPath[-1], i, 1.0)
        edge(posteriorInhibition, i, 2.0)

    cell(dorsal, leak=-35.0, threshold=-35.0, slope=0.8, tau=50.0, bias=15.0)
    cell(ventral, leak=-65.0, threshold=-15.0, slope=0.8, tau=50.0)

    tonicWeight = 0.26
    trimWeight = 0.65

    def targetInhibition(concentration, trim):
        sensorA = 1.0 / (1.0 + np.exp(-1.44 * (concentration - 0.5)))
        relayVoltage = -75.0 / (1.0 + 0.8 * sensorA)
        relaySlope = 4.0 * 1.4 * 1.4 / 60.0
        inhibitoryA = 1.0 / (1.0 + np.exp(-relaySlope * (relayVoltage + 75.0 / 1.4)))
        radius = np.sqrt(-50.0 * np.log(concentration))
        release = 1.0 / (7.2 * radius * 0.9)
        voltage = -35.0 + np.log(release / (1.0 - release)) / 0.8
        conductance = 1.0 + 2.0 * (1.0 - sensorA) + tonicWeight + trim + 2.0 * inhibitoryA
        numerator = -20.0 - 160.0 * inhibitoryA
        return float((numerator - voltage * conductance) / (80.0 + voltage))

    highWeight = targetInhibition(0.80, 0.0)
    lowWeight = targetInhibition(0.20, trimWeight)
    burstWeight = targetInhibition(0.16, 0.0) - highWeight

    repellentOff = allocate(-1, 1)[0]
    cell([repellentOff], leak=-35.0)
    edge(lowInhibition, repellentOff, 2.0)
    edge(burstInhibition, repellentOff, 2.0)
    repellent = allocate(1, 1)[0]
    cell([repellent], leak=-35.0, threshold=-28.0, slope=0.8, tau=40.0, bias=15.0)
    edge(salt[0], repellent, 2.0)
    edge(saltInhibition[1], repellent, 2.0)
    edge(repellentOff, repellent, 2.5)

    for i in dorsal:
        edge(salt[1], i, 2.0)
        edge(saltInhibition[0], i, 2.0)
        edge(navigation[-1], i, tonicWeight)
        edge(highInhibition, i, highWeight)
        edge(lowInhibition, i, lowWeight)
        edge(burstInhibition, i, burstWeight)
        edge(lowCalibration[-1], i, trimWeight)
        edge(repellent, i, 5.0)

    # Without a remembered cue, the continuous salt steering circuit
    # operates without a target-offset conductance. Uphill ASEL release
    # opens the trajectory; downhill ASER release increases curvature.
    # Cue memory suppresses the additional forward drive below.
    defaultForward = allocate(1, 1)[0]
    cell([defaultForward], leak=-35.0, threshold=-45.0, tau=20.0)
    edge(highInhibition, defaultForward, 4.0)
    edge(lowInhibition, defaultForward, 4.0)
    for i in forward:
        edge(defaultForward, i, 0.14)

    groups = [
        {'family': 'F1', 'cells': navigation},
        {'family': 'F2', 'cells': highMemory},
        {'family': 'F3', 'cells': lowMemory},
        {'family': 'F4', 'cells': anteriorPath},
        {'family': 'F4', 'cells': posteriorPath},
        {'family': 'F5', 'cells': firstTapMemory},
        {'family': 'F5', 'cells': burstMemory},
        {'family': 'F6', 'cells': lowCalibration}
    ]
    return {
        'parameters': parameters,
        'signs': signs,
        'chem_sources': np.array(sources, dtype=np.int32),
        'chem_destinations': np.array(destinations, dtype=np.int32),
        'chem_weights': np.array(weights, dtype=np.float64),
        'gap_u': np.array([], dtype=np.int32),
        'gap_v': np.array([], dtype=np.int32),
        'gap_weights': np.array([], dtype=np.float64),
        'groups': groups
    }
