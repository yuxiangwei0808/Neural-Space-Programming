def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed < 0, -1, 1).astype(np.int8)
    tau = np.full(n, 20.0)
    leak = np.full(n, -65.0)
    theta = np.full(n, -40.0)
    beta = np.full(n, 0.8)
    gain = np.zeros(n)
    bias = np.zeros(n)
    inter = [int(i) for i in context['idx_interneurons']]
    positive = [i for i in inter if fixed[i] > 0]
    negative = [i for i in inter if fixed[i] < 0]
    flexible = [i for i in inter if fixed[i] == 0]
    counts = [0, 0, 0]
    sources = []
    destinations = []
    weights = []

    def cell(sign=1, time=20.0, resting=-65.0, threshold=-40.0, slope=0.8):
        if sign > 0 and counts[0] < len(positive):
            index = positive[counts[0]]
            counts[0] += 1
        elif sign < 0 and counts[1] < len(negative):
            index = negative[counts[1]]
            counts[1] += 1
        else:
            index = flexible[counts[2]]
            counts[2] += 1
        signs[index] = sign
        tau[index] = time
        leak[index] = resting
        theta[index] = threshold
        beta[index] = slope
        return index

    def link(source, destination, weight):
        sources.append(int(source))
        destinations.append(int(destination))
        weights.append(float(weight))

    def voltage(rate):
        return -40.0 + np.log(rate / (1.0 - rate)) / 0.6

    tonicExc = cell(1, resting=-35.0, threshold=-65.0)
    tonicInh = cell(-1, resting=-35.0, threshold=-65.0)
    highRing = [cell() for j in range(8)]
    highChain = [cell() for j in range(8)]
    lowRing = [cell() for j in range(8)]
    lowChain = [cell() for j in range(8)]
    anteriorChain = [cell() for j in range(8)]
    posteriorChain = [cell() for j in range(8)]
    burstRing = [cell() for j in range(8)]
    burstChain = [cell() for j in range(8)]

    for ring in (highRing, lowRing, burstRing):
        for j in range(8):
            link(ring[j], ring[(j + 1) % 8], 1.1)
    for chain in (highChain, lowChain, anteriorChain, posteriorChain, burstChain):
        for j in range(7):
            link(chain[j], chain[j + 1], 1.1)
    link(highRing[-1], highChain[0], 1.1)
    link(lowRing[-1], lowChain[0], 1.1)
    link(burstRing[-1], burstChain[0], 1.1)

    salt = [int(i) for i in context['idx_salt']]
    cue = [int(i) for i in context['idx_cue']]
    anterior = [int(i) for i in context['idx_ant_touch']]
    posterior = [int(i) for i in context['idx_post_touch']]
    for index in salt:
        tau[index] = 20.0
        leak[index] = -60.0
        theta[index] = -54.0
        beta[index] = 0.05
        gain[index] = 60.0
    for index in cue + anterior + posterior:
        tau[index] = 20.0
        leak[index] = -65.0
        theta[index] = -40.0
        beta[index] = 0.8
        gain[index] = 60.0
    for index in highRing:
        link(cue[0], index, 1.4)
    for index in lowRing:
        link(cue[1], index, 1.4)

    anteriorMaster = cell()
    posteriorMaster = cell()
    for index in anterior:
        link(index, anteriorMaster, 1.2 / len(anterior))
    for index in posterior:
        link(index, posteriorMaster, 1.2 / len(posterior))
    link(anteriorMaster, anteriorChain[0], 1.1)
    link(posteriorMaster, posteriorChain[0], 1.1)

    highInh = cell(-1)
    lowInh = cell(-1)
    burstInh = cell(-1)
    anteriorInh = cell(-1)
    posteriorInh = cell(-1)
    link(highChain[-1], highInh, 1.1)
    link(lowChain[-1], lowInh, 1.1)
    link(burstChain[-1], burstInh, 1.1)
    link(anteriorChain[-1], anteriorInh, 1.1)
    link(posteriorChain[-1], posteriorInh, 1.1)

    edgeDelay = cell(-1, time=150.0)
    edge = cell(1, threshold=-35.0)
    link(anteriorMaster, edgeDelay, 1.1)
    link(anteriorMaster, edge, 1.8)
    link(edgeDelay, edge, 3.0)

    countOne = [cell() for j in range(2)]
    countTwo = [cell() for j in range(2)]
    for pair in (countOne, countTwo):
        link(pair[0], pair[1], 1.1)
        link(pair[1], pair[0], 1.1)
    for index in countOne:
        link(edge, index, 1.4)
    readyOne = [cell(time=150.0) for j in range(2)]
    readyTwo = [cell(time=150.0) for j in range(2)]
    link(countOne[-1], readyOne[0], 1.1)
    link(readyOne[0], readyOne[1], 1.1)
    link(countTwo[-1], readyTwo[0], 1.1)
    link(readyTwo[0], readyTwo[1], 1.1)
    secondGate = cell(threshold=-35.0)
    thirdGate = cell(threshold=-35.0)
    link(edge, secondGate, 0.7)
    link(readyOne[-1], secondGate, 0.7)
    link(edge, thirdGate, 0.7)
    link(readyTwo[-1], thirdGate, 0.7)
    for index in countTwo:
        link(secondGate, index, 1.4)
    for index in burstRing:
        link(thirdGate, index, 1.4)
    for index in countOne + countTwo + burstRing:
        link(posteriorInh, index, 3.0)

    copySlope = 9.0 / 65.0
    copyTheta = -65.0 / 1.5
    saltCopies = [cell(-1, threshold=copyTheta, slope=copySlope) for j in range(8)]
    for index in saltCopies:
        link(salt[0], index, 1.0)

    defaultSalt = 1.0 / (1.0 + np.exp(-0.6 * (1.12 - 0.5)))
    defaultCopy = 1.0 / (1.0 + np.exp(-copySlope * (-65.0 / (1.0 + defaultSalt) - copyTheta)))
    headConstant = 8.0 * (defaultCopy - (1.0 - defaultSalt))

    def headWeight(concentration):
        releaseA = 1.0 / (1.0 + np.exp(-0.6 * (concentration - 0.5)))
        releaseB = 1.0 - releaseA
        releaseCopy = 1.0 / (1.0 + np.exp(-copySlope * (-65.0 / (1.0 + releaseA) - copyTheta)))
        radius = np.sqrt(-50.0 * np.log(concentration))
        angle = 1.0 / (7.2 * radius)
        targetVoltage = voltage(0.5 + angle / 0.9)
        numerator = -40.0 - 640.0 * releaseCopy
        denominator = 1.0 + 8.0 * (releaseB + releaseCopy) + headConstant
        return (numerator - targetVoltage * denominator) / (80.0 + targetVoltage)

    highWeight = headWeight(0.83)
    lowWeight = headWeight(0.17)
    burstWeight = headWeight(0.07)
    for index in context['idx_motor_dorsal']:
        index = int(index)
        tau[index] = 20.0
        leak[index] = -40.0
        theta[index] = -40.0
        beta[index] = 0.6
        link(tonicExc, index, headConstant)
        link(salt[1], index, 8.0)
        for source in saltCopies:
            link(source, index, 1.0)
        link(highInh, index, highWeight)
        link(lowInh, index, lowWeight)
        link(burstInh, index, burstWeight - highWeight)
    for index in context['idx_motor_ventral']:
        index = int(index)
        tau[index] = 20.0
        leak[index] = -40.0
        theta[index] = -40.0
        beta[index] = 0.6
        link(tonicExc, index, 10.0)
        link(tonicInh, index, 10.0)

    forwardVoltage = voltage(0.90)
    forwardExc = -840.0 / forwardVoltage - 11.0
    forwardDenominator = 11.0 + forwardExc
    contextVoltage = voltage(0.82)
    forwardContext = (-840.0 - contextVoltage * forwardDenominator) / (80.0 + contextVoltage)
    contextNumerator = -840.0 - 80.0 * forwardContext
    contextDenominator = forwardDenominator + forwardContext
    forwardBurst = contextNumerator / voltage(0.94) - contextDenominator
    backwardVoltage = voltage(0.14)
    backwardInh = (-40.0 - 11.0 * backwardVoltage) / (80.0 + backwardVoltage)

    for index in context['idx_motor_fwd']:
        index = int(index)
        tau[index] = 20.0
        leak[index] = -40.0
        theta[index] = -40.0
        beta[index] = 0.6
        link(tonicExc, index, forwardExc)
        link(tonicInh, index, 10.0)
        link(highInh, index, forwardContext)
        link(lowInh, index, forwardContext)
        link(burstChain[-1], index, forwardBurst)
        link(anteriorInh, index, 8.0)
        link(posteriorChain[-1], index, 5.0)
    for index in context['idx_motor_bwd']:
        index = int(index)
        tau[index] = 20.0
        leak[index] = -40.0
        theta[index] = -40.0
        beta[index] = 0.6
        link(tonicExc, index, 10.0)
        link(tonicInh, index, backwardInh)
        link(anteriorChain[-1], index, 8.0)
        link(posteriorInh, index, 4.0)

    groups = [
        {'family': 'F2', 'cells': highRing},
        {'family': 'F2', 'cells': highChain},
        {'family': 'F3', 'cells': lowRing},
        {'family': 'F3', 'cells': lowChain},
        {'family': 'F4', 'cells': anteriorChain},
        {'family': 'F4', 'cells': posteriorChain},
        {'family': 'F5', 'cells': burstRing},
        {'family': 'F5', 'cells': burstChain}
    ]
    return {
        'parameters': {'tau_m': tau, 'e_leak': leak, 'theta': theta, 'beta': beta, 'input_gain': gain, 'bias': bias},
        'signs': signs,
        'chem_sources': np.asarray(sources, dtype=np.int32),
        'chem_destinations': np.asarray(destinations, dtype=np.int32),
        'chem_weights': np.asarray(weights, dtype=np.float64),
        'gap_u': np.zeros(0, dtype=np.int32),
        'gap_v': np.zeros(0, dtype=np.int32),
        'gap_weights': np.zeros(0, dtype=np.float64),
        'groups': groups
    }
