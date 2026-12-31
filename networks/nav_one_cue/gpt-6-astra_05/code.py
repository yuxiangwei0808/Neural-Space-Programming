def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    parameters = {
        'tau_m': np.full(n, 100.0),
        'e_leak': np.full(n, -65.0),
        'theta': np.full(n, -15.0),
        'beta': np.full(n, 0.8),
        'input_gain': np.zeros(n),
        'bias': np.zeros(n)
    }
    pool = [int(c) for c in context['idx_interneurons']]
    used = []
    edges = {}

    def configure(c, equilibrium, threshold=-40.0, tau=20.0, beta=0.8):
        c = int(c)
        leak = float(np.clip(equilibrium, -75.0, -35.0))
        parameters['e_leak'][c] = leak
        parameters['bias'][c] = float(equilibrium - leak)
        parameters['theta'][c] = float(threshold)
        parameters['tau_m'][c] = float(tau)
        parameters['beta'][c] = float(beta)

    def fresh(sign):
        for category in (sign, 0):
            for c in pool:
                if c not in used and int(fixed[c]) == category:
                    used.append(c)
                    signs[c] = sign
                    return c

    def wire(a, b, weight):
        a = int(a)
        b = int(b)
        if a != b and weight > 0.0:
            key = (a, b)
            edges[key] = edges.get(key, 0.0) + float(weight)

    def relay(sign=1, equilibrium=-65.0, threshold=-40.0, tau=20.0, beta=0.8):
        c = fresh(sign)
        configure(c, equilibrium, threshold, tau, beta)
        return c

    def chain(cells, source, tau=20.0):
        previous = source
        for c in cells:
            configure(c, -65.0, -40.0, tau, 0.8)
            wire(previous, c, 1.4)
            previous = c
        return previous

    def ring(cells):
        for j, c in enumerate(cells):
            configure(c, -65.0, -40.0, 60.0, 0.8)
            wire(cells[(j + len(cells) - 1) % len(cells)], c, 1.3)

    def positiveInput(c):
        c = int(c)
        if int(signs[c]) == 1:
            return c
        inverse = relay(-1, -20.0, -45.0)
        output = relay(1, -20.0, -45.0)
        wire(c, inverse, 2.2)
        wire(inverse, output, 2.2)
        return output

    groupFamilies = ['F1', 'F2', 'F3', 'F4', 'F4', 'F5', 'F6', 'F5']
    groupCells = []
    groups = []
    for family in groupFamilies:
        cells = [fresh(1) for j in range(8)]
        groupCells.append(cells)
        groups.append({'family': family, 'cells': cells.copy()})

    saltSources = []
    saltMapped = []
    for c in context['idx_salt']:
        c = int(c)
        configure(c, -60.0, -54.0, 20.0, 0.2)
        parameters['input_gain'][c] = 60.0
        if int(fixed[c]) == 0:
            signs[c] = -1
        if int(signs[c]) == -1:
            saltSources.append(c)
            saltMapped.append(False)
        else:
            mapped = relay(-1, -75.0, -50.0, 20.0, 0.2)
            wire(c, mapped, 1.0)
            saltSources.append(mapped)
            saltMapped.append(True)

    touchAndCue = list(context['idx_ant_touch']) + list(context['idx_post_touch']) + list(context['idx_cue'])
    for c in touchAndCue:
        c = int(c)
        configure(c, -65.0, -35.0, 20.0, 0.8)
        parameters['input_gain'][c] = 60.0
        if int(fixed[c]) == 0:
            signs[c] = 1

    anteriorInputs = [positiveInput(c) for c in context['idx_ant_touch']]
    posteriorInputs = [positiveInput(c) for c in context['idx_post_touch']]
    highCue = positiveInput(context['idx_cue'][0])
    lowCue = positiveInput(context['idx_cue'][1])
    anterior = relay()
    posterior = relay()
    for c in anteriorInputs:
        wire(c, anterior, 1.4 / len(anteriorInputs))
    for c in posteriorInputs:
        wire(c, posterior, 1.4 / len(posteriorInputs))

    tonicCells = groupCells[0]
    configure(tonicCells[0], -20.0, -40.0, 20.0, 0.8)
    tonic = chain(tonicCells[1:], tonicCells[0])

    highCells = groupCells[1]
    lowCells = groupCells[2]
    burstCells = groupCells[5]
    ring(highCells)
    ring(lowCells)
    ring(burstCells)
    for c in highCells:
        wire(highCue, c, 1.4)
    for c in lowCells:
        wire(lowCue, c, 1.4)
    highMemory = highCells[-1]
    lowMemory = lowCells[-1]
    burstMemory = burstCells[-1]

    anteriorCells = groupCells[3]
    posteriorCells = groupCells[4]
    configure(anteriorCells[0], -20.0, -40.0)
    configure(posteriorCells[0], -20.0, -40.0)
    anteriorSupport = chain(anteriorCells[1:], anteriorCells[0])
    posteriorSupport = chain(posteriorCells[1:], posteriorCells[0])
    anteriorCommand = relay(1, -70.0, -40.0, 100.0)
    posteriorCommand = relay(1, -70.0, -40.0, 150.0)
    wire(anterior, anteriorCommand, 0.5)
    wire(anteriorSupport, anteriorCommand, 0.5)
    wire(posterior, posteriorCommand, 0.5)
    wire(posteriorSupport, posteriorCommand, 0.5)
    resetCommand = chain(groupCells[7], posterior)

    firstTouchCells = [fresh(1) for j in range(4)]
    ring(firstTouchCells)
    for c in firstTouchCells:
        wire(anterior, c, 1.4)

    delayedAnterior = relay(-1, -65.0, -40.0, 250.0)
    wire(anterior, delayedAnterior, 1.0)
    anteriorOnset = relay()
    wire(anterior, anteriorOnset, 1.4)
    wire(delayedAnterior, anteriorOnset, 2.0)

    eligible = firstTouchCells[-1]
    for j in range(3):
        nextEligible = relay(1, -65.0, -40.0, 250.0)
        wire(eligible, nextEligible, 1.0)
        eligible = nextEligible
    burstTrigger = relay(1, -70.0, -40.0, 20.0)
    wire(anteriorOnset, burstTrigger, 0.5)
    wire(eligible, burstTrigger, 0.5)
    for c in burstCells:
        wire(burstTrigger, c, 1.4)

    resetInhibition = relay(-1)
    wire(resetCommand, resetInhibition, 1.4)
    for c in burstCells + firstTouchCells:
        wire(resetInhibition, c, 3.0)

    highPresent = relay(-1)
    lowPresent = relay(-1)
    wire(highMemory, highPresent, 1.4)
    wire(lowMemory, lowPresent, 1.4)
    wire(burstMemory, lowPresent, 1.4)
    highAbsent = relay(-1, -20.0, -45.0)
    lowAbsent = relay(-1, -20.0, -45.0)
    wire(highPresent, highAbsent, 2.2)
    wire(lowPresent, lowAbsent, 2.2)

    def sensoryThreshold(side, concentration):
        release = 1.0 / (1.0 + np.exp(-0.2 * (12.0 * concentration - 6.0)))
        if saltMapped[side]:
            voltage = -75.0 / (1.0 + release)
            release = 1.0 / (1.0 + np.exp(-0.2 * (voltage + 50.0)))
        return float(release)

    def below(side, concentration, blockers):
        c = relay(1, -20.0, -45.0, 40.0)
        weight = (25.0 / 35.0) / sensoryThreshold(side, concentration)
        wire(saltSources[side], c, weight)
        for blocker in blockers:
            wire(blocker, c, 3.0)
        return c

    highBelowLeft = below(0, 0.8, [highAbsent, lowPresent])
    highBelowRight = below(1, 0.2, [highAbsent, lowPresent])
    lowBelowLeft = below(0, 0.2, [lowAbsent])
    lowBelowRight = below(1, 0.8, [lowAbsent])

    defaultShunt = relay(-1, -20.0, -45.0)
    wire(highPresent, defaultShunt, 3.0)
    wire(lowPresent, defaultShunt, 3.0)
    for c in context['idx_salt']:
        wire(defaultShunt, int(c), 1.0)

    gradientChannels = []
    for side in range(2):
        channelSign = 1 if side == 0 else -1
        channel = relay(channelSign, -20.0, -50.0, 250.0, 0.2)
        reference = 0.25
        if saltMapped[side]:
            voltage = -75.0 / (1.0 + reference)
            reference = float(1.0 / (1.0 + np.exp(-0.2 * (voltage + 50.0))))
        wire(saltSources[side], channel, 1.0 / reference)
        gradientChannels.append(channel)

    descending = relay(1, -40.0, -40.0, 250.0, 0.8)
    wire(gradientChannels[0], descending, 3.0)
    wire(gradientChannels[1], descending, 3.0)
    wire(highPresent, descending, 3.0)
    wire(lowPresent, descending, 3.0)
    defaultGate = relay(1, -70.0, -40.0, 250.0)
    wire(tonic, defaultGate, 0.5)
    wire(descending, defaultGate, 0.5)
    wire(highPresent, defaultGate, 3.0)
    wire(lowPresent, defaultGate, 3.0)

    lowBoundary = chain(groupCells[6], lowBelowLeft)
    turn = relay(1, -65.0, -40.0, 140.0)
    for c in [defaultGate, highBelowLeft, highBelowRight, lowBoundary, lowBelowRight]:
        wire(c, turn, 1.25)

    defaultSpeed = relay(1, -20.0, -45.0)
    wire(highPresent, defaultSpeed, 3.0)
    wire(lowPresent, defaultSpeed, 3.0)
    wire(defaultSpeed, int(context['idx_salt'][1]), 0.20)
    anteriorBrake = relay(-1)
    wire(anteriorCommand, anteriorBrake, 1.4)

    def motorVoltage(release):
        return -40.0 + float(np.log(release / (1.0 - release))) / 0.5

    forwardCruise = motorVoltage(0.77)
    withoutTonic = motorVoltage(0.71)
    withoutSupport = motorVoltage(0.72)
    tonicFraction = 1.0 - forwardCruise / withoutTonic
    supportFraction = 1.0 - forwardCruise / withoutSupport
    cruiseConductance = 1.0 / (1.0 - tonicFraction - 2.0 * supportFraction)
    forwardBase = forwardCruise * cruiseConductance
    tonicWeight = tonicFraction * cruiseConductance
    supportWeight = supportFraction * cruiseConductance
    forwardStandard = motorVoltage(0.98)
    forwardPost = motorVoltage(0.995)
    forwardAnt = motorVoltage(0.02)
    backwardBase = motorVoltage(0.02)
    backwardAnt = motorVoltage(0.94)
    defaultWeight = forwardBase / forwardStandard - cruiseConductance
    posteriorWeight = forwardBase / forwardPost - cruiseConductance
    brakeWeight = (forwardBase - forwardAnt * cruiseConductance) / (80.0 + forwardAnt)
    backwardWeight = backwardBase / backwardAnt - 1.0

    for c in context['idx_motor_fwd']:
        c = int(c)
        configure(c, forwardBase, -40.0, 40.0, 0.5)
        wire(tonic, c, tonicWeight)
        wire(anteriorSupport, c, supportWeight)
        wire(posteriorSupport, c, supportWeight)
        wire(defaultSpeed, c, defaultWeight)
        wire(posteriorCommand, c, posteriorWeight)
        wire(anteriorBrake, c, brakeWeight)
    for c in context['idx_motor_bwd']:
        c = int(c)
        configure(c, backwardBase, -40.0, 40.0, 0.5)
        wire(anteriorCommand, c, backwardWeight)

    headBase = motorVoltage(0.02)
    headActive = motorVoltage(0.98)
    headWeight = headBase / headActive - 1.0
    for c in context['idx_motor_dorsal']:
        c = int(c)
        configure(c, headBase, -40.0, 40.0, 0.5)
        wire(turn, c, headWeight)
    for c in context['idx_motor_ventral']:
        configure(int(c), headBase, -40.0, 40.0, 0.5)

    mask = np.asarray(context['input_mask'], dtype=np.bool_)
    parameters['input_gain'] = np.where(mask, parameters['input_gain'], 0.0)
    sources = []
    destinations = []
    weights = []
    for key, weight in edges.items():
        sources.append(key[0])
        destinations.append(key[1])
        weights.append(weight)
    return {
        'parameters': parameters,
        'signs': signs,
        'chem_sources': np.array(sources, dtype=np.int32),
        'chem_destinations': np.array(destinations, dtype=np.int32),
        'chem_weights': np.array(weights, dtype=np.float64),
        'gap_u': np.zeros(0, dtype=np.int32),
        'gap_v': np.zeros(0, dtype=np.int32),
        'gap_weights': np.zeros(0, dtype=np.float64),
        'groups': groups
    }
