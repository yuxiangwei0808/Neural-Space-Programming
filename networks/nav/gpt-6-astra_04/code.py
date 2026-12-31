def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed == -1, -1, 1).astype(np.int8)
    parameters = {
        'tau_m': np.full(n, 50.0),
        'e_leak': np.full(n, -65.0),
        'theta': np.full(n, -40.0),
        'beta': np.full(n, 0.8),
        'input_gain': np.zeros(n),
        'bias': np.zeros(n)
    }
    motorKeys = ['idx_motor_fwd', 'idx_motor_bwd', 'idx_motor_dorsal', 'idx_motor_ventral']
    reserved = [int(i) for i in np.flatnonzero(context['input_mask'])]
    for key in motorKeys:
        reserved = reserved + [int(i) for i in context[key]]
    used = sorted(set(reserved))
    chemical = {}

    def tune(index, leak=-65.0, threshold=-40.0, slope=0.8, tau=50.0, bias=0.0, gain=0.0):
        index = int(index)
        parameters['e_leak'][index] = leak
        parameters['theta'][index] = threshold
        parameters['beta'][index] = slope
        parameters['tau_m'][index] = tau
        parameters['bias'][index] = bias
        parameters['input_gain'][index] = gain

    def new(sign, leak=-65.0, threshold=-40.0, slope=0.8, tau=50.0, bias=0.0):
        candidates = [i for i in range(n) if i not in used and fixed[i] == sign]
        candidates = candidates + [i for i in range(n) if i not in used and fixed[i] == 0]
        index = candidates[0]
        used.append(index)
        signs[index] = sign
        tune(index, leak, threshold, slope, tau, bias)
        return index

    def connect(source, destination, weight):
        source = int(source)
        destination = int(destination)
        if source != destination and weight > 0.0:
            edge = (source, destination)
            chemical[edge] = chemical.get(edge, 0.0) + float(weight)

    positiveCache = {}

    def positive(index):
        index = int(index)
        if signs[index] == 1:
            return index
        if index in positiveCache:
            return positiveCache[index]
        threshold = (-20.0 - 80.0 * 0.8 * 0.5) / (1.0 + 0.8 * 0.5)
        inverter = new(-1, -35.0, threshold, 0.15, 20.0, 15.0)
        output = new(1, -35.0, threshold, 0.15, 20.0, 15.0)
        connect(index, inverter, 0.8)
        connect(inverter, output, 0.8)
        positiveCache[index] = output
        return output

    for key in ['idx_ant_touch', 'idx_post_touch', 'idx_cue', 'idx_cue_b']:
        for index in context[key]:
            tune(int(index), -65.0, -35.0, 0.8, 20.0, 0.0, 60.0)

    saltL = int(context['idx_salt'][0])
    saltR = int(context['idx_salt'][1])
    targetDefault = 0.99
    saltOperatingRelease = 0.65
    saltOffset = float(np.log(saltOperatingRelease / (1.0 - saltOperatingRelease))) / 0.8
    saltVoltageL = -64.0 + 12.0 * targetDefault
    saltVoltageR = -64.0 + 12.0 * (1.0 - targetDefault)
    tune(saltL, -64.0, saltVoltageL - saltOffset, 0.8, 100.0, 0.0, 60.0)
    tune(saltR, -64.0, saltVoltageR - saltOffset, 0.8, 100.0, 0.0, 60.0)
    saltOutL = positive(saltL)
    saltOutR = positive(saltR)

    def sensoryAggregate(indices, sign):
        output = new(sign, -65.0, -40.0, 0.8, 20.0)
        for index in indices:
            connect(positive(int(index)), output, 1.15 / float(len(indices)))
        return output

    antE = sensoryAggregate(context['idx_ant_touch'], 1)
    antI = sensoryAggregate(context['idx_ant_touch'], -1)
    postE = sensoryAggregate(context['idx_post_touch'], 1)
    postI = sensoryAggregate(context['idx_post_touch'], -1)
    cueHigh = positive(int(context['idx_cue'][0]))
    cueLow = positive(int(context['idx_cue'][1]))
    cueKeep = positive(int(context['idx_cue_b'][0]))
    cueSwap = positive(int(context['idx_cue_b'][1]))
    keepReset = new(-1, -65.0, -40.0, 0.8, 20.0)
    connect(cueKeep, keepReset, 1.15)

    def latch(trigger, reset=-1):
        first = new(1, -65.0, -40.0, 0.8, 50.0)
        second = new(1, -65.0, -40.0, 0.8, 50.0)
        inhibitory = new(-1, -65.0, -40.0, 0.8, 25.0)
        connect(first, second, 1.3)
        connect(second, first, 1.3)
        connect(trigger, first, 1.0)
        connect(trigger, second, 1.0)
        connect(first, inhibitory, 1.2)
        if reset >= 0:
            connect(reset, first, 3.0)
            connect(reset, second, 3.0)
            connect(reset, inhibitory, 3.0)
        return first, inhibitory

    highE, highI = latch(cueHigh)
    lowE, lowI = latch(cueLow)
    swapE, swapI = latch(cueSwap, keepReset)

    def blockedGate(source, blocker, sign=1, tau=20.0):
        output = new(sign, -65.0, -40.0, 0.8, tau)
        connect(source, output, 1.15)
        connect(blocker, output, 3.0)
        return output

    def conjunction(first, second, sign=1):
        output = new(sign, -70.0, -40.0, 0.8, 20.0)
        connect(first, output, 0.55)
        connect(second, output, 0.55)
        return output

    def disjunction(first, second, sign=1, tau=20.0):
        output = new(sign, -65.0, -40.0, 0.8, tau)
        connect(first, output, 1.15)
        connect(second, output, 1.15)
        return output

    seenE, seenI = latch(antE, postI)
    armSetter = blockedGate(seenE, antI)
    armedE, armedI = latch(armSetter, postI)
    burstSetter = conjunction(armedE, antE)
    burstE, burstI = latch(burstSetter, postI)

    targetHighE = blockedGate(highE, burstI, 1, 40.0)
    targetHighI = blockedGate(highE, burstI, -1, 40.0)
    targetLowE = disjunction(lowE, burstE, 1, 40.0)
    targetLowI = disjunction(lowE, burstE, -1, 40.0)

    # Offset the cued comparator levels to compensate for the moving nose's
    # derivative contribution and the observed concentration undershoot.
    for target, excitatory, inhibitory in [(0.85, targetHighE, targetHighI), (0.23, targetLowE, targetLowI)]:
        shift = 12.0 * (targetDefault - target)
        connect(excitatory, saltL, shift / (-saltVoltageL))
        connect(inhibitory, saltR, shift / (80.0 + saltVoltageR))

    defaultE = new(1, -35.0, -40.0, 0.8, 40.0, 15.0)
    defaultI = new(-1, -35.0, -40.0, 0.8, 40.0, 15.0)
    for output in [defaultE, defaultI]:
        connect(highI, output, 2.0)
        connect(lowI, output, 2.0)
        connect(burstI, output, 2.0)

    noiseRectificationCurrent = 14.2
    connect(defaultI, saltL, noiseRectificationCurrent / (80.0 + parameters['theta'][saltL]))
    connect(defaultI, saltR, noiseRectificationCurrent / (80.0 + parameters['theta'][saltR]))

    relayWeight = 1.2
    relayVoltage = -65.0 / (1.0 + relayWeight * saltOperatingRelease)
    relayThreshold = relayVoltage - float(np.log(9.0)) / 0.8
    enoughL = new(-1, -65.0, relayThreshold, 0.8, 150.0)
    enoughR = new(-1, -65.0, relayThreshold, 0.8, 150.0)
    connect(saltOutL, enoughL, relayWeight)
    connect(saltOutR, enoughR, relayWeight)

    # Remembered cues select the two-sensor set-point circuit. In the default
    # state, noisy rectified ON/OFF signals instead feed a rising-salt pathway.
    connect(defaultI, enoughL, 3.0)
    connect(defaultI, enoughR, 3.0)
    chemOperatingRelease = 0.58
    chemRelayVoltage = -65.0 / (1.0 + relayWeight * chemOperatingRelease)
    chemRelayThreshold = chemRelayVoltage - float(np.log(24.0)) / 0.8
    chemotaxisI = new(-1, -65.0, chemRelayThreshold, 0.8, 250.0)
    connect(saltOutL, chemotaxisI, relayWeight)
    connect(highI, chemotaxisI, 3.0)
    connect(lowI, chemotaxisI, 3.0)
    connect(burstI, chemotaxisI, 3.0)

    keepAnt = blockedGate(antE, swapI)
    keepPost = blockedGate(postE, swapI)
    swapAnt = conjunction(antE, swapE)
    swapPost = conjunction(postE, swapE)
    reverseE = disjunction(keepAnt, swapPost, 1)
    reverseI = disjunction(keepAnt, swapPost, -1)
    accelerateE = disjunction(keepPost, swapAnt, 1)
    accelerateI = disjunction(keepPost, swapAnt, -1)

    forwardThreshold = -40.0 - float(np.log(0.65 / 0.35)) / 0.25
    backwardThreshold = -60.0 - float(np.log(0.05 / 0.95)) / 0.30
    for index in context['idx_motor_fwd']:
        index = int(index)
        tune(index, -40.0, forwardThreshold, 0.25, 60.0)
        connect(reverseI, index, 2.0)
        connect(accelerateE, index, 0.9)
        connect(defaultE, index, 0.16)
    for index in context['idx_motor_bwd']:
        index = int(index)
        tune(index, -60.0, backwardThreshold, 0.30, 60.0)
        connect(reverseE, index, 1.5)
        connect(accelerateI, index, 1.0)

    ventralSlope = float(np.log(49.0)) / 15.0
    for index in context['idx_motor_ventral']:
        tune(int(index), -60.0, -45.0, ventralSlope, 80.0)
    for index in context['idx_motor_dorsal']:
        index = int(index)
        tune(index, -35.0, -45.0, 0.8, 80.0, 15.0)
        connect(enoughL, index, 0.51)
        connect(enoughR, index, 0.51)
        connect(targetLowI, index, 0.04)
        connect(chemotaxisI, index, 1.02)

    parameters['input_gain'] = np.where(np.asarray(context['input_mask'], dtype=np.bool_), parameters['input_gain'], 0.0)
    edges = sorted(chemical.keys())
    return {
        'parameters': parameters,
        'signs': signs,
        'chem_sources': np.array([edge[0] for edge in edges], dtype=np.int32),
        'chem_destinations': np.array([edge[1] for edge in edges], dtype=np.int32),
        'chem_weights': np.array([chemical[edge] for edge in edges], dtype=np.float64),
        'gap_u': np.zeros(0, dtype=np.int32),
        'gap_v': np.zeros(0, dtype=np.int32),
        'gap_weights': np.zeros(0, dtype=np.float64)
    }
