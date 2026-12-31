def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed == -1, -1, 1).astype(np.int8)
    parameters = {
        'tau_m': np.full(n, 100.0),
        'e_leak': np.full(n, -65.0),
        'theta': np.full(n, -45.0),
        'beta': np.full(n, 0.2),
        'input_gain': np.zeros(n),
        'bias': np.zeros(n)
    }
    occupied = np.asarray(context['input_mask'], dtype=np.bool_).copy()
    motorKeys = ['idx_motor_fwd', 'idx_motor_bwd', 'idx_motor_dorsal', 'idx_motor_ventral']
    for key in motorKeys:
        for index in context[key]:
            occupied[int(index)] = True
    edges = {}

    def connect(source, destination, weight):
        pair = (int(source), int(destination))
        edges[pair] = edges.get(pair, 0.0) + float(weight)

    def configure(index, leak=-65.0, threshold=-45.0, slope=0.8, tau=20.0, bias=0.0):
        index = int(index)
        parameters['e_leak'][index] = leak
        parameters['theta'][index] = threshold
        parameters['beta'][index] = slope
        parameters['tau_m'][index] = tau
        parameters['bias'][index] = bias
        return index

    def cell(sign=1, leak=-65.0, threshold=-45.0, slope=0.8, tau=20.0):
        candidates = [i for i in range(n) if not occupied[i] and fixed[i] != -sign]
        index = candidates[0]
        occupied[index] = True
        signs[index] = sign
        configure(index, leak, threshold, slope, tau)
        return index

    def relay(source, sign=1, tau=20.0):
        destination = cell(sign=sign, tau=tau)
        connect(source, destination, 1.0)
        return destination

    def either(sources, tau=20.0):
        destination = cell(tau=tau)
        for source in sources:
            connect(source, destination, 1.0)
        return destination

    def both(first, second, tau=20.0):
        destination = cell(threshold=-27.0, tau=tau)
        connect(first, destination, 1.0)
        connect(second, destination, 1.0)
        return destination

    def complement(inhibitor, tau=20.0):
        destination = cell(leak=-35.0, threshold=-50.0, tau=tau)
        connect(inhibitor, destination, 3.0)
        return destination

    def memory(setters, resetters, setWeight=1.2, resetWeight=4.0):
        first = cell(threshold=-40.0, tau=50.0)
        second = cell(threshold=-40.0, tau=50.0)
        connect(first, second, 1.4)
        connect(second, first, 1.4)
        for setter in setters:
            connect(setter, first, setWeight)
            connect(setter, second, setWeight)
        for resetter in resetters:
            connect(resetter, first, resetWeight)
            connect(resetter, second, resetWeight)
        return first

    saltA = int(context['idx_salt'][0])
    saltB = int(context['idx_salt'][1])
    for index in [saltA, saltB]:
        configure(index, threshold=-59.0, slope=0.8, tau=100.0)
        parameters['input_gain'][index] = 60.0

    for key in ['idx_ant_touch', 'idx_post_touch', 'idx_cue', 'idx_cue_b']:
        for index in context[key]:
            configure(index, threshold=-40.0, slope=0.8, tau=20.0)
            parameters['input_gain'][int(index)] = 60.0

    cueHigh = int(context['idx_cue'][0])
    cueLow = int(context['idx_cue'][1])
    cueKeep = int(context['idx_cue_b'][0])
    cueSwap = int(context['idx_cue_b'][1])

    highReset = relay(cueHigh, sign=-1)
    rememberedLow = memory([cueLow], [highReset])
    rememberedCue = memory([cueHigh, cueLow], [])
    keepReset = relay(cueKeep, sign=-1)
    rememberedSwap = memory([cueSwap], [keepReset])
    swapInhibitor = relay(rememberedSwap, sign=-1)
    rememberedKeep = complement(swapInhibitor)

    goalReady = rememberedCue
    for stage in range(3):
        destination = cell(threshold=-40.0, slope=0.8, tau=250.0)
        connect(goalReady, destination, 1.0)
        goalReady = destination

    anterior = either([int(i) for i in context['idx_ant_touch']])
    posterior = either([int(i) for i in context['idx_post_touch']])
    posteriorReset = relay(posterior, sign=-1)

    delayedAnterior = anterior
    for stage in range(6):
        destination = cell(threshold=-57.0, slope=0.8, tau=250.0)
        connect(delayedAnterior, destination, 0.4)
        delayedAnterior = destination
    repeatedAnterior = both(anterior, delayedAnterior)
    burstMemory = memory([repeatedAnterior], [posteriorReset])

    lowMode = either([rememberedLow, burstMemory])
    lowInhibitor = relay(lowMode, sign=-1)
    highMode = complement(lowInhibitor)
    highInhibitor = relay(highMode, sign=-1)

    anteriorKeep = both(anterior, rememberedKeep)
    posteriorSwap = both(posterior, rememberedSwap)
    posteriorKeep = both(posterior, rememberedKeep)
    anteriorSwap = both(anterior, rememberedSwap)
    reverseCommand = either([anteriorKeep, posteriorSwap])
    accelerateCommand = either([posteriorKeep, anteriorSwap])
    reverseInhibitor = relay(reverseCommand, sign=-1)

    cueInhibitor = relay(rememberedCue, sign=-1)
    uncued = complement(cueInhibitor)
    uncuedInhibitor = relay(uncued, sign=-1)
    for index in [saltA, saltB]:
        connect(uncued, index, 2.3625)
        connect(uncuedInhibitor, index, 6.6375)

    saltAInhibitor = cell(sign=-1, threshold=-65.0 / 1.5, slope=0.16, tau=80.0)
    saltBInhibitor = cell(sign=-1, threshold=-65.0 / 1.5, slope=0.16, tau=80.0)
    connect(saltA, saltAInhibitor, 1.0)
    connect(saltB, saltBInhibitor, 1.0)

    assayTurn = cell(threshold=-38.0, slope=0.8, tau=40.0)
    connect(saltB, assayTurn, 3.0)
    connect(saltAInhibitor, assayTurn, 3.0)
    connect(lowInhibitor, assayTurn, 4.0)
    connect(uncued, assayTurn, 0.95)
    connect(cueInhibitor, assayTurn, 4.0)

    highTurn = cell(threshold=-38.0, slope=0.8, tau=80.0)
    connect(saltB, highTurn, 3.0)
    connect(saltA, highTurn, 1.2)
    connect(saltAInhibitor, highTurn, 3.0)
    connect(lowInhibitor, highTurn, 4.0)
    connect(uncuedInhibitor, highTurn, 4.0)

    # A recurrent turn latch survives the transient sensory improvement
    # caused by rotating the nose. Delayed inhibition ends the turn.
    turnReset = cell(sign=-1, threshold=-45.0, slope=0.8, tau=20.0)
    turnHold = memory(
        [highTurn],
        [turnReset, lowInhibitor, uncuedInhibitor],
        setWeight=2.4,
        resetWeight=6.0
    )
    delayedTurn = turnHold
    for stage in range(10):
        destination = cell(threshold=-40.0, slope=0.8, tau=250.0)
        connect(delayedTurn, destination, 1.0)
        delayedTurn = destination
    connect(delayedTurn, turnReset, 1.0)
    highTurnOutputs = [assayTurn, highTurn, turnHold]

    lowTurn = cell(threshold=-38.0, slope=0.8, tau=40.0)
    connect(saltA, lowTurn, 3.0)
    connect(saltBInhibitor, lowTurn, 3.0)
    connect(highInhibitor, lowTurn, 4.0)

    def lowSaltSignal(source, cut, weight=4.0):
        rawCut = 1.0 / (1.0 + np.exp(-0.8 * (12.0 * cut - 6.0)))
        threshold = -65.0 / (1.0 + weight * rawCut) + np.log(5.0) / 0.8
        above = cell(sign=-1, threshold=threshold, slope=0.8, tau=100.0)
        connect(source, above, weight)
        below = complement(above, tau=80.0)
        return below

    # Capture slightly earlier while retaining room for nose excursions.
    lowConcentration = lowSaltSignal(saltA, 0.18)
    highConcentration = lowSaltSignal(saltB, 0.17)
    highGoalEligible = both(highConcentration, highMode, tau=100.0)
    highGoalSet = both(highGoalEligible, goalReady, tau=100.0)
    lowGoalEligible = both(lowConcentration, lowMode, tau=100.0)
    lowGoalSet = both(lowGoalEligible, goalReady, tau=100.0)

    highLost = lowSaltSignal(saltA, 0.70, weight=2.0)
    lowLost = lowSaltSignal(saltB, 0.70, weight=2.0)
    highLostInhibitor = relay(highLost, sign=-1)
    lowLostInhibitor = relay(lowLost, sign=-1)
    highGoal = memory([highGoalSet], [lowInhibitor, highLostInhibitor])
    lowGoal = memory([lowGoalSet], [highInhibitor, lowLostInhibitor])

    for index in context['idx_motor_fwd']:
        index = configure(index, leak=-35.0, threshold=-38.0, slope=0.2, tau=20.0)
        connect(reverseInhibitor, index, 4.0)
        connect(accelerateCommand, index, 1.5)

    for index in context['idx_motor_bwd']:
        index = configure(index, leak=-65.0, threshold=-45.0, slope=0.4, tau=20.0)
        connect(reverseCommand, index, 2.0)

    for index in context['idx_motor_dorsal']:
        index = configure(index, leak=-65.0, threshold=-45.0, slope=0.6, tau=30.0)
        for source in highTurnOutputs:
            connect(source, index, 1.5)
        connect(lowTurn, index, 1.5)
        connect(highGoal, index, 1.5)
        connect(lowGoal, index, 1.5)

    for index in context['idx_motor_ventral']:
        configure(index, leak=-65.0, threshold=-45.0, slope=0.6, tau=30.0)

    pairs = list(edges.keys())
    return {
        'parameters': parameters,
        'signs': signs,
        'chem_sources': np.array([pair[0] for pair in pairs], dtype=np.int32),
        'chem_destinations': np.array([pair[1] for pair in pairs], dtype=np.int32),
        'chem_weights': np.array([edges[pair] for pair in pairs], dtype=np.float64),
        'gap_u': np.zeros(0, dtype=np.int32),
        'gap_v': np.zeros(0, dtype=np.int32),
        'gap_weights': np.zeros(0, dtype=np.float64)
    }
