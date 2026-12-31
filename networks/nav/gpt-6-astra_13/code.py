def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'])
    inputMask = np.asarray(context['input_mask'], dtype=np.bool_)
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    parameters = {
        'tau_m': np.full(n, 50.0),
        'e_leak': np.full(n, -60.0),
        'theta': np.full(n, -40.0),
        'beta': np.full(n, 0.8),
        'input_gain': np.zeros(n),
        'bias': np.zeros(n)
    }
    sources = []
    destinations = []
    weights = []
    gapU = []
    gapV = []
    gapWeights = []
    occupied = np.zeros(n, dtype=np.bool_)
    forward = [int(x) for x in context['idx_motor_fwd']]
    backward = [int(x) for x in context['idx_motor_bwd']]
    dorsal = [int(x) for x in context['idx_motor_dorsal']]
    ventral = [int(x) for x in context['idx_motor_ventral']]
    motors = sorted(set(forward + backward + dorsal + ventral))
    for cell in np.flatnonzero(inputMask):
        occupied[int(cell)] = True
    for cell in motors:
        occupied[cell] = True

    def configure(cell, base=-60.0, threshold=-40.0, slope=0.8, tau=50.0):
        leak = max(-75.0, min(-35.0, base))
        parameters['e_leak'][cell] = leak
        parameters['bias'][cell] = base - leak
        parameters['theta'][cell] = threshold
        parameters['beta'][cell] = slope
        parameters['tau_m'][cell] = tau

    def allocate(polarity=1, base=-60.0, threshold=-40.0, slope=0.8, tau=50.0):
        candidates = [j for j in range(n) if not occupied[j] and fixed[j] == polarity]
        if len(candidates) == 0:
            candidates = [j for j in range(n) if not occupied[j] and fixed[j] == 0]
        cell = int(candidates[0])
        occupied[cell] = True
        signs[cell] = polarity
        configure(cell, base, threshold, slope, tau)
        return cell

    def connect(source, destination, weight):
        if source != destination and weight > 0.0:
            sources.append(int(source))
            destinations.append(int(destination))
            weights.append(float(min(50.0, weight)))

    def gap(first, second, weight=1.0):
        gapU.append(int(first))
        gapV.append(int(second))
        gapWeights.append(float(weight))

    def positiveInput(cell):
        cell = int(cell)
        configure(cell, -65.0, -38.0, 0.8, 20.0)
        parameters['input_gain'][cell] = 60.0 if inputMask[cell] else 0.0
        if signs[cell] == 1:
            return cell
        inverse = allocate(-1, -35.0, -45.0, 0.8, 20.0)
        result = allocate(1, -35.0, -45.0, 0.8, 20.0)
        connect(cell, inverse, 2.0)
        connect(inverse, result, 2.0)
        return result

    def relay(inputs, polarity=1, weight=1.5, tau=20.0):
        result = allocate(polarity, -60.0, -40.0, 0.8, tau)
        for source in inputs:
            connect(source, result, weight)
        return result

    def conjunction(first, second, polarity=1):
        result = allocate(polarity, -85.0, -35.0, 0.8, 20.0)
        connect(first, result, 1.0)
        connect(second, result, 1.0)
        return result

    def exceptGate(signal, inhibitor, base=-60.0):
        result = allocate(1, base, -40.0, 0.8, 20.0)
        connect(signal, result, 1.5)
        connect(inhibitor, result, 3.0)
        return result

    def memory(setters, resetters):
        first = allocate(1, -60.0, -40.0, 0.8, 60.0)
        second = allocate(1, -60.0, -40.0, 0.8, 60.0)
        connect(first, second, 1.5)
        connect(second, first, 1.5)
        for source in setters:
            connect(source, first, 1.5)
            connect(source, second, 1.5)
        for source in resetters:
            connect(source, first, 3.0)
            connect(source, second, 3.0)
        return [first, second]

    anteriorInputs = [positiveInput(x) for x in context['idx_ant_touch']]
    posteriorInputs = [positiveInput(x) for x in context['idx_post_touch']]
    cueHigh = positiveInput(context['idx_cue'][0])
    cueLow = positiveInput(context['idx_cue'][1])
    cueKeep = positiveInput(context['idx_cue_b'][0])
    cueSwap = positiveInput(context['idx_cue_b'][1])
    anterior = relay(anteriorInputs, 1, 1.5 / len(anteriorInputs))
    anteriorInhibitory = relay(anteriorInputs, -1, 1.5 / len(anteriorInputs))
    posterior = relay(posteriorInputs, 1, 1.5 / len(posteriorInputs))
    posteriorInhibitory = relay(posteriorInputs, -1, 1.5 / len(posteriorInputs))
    highMemory = memory([cueHigh], [])
    lowMemory = memory([cueLow], [])
    keepReset = relay([cueKeep], -1)
    swapMemory = memory([cueSwap], [keepReset])
    swapInhibitory = relay([swapMemory[0]], -1)

    # Short eligibility bridges separate taps; recurrence retains their effect.
    delayedAnterior = relay([anterior], 1, 1.5, 250.0)
    fallingEdge = exceptGate(delayedAnterior, anteriorInhibitory)
    eligibility = allocate(1, -60.0, -50.0, 0.8, 250.0)
    connect(fallingEdge, eligibility, 3.0)
    repeatedTap = conjunction(anterior, eligibility)
    burstMemory = memory([repeatedTap], [posteriorInhibitory])
    burstInhibitory = relay([burstMemory[0]], -1)
    highTarget = exceptGate(highMemory[0], burstInhibitory)
    lowTarget = relay([lowMemory[0], burstMemory[0]])

    ordinaryReverse = exceptGate(anterior, swapInhibitory)
    ordinaryAccelerate = exceptGate(posterior, swapInhibitory)
    swappedReverse = conjunction(posterior, swapMemory[0])
    swappedAccelerate = conjunction(anterior, swapMemory[0])
    reverseExcitatory = relay([ordinaryReverse, swappedReverse], 1)
    reverseInhibitory = relay([ordinaryReverse, swappedReverse], -1)
    accelerateExcitatory = relay([ordinaryAccelerate, swappedAccelerate], 1)
    accelerateInhibitory = relay([ordinaryAccelerate, swappedAccelerate], -1)

    saltCells = [int(x) for x in context['idx_salt']]
    saltPairs = []
    for cell in saltCells:
        configure(cell, -60.0, -54.0, 0.2, 250.0)
        parameters['input_gain'][cell] = 60.0 if inputMask[cell] else 0.0
        if signs[cell] == 1:
            positive = allocate(1, -60.0, -40.0, 0.15, 40.0)
            negative = allocate(-1, -60.0, -40.0, 0.15, 40.0)
            connect(cell, positive, 1.0)
            connect(cell, negative, 1.0)
        else:
            inverse = allocate(-1, -20.0, -40.0, 0.15, 40.0)
            connect(cell, inverse, 1.0)
            positive = allocate(1, -20.0, -40.0, 0.15, 40.0)
            negative = allocate(-1, -20.0, -40.0, 0.15, 40.0)
            connect(inverse, positive, 1.0)
            connect(inverse, negative, 1.0)
        gap(positive, negative, 1.0)
        saltPairs.append([positive, negative])

    def copiedRelease(cell, concentration):
        sensory = 1.0 / (1.0 + np.exp(-0.2 * (-60.0 + 12.0 * concentration + 54.0)))
        if signs[cell] == 1:
            voltage = -60.0 / (1.0 + sensory)
            return 1.0 / (1.0 + np.exp(-0.15 * (voltage + 40.0)))
        voltage = (-20.0 - 80.0 * sensory) / (1.0 + sensory)
        intermediate = 1.0 / (1.0 + np.exp(-0.15 * (voltage + 40.0)))
        voltage = (-20.0 - 80.0 * intermediate) / (1.0 + intermediate)
        return 1.0 / (1.0 + np.exp(-0.15 * (voltage + 40.0)))

    def belowThreshold(inhibitorySource, threshold):
        comparator = allocate(1, -20.0, -55.0, 0.8, 50.0)
        connect(inhibitorySource, comparator, 1.4 / threshold)
        return relay([comparator], 1, 1.0, 40.0)

    highUpper = belowThreshold(saltPairs[1][1], copiedRelease(saltCells[1], 0.18))
    highLower = belowThreshold(saltPairs[0][1], copiedRelease(saltCells[0], 0.78))
    lowUpper = belowThreshold(saltPairs[1][1], copiedRelease(saltCells[1], 0.78))
    lowLower = belowThreshold(saltPairs[0][1], copiedRelease(saltCells[0], 0.18))
    descendHigh = conjunction(highUpper, highTarget)
    descendLow = conjunction(lowUpper, lowTarget)
    ascendHigh = conjunction(highLower, highTarget, -1)
    ascendLow = conjunction(lowLower, lowTarget, -1)
    descending = memory([descendHigh, descendLow], [ascendHigh, ascendLow])
    descendingInhibitory = relay([descending[0]], -1)

    # Static construction of a distributed analogue delay circuit.
    previous = [saltPairs[0][0], saltPairs[0][1], saltPairs[1][0], saltPairs[1][1]]
    fast = []
    for stage in range(17):
        coupling = 1.0 / 7.0 if stage == 0 else 1.0
        tau = 150.0 if stage == 0 else 250.0
        positiveExcitatory = allocate(1, -40.0, -40.0, 0.1, tau)
        positiveInhibitory = allocate(-1, -40.0, -40.0, 0.1, tau)
        negativeExcitatory = allocate(1, -40.0, -40.0, 0.1, tau)
        negativeInhibitory = allocate(-1, -40.0, -40.0, 0.1, tau)
        current = [positiveExcitatory, positiveInhibitory, negativeExcitatory, negativeInhibitory]
        for destination in [positiveExcitatory, positiveInhibitory]:
            connect(previous[0], destination, coupling)
            connect(previous[3], destination, coupling)
        for destination in [negativeExcitatory, negativeInhibitory]:
            connect(previous[2], destination, coupling)
            connect(previous[1], destination, coupling)
        gap(positiveExcitatory, positiveInhibitory, 1.0)
        gap(negativeExcitatory, negativeInhibitory, 1.0)
        if stage == 0:
            fast = current
        previous = current
    slow = previous
    uphillError = allocate(1, -40.0, -40.0, 0.8, 40.0)
    downhillError = allocate(1, -40.0, -40.0, 0.8, 40.0)
    for source in [fast[2], fast[1], slow[0], slow[3]]:
        connect(source, uphillError, 8.0)
    for source in [fast[0], fast[3], slow[2], slow[1]]:
        connect(source, downhillError, 8.0)
    uphillAmplified = relay([uphillError], 1, 1.0, 40.0)
    downhillAmplified = relay([downhillError], 1, 1.0, 40.0)
    uphillTurn = exceptGate(uphillAmplified, descendingInhibitory, -66.0)
    downhillTurn = conjunction(downhillAmplified, descending[0])
    turnExcitatory = relay([uphillTurn, downhillTurn], 1, 1.5, 40.0)
    turnInhibitory = relay([uphillTurn, downhillTurn], -1, 1.5, 40.0)
    for destination in [turnExcitatory, turnInhibitory]:
        connect(reverseInhibitory, destination, 3.0)
        connect(accelerateInhibitory, destination, 3.0)

    # Cue absence and retained burst state recruit additional forward drive.
    cuePresent = relay([highMemory[0], lowMemory[0]], -1)
    uncuedExcitatory = allocate(1, -35.0, -45.0, 0.8, 40.0)
    connect(cuePresent, uncuedExcitatory, 3.0)
    uncuedInhibitory = relay([uncuedExcitatory], -1)

    speedAxis = np.zeros(n)
    steeringAxis = np.zeros(n)
    for cell in forward:
        speedAxis[cell] += 1.0 / len(forward)
    for cell in backward:
        speedAxis[cell] -= 1.0 / len(backward)
    for cell in dorsal:
        steeringAxis[cell] += 1.0 / len(dorsal)
    for cell in ventral:
        steeringAxis[cell] -= 1.0 / len(ventral)
    speedNorm = float(np.sum(speedAxis * speedAxis))
    steeringNorm = float(np.sum(steeringAxis * steeringAxis))
    overlap = float(np.sum(speedAxis * steeringAxis))
    determinant = speedNorm * steeringNorm - overlap * overlap
    if determinant > 0.000000000001:
        baselineSpeedCoefficient = 0.60 * steeringNorm / determinant
        baselineSteeringCoefficient = -0.60 * overlap / determinant
        turningSpeedCoefficient = (0.60 * steeringNorm - 0.70 * overlap) / determinant
        turningSteeringCoefficient = (0.70 * speedNorm - 0.60 * overlap) / determinant
    else:
        baselineSpeedCoefficient = 0.60 / max(speedNorm, 0.000001)
        baselineSteeringCoefficient = 0.0
        turningSpeedCoefficient = baselineSpeedCoefficient
        turningSteeringCoefficient = 0.70 / max(steeringNorm, 0.000001)
    for cell in motors:
        speedComponent = baselineSpeedCoefficient * speedAxis[cell] + baselineSteeringCoefficient * steeringAxis[cell]
        baselineRelease = max(0.025, min(0.975, 0.5 + speedComponent))
        turningRelease = max(0.025, min(0.975, 0.5 + turningSpeedCoefficient * speedAxis[cell] + turningSteeringCoefficient * steeringAxis[cell]))
        baselineVoltage = -40.0 + float(np.log(baselineRelease / (1.0 - baselineRelease))) / 0.8
        turningVoltage = -40.0 + float(np.log(turningRelease / (1.0 - turningRelease))) / 0.8
        configure(cell, baselineVoltage, -40.0, 0.8, 60.0)
        if turningVoltage > baselineVoltage + 0.00000001:
            conductance = baselineVoltage / turningVoltage - 1.0
            connect(turnExcitatory, cell, conductance)
        if turningVoltage < baselineVoltage - 0.00000001:
            conductance = (baselineVoltage - turningVoltage) / (80.0 + turningVoltage)
            connect(turnInhibitory, cell, conductance)
        # Closed-form motor conductances for two additional operating speeds.
        for excitatory, inhibitory, factor in [(uncuedExcitatory, uncuedInhibitory, 0.76 / 0.60), (burstMemory[0], burstInhibitory, 0.80 / 0.60)]:
            boostedRelease = max(0.025, min(0.975, 0.5 + factor * speedComponent))
            boostedVoltage = -40.0 + float(np.log(boostedRelease / (1.0 - boostedRelease))) / 0.8
            if boostedVoltage > baselineVoltage + 0.00000001:
                connect(excitatory, cell, baselineVoltage / boostedVoltage - 1.0)
            if boostedVoltage < baselineVoltage - 0.00000001:
                connect(inhibitory, cell, (baselineVoltage - boostedVoltage) / (80.0 + boostedVoltage))
        if speedAxis[cell] > 0.00000001:
            connect(reverseInhibitory, cell, 1.5)
            connect(accelerateExcitatory, cell, 0.8)
        if speedAxis[cell] < -0.00000001:
            connect(reverseExcitatory, cell, 1.5)
            connect(accelerateInhibitory, cell, 0.8)

    return {
        'parameters': parameters,
        'signs': signs,
        'chem_sources': np.asarray(sources, dtype=np.int32),
        'chem_destinations': np.asarray(destinations, dtype=np.int32),
        'chem_weights': np.asarray(weights, dtype=np.float64),
        'gap_u': np.asarray(gapU, dtype=np.int32),
        'gap_v': np.asarray(gapV, dtype=np.int32),
        'gap_weights': np.asarray(gapWeights, dtype=np.float64)
    }
