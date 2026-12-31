def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed == -1, -1, 1).astype(np.int8)
    parameters = {
        'tau_m': np.full(n, 20.0),
        'e_leak': np.full(n, -60.0),
        'theta': np.full(n, -35.0),
        'beta': np.full(n, 0.8),
        'input_gain': np.zeros(n),
        'bias': np.zeros(n)
    }
    occupied = np.asarray(context['input_mask'], dtype=np.bool_).copy()
    motorKeys = ['idx_motor_fwd', 'idx_motor_bwd', 'idx_motor_dorsal', 'idx_motor_ventral']
    for key in motorKeys:
        for value in context[key]:
            occupied[int(value)] = True
    sources = []
    destinations = []
    weights = []
    gapU = []
    gapV = []
    gapWeights = []

    def configure(cell, tau, leak, threshold, slope, offset):
        parameters['tau_m'][cell] = tau
        parameters['e_leak'][cell] = leak
        parameters['theta'][cell] = threshold
        parameters['beta'][cell] = slope
        parameters['bias'][cell] = offset

    def make(sign, tau=20.0, leak=-60.0, threshold=-35.0, slope=0.8, offset=0.0):
        for preference in range(2):
            for cell in range(n):
                compatible = (preference == 0 and int(fixed[cell]) == sign) or (preference == 1 and int(fixed[cell]) not in (-1, 1))
                if not occupied[cell] and compatible:
                    occupied[cell] = True
                    signs[cell] = sign
                    configure(cell, tau, leak, threshold, slope, offset)
                    return cell

    def connect(source, destination, weight):
        if source != destination and weight > 0.0:
            sources.append(int(source))
            destinations.append(int(destination))
            weights.append(float(min(50.0, weight)))

    def either(inputs, sign=1):
        cell = make(sign)
        for source in inputs:
            connect(source, cell, 2.0)
        return cell

    def both(first, second, sign=1):
        cell = make(sign)
        connect(first, cell, 0.5)
        connect(second, cell, 0.5)
        return cell

    def negate(inhibitorySource, sign=1):
        cell = make(sign, 20.0, -35.0, -45.0, 0.8, 10.0)
        connect(inhibitorySource, cell, 2.0)
        return cell

    def veto(positiveSource, inhibitorySource, sign=1):
        cell = make(sign)
        connect(positiveSource, cell, 2.0)
        connect(inhibitorySource, cell, 4.0)
        return cell

    def memory(setters, resetter=None):
        first = make(1, 50.0)
        second = make(1, 50.0)
        connect(first, second, 1.4)
        connect(second, first, 1.4)
        for setter in setters:
            connect(setter, first, 2.0)
            connect(setter, second, 2.0)
        if resetter is not None:
            connect(resetter, first, 5.0)
            connect(resetter, second, 5.0)
        return [first, second]

    def digital(cell):
        cell = int(cell)
        configure(cell, 20.0, -60.0, -35.0, 0.8, 0.0)
        parameters['input_gain'][cell] = 60.0
        if int(fixed[cell]) != -1:
            signs[cell] = 1
            return cell
        inverse = negate(cell, -1)
        return negate(inverse, 1)

    def saltPair(cell):
        cell = int(cell)
        if int(fixed[cell]) not in (-1, 1):
            signs[cell] = 1
        configure(cell, 20.0, -60.0, -56.4, 1.0 / 12.0, 0.0)
        parameters['input_gain'][cell] = 60.0
        companion = make(-int(signs[cell]), 20.0, -60.0, -57.6, 0.125, 0.0)
        gapU.append(cell)
        gapV.append(companion)
        gapWeights.append(2.0)
        if int(signs[cell]) == 1:
            return [cell, companion]
        return [companion, cell]

    for value in context['idx_motor_fwd']:
        configure(int(value), 20.0, -40.0, -40.0, 0.2, 9.0)
    for value in context['idx_motor_bwd']:
        configure(int(value), 20.0, -60.0, -40.0, 0.4, 0.0)
    for value in context['idx_motor_ventral']:
        configure(int(value), 20.0, -65.0, -30.0, 0.8, 0.0)
    for value in context['idx_motor_dorsal']:
        configure(int(value), 20.0, -60.0, -35.0, 0.8, 0.0)

    saltLeft = saltPair(context['idx_salt'][0])
    saltRight = saltPair(context['idx_salt'][1])
    anteriorInputs = [digital(cell) for cell in context['idx_ant_touch']]
    posteriorInputs = [digital(cell) for cell in context['idx_post_touch']]
    cueHigh = digital(context['idx_cue'][0])
    cueLow = digital(context['idx_cue'][1])
    cueKeep = digital(context['idx_cue_b'][0])
    cueSwap = digital(context['idx_cue_b'][1])

    anterior = either(anteriorInputs)
    anteriorInhibitory = either(anteriorInputs, -1)
    posterior = either(posteriorInputs)
    posteriorInhibitory = either(posteriorInputs, -1)

    highMemory = memory([cueHigh])
    lowMemory = memory([cueLow])
    swapMemory = memory([cueSwap])
    swapInhibitory = either([swapMemory[0]], -1)
    keep = negate(swapInhibitory)

    reverseAnterior = both(anterior, keep)
    reversePosterior = both(posterior, swapMemory[0])
    acceleratePosterior = both(posterior, keep)
    accelerateAnterior = both(anterior, swapMemory[0])
    reversal = either([reverseAnterior, reversePosterior])
    reversalInhibitory = either([reverseAnterior, reversePosterior], -1)
    acceleration = either([acceleratePosterior, accelerateAnterior])

    for value in context['idx_motor_fwd']:
        cell = int(value)
        connect(reversalInhibitory, cell, 5.0)
        connect(acceleration, cell, 3.0)
    for value in context['idx_motor_bwd']:
        connect(reversal, int(value), 2.0)

    firstTap = memory([anterior], posteriorInhibitory)
    firstGapSignal = make(1, 250.0)
    connect(firstTap[0], firstGapSignal, 2.0)
    connect(anteriorInhibitory, firstGapSignal, 4.0)
    firstGap = memory([firstGapSignal], posteriorInhibitory)
    secondTapSignal = both(firstGap[0], anterior)
    secondTap = memory([secondTapSignal], posteriorInhibitory)
    secondGapSignal = make(1, 250.0)
    connect(secondTap[0], secondGapSignal, 2.0)
    connect(anteriorInhibitory, secondGapSignal, 4.0)
    secondGap = memory([secondGapSignal], posteriorInhibitory)
    thirdTapSignal = both(secondGap[0], anterior)
    burstMemory = memory([thirdTapSignal], posteriorInhibitory)

    lowGoal = either([lowMemory[0], burstMemory[0]])
    lowGoalInhibitory = either([lowMemory[0], burstMemory[0]], -1)
    highGoalInhibitory = veto(highMemory[0], lowGoalInhibitory, -1)
    notLowGoal = negate(lowGoalInhibitory, -1)

    opponent = make(1, 250.0, -40.0, -40.0, 0.6, 0.0)
    connect(saltRight[0], opponent, 1.0)
    connect(saltLeft[1], opponent, 1.0)
    connect(lowGoalInhibitory, opponent, 4.0)

    lowOpponent = make(1, 250.0, -35.0, -40.0, 0.8, 8.0)
    connect(saltRight[0], lowOpponent, 0.35)
    connect(saltLeft[1], lowOpponent, 1.0)
    connect(notLowGoal, lowOpponent, 4.0)

    def opponentAt(concentration):
        left = 1.0 / (1.0 + np.exp(-0.6 * (concentration - 0.5)))
        difference = 2.0 * left - 1.0
        return 1.0 / (1.0 + np.exp(12.0 * difference))

    def lowOpponentAt(concentration):
        left = 1.0 / (1.0 + np.exp(-0.6 * (concentration - 0.5)))
        right = 1.0 - left
        voltage = (-27.0 - 80.0 * left) / (1.0 + 0.35 * right + left)
        return 1.0 / (1.0 + np.exp(-0.8 * (voltage + 40.0)))

    def headVoltage(angle):
        release = angle / 0.9
        return -35.0 + np.log(release / (1.0 - release)) / 0.8

    defaultVoltage = headVoltage(0.30)
    steeringWeight = (-60.0 / defaultVoltage - 1.0) / opponentAt(0.99)
    highConcentration = 0.83
    lowConcentration = 0.18
    highRadius = 5.0 * np.sqrt(-2.0 * np.log(highConcentration))
    lowRadius = 5.0 * np.sqrt(-2.0 * np.log(lowConcentration))
    highVoltage = headVoltage(1.0 / (7.2 * highRadius))
    lowVoltage = headVoltage(1.0 / (7.2 * lowRadius))
    highWeight = (-60.0 - highVoltage * (1.0 + steeringWeight * opponentAt(highConcentration))) / (80.0 + highVoltage)
    lowWeight = (-60.0 - lowVoltage * (1.0 + steeringWeight * lowOpponentAt(lowConcentration))) / (80.0 + lowVoltage)

    for value in context['idx_motor_dorsal']:
        cell = int(value)
        connect(opponent, cell, steeringWeight)
        connect(lowOpponent, cell, steeringWeight)
        connect(highGoalInhibitory, cell, highWeight)
        connect(lowGoalInhibitory, cell, lowWeight)

    parameters['input_gain'] = np.where(np.asarray(context['input_mask'], dtype=np.bool_), parameters['input_gain'], 0.0)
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
