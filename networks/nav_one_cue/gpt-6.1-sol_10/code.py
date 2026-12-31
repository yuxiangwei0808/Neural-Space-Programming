def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'])
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    parameters = {
        'tau_m': np.full(n, 20.0),
        'e_leak': np.full(n, -65.0),
        'theta': np.full(n, -40.0),
        'beta': np.full(n, 0.8),
        'input_gain': np.zeros(n),
        'bias': np.zeros(n)
    }
    occupied = []
    sources = []
    destinations = []
    weights = []
    groups = []

    def take(sign, count):
        result = []
        for wanted in (sign, 0):
            for item in context['idx_interneurons']:
                cell = int(item)
                if len(result) < count and cell not in occupied and int(fixed[cell]) == wanted:
                    result.append(cell)
                    occupied.append(cell)
                    signs[cell] = sign
        return result

    def make(sign=1, leak=-65.0, threshold=-40.0, slope=0.8, tau=20.0, bias=0.0):
        cell = take(sign, 1)[0]
        parameters['e_leak'][cell] = leak
        parameters['theta'][cell] = threshold
        parameters['beta'][cell] = slope
        parameters['tau_m'][cell] = tau
        parameters['bias'][cell] = bias
        return cell

    def connect(source, destination, weight):
        sources.append(int(source))
        destinations.append(int(destination))
        weights.append(float(weight))

    def relay(source, sign=1, weight=2.0, tau=20.0):
        cell = make(sign=sign, tau=tau)
        connect(source, cell, weight)
        return cell

    def inhibitory(source):
        return relay(source, sign=-1)

    def inverse(source):
        suppression = inhibitory(source)
        cell = make(leak=-35.0, bias=15.0)
        connect(suppression, cell, 2.0)
        return cell

    def gate(positive, negative=()):
        cell = make()
        count = len(positive)
        amount = 2.0 if count == 1 else 0.625 / (float(count) - 0.5)
        for source in positive:
            connect(source, cell, amount)
        for source in negative:
            connect(source, cell, 4.0)
        return cell

    def either(positive):
        cell = make()
        for source in positive:
            connect(source, cell, 2.0)
        return cell

    def latch(setCells, resetCells=()):
        first = make(tau=50.0)
        second = make(tau=50.0)
        connect(first, second, 2.0)
        connect(second, first, 2.0)
        for source in setCells:
            connect(source, first, 1.4)
            connect(source, second, 1.4)
        for source in resetCells:
            connect(source, first, 5.0)
            connect(source, second, 5.0)
        return [first, second]

    def chain(source, family):
        cells = []
        current = source
        for step in range(8):
            current = relay(current)
            cells.append(current)
        groups.append({'family': family, 'cells': cells})
        return current

    def memoryRing(source, family):
        cells = take(1, 8)
        for position in range(8):
            parameters['tau_m'][cells[position]] = 50.0
            connect(cells[position], cells[(position + 1) % 8], 2.0)
            connect(source, cells[position], 2.0)
        groups.append({'family': family, 'cells': cells})
        return cells

    for collection in (context['idx_ant_touch'], context['idx_post_touch'], context['idx_cue']):
        for item in collection:
            cell = int(item)
            parameters['input_gain'][cell] = 60.0
            if int(fixed[cell]) == 0:
                signs[cell] = 1

    saltCells = [int(item) for item in context['idx_salt']]
    for side in range(2):
        cell = saltCells[side]
        parameters['e_leak'][cell] = -60.0
        parameters['theta'][cell] = -50.0
        parameters['beta'][cell] = 0.1
        parameters['tau_m'][cell] = 250.0
        parameters['input_gain'][cell] = 60.0
        if int(fixed[cell]) == 0:
            signs[cell] = 1 if side == 0 else -1

    def positiveInput(source):
        if int(signs[source]) == 1:
            return source
        opposite = make(leak=-35.0, bias=15.0)
        connect(source, opposite, 2.0)
        return inverse(opposite)

    anteriorInputs = [positiveInput(int(item)) for item in context['idx_ant_touch']]
    posteriorInputs = [positiveInput(int(item)) for item in context['idx_post_touch']]
    cueInputs = [positiveInput(int(item)) for item in context['idx_cue']]
    rawAnterior = either(anteriorInputs)
    rawPosterior = either(posteriorInputs)
    tonic = make(leak=-35.0, bias=15.0)

    locomotorSupport = chain(tonic, 'F1')
    highMemoryCells = memoryRing(cueInputs[0], 'F2')
    lowMemoryCells = memoryRing(cueInputs[1], 'F3')
    highMemory = highMemoryCells[7]
    lowMemory = lowMemoryCells[7]
    anteriorCommand = chain(rawAnterior, 'F4')
    posteriorCommand = chain(rawPosterior, 'F4')
    posteriorReset = chain(rawPosterior, 'F5')
    interruptionGuard = chain(tonic, 'F6')
    cueMemory = latch(cueInputs)[0]
    defaultMode = inverse(cueMemory)
    defaultDrive = gate([defaultMode, locomotorSupport])

    saltReadout = []
    saltProxy = []
    for source in saltCells:
        if int(signs[source]) == -1:
            saltReadout.append(source)
            saltProxy.append(False)
        else:
            cell = make(sign=-1, threshold=-40.0, slope=0.1, tau=30.0)
            connect(source, cell, 2.0)
            saltReadout.append(cell)
            saltProxy.append(True)

    def rawState(level, noisy=False):
        shift = 0.235 if noisy else 0.0
        factor = 0.98 if noisy else 1.0
        value = 1.0 / (1.0 + np.exp(-factor * (-1.0 + 6.0 * (level + shift))))
        derivative = 6.0 * factor * value * (1.0 - value)
        return [value, derivative]

    def saltState(level, side, noisy=False):
        state = rawState(level, noisy)
        value = state[0]
        derivative = state[1]
        if saltProxy[side]:
            denominator = 1.0 + 2.0 * value
            voltage = -65.0 / denominator
            output = 1.0 / (1.0 + np.exp(-0.1 * (voltage + 40.0)))
            derivative = 0.1 * output * (1.0 - output) * 130.0 * derivative / (denominator * denominator)
            value = output
        return [value, derivative]

    def saltValue(level, side):
        return saltState(level, side)[0]

    def lessThan(level, side):
        comparison = make(leak=-35.0, threshold=-50.0, tau=100.0, bias=15.0)
        connect(saltReadout[side], comparison, 1.0 / saltValue(level, side))
        return relay(comparison, weight=1.25)

    levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.96]
    concentrationBits = []
    for level in levels:
        setSignal = lessThan(0.2 * (1.0 - level - 0.015), 1)
        resetSignal = lessThan(0.2 * (level - 0.015), 0)
        resetInhibition = inhibitory(resetSignal)
        concentrationBits.append(latch([setSignal], [resetInhibition])[0])
    concentrationInhibition = [inhibitory(concentrationBits[position]) for position in range(9)]

    counterOff = inverse(rawAnterior)
    firstTap = latch([rawAnterior])[0]
    firstGap = latch([gate([firstTap, counterOff])])[0]
    secondTap = latch([gate([firstGap, rawAnterior])])[0]
    secondGap = latch([gate([secondTap, counterOff])])[0]
    thirdTap = gate([secondGap, rawAnterior])
    burstCommand = chain(thirdTap, 'F5')
    resetBurst = inhibitory(posteriorReset)
    burstMemory = latch([burstCommand], [resetBurst])[0]

    guardInhibition = inhibitory(interruptionGuard)
    unprotectedTouch = gate([rawAnterior], [guardInhibition])
    memoryErasure = inhibitory(unprotectedTouch)
    for cell in highMemoryCells:
        connect(memoryErasure, cell, 5.0)
    for cell in lowMemoryCells:
        connect(memoryErasure, cell, 5.0)

    lowMode = either([lowMemory, burstMemory])
    lowInhibition = inhibitory(lowMode)
    highMode = make(leak=-35.0, bias=15.0)
    connect(lowInhibition, highMode, 2.0)
    highInhibition = inhibitory(highMode)

    highOrbit = gate([highMemory, concentrationBits[7]], [lowInhibition])
    belowLow = inverse(concentrationBits[1])
    lowOrbit = gate([lowMode, belowLow])
    orbitCommand = either([highOrbit, lowOrbit])

    favorableHigh = make(leak=-35.0, threshold=-50.0, tau=80.0, bias=15.0)
    favorableLow = make(leak=-35.0, threshold=-50.0, tau=80.0, bias=15.0)
    highScale = 0.94 / saltValue(0.19, 1)
    lowScale = 0.94 / saltValue(0.01, 0)
    connect(saltReadout[1], favorableHigh, highScale)
    connect(saltReadout[0], favorableLow, lowScale)
    for position in range(9):
        level = levels[position]
        previous = level - 0.05
        following = level + 0.05
        highDifference = saltValue(0.2 * (1.0 - previous), 1) - saltValue(0.2 * (1.0 - following), 1)
        lowDifference = saltValue(0.2 * following, 0) - saltValue(0.2 * previous, 0)
        connect(concentrationInhibition[position], favorableHigh, highScale * highDifference)
        connect(concentrationBits[position], favorableLow, 0.6 * lowScale * lowDifference)
    favorableHighAmplified = relay(favorableHigh, weight=1.25)
    favorableLowAmplified = relay(favorableLow, weight=1.25)
    adverseHigh = inverse(favorableHighAmplified)
    adverseLow = inverse(favorableLowAmplified)
    selectedHigh = gate([adverseHigh], [lowInhibition])
    selectedLow = gate([adverseLow], [highInhibition])
    searchCommand = either([selectedHigh, selectedLow])
    filteredSearch = searchCommand
    for stage in range(4):
        filteredSearch = relay(filteredSearch, tau=250.0)
    cuedSearch = gate([cueMemory, filteredSearch])

    positiveSalt = saltCells[0]
    nativePositiveSalt = int(signs[positiveSalt]) == 1
    if not nativePositiveSalt:
        firstAnalog = make(leak=-35.0, threshold=-50.0, slope=0.1, bias=15.0)
        connect(positiveSalt, firstAnalog, 1.0)
        secondAnalog = make(sign=-1, threshold=-40.0, slope=0.1)
        connect(firstAnalog, secondAnalog, 2.0)
        positiveSalt = make(leak=-35.0, threshold=-50.0, slope=0.1, bias=15.0)
        connect(secondAnalog, positiveSalt, 1.0)

    def positiveSaltState(level, noisy=False):
        state = rawState(level, noisy)
        value = state[0]
        derivative = state[1]
        if not nativePositiveSalt:
            denominator = 1.0 + value
            voltage = (-20.0 - 80.0 * value) / denominator
            output = 1.0 / (1.0 + np.exp(-0.1 * (voltage + 50.0)))
            derivative = -6.0 * output * (1.0 - output) * derivative / (denominator * denominator)
            value = output
            denominator = 1.0 + 2.0 * value
            voltage = -65.0 / denominator
            output = 1.0 / (1.0 + np.exp(-0.1 * (voltage + 40.0)))
            derivative = 13.0 * output * (1.0 - output) * derivative / (denominator * denominator)
            value = output
            denominator = 1.0 + value
            voltage = (-20.0 - 80.0 * value) / denominator
            output = 1.0 / (1.0 + np.exp(-0.1 * (voltage + 50.0)))
            derivative = -6.0 * output * (1.0 - output) * derivative / (denominator * denominator)
            value = output
        return [value, derivative]

    referenceSlope = rawState(0.1, True)[1]
    positiveSlope = positiveSaltState(0.1, True)[1]
    negativeSlope = saltState(0.1, 1, True)[1]
    positiveWeight = min(50.0, 2.0 * referenceSlope / positiveSlope)
    negativeWeight = min(50.0, (10.0 / 3.0) * referenceSlope / negativeSlope)
    defaultFavorable = make(leak=-65.0, threshold=-50.0, tau=250.0, bias=15.0)
    connect(positiveSalt, defaultFavorable, positiveWeight)
    connect(saltReadout[1], defaultFavorable, negativeWeight)
    referencePositive = positiveSaltState(0.15, True)[0]
    referenceNegative = saltState(0.05, 1, True)[0]
    referenceCurrent = 50.0 * positiveWeight * referencePositive - 30.0 * negativeWeight * referenceNegative
    if referenceCurrent > 0.0:
        tonicNegative = inhibitory(tonic)
        connect(tonicNegative, defaultFavorable, referenceCurrent / 30.0)
    if referenceCurrent < 0.0:
        connect(tonic, defaultFavorable, -referenceCurrent / 50.0)
    defaultAmplified = relay(defaultFavorable, weight=1.25)
    defaultAdverse = inverse(defaultAmplified)
    defaultFiltered = defaultAdverse
    for stage in range(2):
        defaultFiltered = relay(defaultFiltered, tau=80.0)
    defaultSearch = gate([defaultDrive, defaultFiltered])

    reversal = anteriorCommand
    for stage in range(3):
        reversal = relay(reversal, tau=250.0)
    reversalInhibition = inhibitory(reversal)

    for item in context['idx_motor_fwd']:
        cell = int(item)
        parameters['e_leak'][cell] = -65.0
        parameters['theta'][cell] = -40.0
        parameters['beta'][cell] = 0.2
        parameters['tau_m'][cell] = 40.0
        parameters['bias'][cell] = 0.0
        connect(tonic, cell, 0.78)
        connect(locomotorSupport, cell, 0.03)
        connect(defaultDrive, cell, 0.10)
        connect(burstMemory, cell, 0.08)
        connect(posteriorCommand, cell, 1.0)
        connect(reversalInhibition, cell, 2.0)

    for item in context['idx_motor_bwd']:
        cell = int(item)
        parameters['e_leak'][cell] = -65.0
        parameters['theta'][cell] = -50.0
        parameters['beta'][cell] = 0.2
        parameters['tau_m'][cell] = 40.0
        parameters['bias'][cell] = 0.0
        connect(reversal, cell, 0.25)

    for item in context['idx_motor_dorsal']:
        cell = int(item)
        parameters['e_leak'][cell] = -65.0
        parameters['theta'][cell] = -50.0
        parameters['beta'][cell] = 0.2
        parameters['tau_m'][cell] = 40.0
        parameters['bias'][cell] = 0.0
        connect(tonic, cell, 0.030)
        connect(cuedSearch, cell, 0.80)
        connect(defaultSearch, cell, 0.80)
        connect(orbitCommand, cell, 0.80)

    for item in context['idx_motor_ventral']:
        cell = int(item)
        parameters['e_leak'][cell] = -65.0
        parameters['theta'][cell] = -50.0
        parameters['beta'][cell] = 0.2
        parameters['tau_m'][cell] = 40.0
        parameters['bias'][cell] = 0.0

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
