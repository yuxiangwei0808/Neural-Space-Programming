def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    mask = np.asarray(context['input_mask'], dtype=np.bool_)
    parameters = {
        'tau_m': np.full(n, 100.0),
        'e_leak': np.full(n, -65.0),
        'theta': np.full(n, -40.0),
        'beta': np.full(n, 0.8),
        'input_gain': np.zeros(n),
        'bias': np.zeros(n)
    }
    motorList = []
    for key in ('idx_motor_fwd', 'idx_motor_bwd', 'idx_motor_dorsal', 'idx_motor_ventral'):
        for cell in context[key]:
            motorList.append(int(cell))
    motorSet = set(motorList)
    reserved = set(motorList + [i for i in range(n) if bool(mask[i])])
    hidden = [i for i in range(n) if i not in reserved]
    positivePool = [i for i in hidden if int(fixed[i]) == 1]
    negativePool = [i for i in hidden if int(fixed[i]) == -1]
    freePool = [i for i in hidden if int(fixed[i]) == 0]
    cursor = {'positive': 0, 'negative': 0, 'free': 0}
    sources = []
    destinations = []
    weights = []
    gapU = []
    gapV = []
    gapWeights = []

    def node(sign=1, tau=60.0, leak=-65.0, threshold=-40.0, slope=0.8, offset=0.0):
        if sign == 1 and cursor['positive'] < len(positivePool):
            cell = positivePool[cursor['positive']]
            cursor['positive'] += 1
        elif sign == -1 and cursor['negative'] < len(negativePool):
            cell = negativePool[cursor['negative']]
            cursor['negative'] += 1
        else:
            cell = freePool[cursor['free']]
            cursor['free'] += 1
        signs[cell] = sign
        parameters['tau_m'][cell] = tau
        parameters['e_leak'][cell] = leak
        parameters['theta'][cell] = threshold
        parameters['beta'][cell] = slope
        parameters['bias'][cell] = offset
        return cell

    def chemical(source, destination, weight):
        sources.append(int(source))
        destinations.append(int(destination))
        weights.append(float(weight))

    def electrical(a, b, weight):
        gapU.append(int(a))
        gapV.append(int(b))
        gapWeights.append(float(weight))

    def either(cells, tau=60.0):
        result = node(1, tau)
        for cell in cells:
            chemical(cell, result, 1.2)
        return result

    def both(a, b, tau=60.0):
        result = node(1, tau)
        chemical(a, result, 0.42)
        chemical(b, result, 0.42)
        return result

    def inhibitory(cell, tau=30.0):
        result = node(-1, tau)
        chemical(cell, result, 1.2)
        return result

    def veto(cell, inhibitor, tau=60.0):
        result = node(1, tau)
        chemical(cell, result, 1.2)
        chemical(inhibitor, result, 5.0)
        return result

    def latch(trigger, reset=None):
        a = node(1, 100.0)
        b = node(1, 100.0)
        chemical(a, b, 1.2)
        chemical(b, a, 1.2)
        chemical(trigger, a, 1.3)
        chemical(trigger, b, 1.3)
        if reset is not None:
            chemical(reset, a, 6.0)
            chemical(reset, b, 6.0)
        return (a, b)

    def amplifier(cell, tau=80.0):
        result = node(1, tau, -75.0, -40.0, 0.8, -5.0)
        chemical(cell, result, 2.0)
        return result

    def positiveSensor(cell):
        cell = int(cell)
        if int(signs[cell]) == 1:
            return cell
        complement = node(-1, 20.0, -35.0, -45.0, 0.8, 15.0)
        result = node(1, 20.0, -65.0, -60.0, 0.8, 15.0)
        chemical(cell, complement, 3.0)
        chemical(complement, result, 3.0)
        return result

    for key in ('idx_ant_touch', 'idx_post_touch', 'idx_cue', 'idx_cue_b'):
        for cell in context[key]:
            cell = int(cell)
            parameters['tau_m'][cell] = 20.0
            parameters['e_leak'][cell] = -65.0
            parameters['theta'][cell] = -40.0
            parameters['beta'][cell] = 0.8
            parameters['bias'][cell] = 0.0
            parameters['input_gain'][cell] = 60.0

    tonicE = node(1, 20.0, -35.0, -45.0, 0.8, 15.0)
    tonicI = node(-1, 20.0, -35.0, -45.0, 0.8, 15.0)
    cueHigh = positiveSensor(context['idx_cue'][0])
    cueLow = positiveSensor(context['idx_cue'][1])
    cueSwap = positiveSensor(context['idx_cue_b'][1])
    memoryHigh = latch(cueHigh)[0]
    memoryLow = latch(cueLow)[0]
    memorySwap = latch(cueSwap)[0]
    swapI = inhibitory(memorySwap)

    anterior = node(1, 35.0)
    posterior = node(1, 35.0)
    for cell in context['idx_ant_touch']:
        chemical(positiveSensor(cell), anterior, 1.3 / len(context['idx_ant_touch']))
    for cell in context['idx_post_touch']:
        chemical(positiveSensor(cell), posterior, 1.3 / len(context['idx_post_touch']))
    anteriorI = inhibitory(anterior, 20.0)
    posteriorI = inhibitory(posterior, 20.0)

    reverseKeep = veto(anterior, swapI, 35.0)
    reverseSwap = both(posterior, memorySwap, 35.0)
    accelerateKeep = veto(posterior, swapI, 35.0)
    accelerateSwap = both(anterior, memorySwap, 35.0)
    reverse = either([reverseKeep, reverseSwap], 30.0)
    reverseI = inhibitory(reverse, 20.0)
    accelerate = either([accelerateKeep, accelerateSwap], 30.0)
    accelerateI = inhibitory(accelerate, 20.0)

    firstTap = latch(anterior, posteriorI)[0]
    firstOff = veto(firstTap, anteriorI, 100.0)
    readySecond = latch(firstOff, posteriorI)[0]
    secondOn = both(anterior, readySecond, 45.0)
    secondTap = latch(secondOn, posteriorI)[0]
    secondOff = veto(secondTap, anteriorI, 100.0)
    readyThird = latch(secondOff, posteriorI)[0]
    thirdOn = both(anterior, readyThird, 45.0)
    burstMemory = latch(thirdOn, posteriorI)[0]

    lowMode = either([memoryLow, burstMemory])
    lowModeI = inhibitory(lowMode)
    cuedMode = either([memoryHigh, memoryLow])
    cuedModeI = inhibitory(cuedMode)

    saltE = []
    saltI = []
    for original in context['idx_salt']:
        original = int(original)
        parameters['tau_m'][original] = 100.0
        parameters['e_leak'][original] = -41.875
        parameters['theta'][original] = -40.0
        parameters['beta'][original] = 0.1
        parameters['bias'][original] = 0.0
        parameters['input_gain'][original] = 60.0
        exc = node(1, 100.0, -41.875, -40.0, 0.1)
        inh = node(-1, 100.0, -41.875, -40.0, 0.1)
        electrical(original, exc, 5.0)
        electrical(original, inh, 5.0)
        electrical(exc, inh, 5.0)
        saltE.append(exc)
        saltI.append(inh)

    basisCount = 17
    spacing = 2.0
    if len(hidden) < 177:
        basisCount = 15
    if len(hidden) < 165:
        basisCount = 13
        spacing = 2.5
    if len(hidden) < 153:
        basisCount = 11
        spacing = 3.0
    plusA = []
    plusB = []
    plusI = []
    minusA = []
    minusB = []
    minusI = []
    for j in range(basisCount):
        threshold = -40.0 + spacing * (j - (basisCount - 1) / 2.0)
        plusA.append(node(1, 250.0, -40.0, threshold, 0.8))
        plusB.append(node(1, 250.0, -40.0, threshold, 0.8))
        plusI.append(node(-1, 250.0, -40.0, threshold, 0.8))
        minusA.append(node(1, 250.0, -40.0, threshold, 0.8))
        minusB.append(node(1, 250.0, -40.0, threshold, 0.8))
        minusI.append(node(-1, 250.0, -40.0, threshold, 0.8))

    sensoryWeight = 0.02
    epsilon = 0.0125
    recurrentWeight = (1.0 + sensoryWeight - epsilon) / (80.0 / spacing - basisCount)
    for target in plusA + plusB + plusI:
        for j in range(basisCount):
            source = plusA[j]
            if source == target:
                source = plusB[j]
            chemical(source, target, recurrentWeight)
            chemical(minusI[j], target, recurrentWeight)
        chemical(saltE[0], target, sensoryWeight)
        chemical(saltI[1], target, sensoryWeight)
    for target in minusA + minusB + minusI:
        for j in range(basisCount):
            source = minusA[j]
            if source == target:
                source = minusB[j]
            chemical(source, target, recurrentWeight)
            chemical(plusI[j], target, recurrentWeight)
        chemical(saltE[1], target, sensoryWeight)
        chemical(saltI[0], target, sensoryWeight)

    def aboveConcentration(concentration):
        result = node(1, 80.0, -40.0, -40.0, 0.8)
        for j in range(basisCount):
            chemical(plusA[j], result, 1.0)
            chemical(minusI[j], result, 1.0)
        displacement = 12.0 * (concentration - 0.5)
        if displacement > 0.0:
            chemical(tonicI, result, 2.0 * displacement / spacing)
        elif displacement < 0.0:
            chemical(tonicE, result, -2.0 * displacement / spacing)
        return amplifier(result, 80.0)

    aboveHigh = aboveConcentration(0.80)
    aboveLow = aboveConcentration(0.18)
    highRepel = both(memoryHigh, aboveHigh)
    chemical(lowModeI, highRepel, 5.0)
    lowRepel = both(lowMode, aboveLow)
    repel = either([highRepel, lowRepel], 45.0)
    repelI = inhibitory(repel, 25.0)

    gradientWeight = 6.0
    cancellationWeight = gradientWeight * 0.1875 * spacing / 24.0
    gradientBias = 150.0 * gradientWeight * 0.008
    positiveGradient = node(1, 180.0, -40.0, -40.0, 0.8, gradientBias)
    negativeGradient = node(1, 180.0, -40.0, -40.0, 0.8, gradientBias)
    chemical(saltE[0], positiveGradient, gradientWeight)
    chemical(saltI[1], positiveGradient, gradientWeight)
    chemical(saltE[1], negativeGradient, gradientWeight)
    chemical(saltI[0], negativeGradient, gradientWeight)
    for j in range(basisCount):
        chemical(minusA[j], positiveGradient, cancellationWeight)
        chemical(plusI[j], positiveGradient, cancellationWeight)
        chemical(plusA[j], negativeGradient, cancellationWeight)
        chemical(minusI[j], negativeGradient, cancellationWeight)
    uphillBad = amplifier(negativeGradient, 250.0)
    downhillBad = amplifier(positiveGradient, 250.0)
    attractionTurn = veto(uphillBad, repelI, 60.0)
    repulsionTurn = both(downhillBad, repel, 60.0)
    turn = either([attractionTurn, repulsionTurn], 70.0)
    turnI = inhibitory(turn, 40.0)

    forwardSet = set([int(i) for i in context['idx_motor_fwd']])
    backwardSet = set([int(i) for i in context['idx_motor_bwd']])
    dorsalSet = set([int(i) for i in context['idx_motor_dorsal']])
    ventralSet = set([int(i) for i in context['idx_motor_ventral']])
    for cell in sorted(motorSet):
        forward = cell in forwardSet and cell not in backwardSet
        backward = cell in backwardSet and cell not in forwardSet
        if forward:
            baseline = 0.85
        elif backward:
            baseline = 0.03
        else:
            baseline = 0.5
        voltage = -40.0 + np.log(baseline / (1.0 - baseline)) / 0.25
        leak = float(np.clip(voltage, -75.0, -35.0))
        parameters['tau_m'][cell] = 60.0
        parameters['e_leak'][cell] = leak
        parameters['theta'][cell] = -40.0
        parameters['beta'][cell] = 0.25
        parameters['bias'][cell] = voltage - leak
        parameters['input_gain'][cell] = 0.0
        headSign = int(cell in dorsalSet) - int(cell in ventralSet)
        targetRelease = baseline
        if headSign > 0:
            if forward:
                targetRelease = 0.98
            elif backward:
                targetRelease = 0.55
            else:
                targetRelease = 0.92
        elif headSign < 0:
            if forward:
                targetRelease = 0.20
            elif backward:
                targetRelease = 0.003
            else:
                targetRelease = 0.08
        if headSign != 0:
            targetVoltage = -40.0 + np.log(targetRelease / (1.0 - targetRelease)) / 0.25
            if targetVoltage > voltage:
                chemical(turn, cell, voltage / targetVoltage - 1.0)
            elif targetVoltage < voltage:
                chemical(turnI, cell, (voltage - targetVoltage) / (targetVoltage + 80.0))
        if forward:
            cueVoltage = -40.0 + np.log(0.55 / 0.45) / 0.25
            chemical(cuedModeI, cell, (voltage - cueVoltage) / (cueVoltage + 80.0))
            chemical(reverseI, cell, 5.0)
            chemical(accelerate, cell, 4.0)
        elif backward:
            chemical(reverse, cell, 3.0)
            chemical(accelerateI, cell, 5.0)

    for cell in range(n):
        if not bool(mask[cell]):
            parameters['input_gain'][cell] = 0.0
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
