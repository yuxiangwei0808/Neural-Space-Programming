def build(context):
    n = 302
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    tau = np.full(n, 50.0)
    leak = np.full(n, -65.0)
    theta = np.full(n, -40.0)
    beta = np.full(n, 0.8)
    gain = np.zeros(n)
    bias = np.zeros(n)
    sources = []
    destinations = []
    weights = []
    gapU = []
    gapV = []
    gapW = []

    motorList = []
    for key in ('idx_motor_fwd', 'idx_motor_bwd', 'idx_motor_dorsal', 'idx_motor_ventral'):
        for index in context[key]:
            motorList.append(int(index))
    motorList = sorted(set(motorList))
    motorArray = np.asarray(motorList, dtype=np.int32)
    reserved = set(list(np.flatnonzero(context['input_mask'])) + motorList)
    positivePool = [i for i in range(n) if i not in reserved and fixed[i] == 1]
    negativePool = [i for i in range(n) if i not in reserved and fixed[i] == -1]
    flexiblePool = [i for i in range(n) if i not in reserved and fixed[i] == 0]
    cursors = [0, 0, 0]

    def cell(sign, duration=30.0, resting=-60.0):
        if sign == 1 and cursors[0] < len(positivePool):
            index = positivePool[cursors[0]]
            cursors[0] += 1
        elif sign == -1 and cursors[1] < len(negativePool):
            index = negativePool[cursors[1]]
            cursors[1] += 1
        else:
            index = flexiblePool[cursors[2]]
            cursors[2] += 1
        signs[index] = sign
        tau[index] = duration
        leak[index] = max(-75.0, min(-35.0, resting))
        bias[index] = resting - leak[index]
        theta[index] = -40.0
        beta[index] = 0.8
        gain[index] = 0.0
        return index

    def connect(source, destination, weight):
        if source != destination and weight > 0.0:
            sources.append(int(source))
            destinations.append(int(destination))
            weights.append(float(weight))

    def relay(source, sign=1, weight=1.2, duration=20.0):
        result = cell(sign, duration)
        connect(source, result, weight)
        return result

    def conjunction(first, second):
        result = cell(1, 20.0)
        connect(first, result, 0.34)
        connect(second, result, 0.34)
        return result

    def memory(driver, reset=-1):
        first = cell(1, 50.0)
        second = cell(1, 50.0)
        connect(first, second, 0.9)
        connect(second, first, 0.9)
        connect(driver, first, 0.9)
        connect(driver, second, 0.9)
        if reset >= 0:
            connect(reset, first, 3.0)
            connect(reset, second, 3.0)
        return first

    def binaryInput(index):
        index = int(index)
        tau[index] = 20.0
        leak[index] = -65.0
        bias[index] = 0.0
        theta[index] = -40.0
        beta[index] = 0.8
        gain[index] = 60.0
        if signs[index] == 1:
            return index
        complement = cell(-1, 20.0, -20.0)
        result = cell(1, 20.0, -20.0)
        connect(index, complement, 1.5)
        connect(complement, result, 1.5)
        return result

    # Electrical partners supply both Dale polarities of each salt signal.
    # Their release curves match under closed-form steady voltage division.
    def saltInput(index):
        index = int(index)
        partner = cell(-int(signs[index]), 250.0)
        tau[index] = 250.0
        leak[index] = -65.0
        bias[index] = 0.0
        gain[index] = 60.0
        theta[index] = -65.0 + 6.0 * 4.0 / 7.0
        beta[index] = 0.22
        leak[partner] = -65.0
        bias[partner] = 0.0
        theta[partner] = -65.0 + 6.0 * 3.0 / 7.0
        beta[partner] = 0.22 * 4.0 / 3.0
        gapU.append(index)
        gapV.append(partner)
        gapW.append(3.0)
        if signs[index] == 1:
            return (index, partner)
        return (partner, index)

    saltLeft, saltLeftNegative = saltInput(context['idx_salt'][0])
    saltRight, saltRightNegative = saltInput(context['idx_salt'][1])
    anteriorInputs = [binaryInput(i) for i in context['idx_ant_touch']]
    posteriorInputs = [binaryInput(i) for i in context['idx_post_touch']]
    highInput = binaryInput(context['idx_cue'][0])
    lowInput = binaryInput(context['idx_cue'][1])
    keepInput = binaryInput(context['idx_cue_b'][0])
    swapInput = binaryInput(context['idx_cue_b'][1])

    anterior = cell(1, 20.0)
    posterior = cell(1, 20.0)
    for index in anteriorInputs:
        connect(index, anterior, 1.2 / len(anteriorInputs))
    for index in posteriorInputs:
        connect(index, posterior, 1.2 / len(posteriorInputs))
    posteriorReset = relay(posterior, -1)

    highMemory = memory(highInput)
    lowMemory = memory(lowInput)
    keepReset = relay(keepInput, -1)
    swapMemory = memory(swapInput, keepReset)
    swapNegative = relay(swapMemory, -1)
    keepState = cell(1, 20.0, -20.0)
    connect(swapNegative, keepState, 1.5)

    # Independently remembered cue B routes the two physical touch sites.
    reverseAnterior = conjunction(anterior, keepState)
    reversePosterior = conjunction(posterior, swapMemory)
    acceleratePosterior = conjunction(posterior, keepState)
    accelerateAnterior = conjunction(anterior, swapMemory)
    reverseCommand = cell(1, 20.0)
    accelerateCommand = cell(1, 20.0)
    connect(reverseAnterior, reverseCommand, 1.0)
    connect(reversePosterior, reverseCommand, 1.0)
    connect(acceleratePosterior, accelerateCommand, 1.0)
    connect(accelerateAnterior, accelerateCommand, 1.0)

    # Rising-edge counter with recurrent storage and delayed eligibility.
    delayedAnterior = cell(1, 250.0)
    connect(anterior, delayedAnterior, 1.2)
    delayedAnteriorNegative = relay(delayedAnterior, -1, 1.3)
    anteriorEdge = cell(1, 20.0)
    connect(anterior, anteriorEdge, 1.0)
    connect(delayedAnteriorNegative, anteriorEdge, 3.0)
    firstCount = memory(anteriorEdge, posteriorReset)
    firstReady = cell(1, 250.0)
    connect(firstCount, firstReady, 0.65)
    secondEvent = conjunction(anteriorEdge, firstReady)
    secondCount = memory(secondEvent, posteriorReset)
    secondReady = cell(1, 250.0)
    connect(secondCount, secondReady, 0.65)
    thirdEvent = conjunction(anteriorEdge, secondReady)
    burstMemory = memory(thirdEvent, posteriorReset)

    lowMode = cell(1, 20.0)
    connect(lowMemory, lowMode, 1.0)
    connect(burstMemory, lowMode, 1.0)
    lowModeNegative = relay(lowMode, -1)
    cuedNegative = cell(-1, 20.0)
    connect(highMemory, cuedNegative, 1.0)
    connect(lowMemory, cuedNegative, 1.0)

    # Both sensory signals must clear the tonic levels at the target.
    saltSlope = 12.0 * 0.22 * 4.0 / 7.0

    def targetProgress(target):
        leftThreshold = 1.0 / (1.0 + np.exp(-saltSlope * (target - 0.5)))
        rightThreshold = 1.0 / (1.0 + np.exp(-saltSlope * (0.5 - target)))
        leftComparator = cell(1, 30.0)
        rightComparator = cell(1, 30.0)
        connect(saltLeft, leftComparator, 0.5 / leftThreshold)
        connect(saltRight, rightComparator, 0.5 / rightThreshold)
        leftSharp = relay(leftComparator, 1, 1.0)
        rightSharp = relay(rightComparator, 1, 1.0)
        return conjunction(leftSharp, rightSharp)

    highProgress = targetProgress(0.80)
    lowProgress = targetProgress(0.20)
    selectedHigh = conjunction(highProgress, highMemory)
    connect(lowModeNegative, selectedHigh, 2.0)
    selectedLow = conjunction(lowProgress, lowMode)

    # Uncued chemotaxis uses opponent sensing to reject common rectified noise.
    # At v = -40, its equilibrium boundary is 80*(sLeft-sRight) = 15.
    # Requiring stronger opponent evidence limits tonic-salt-driven straight
    # runs near the source. Cue memories suppress this branch during episodes.
    standardComparator = cell(1, 80.0, -55.0)
    connect(saltLeft, standardComparator, 2.0)
    connect(saltRightNegative, standardComparator, 2.0)
    standardSharp = relay(standardComparator, 1, 1.0)
    selectedStandard = relay(standardSharp, 1, 1.0)
    connect(cuedNegative, selectedStandard, 2.0)
    connect(lowModeNegative, selectedStandard, 2.0)

    progress = cell(1, 20.0)
    connect(selectedHigh, progress, 1.0)
    connect(selectedLow, progress, 1.0)
    connect(selectedStandard, progress, 1.0)
    progressNegative = relay(progress, -1)

    # Motor commands provide matched excitation and inhibition.
    reversePositive = relay(reverseCommand, 1)
    reverseNegative = relay(reverseCommand, -1)
    acceleratePositive = relay(accelerateCommand, 1)
    accelerateNegative = relay(accelerateCommand, -1)
    straightPositive = relay(progress, 1)
    straightNegative = relay(progress, -1)
    turnPositive = cell(1, 20.0, -20.0)
    turnNegative = cell(-1, 20.0, -20.0)
    for index in (straightPositive, straightNegative):
        connect(reverseNegative, index, 3.0)
        connect(accelerateNegative, index, 3.0)
    for index in (turnPositive, turnNegative):
        connect(progressNegative, index, 1.5)
        connect(reverseNegative, index, 1.5)
        connect(accelerateNegative, index, 1.5)

    # Static closed-form projection onto possibly overlapping motor readouts.
    forwardReadout = np.zeros(n)
    dorsalReadout = np.zeros(n)
    for index in context['idx_motor_fwd']:
        forwardReadout[int(index)] += 1.0 / len(context['idx_motor_fwd'])
    for index in context['idx_motor_bwd']:
        forwardReadout[int(index)] -= 1.0 / len(context['idx_motor_bwd'])
    for index in context['idx_motor_dorsal']:
        dorsalReadout[int(index)] += 1.0 / len(context['idx_motor_dorsal'])
    for index in context['idx_motor_ventral']:
        dorsalReadout[int(index)] -= 1.0 / len(context['idx_motor_ventral'])
    ff = float(np.sum(forwardReadout * forwardReadout))
    dd = float(np.sum(dorsalReadout * dorsalReadout))
    fd = float(np.sum(forwardReadout * dorsalReadout))
    determinant = ff * dd - fd * fd

    def motorProfile(forward, dorsal):
        if determinant > 0.000000000001:
            first = (forward * dd - dorsal * fd) / determinant
            second = (dorsal * ff - forward * fd) / determinant
        else:
            first = forward / max(ff, 0.000000000001)
            second = 0.0
        deviation = first * forwardReadout + second * dorsalReadout
        peak = float(np.max(np.abs(deviation[motorArray])))
        scale = min(1.0, 0.49 / max(peak, 0.000000000001))
        return np.clip(0.5 + scale * deviation, 0.01, 0.99)

    straightProfile = motorProfile(0.72, 0.0)
    turnProfile = motorProfile(0.60, 0.98)
    reverseProfile = motorProfile(-0.80, 0.0)
    accelerateProfile = motorProfile(0.98, 0.0)
    profiles = [turnProfile, straightProfile, reverseProfile, accelerateProfile]
    statePositive = [turnPositive, straightPositive, reversePositive, acceleratePositive]
    stateNegative = [turnNegative, straightNegative, reverseNegative, accelerateNegative]

    for index in motorList:
        theta[index] = -45.0
        beta[index] = 0.25
        tau[index] = 60.0
        release = float(straightProfile[index])
        baseline = -45.0 + float(np.log(release / (1.0 - release))) / 0.25
        leak[index] = max(-75.0, min(-35.0, baseline))
        bias[index] = baseline - leak[index]
        for state in range(4):
            release = float(profiles[state][index])
            voltage = -45.0 + float(np.log(release / (1.0 - release))) / 0.25
            inhibition = (baseline - 7.0 * voltage) / 80.0
            excitation = 6.0 - inhibition
            connect(statePositive[state], index, excitation)
            connect(stateNegative[state], index, inhibition)

    gain = np.where(np.asarray(context['input_mask'], dtype=np.bool_), gain, 0.0)
    return {
        'parameters': {
            'tau_m': tau,
            'e_leak': leak,
            'theta': theta,
            'beta': beta,
            'input_gain': gain,
            'bias': bias
        },
        'signs': signs,
        'chem_sources': np.asarray(sources, dtype=np.int32),
        'chem_destinations': np.asarray(destinations, dtype=np.int32),
        'chem_weights': np.asarray(weights, dtype=np.float64),
        'gap_u': np.asarray(gapU, dtype=np.int32),
        'gap_v': np.asarray(gapV, dtype=np.int32),
        'gap_weights': np.asarray(gapW, dtype=np.float64)
    }
