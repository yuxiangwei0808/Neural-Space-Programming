def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    parameters = {
        'tau_m': np.full(n, 100.0),
        'e_leak': np.full(n, -65.0),
        'theta': np.full(n, -25.0),
        'beta': np.full(n, 0.5),
        'input_gain': np.zeros(n),
        'bias': np.zeros(n)
    }
    forward = list(context['idx_motor_fwd'])
    backward = list(context['idx_motor_bwd'])
    dorsal = list(context['idx_motor_dorsal'])
    ventral = list(context['idx_motor_ventral'])
    reserved = list(np.flatnonzero(context['input_mask']))
    for group in (forward, backward, dorsal, ventral):
        for j in group:
            if j not in reserved:
                reserved.append(j)
    used = reserved.copy()
    sources = []
    destinations = []
    weights = []
    gapu = []
    gapv = []
    gapw = []

    def configure(j, leak=-60.0, threshold=-38.0, slope=0.8, tau=30.0, bias=0.0, gain=0.0):
        parameters['e_leak'][j] = leak
        parameters['theta'][j] = threshold
        parameters['beta'][j] = slope
        parameters['tau_m'][j] = tau
        parameters['bias'][j] = bias
        parameters['input_gain'][j] = gain

    def cell(polarity, leak=-60.0, threshold=-38.0, slope=0.8, tau=30.0, bias=0.0):
        for preference in (polarity, 0):
            for j in range(n):
                if j not in used and fixed[j] == preference:
                    used.append(j)
                    signs[j] = polarity
                    configure(j, leak, threshold, slope, tau, bias)
                    return j

    def connect(a, b, weight):
        if a != b and weight > 0.0:
            sources.append(int(a))
            destinations.append(int(b))
            weights.append(float(min(weight, 50.0)))

    def inhibit(source, tau=20.0):
        j = cell(-1, tau=tau)
        connect(source, j, 0.9)
        return j

    def analogInhibit(source, tau=250.0):
        j = cell(-1, threshold=-40.0, slope=0.15, tau=tau)
        connect(source, j, 1.0)
        return j

    def memory(drivers, reset=None, strength=0.9, resetStrength=3.0, tau=40.0):
        a = cell(1, threshold=-40.0, tau=tau)
        b = cell(1, threshold=-40.0, tau=tau)
        connect(a, b, 1.2)
        connect(b, a, 1.2)
        gapu.append(a)
        gapv.append(b)
        gapw.append(0.25)
        for driver in drivers:
            connect(driver, a, strength)
            connect(driver, b, strength)
        if reset is not None:
            connect(reset, a, resetStrength)
            connect(reset, b, resetStrength)
        return (a, b)

    def either(a, b, strength=0.95):
        j = cell(1, tau=20.0)
        connect(a, j, strength)
        connect(b, j, strength)
        return j

    def both(a, b, strength=0.4):
        j = cell(1, tau=20.0)
        connect(a, j, strength)
        connect(b, j, strength)
        return j

    def unless(source, blocker):
        j = cell(1, tau=20.0)
        connect(source, j, 0.9)
        connect(blocker, j, 3.0)
        return j

    for key in ('idx_ant_touch', 'idx_post_touch', 'idx_cue', 'idx_cue_b'):
        for j in context[key]:
            configure(j, leak=-65.0, threshold=-40.0, slope=0.5, tau=20.0, gain=60.0)
    for j in context['idx_salt']:
        configure(j, leak=-60.0, threshold=-54.0, slope=0.15, tau=200.0, gain=60.0)

    motor = sorted(set(forward + backward + dorsal + ventral))
    for j in motor:
        if j in forward:
            threshold = -40.0 - np.log(0.70 / 0.30) / 0.25
            configure(j, leak=-45.0, threshold=threshold, slope=0.25, tau=30.0, bias=5.0)
        else:
            configure(j, leak=-60.0, threshold=-40.0, slope=0.3, tau=30.0)

    tonic = cell(1, leak=-35.0, threshold=-45.0, slope=0.8, tau=20.0, bias=15.0)
    anterior = cell(1, tau=20.0)
    posterior = cell(1, tau=20.0)
    for j in context['idx_ant_touch']:
        connect(j, anterior, 0.95 / len(context['idx_ant_touch']))
    for j in context['idx_post_touch']:
        connect(j, posterior, 0.95 / len(context['idx_post_touch']))

    highMemory = memory([context['idx_cue'][0]])
    lowMemory = memory([context['idx_cue'][1]])
    swapMemory = memory([context['idx_cue_b'][1]])
    swapBlock = inhibit(swapMemory[0])

    anteriorKeep = unless(anterior, swapBlock)
    posteriorKeep = unless(posterior, swapBlock)
    anteriorSwap = both(anterior, swapMemory[0], 0.35)
    posteriorSwap = both(posterior, swapMemory[0], 0.35)
    reverse = either(anteriorKeep, posteriorSwap)
    accelerate = either(posteriorKeep, anteriorSwap)
    reverseBlock = inhibit(reverse)
    accelerateBlock = inhibit(accelerate)
    for j in forward:
        connect(reverseBlock, j, 8.0)
        connect(accelerate, j, 4.0)
    for j in backward:
        connect(reverse, j, 3.0)
        connect(accelerateBlock, j, 4.0)

    delayedAnterior = cell(-1, threshold=-38.0, tau=250.0)
    connect(anterior, delayedAnterior, 0.9)
    onset = cell(1, tau=20.0)
    connect(anterior, onset, 0.95)
    connect(delayedAnterior, onset, 4.0)
    posteriorReset = inhibit(posterior)
    firstTap = memory([onset], posteriorReset, 3.0, 5.0, 20.0)
    firstDelay = cell(1, threshold=-40.0, tau=250.0)
    firstEligible = cell(1, threshold=-40.0, tau=250.0)
    connect(firstTap[0], firstDelay, 1.0)
    connect(firstDelay, firstEligible, 1.0)
    secondOnset = both(onset, firstEligible)
    secondTap = memory([secondOnset], posteriorReset, 3.0, 5.0, 20.0)
    secondDelay = cell(1, threshold=-40.0, tau=250.0)
    secondEligible = cell(1, threshold=-40.0, tau=250.0)
    connect(secondTap[0], secondDelay, 1.0)
    connect(secondDelay, secondEligible, 1.0)
    thirdOnset = both(onset, secondEligible)
    burstMemory = memory([thirdOnset], posteriorReset, 3.0, 5.0, 20.0)
    lowMode = either(lowMemory[0], burstMemory[0])
    lowBlock = inhibit(lowMode)

    left = int(context['idx_salt'][0])
    right = int(context['idx_salt'][1])
    leftTracker = analogInhibit(left)
    rightTracker = analogInhibit(right)

    def saltRate(concentration):
        return 1.0 / (1.0 + np.exp(-0.15 * (12.0 * concentration - 6.0)))

    def belowRate(tracker, rate):
        tracked = 1.0 / (1.0 + np.exp(-0.15 * (-60.0 / (1.0 + rate) + 40.0)))
        j = cell(1, threshold=-40.0, tau=100.0)
        connect(tonic, j, 0.5 + 20.0 * tracked)
        connect(tracker, j, 20.0)
        return j

    highGoal = 0.79
    lowGoal = 0.205
    aboveHighEvidence = belowRate(rightTracker, saltRate(1.0 - highGoal))
    belowHighEvidence = belowRate(leftTracker, saltRate(highGoal))
    belowLowEvidence = belowRate(leftTracker, saltRate(lowGoal))
    aboveLowEvidence = belowRate(rightTracker, saltRate(1.0 - lowGoal))
    highReset = analogInhibit(belowHighEvidence, 60.0)
    lowReset = analogInhibit(aboveLowEvidence, 60.0)
    aboveHigh = memory([aboveHighEvidence], highReset, 0.60, 0.80)
    belowLow = memory([belowLowEvidence], lowReset, 0.60, 0.80)
    belowLowBlock = inhibit(belowLow[0])
    highDown = both(highMemory[0], aboveHigh[0])
    connect(lowBlock, highDown, 3.0)
    lowDown = unless(lowMode, belowLowBlock)
    seekDown = either(highDown, lowDown)
    seekDownBlock = inhibit(seekDown)

    def trend(sensor, tracker):
        absolute = cell(1, threshold=-35.0, tau=30.0)
        connect(sensor, absolute, (60.0 / 35.0 - 1.0) / 0.72)
        phasic = cell(1, threshold=-40.0, tau=50.0)
        connect(sensor, phasic, 10.0)
        connect(tracker, phasic, 10.0)
        return either(absolute, phasic, 1.1)

    rising = trend(left, leftTracker)
    falling = trend(right, rightTracker)
    risingGood = unless(rising, seekDownBlock)
    fallingBad = unless(falling, seekDownBlock)
    risingBad = both(rising, seekDown)
    fallingGood = both(falling, seekDown)
    good = either(risingGood, fallingGood, 1.0)
    bad = either(fallingBad, risingBad, 1.0)
    badBlock = inhibit(bad)
    confirmedGood = cell(1, tau=200.0)
    connect(good, confirmedGood, 1.05)
    connect(badBlock, confirmedGood, 2.0)

    goodDelay = confirmedGood
    for stage in range(5):
        relay = cell(1, threshold=-40.0, tau=250.0)
        connect(goodDelay, relay, 0.72)
        if stage >= 2:
            connect(lowMode, relay, 1.0)
        goodDelay = relay
    qualifiedGood = both(confirmedGood, goodDelay)

    badDelay = bad
    for stage in range(2):
        relay = cell(1, threshold=-40.0, tau=250.0)
        connect(badDelay, relay, 0.72)
        connect(lowMode, relay, 1.0)
        badDelay = relay
    qualifiedBad = both(bad, badDelay)
    qualifiedBadBlock = inhibit(qualifiedBad)
    runMemory = memory([qualifiedGood], qualifiedBadBlock, 1.0, 3.0)
    runBlock = inhibit(runMemory[0])

    task = either(highMemory[0], lowMemory[0])
    taskBlock = inhibit(task)
    noTask = unless(tonic, taskBlock)
    noTaskBlock = inhibit(noTask)

    turn = cell(1, tau=30.0)
    connect(tonic, turn, 0.9)
    connect(runBlock, turn, 3.0)
    connect(reverseBlock, turn, 5.0)
    connect(accelerateBlock, turn, 5.0)
    connect(noTaskBlock, turn, 5.0)

    # Uncued navigation: compressed opponent signals, matched smoothing,
    # and monostable recurrent baselines. These are construction formulas.
    tonicBlock = inhibit(tonic)
    tonicRate = 1.0 / (1.0 + np.exp(-20.0))
    tonicBlockVoltage = -60.0 / (1.0 + 0.9 * tonicRate)
    tonicBlockRate = 1.0 / (1.0 + np.exp(-0.8 * (tonicBlockVoltage + 38.0)))
    center = 0.46875
    logitCenter = np.log(center / (1.0 - center))
    baselineSlope = 0.8
    totalFeedback = 1.0 / (40.0 * baselineSlope * center * (1.0 - center) - 2.0 * center)
    baselineInput = 0.008
    baselineFeedback = totalFeedback - baselineInput
    baselineInhibition = center * totalFeedback
    baselineThreshold = -40.0 - logitCenter / baselineSlope
    smoothingSlope = 0.16
    smoothingWeight = 1.0 / (40.0 * smoothingSlope * center * (1.0 - center) - 2.0 * center)
    smoothingInhibition = center * smoothingWeight
    smoothingThreshold = -40.0 - logitCenter / smoothingSlope
    sensoryFast = []
    sensorySlow = []

    for sensor in (left, right):
        compressed = cell(1, leak=-40.0, threshold=-40.0 - logitCenter / 0.05, slope=0.05, tau=250.0)
        connect(sensor, compressed, 0.10)
        connect(tonicBlock, compressed, 0.085 / tonicBlockRate)
        smoothed = compressed
        for stage in range(3):
            relay = cell(1, leak=-40.0, threshold=smoothingThreshold, slope=smoothingSlope, tau=250.0)
            connect(smoothed, relay, smoothingWeight)
            connect(tonicBlock, relay, smoothingInhibition / tonicBlockRate)
            smoothed = relay

        a = cell(1, leak=-40.0, threshold=baselineThreshold, slope=baselineSlope, tau=250.0)
        b = cell(1, leak=-40.0, threshold=baselineThreshold, slope=baselineSlope, tau=250.0)
        connect(a, b, baselineFeedback)
        connect(b, a, baselineFeedback)
        connect(smoothed, a, baselineInput)
        connect(smoothed, b, baselineInput)
        connect(tonicBlock, a, baselineInhibition / tonicBlockRate)
        connect(tonicBlock, b, baselineInhibition / tonicBlockRate)

        fastOutput = cell(1, leak=-40.0, threshold=smoothingThreshold, slope=smoothingSlope, tau=100.0)
        slowOutput = cell(-1, leak=-40.0, threshold=smoothingThreshold, slope=smoothingSlope, tau=100.0)
        connect(smoothed, fastOutput, smoothingWeight)
        connect(a, slowOutput, smoothingWeight)
        connect(tonicBlock, fastOutput, smoothingInhibition / tonicBlockRate)
        connect(tonicBlock, slowOutput, smoothingInhibition / tonicBlockRate)
        sensoryFast.append(fastOutput)
        sensorySlow.append(slowOutput)

    uphillEvidence = cell(-1, leak=-40.0, threshold=-40.0, slope=0.8, tau=100.0)
    downhillEvidence = cell(1, leak=-40.0, threshold=-40.0, slope=0.8, tau=100.0)
    connect(sensoryFast[0], uphillEvidence, 10.0)
    connect(sensorySlow[0], uphillEvidence, 10.0)
    connect(sensoryFast[1], downhillEvidence, 10.0)
    connect(sensorySlow[1], downhillEvidence, 10.0)
    opponent = cell(1, leak=-40.0, threshold=-40.0, slope=0.8, tau=100.0)
    connect(downhillEvidence, opponent, 10.0)
    connect(uphillEvidence, opponent, 10.0)
    relayThreshold = -60.0 / 1.35
    sharpened = cell(1, threshold=relayThreshold, slope=0.8, tau=100.0)
    connect(opponent, sharpened, 0.7)
    standardTurn = cell(1, threshold=relayThreshold, slope=0.8, tau=100.0)
    connect(sharpened, standardTurn, 0.7)
    connect(taskBlock, standardTurn, 5.0)
    connect(reverseBlock, standardTurn, 5.0)
    connect(accelerateBlock, standardTurn, 5.0)
    for j in forward:
        connect(noTask, j, 0.10)

    turnBlock = inhibit(turn)
    connect(standardTurn, turnBlock, 0.9)
    for j in dorsal:
        strength = 0.12 if j in backward else 0.6
        connect(turn, j, strength)
        connect(standardTurn, j, strength)
    for j in ventral:
        connect(turnBlock, j, 0.22 if j in forward else 2.0)

    parameters['input_gain'] = np.where(context['input_mask'], parameters['input_gain'], 0.0)
    return {
        'parameters': parameters,
        'signs': signs,
        'chem_sources': np.array(sources, dtype=np.int32),
        'chem_destinations': np.array(destinations, dtype=np.int32),
        'chem_weights': np.array(weights, dtype=np.float64),
        'gap_u': np.array(gapu, dtype=np.int32),
        'gap_v': np.array(gapv, dtype=np.int32),
        'gap_weights': np.array(gapw, dtype=np.float64)
    }
