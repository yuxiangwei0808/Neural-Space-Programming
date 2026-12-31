def build(context):
    n = int(context['n'])
    parameters = {
        'tau_m': np.full(n, 100.0),
        'e_leak': np.full(n, -65.0),
        'theta': np.full(n, -40.0),
        'beta': np.full(n, 0.2),
        'input_gain': np.zeros(n),
        'bias': np.zeros(n)
    }
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    used = np.asarray(context['input_mask'], dtype=np.bool_).copy()
    for key in ['idx_motor_fwd', 'idx_motor_bwd', 'idx_motor_dorsal', 'idx_motor_ventral']:
        for index in context[key]:
            used[int(index)] = True
    sources = []
    destinations = []
    weights = []

    def configure(index, voltage, threshold, slope, time):
        leak = max(-75.0, min(-35.0, float(voltage)))
        parameters['e_leak'][index] = leak
        parameters['bias'][index] = float(voltage) - leak
        parameters['theta'][index] = threshold
        parameters['beta'][index] = slope
        parameters['tau_m'][index] = time

    def cell(polarity, voltage=-65.0, threshold=-40.0, slope=0.8, time=80.0):
        for preference in [polarity, 0]:
            for index in range(n):
                if not bool(used[index]) and int(fixed[index]) == preference:
                    used[index] = True
                    signs[index] = polarity
                    configure(index, voltage, threshold, slope, time)
                    return index

    def wire(source, destination, weight):
        sources.append(int(source))
        destinations.append(int(destination))
        weights.append(float(weight))

    def meanWire(group, destination, total):
        for source in group:
            wire(source, destination, total / len(group))

    def latch():
        pair = [cell(1), cell(1)]
        wire(pair[0], pair[1], 1.6)
        wire(pair[1], pair[0], 1.6)
        return pair

    def conjunction(first, second):
        result = cell(1, -65.0, -31.0, 0.8, 50.0)
        wire(first, result, 0.8)
        wire(second, result, 0.8)
        return result

    for key in ['idx_ant_touch', 'idx_post_touch', 'idx_cue', 'idx_cue_b']:
        for index in context[key]:
            index = int(index)
            configure(index, -65.0, -40.0, 0.8, 20.0)
            if bool(context['input_mask'][index]):
                parameters['input_gain'][index] = 60.0
    for index in context['idx_salt']:
        index = int(index)
        configure(index, -60.0, -49.0, 0.4, 20.0)
        if bool(context['input_mask'][index]):
            parameters['input_gain'][index] = 60.0
    for key in ['idx_proprio_dorsal', 'idx_proprio_ventral']:
        for index in context[key]:
            configure(int(index), -65.0, -40.0, 0.2, 100.0)

    forwardVoltage = -40.0 + np.log(0.7 / 0.3) / 0.2
    dorsalVoltage = -40.0 + np.log(0.68 / 0.32) / 0.2
    for index in context['idx_motor_fwd']:
        configure(int(index), forwardVoltage, -40.0, 0.2, 50.0)
    for index in context['idx_motor_bwd']:
        configure(int(index), -65.0, -40.0, 0.25, 50.0)
    for index in context['idx_motor_dorsal']:
        configure(int(index), dorsalVoltage, -40.0, 0.2, 60.0)
    for index in context['idx_motor_ventral']:
        configure(int(index), -65.0, -40.0, 0.2, 60.0)

    lowMemory = latch()
    cueMemory = latch()
    swapMemory = latch()
    for destination in lowMemory:
        wire(context['idx_cue'][1], destination, 2.0)
    for destination in cueMemory:
        for source in context['idx_cue']:
            wire(source, destination, 2.0)
    for destination in swapMemory:
        wire(context['idx_cue_b'][1], destination, 2.0)

    burstRate = 0.02
    burstVoltage = -40.0 + np.log(burstRate / (1.0 - burstRate)) / 0.2
    burstFeedback = 0.8 / ((-burstVoltage) * 0.2 * burstRate * (1.0 - burstRate) - 0.8 * burstRate)
    burstDrive = burstVoltage * (1.0 + burstFeedback * burstRate)
    burst = [cell(1, burstDrive, -40.0, 0.2, 250.0) for number in range(16)]
    for source in burst:
        for destination in burst:
            if source != destination:
                wire(source, destination, burstFeedback / (len(burst) - 1))
        meanWire(context['idx_ant_touch'], source, 0.0215)
    posteriorReset = cell(-1, -65.0, -40.0, 0.8, 20.0)
    meanWire(context['idx_post_touch'], posteriorReset, 1.6)
    for destination in burst:
        wire(posteriorReset, destination, 3.0)

    swapInhibition = cell(-1, -65.0, -40.0, 0.8, 30.0)
    wire(swapMemory[0], swapInhibition, 1.6)
    normalReverse = cell(1, -65.0, -40.0, 0.8, 30.0)
    normalAccelerate = cell(1, -65.0, -40.0, 0.8, 30.0)
    swappedReverse = cell(1, -65.0, -29.0, 0.8, 30.0)
    swappedAccelerate = cell(1, -65.0, -29.0, 0.8, 30.0)
    meanWire(context['idx_ant_touch'], normalReverse, 1.6)
    meanWire(context['idx_post_touch'], normalAccelerate, 1.6)
    wire(swapInhibition, normalReverse, 3.0)
    wire(swapInhibition, normalAccelerate, 3.0)
    meanWire(context['idx_post_touch'], swappedReverse, 0.8)
    meanWire(context['idx_ant_touch'], swappedAccelerate, 0.8)
    wire(swapMemory[0], swappedReverse, 0.8)
    wire(swapMemory[0], swappedAccelerate, 0.8)

    reverseDrivers = [normalReverse, swappedReverse]
    previousStages = reverseDrivers
    for number in range(4):
        stage = cell(1, -65.0, -50.0, 0.8, 250.0)
        for source in previousStages:
            wire(source, stage, 1.6)
        previousStages = [stage]
    reverseDrivers = [normalReverse, swappedReverse, previousStages[0]]
    reverseBrake = cell(-1, -65.0, -40.0, 0.8, 25.0)
    for source in reverseDrivers:
        wire(source, reverseBrake, 1.6)
    for destination in context['idx_motor_fwd']:
        wire(reverseBrake, destination, 3.0)
        wire(normalAccelerate, destination, 1.0)
        wire(swappedAccelerate, destination, 1.0)
    for destination in context['idx_motor_bwd']:
        for source in reverseDrivers:
            wire(source, destination, 1.6)

    lowMode = cell(1, -65.0, -40.0, 0.8, 40.0)
    lowInhibition = cell(-1, -65.0, -40.0, 0.8, 40.0)
    for destination in [lowMode, lowInhibition]:
        wire(lowMemory[0], destination, 1.6)
        meanWire(burst, destination, 1.6)
    highMode = cell(1, -65.0, -40.0, 0.8, 40.0)
    wire(cueMemory[0], highMode, 1.6)
    wire(lowInhibition, highMode, 3.0)

    saltProxies = [cell(-1, -65.0, -45.0, 0.2, 120.0) for number in range(2)]
    for source, destination in zip(context['idx_salt'], saltProxies):
        wire(source, destination, 1.0)

    def below(proxy, fraction):
        sensoryRate = 1.0 / (1.0 + np.exp(-0.4 * (-11.0 + 12.0 * fraction)))
        proxyVoltage = -65.0 / (1.0 + sensoryRate)
        proxyRate = 1.0 / (1.0 + np.exp(-0.2 * (proxyVoltage + 45.0)))
        result = cell(1, -20.0, -50.0, 0.8, 120.0)
        wire(proxy, result, 1.0 / proxyRate)
        return result

    highBelow = below(saltProxies[0], 0.78)
    highAbove = below(saltProxies[1], 0.18)
    lowBelow = below(saltProxies[0], 0.11)
    lowAbove = below(saltProxies[1], 0.86)
    highFar = below(saltProxies[0], 0.64)
    lowFar = below(saltProxies[1], 0.70)
    highUp = conjunction(highMode, highBelow)
    highDown = conjunction(highMode, highAbove)
    lowUp = conjunction(lowMode, lowBelow)
    lowDown = conjunction(lowMode, lowAbove)
    highFarSelected = conjunction(highMode, highFar)
    lowFarSelected = conjunction(lowMode, lowFar)

    upReset = cell(-1, -65.0, -40.0, 0.8, 30.0)
    wire(highUp, upReset, 1.6)
    wire(lowUp, upReset, 1.6)
    downMemory = latch()
    for destination in downMemory:
        wire(highDown, destination, 1.6)
        wire(lowDown, destination, 1.6)
        wire(upReset, destination, 2.5)
    downInhibition = cell(-1, -65.0, -40.0, 0.8, 30.0)
    wire(downMemory[0], downInhibition, 1.6)
    upInhibition = cell(-1, -35.0, -50.0, 0.8, 30.0)
    wire(downInhibition, upInhibition, 1.8)

    farReset = cell(-1, -65.0, -40.0, 0.8, 30.0)
    wire(highFarSelected, farReset, 1.6)
    wire(lowFarSelected, farReset, 1.6)
    arrivalMemory = latch()
    for destination in arrivalMemory:
        wire(highDown, destination, 1.6)
        wire(lowUp, destination, 1.6)
        wire(farReset, destination, 2.5)
    arrivalInhibition = cell(-1, -65.0, -40.0, 0.8, 40.0)
    wire(arrivalMemory[0], arrivalInhibition, 1.6)
    for destination in context['idx_motor_fwd']:
        wire(arrivalInhibition, destination, 0.29)

    leftSalt = int(context['idx_salt'][0])
    rightSalt = int(context['idx_salt'][1])
    goodGates = []
    for sensory, blocker in [(leftSalt, downInhibition), (rightSalt, upInhibition)]:
        gate = cell(1, -65.0, -40.0, 0.8, 40.0)
        wire(sensory, gate, 0.64)
        wire(arrivalMemory[0], gate, 0.22)
        wire(blocker, gate, 3.0)
        goodGates.append(gate)

    nearHigh = conjunction(highMode, arrivalMemory[0])
    nearLow = conjunction(lowMode, arrivalMemory[0])
    for sensory, selected, blocker in [(rightSalt, nearHigh, upInhibition), (leftSalt, nearLow, downInhibition)]:
        feature = cell(1, -65.0, -40.0, 0.8, 40.0)
        wire(sensory, feature, 6.0)
        gate = cell(1, -65.0, -31.0, 0.8, 40.0)
        wire(feature, gate, 0.8)
        wire(selected, gate, 0.8)
        wire(blocker, gate, 3.0)
        goodGates.append(gate)

    goodInhibition = cell(-1, -65.0, -40.0, 0.8, 40.0)
    for source in goodGates:
        wire(source, goodInhibition, 1.6)
    for destination in context['idx_motor_dorsal']:
        wire(goodInhibition, destination, 1.3)

    return {
        'parameters': parameters,
        'signs': signs,
        'chem_sources': np.asarray(sources, dtype=np.int32),
        'chem_destinations': np.asarray(destinations, dtype=np.int32),
        'chem_weights': np.asarray(weights, dtype=np.float64),
        'gap_u': np.zeros(0, dtype=np.int32),
        'gap_v': np.zeros(0, dtype=np.int32),
        'gap_weights': np.zeros(0, dtype=np.float64)
    }
