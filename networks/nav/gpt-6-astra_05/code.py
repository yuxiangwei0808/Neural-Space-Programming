def build(context):
    n = 302
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    p = {'tau_m': np.full(n, 100.0), 'e_leak': np.full(n, -65.0), 'theta': np.full(n, -40.0), 'beta': np.full(n, 0.8), 'input_gain': np.zeros(n), 'bias': np.zeros(n)}
    groups = [context['idx_motor_fwd'], context['idx_motor_bwd'], context['idx_motor_dorsal'], context['idx_motor_ventral']]
    motors = sorted(set([int(i) for group in groups for i in group]))
    mask = np.asarray(context['input_mask'], dtype=np.bool_)
    available = [i for i in range(n) if not mask[i] and i not in motors]
    used = []
    sources = []
    destinations = []
    weights = []

    def cell(sign=1, tau=60.0, leak=-65.0, threshold=-40.0, slope=0.8, bias=0.0):
        choices = [i for i in available if i not in used and fixed[i] == sign]
        if len(choices) == 0:
            choices = [i for i in available if i not in used and fixed[i] == 0]
        i = int(choices[0])
        used.append(i)
        signs[i] = sign
        p['tau_m'][i] = tau
        p['e_leak'][i] = leak
        p['theta'][i] = threshold
        p['beta'][i] = slope
        p['bias'][i] = bias
        return i

    def edge(source, destination, weight):
        if weight > 0.000000001:
            sources.append(int(source))
            destinations.append(int(destination))
            weights.append(float(weight))

    def drive(source, pair, weight):
        for destination in pair:
            edge(source, destination, weight)

    def latch():
        pair = [cell(tau=80.0), cell(tau=80.0)]
        edge(pair[0], pair[1], 1.4)
        edge(pair[1], pair[0], 1.4)
        return pair

    def followers(inputs, weight=1.4, tau=35.0):
        pair = [cell(1, tau=tau), cell(-1, tau=tau)]
        for source in inputs:
            drive(source, pair, weight)
        return pair

    def conjunction(first, second, sign=1):
        destination = cell(sign, tau=40.0)
        edge(first, destination, 0.45)
        edge(second, destination, 0.45)
        return destination

    def exclusion(first, blocker, sign=1):
        destination = cell(sign, tau=40.0)
        edge(first, destination, 1.4)
        edge(blocker, destination, 2.5)
        return destination

    salt = [int(i) for i in context['idx_salt']]
    for i in salt:
        if fixed[i] == 0:
            signs[i] = -1
        p['tau_m'][i] = 200.0
        p['e_leak'][i] = -60.0
        p['theta'][i] = -45.0
        p['beta'][i] = 0.2
        p['input_gain'][i] = 60.0
    eventGroups = [context['idx_ant_touch'], context['idx_post_touch'], context['idx_cue'], context['idx_cue_b']]
    for group in eventGroups:
        for index in group:
            i = int(index)
            if fixed[i] == 0:
                signs[i] = 1
            p['tau_m'][i] = 25.0
            p['e_leak'][i] = -65.0
            p['theta'][i] = -40.0
            p['beta'][i] = 0.8
            p['input_gain'][i] = 60.0

    # Recurrent memories retain the two independent cue meanings.
    highMemory = latch()
    lowMemory = latch()
    swapMemory = latch()
    drive(int(context['idx_cue'][0]), highMemory, 1.3)
    drive(int(context['idx_cue'][1]), lowMemory, 1.3)
    drive(int(context['idx_cue_b'][1]), swapMemory, 1.3)
    swapInhibitor = cell(-1, tau=30.0)
    edge(swapMemory[0], swapInhibitor, 1.4)

    anterior = [cell(1, tau=30.0), cell(-1, tau=30.0)]
    posterior = [cell(1, tau=30.0), cell(-1, tau=30.0)]
    for source in context['idx_ant_touch']:
        drive(int(source), anterior, 1.4 / len(context['idx_ant_touch']))
    for source in context['idx_post_touch']:
        drive(int(source), posterior, 1.4 / len(context['idx_post_touch']))
    anteriorKeep = exclusion(anterior[0], swapInhibitor)
    posteriorKeep = exclusion(posterior[0], swapInhibitor)
    anteriorSwap = conjunction(anterior[0], swapMemory[0])
    posteriorSwap = conjunction(posterior[0], swapMemory[0])
    reverse = followers([anteriorKeep, posteriorSwap], tau=30.0)
    accelerate = followers([posteriorKeep, anteriorSwap], tau=30.0)

    # Separated pulse counting with a recurrent reset interval.
    burstMemory = latch()
    countFirst = latch()
    countGap = latch()
    countSecond = latch()
    countSecondGap = latch()
    drive(anterior[0], countFirst, 1.3)
    firstGapGate = exclusion(countFirst[0], anterior[1])
    drive(firstGapGate, countGap, 1.3)
    secondGate = conjunction(countGap[0], anterior[0])
    drive(secondGate, countSecond, 1.3)
    secondGapGate = exclusion(countSecond[0], anterior[1])
    drive(secondGapGate, countSecondGap, 1.3)
    thirdGate = conjunction(countSecondGap[0], anterior[0])
    drive(thirdGate, burstMemory, 1.4)
    previous = countFirst[0]
    for stage in range(12):
        destination = cell(1, tau=250.0)
        edge(previous, destination, 1.0)
        previous = destination
    countReset = cell(-1, tau=30.0)
    edge(previous, countReset, 1.4)
    for pair in [countFirst, countGap, countSecond, countSecondGap]:
        drive(countReset, pair, 4.0)
        drive(posterior[1], pair, 4.0)
    drive(posterior[1], burstMemory, 4.0)
    lowTarget = followers([lowMemory[0], burstMemory[0]], tau=45.0)
    highTarget = exclusion(highMemory[0], lowTarget[1])

    cuePresent = followers([highMemory[0], lowMemory[0]], tau=35.0)
    uncued = cell(1, tau=50.0, leak=-35.0, bias=15.0)
    edge(cuePresent[1], uncued, 3.0)
    uncuedDrive = followers([uncued], tau=40.0)
    burstDrive = followers([burstMemory[0]], tau=40.0)

    def sensory_release(current):
        return 1.0 / (1.0 + np.exp(-0.2 * (current - 15.0)))

    def below(source, current, sign=1, tau=80.0):
        destination = cell(sign, tau=tau, leak=-35.0, threshold=-45.0, bias=15.0)
        weight = (25.0 / 35.0) / sensory_release(current)
        edge(source, destination, weight)
        return destination

    leftSmall = below(salt[0], 2.0)
    rightSmall = below(salt[1], 2.16)
    leftLarge = below(salt[0], 9.48)
    rightLarge = below(salt[1], 9.2)
    seekLow = latch()
    highBoundary = conjunction(rightSmall, highTarget)
    highReturn = conjunction(leftLarge, highTarget, -1)
    lowBoundary = conjunction(rightLarge, lowTarget[0])
    lowReturn = conjunction(leftSmall, lowTarget[0], -1)
    drive(highBoundary, seekLow, 1.5)
    drive(lowBoundary, seekLow, 1.5)
    drive(highReturn, seekLow, 2.5)
    drive(lowReturn, seekLow, 2.5)
    seekLowInhibitor = cell(-1, tau=30.0)
    edge(seekLow[0], seekLowInhibitor, 1.4)

    descentEstablished = latch()
    descendingBoundary = below(salt[0], 5.4)
    descentGate = conjunction(descendingBoundary, lowTarget[0])
    drive(descentGate, descentEstablished, 1.3)
    drive(lowMemory[0], descentEstablished, 1.3)
    descentInhibitor = conjunction(descentEstablished[0], lowTarget[0], -1)

    primaryThreshold = 6.0
    returnThreshold = 11.0
    rightQuiet = below(salt[1], primaryThreshold, -1, tau=55.0)
    leftQuiet = below(salt[0], returnThreshold, -1, tau=55.0)
    primaryRelease = sensory_release(primaryThreshold)
    returnRelease = sensory_release(returnThreshold)
    rightWeight = (25.0 / 35.0) / primaryRelease
    leftWeight = (25.0 / 35.0) / returnRelease
    edge(lowTarget[0], rightQuiet, 35.0 * rightWeight * (returnRelease - primaryRelease) / 45.0)
    edge(lowTarget[0], leftQuiet, 35.0 * leftWeight * (sensory_release(13.0) - returnRelease) / 45.0)
    edge(descentInhibitor, leftQuiet, leftWeight * (sensory_release(13.0) - sensory_release(7.0)))

    turnHigh = cell(1, tau=45.0, leak=-35.0, threshold=-40.0, bias=15.0)
    edge(rightQuiet, turnHigh, 2.0)
    edge(seekLowInhibitor, turnHigh, 2.5)
    turnLow = cell(1, tau=45.0)
    edge(seekLow[0], turnLow, 1.4)
    edge(leftQuiet, turnLow, 2.0)

    # Uncued chemotaxis compares both salt channels. The inhibitory
    # complement approximates 1 - ASEL release over the useful range.
    # Comparing ASER plus this complement reduces sensitivity to the
    # shared rectification offset produced by concentration noise.
    uncuedGate = cell(-1, tau=35.0)
    edge(uncued, uncuedGate, 1.4)
    edge(uncuedGate, turnHigh, 3.0)
    saltComplement = cell(-1, tau=60.0, leak=-35.0, threshold=-27.82608695652174, slope=0.3, bias=15.0)
    edge(salt[0], saltComplement, 0.3)
    differentialQuiet = cell(-1, tau=100.0, leak=-35.0, threshold=-45.0, slope=0.8, bias=15.0)
    edge(salt[1], differentialQuiet, 0.925)
    edge(saltComplement, differentialQuiet, 0.925)
    uncuedTurn = cell(1, tau=45.0, leak=-35.0, threshold=-40.0, bias=15.0)
    edge(differentialQuiet, uncuedTurn, 2.0)
    edge(cuePresent[1], uncuedTurn, 3.0)
    turn = followers([turnHigh, turnLow, uncuedTurn], tau=35.0)
    # Remove the uncued speed boost during turns, restoring head authority.
    drive(turn[1], uncuedDrive, 2.5)

    # Closed-form motor readouts account for overlapping populations.
    speedAxis = np.zeros(n)
    headAxis = np.zeros(n)
    for i in groups[0]:
        speedAxis[int(i)] += 1.0 / len(groups[0])
    for i in groups[1]:
        speedAxis[int(i)] -= 1.0 / len(groups[1])
    for i in groups[2]:
        headAxis[int(i)] += 1.0 / len(groups[2])
    for i in groups[3]:
        headAxis[int(i)] -= 1.0 / len(groups[3])
    speedNorm = float(np.sum(speedAxis * speedAxis))
    headNorm = float(np.sum(headAxis * headAxis))
    overlap = float(np.sum(speedAxis * headAxis))
    speedDirection = speedAxis - headAxis * overlap / max(headNorm, 0.000000001)
    speedScale = max(float(np.sum(speedAxis * speedDirection)), 0.000000001)
    headDirection = headAxis - speedAxis * overlap / max(speedNorm, 0.000000001)
    baseline = np.clip(0.5 + 0.62 * speedDirection / speedScale, 0.02, 0.98)
    reverseTarget = np.clip(0.5 - 0.86 * speedDirection / speedScale, 0.02, 0.98)
    accelerateTarget = np.clip(0.5 + 0.96 * speedDirection / speedScale, 0.02, 0.98)
    uncuedTarget = np.clip(0.5 + 0.80 * speedDirection / speedScale, 0.02, 0.98)
    burstTarget = np.clip(0.5 + 0.82 * speedDirection / speedScale, 0.02, 0.98)
    limits = []
    for i in motors:
        if headDirection[i] > 0.000000001:
            limits.append((0.985 - baseline[i]) / headDirection[i])
        if headDirection[i] < -0.000000001:
            limits.append((baseline[i] - 0.015) / (-headDirection[i]))
    headScale = 0.96 * min(limits) if len(limits) > 0 else 0.0
    turnTarget = np.clip(baseline + headScale * headDirection, 0.015, 0.985)

    def logit(value):
        return float(np.log(value / (1.0 - value)))

    for i in motors:
        p['tau_m'][i] = 60.0
        p['e_leak'][i] = -55.0
        p['bias'][i] = 0.0
        p['beta'][i] = 0.4
        baseLogit = logit(baseline[i])
        p['theta'][i] = -55.0 - baseLogit / 0.4
        turnVoltage = -55.0 + (logit(turnTarget[i]) - baseLogit) / 0.4
        if turnVoltage > -55.0:
            edge(turn[0], i, (turnVoltage + 55.0) / (-turnVoltage))
        if turnVoltage < -55.0:
            edge(turn[1], i, (-55.0 - turnVoltage) / (80.0 + turnVoltage))
        for command, target in [(uncuedDrive, uncuedTarget), (burstDrive, burstTarget)]:
            voltage = -55.0 + (logit(target[i]) - baseLogit) / 0.4
            if voltage > -55.0:
                edge(command[0], i, (voltage + 55.0) / (-voltage))
            if voltage < -55.0:
                edge(command[1], i, (-55.0 - voltage) / (80.0 + voltage))
        for command, target in [(reverse, reverseTarget), (accelerate, accelerateTarget)]:
            voltage = -55.0 + (logit(target[i]) - baseLogit) / 0.4
            totalConductance = 10.0
            inhibitoryConductance = (-55.0 - voltage * (1.0 + totalConductance)) / 80.0
            excitatoryConductance = totalConductance - inhibitoryConductance
            edge(command[0], i, excitatoryConductance)
            edge(command[1], i, inhibitoryConductance)

    p['input_gain'] = np.where(mask, p['input_gain'], 0.0)
    return {'parameters': p, 'signs': signs, 'chem_sources': np.asarray(sources, dtype=np.int32), 'chem_destinations': np.asarray(destinations, dtype=np.int32), 'chem_weights': np.asarray(weights, dtype=np.float64), 'gap_u': np.zeros(0, dtype=np.int32), 'gap_v': np.zeros(0, dtype=np.int32), 'gap_weights': np.zeros(0, dtype=np.float64)}
