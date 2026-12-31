def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'])
    signs = np.where(fixed == -1, -1, 1).astype(np.int8)
    parameters = {
        'tau_m': np.full(n, 100.0),
        'e_leak': np.full(n, -65.0),
        'theta': np.full(n, -40.0),
        'beta': np.full(n, 0.8),
        'input_gain': np.zeros(n),
        'bias': np.zeros(n)
    }
    sources = []
    destinations = []
    weights = []
    gapu = []
    gapv = []
    gapw = []
    forward = set(int(i) for i in context['idx_motor_fwd'])
    backward = set(int(i) for i in context['idx_motor_bwd'])
    dorsal = set(int(i) for i in context['idx_motor_dorsal'])
    ventral = set(int(i) for i in context['idx_motor_ventral'])
    motors = forward | backward | dorsal | ventral
    protected = motors | set(i for i in range(n) if context['input_mask'][i])
    positive = [i for i in range(n) if i not in protected and fixed[i] == 1]
    negative = [i for i in range(n) if i not in protected and fixed[i] == -1]
    flexible = [i for i in range(n) if i not in protected and fixed[i] != 1 and fixed[i] != -1]
    cursors = [0, 0, 0]

    def allocate(sign):
        if sign == 1 and cursors[0] < len(positive):
            i = positive[cursors[0]]
            cursors[0] += 1
        elif sign == -1 and cursors[1] < len(negative):
            i = negative[cursors[1]]
            cursors[1] += 1
        else:
            i = flexible[cursors[2]]
            cursors[2] += 1
        signs[i] = sign
        return i

    def configure(i, resting, threshold=-40.0, beta=0.8, tau=60.0):
        leak = max(-75.0, min(-35.0, resting))
        parameters['e_leak'][i] = leak
        parameters['bias'][i] = resting - leak
        parameters['theta'][i] = threshold
        parameters['beta'][i] = beta
        parameters['tau_m'][i] = tau

    def wire(source, destination, weight):
        if source != destination and weight > 0.0:
            sources.append(int(source))
            destinations.append(int(destination))
            weights.append(float(weight))

    def pair(resting=-40.0, threshold=-40.0, beta=0.8, tau=60.0):
        result = (allocate(1), allocate(-1))
        for i in result:
            configure(i, resting, threshold, beta, tau)
        return result

    def gate(terms, threshold=0.5, tau=40.0):
        result = pair(-40.0 - 20.0 * threshold, -40.0, 0.8, tau)
        for signal, coefficient in terms:
            source = signal[0] if coefficient > 0.0 else signal[1]
            for destination in result:
                wire(source, destination, 0.5 * abs(coefficient))
        return result

    def latch(triggers, resets):
        first = allocate(1)
        second = allocate(1)
        inhibitory = allocate(-1)
        for destination in (first, second, inhibitory):
            configure(destination, -60.0, -40.0, 0.8, 70.0)
            wire(second if destination == first else first, destination, 1.0)
            for signal in triggers:
                wire(signal[0], destination, 1.2)
            for signal in resets:
                wire(signal[1], destination, 2.5)
        return (first, inhibitory)

    # Reserve external stimulus neurons for their specified inputs.
    for key in ('idx_ant_touch', 'idx_post_touch', 'idx_cue', 'idx_cue_b'):
        for value in context[key]:
            i = int(value)
            configure(i, -60.0, -40.0, 0.8, 20.0)
            parameters['input_gain'][i] = 60.0

    anterior = gate([((int(i), int(i)), 1.0 / len(context['idx_ant_touch'])) for i in context['idx_ant_touch']], 0.5, 30.0)
    posterior = gate([((int(i), int(i)), 1.0 / len(context['idx_post_touch'])) for i in context['idx_post_touch']], 0.5, 30.0)
    highcue = (int(context['idx_cue'][0]), int(context['idx_cue'][0]))
    lowcue = (int(context['idx_cue'][1]), int(context['idx_cue'][1]))
    swapcue = (int(context['idx_cue_b'][1]), int(context['idx_cue_b'][1]))
    lowmemory = latch([lowcue], [])
    instructed = latch([highcue, lowcue], [])
    swapmemory = latch([swapcue], [])

    keepanterior = gate([(anterior, 1.0), (swapmemory, -1.0)], 0.5, 30.0)
    swapposterior = gate([(posterior, 1.0), (swapmemory, 1.0)], 1.5, 30.0)
    keepposterior = gate([(posterior, 1.0), (swapmemory, -1.0)], 0.5, 30.0)
    swapanterior = gate([(anterior, 1.0), (swapmemory, 1.0)], 1.5, 30.0)
    reverse = gate([(keepanterior, 1.0), (swapposterior, 1.0)], 0.5, 30.0)
    accelerate = gate([(keepposterior, 1.0), (swapanterior, 1.0)], 0.5, 30.0)

    # A propagation delay supplies a burst-coincidence signal.
    delayed = anterior
    for stage in range(7):
        i = allocate(1)
        configure(i, -60.0, -42.0, 0.8, 250.0)
        wire(delayed[0], i, 1.0)
        delayed = (i, i)
    coincidence = gate([(anterior, 1.0), (delayed, 1.0)], 1.5, 30.0)
    burstmemory = latch([coincidence], [posterior])
    lowtarget = gate([(lowmemory, 1.0), (burstmemory, 1.0)], 0.5, 50.0)

    # Gap-coupled copies provide inhibitory access to analog salt signals.
    salt = []
    coupling = 5.0
    originalfraction = (1.0 + coupling) / (1.0 + 2.0 * coupling)
    copyfraction = coupling / (1.0 + 2.0 * coupling)
    for value in context['idx_salt']:
        original = int(value)
        copy = allocate(-1)
        configure(original, -60.0, -60.0 + 6.0 * originalfraction, 0.05, 20.0)
        configure(copy, -60.0, -60.0 + 6.0 * copyfraction, 0.05 * originalfraction / copyfraction, 20.0)
        parameters['input_gain'][original] = 60.0
        gapu.append(original)
        gapv.append(copy)
        gapw.append(coupling)
        salt.append((original, copy))
    saltpositive = pair(-40.0, -40.0, 0.2, 40.0)
    saltnegative = pair(-40.0, -40.0, 0.2, 40.0)
    for destination in saltpositive:
        wire(salt[0][0], destination, 0.25)
        wire(salt[1][1], destination, 0.25)
    for destination in saltnegative:
        wire(salt[1][0], destination, 0.25)
        wire(salt[0][1], destination, 0.25)

    abovehigh = pair(-40.0, -37.0, 0.8, 250.0)
    abovelow = pair(-40.0, -43.0, 0.8, 250.0)
    highbranch = gate([(abovehigh, 1.0), (lowtarget, -1.0)], 0.5, 50.0)
    lowbranch = gate([(abovelow, 1.0), (lowtarget, 1.0)], 1.5, 50.0)
    abovechosen = gate([(highbranch, 1.0), (lowbranch, 1.0)], 0.5, 50.0)
    descend = gate([(abovechosen, 1.0), (instructed, 1.0)], 1.5, 50.0)
    rising = pair(-40.0, -40.0, 0.8, 50.0)
    falling = pair(-40.0, -40.0, 0.8, 50.0)
    badup = gate([(falling, 1.0), (descend, -1.0)], 0.5, 40.0)
    baddown = gate([(rising, 1.0), (descend, 1.0)], 1.5, 40.0)
    turn = gate([(badup, 1.0), (baddown, 1.0)], 0.5, 40.0)

    # Static steady-state calibration of a distributed recurrent estimator.
    remainingpositive = len(positive) - cursors[0]
    remainingnegative = len(negative) - cursors[1]
    remainingflexible = len(flexible) - cursors[2]
    count = min(17, (remainingpositive + remainingnegative + remainingflexible) // 6, (remainingpositive + remainingflexible) // 4, (remainingnegative + remainingflexible) // 2)
    count = max(1, int(count))
    if count % 2 == 0:
        count -= 1
    extent = 17.0
    offsets = [(j + 0.5) * 2.0 * extent / count - extent for j in range(count)]
    releases = [1.0 / (1.0 + np.exp(0.8 * offset)) for offset in offsets]
    slope = sum(0.8 * release * (1.0 - release) for release in releases) / count
    tonicgain = 0.8 * 0.0125 * 60.0 * originalfraction * 0.4
    estimatorleak = 0.25 / 20.0
    saltweight = estimatorleak * 10.0 / (40.0 * tonicgain)
    feedback = (1.0 + saltweight - estimatorleak) / (80.0 * slope - 1.0)
    positivebank = []
    negativebank = []
    for offset in offsets:
        pe = allocate(1)
        pc = allocate(1)
        pi = allocate(-1)
        ne = allocate(1)
        nc = allocate(1)
        ni = allocate(-1)
        for i in (pe, pc, pi):
            configure(i, -40.0, -40.0 + offset, 0.8, 250.0)
        for i in (ne, nc, ni):
            configure(i, -40.0, -40.0 - offset, 0.8, 250.0)
        positivebank.append((pe, pc, pi))
        negativebank.append((ne, nc, ni))

    def estimatorinputs(destination, polarity):
        if polarity == 1:
            same = positivebank
            opposite = negativebank
            sensorysame = saltpositive
            sensoryopposite = saltnegative
        else:
            same = negativebank
            opposite = positivebank
            sensorysame = saltnegative
            sensoryopposite = saltpositive
        for group in same:
            source = group[1] if destination == group[0] else group[0]
            wire(source, destination, feedback / count)
        for group in opposite:
            wire(group[2], destination, feedback / count)
        wire(sensorysame[0], destination, saltweight)
        wire(sensoryopposite[1], destination, saltweight)

    for group in positivebank:
        for destination in group:
            estimatorinputs(destination, 1)
    for group in negativebank:
        for destination in group:
            estimatorinputs(destination, -1)
    for destination in abovehigh + abovelow:
        estimatorinputs(destination, 1)

    # Subtract estimated concentration to extract direction of change.
    derivativeweight = 8.0
    subtractionweight = derivativeweight * tonicgain / (20.0 * slope)
    derivativegain = 40.0 * derivativeweight * tonicgain * 20.0 / (1.0 + derivativeweight + subtractionweight)
    for signal in (rising, falling):
        for i in signal:
            parameters['theta'][i] = -40.0 - 0.009 * derivativegain
    for destination in rising:
        wire(saltpositive[0], destination, derivativeweight)
        wire(saltnegative[1], destination, derivativeweight)
        for group in positivebank:
            wire(group[2], destination, subtractionweight / count)
        for group in negativebank:
            wire(group[0], destination, subtractionweight / count)
    for destination in falling:
        wire(saltnegative[0], destination, derivativeweight)
        wire(saltpositive[1], destination, derivativeweight)
        for group in negativebank:
            wire(group[2], destination, subtractionweight / count)
        for group in positivebank:
            wire(group[0], destination, subtractionweight / count)

    # Touch controls speed independently of the remembered navigation target.
    for i in sorted(motors):
        isforward = i in forward
        isbackward = i in backward
        isdorsal = i in dorsal
        isventral = i in ventral
        if isforward and not isbackward:
            release = 0.68
            configure(i, -40.0 + np.log(release / (1.0 - release)) / 0.5, -40.0, 0.5, 70.0)
        elif isbackward:
            release = 0.02
            configure(i, -40.0 + np.log(release / (1.0 - release)) / 0.5, -40.0, 0.5, 70.0)
        else:
            configure(i, -60.0, -40.0, 0.8, 70.0)
        if isforward:
            wire(reverse[1], i, 2.5)
            wire(accelerate[0], i, 0.8)
        if isbackward:
            wire(reverse[0], i, 2.5)
            wire(accelerate[1], i, 0.8)
        if isdorsal and not isventral:
            if isforward:
                wire(turn[0], i, 0.3)
            elif not isbackward:
                wire(turn[0], i, 1.5)
        if isventral and not isdorsal and isforward:
            wire(turn[1], i, 0.2)

    parameters['input_gain'] = np.where(np.asarray(context['input_mask'], dtype=np.bool_), parameters['input_gain'], 0.0)
    return {
        'parameters': parameters,
        'signs': signs,
        'chem_sources': np.asarray(sources, dtype=np.int32),
        'chem_destinations': np.asarray(destinations, dtype=np.int32),
        'chem_weights': np.asarray(weights, dtype=np.float64),
        'gap_u': np.asarray(gapu, dtype=np.int32),
        'gap_v': np.asarray(gapv, dtype=np.int32),
        'gap_weights': np.asarray(gapw, dtype=np.float64)
    }
