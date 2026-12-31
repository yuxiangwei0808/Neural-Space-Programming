def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    tau = np.full(n, 100.0)
    leak = np.full(n, -65.0)
    theta = np.full(n, -35.0)
    beta = np.full(n, 0.8)
    gain = np.zeros(n)
    bias = np.zeros(n)
    sources = []
    destinations = []
    weights = []
    gapu = []
    gapv = []
    gapw = []
    fwd = set(int(j) for j in context['idx_motor_fwd'])
    bwd = set(int(j) for j in context['idx_motor_bwd'])
    dorsal = set(int(j) for j in context['idx_motor_dorsal'])
    ventral = set(int(j) for j in context['idx_motor_ventral'])
    motors = sorted(fwd | bwd | dorsal | ventral)
    inputs = set(int(j) for j in np.flatnonzero(context['input_mask']))
    occupied = [j in inputs or j in motors for j in range(n)]

    def cell(polarity, resting=-65.0, threshold=-35.0, slope=0.8, duration=20.0, offset=0.0):
        chosen = -1
        for preference in (polarity, 0):
            for j in range(n):
                if chosen < 0 and not occupied[j] and int(fixed[j]) == preference:
                    chosen = j
            if chosen >= 0:
                occupied[chosen] = True
                signs[chosen] = polarity
                leak[chosen] = resting
                theta[chosen] = threshold
                beta[chosen] = slope
                tau[chosen] = duration
                bias[chosen] = offset
                return chosen
        return chosen

    def link(a, b, strength):
        if a != b and strength > 0.0:
            sources.append(int(a))
            destinations.append(int(b))
            weights.append(float(min(50.0, strength)))

    def excite(arguments, polarity=1):
        result = cell(polarity)
        for argument in arguments:
            link(argument, result, 2.0)
        return result

    negativecache = {}

    def negative(argument):
        if signs[argument] < 0:
            return argument
        cached = negativecache.get(int(argument), -1)
        if cached >= 0:
            return cached
        result = excite([argument], -1)
        negativecache[int(argument)] = result
        return result

    def invert(argument):
        result = cell(1, -35.0, -35.0, 0.8, 20.0, 15.0)
        link(negative(argument), result, 3.0)
        return result

    def both(a, b):
        result = cell(1)
        link(a, result, 0.6)
        link(b, result, 0.6)
        return result

    def thresholded(argument, center, polarity=1, duration=30.0):
        result = cell(polarity, -65.0, -35.0, 0.8, duration)
        link(argument, result, (30.0 / 35.0) / center)
        return result

    def latch(trigger, resets=(), setting=2.0, resetting=8.0):
        a = cell(1)
        b = cell(1)
        link(a, b, 2.0)
        link(b, a, 2.0)
        link(trigger, a, setting)
        link(trigger, b, setting)
        for reset in resets:
            link(reset, a, resetting)
            link(reset, b, resetting)
        return a

    def digital(source):
        source = int(source)
        leak[source] = -65.0
        theta[source] = -49.0
        beta[source] = 0.8
        tau[source] = 20.0
        bias[source] = 0.0
        gain[source] = 60.0
        if signs[source] > 0:
            return source
        copy = cell(1, -65.0, -49.0, 0.8, 20.0)
        gapu.append(source)
        gapv.append(copy)
        gapw.append(5.0)
        return copy

    saltindices = [int(j) for j in context['idx_salt']]
    saltplus = []
    saltminus = []
    pluszero = []
    minuszero = []
    minusfactor = []
    for source in saltindices:
        leak[source] = -65.0
        theta[source] = -15.0
        beta[source] = 0.05
        tau[source] = 150.0
        bias[source] = 0.0
        gain[source] = 60.0
        copy = cell(-int(signs[source]), -65.0, -15.0, 0.05, 150.0)
        gapu.append(source)
        gapv.append(copy)
        gapw.append(10.0)
        if signs[source] > 0:
            saltplus.append(source)
            saltminus.append(copy)
            fp = 11.0 / 21.0
            fm = 10.0 / 21.0
        else:
            saltplus.append(copy)
            saltminus.append(source)
            fp = 10.0 / 21.0
            fm = 11.0 / 21.0
        pluszero.append(1.0 / (1.0 + np.exp(-0.05 * (-65.0 + 6.0 * fp + 15.0))))
        minuszero.append(1.0 / (1.0 + np.exp(-0.05 * (-65.0 + 6.0 * fm + 15.0))))
        minusfactor.append(fm)

    antinputs = [digital(j) for j in context['idx_ant_touch']]
    postinputs = [digital(j) for j in context['idx_post_touch']]
    cuehigh = digital(context['idx_cue'][0])
    cuelow = digital(context['idx_cue'][1])
    cuekeep = digital(context['idx_cue_b'][0])
    cueswap = digital(context['idx_cue_b'][1])
    tonic = cell(1, -35.0, -50.0, 0.8, 20.0, 15.0)

    # Allow concentration detectors to settle before recording arrival.
    ready = tonic
    for stage in range(6):
        nextready = cell(1, -65.0, -35.0, 0.8, 250.0)
        link(ready, nextready, 2.0)
        ready = nextready

    anterior = excite(antinputs)
    posterior = excite(postinputs)
    postnegative = negative(posterior)
    highmemory = latch(cuehigh)
    lowmemory = latch(cuelow)
    swapmemory = latch(cueswap, [negative(cuekeep)])
    keepmemory = invert(swapmemory)

    # Separate onset and offset latches count distinct anterior taps.
    first = latch(anterior, [postnegative])
    antquiet = invert(anterior)
    firstoff = latch(both(first, antquiet), [postnegative])
    second = latch(both(firstoff, anterior), [postnegative])
    secondoff = latch(both(second, antquiet), [postnegative])
    burst = latch(both(secondoff, anterior), [postnegative])
    lowmode = excite([lowmemory, burst])
    highmode = invert(lowmode)

    reversal = excite([both(anterior, keepmemory), both(posterior, swapmemory)])
    acceleration = excite([both(anterior, swapmemory), both(posterior, keepmemory)])
    reversalnegative = negative(reversal)
    accelerationnegative = negative(acceleration)
    touched = excite([anterior, posterior])
    touchednegative = negative(touched)

    # Near-critical mutual inhibition supplies a slow analog reference.
    population = 8
    copies = 4
    recurrent = 10.0 / 7.0
    sensing = 0.0035
    decay = 0.025
    membrane = 250.0
    integratorbeta = 4.0 * (1.0 + recurrent / 2.0 + sensing * (1.0 + 35.0 / 45.0) - decay) / (35.0 * recurrent)
    positivei = [cell(-1, -35.0, -45.0, integratorbeta, membrane, 15.0) for j in range(population)]
    negativei = [cell(-1, -35.0, -45.0, integratorbeta, membrane, 15.0) for j in range(population)]
    positivee = [cell(1, -35.0, -45.0, integratorbeta, membrane, 15.0) for j in range(copies)]
    negativee = [cell(1, -35.0, -45.0, integratorbeta, membrane, 15.0) for j in range(copies)]
    for destination in positivei + positivee:
        link(saltplus[0], destination, sensing * (35.0 / 45.0) / pluszero[0])
        link(saltminus[1], destination, sensing / minuszero[1])
        for source in negativei:
            link(source, destination, recurrent / population)
    for destination in negativei + negativee:
        link(saltplus[1], destination, sensing * (35.0 / 45.0) / pluszero[1])
        link(saltminus[0], destination, sensing / minuszero[0])
        for source in positivei:
            link(source, destination, recurrent / population)

    estimategain = integratorbeta * 35.0 * sensing / (2.0 * decay)
    sensoryweight = 2.0
    memoryweight = sensoryweight / estimategain
    uphill = cell(1, -40.0, -40.0, 0.8, 40.0)
    downhill = cell(1, -40.0, -40.0, 0.8, 40.0)
    link(saltplus[0], uphill, sensoryweight / pluszero[0])
    link(saltminus[1], uphill, sensoryweight / minuszero[1])
    link(saltplus[1], downhill, sensoryweight / pluszero[1])
    link(saltminus[0], downhill, sensoryweight / minuszero[0])
    for source in positivei:
        link(source, uphill, memoryweight / population)
    for source in negativee:
        link(source, uphill, memoryweight / copies)
    for source in negativei:
        link(source, downhill, memoryweight / population)
    for source in positivee:
        link(source, downhill, memoryweight / copies)

    def concentrationdetector(channel, concentration, high):
        fraction = 1.0 - concentration if high else concentration
        voltage = -65.0 + 12.0 * minusfactor[channel] * fraction
        release = 1.0 / (1.0 + np.exp(-0.05 * (voltage + 15.0)))
        center = (-20.0 - 80.0 * 50.0 * release) / (1.0 + 0.8 + 50.0 * release)
        firststage = cell(1, -35.0, center, 0.8, 250.0, 15.0)
        link(tonic, firststage, 0.8)
        link(saltminus[channel], firststage, 50.0)
        return thresholded(firststage, 0.5, 1, 120.0)

    nearby = concentrationdetector(1, 0.80, True)
    strongup = thresholded(uphill, 0.82)
    weakup = thresholded(uphill, 0.72)
    gooddown = thresholded(downhill, 0.70)
    badup = thresholded(uphill, 0.59)
    baddown = thresholded(downhill, 0.59)
    goodup = excite([strongup, both(weakup, nearby)])
    runset = excite([both(goodup, highmode), both(gooddown, lowmode)])
    runreset = excite([both(baddown, highmode), both(badup, lowmode)])
    running = latch(runset, [negative(runreset)], 2.0, 2.5)

    # Offset arrival thresholds for the nose displacement during orbit entry.
    # The lower outward threshold adds margin for subsequent touch displacement.
    hightarget = concentrationdetector(1, 0.87, True)
    lowtarget = concentrationdetector(0, 0.14, False)
    peaktarget = concentrationdetector(1, 0.99, True)
    uncued = invert(highmemory)
    higharrivalrequest = excite([both(hightarget, highmemory), both(peaktarget, uncued)])
    higharrival = both(higharrivalrequest, ready)
    highcircle = latch(higharrival, [negative(lowmode)], 1.2, 8.0)
    lowarrival = both(both(lowtarget, lowmode), ready)
    lowcircle = latch(lowarrival, [negative(highmode)], 1.2, 8.0)
    circles = excite([highcircle, lowcircle])
    turnrequest = excite([invert(running), circles])
    turning = cell(1)
    link(turnrequest, turning, 2.0)
    link(touchednegative, turning, 5.0)
    turningnegative = negative(turning)

    kinds = []
    head = []
    base = []
    for j in motors:
        if j in fwd and j not in bwd:
            kind = 0
            value = 0.72
        elif j in bwd and j not in fwd:
            kind = 1
            value = 0.012
        elif j in fwd and j in bwd:
            kind = 2
            value = 0.5
        else:
            kind = 3
            value = 0.5
        kinds.append(kind)
        base.append(value)
        head.append((1.0 / max(1, len(dorsal)) if j in dorsal else 0.0) - (1.0 / max(1, len(ventral)) if j in ventral else 0.0))

    def balanced(values, adjustable):
        direction = [0.0 for j in motors]
        for kind in adjustable:
            members = [q for q in range(len(motors)) if kinds[q] == kind]
            if len(members) > 0:
                center = sum(head[q] for q in members) / len(members)
                for q in members:
                    direction[q] = head[q] - center
        denominator = sum(head[q] * direction[q] for q in range(len(motors)))
        correction = 0.0
        if denominator > 0.000000000001:
            correction = -sum(head[q] * values[q] for q in range(len(motors))) / denominator
        return [min(0.998, max(0.002, values[q] + correction * direction[q])) for q in range(len(motors))]

    base = balanced(base, [0, 3])
    turnvalues = base.copy()
    reversevalues = []
    fastvalues = []
    for q in range(len(motors)):
        j = motors[q]
        kind = kinds[q]
        if kind == 0 or kind == 3:
            if j in dorsal and j not in ventral:
                turnvalues[q] = 0.99
            elif j in ventral and j not in dorsal:
                turnvalues[q] = 0.01
        reversevalues.append(0.005 if kind == 0 else (0.985 if kind == 1 else 0.5))
        fastvalues.append(0.985 if kind == 0 else (0.005 if kind == 1 else 0.5))
    reversevalues = balanced(reversevalues, [1, 3])
    fastvalues = balanced(fastvalues, [0, 3])
    activeinputs = set(saltindices + [int(j) for j in context['idx_ant_touch']] + [int(j) for j in context['idx_post_touch']] + [int(j) for j in context['idx_cue']] + [int(j) for j in context['idx_cue_b']])
    for q in range(len(motors)):
        j = motors[q]
        if j not in activeinputs:
            resting = -50.0
            slope = 0.5
            threshold = resting - np.log(base[q] / (1.0 - base[q])) / slope
            leak[j] = resting
            bias[j] = 0.0
            beta[j] = slope
            theta[j] = threshold
            tau[j] = 50.0
            gain[j] = 0.0
            for target, positive, inhibitory in ((turnvalues[q], turning, turningnegative), (reversevalues[q], reversal, reversalnegative), (fastvalues[q], acceleration, accelerationnegative)):
                desired = threshold + np.log(target / (1.0 - target)) / slope
                if desired > resting + 0.00000001:
                    link(positive, j, (resting - desired) / desired)
                elif desired < resting - 0.00000001:
                    link(inhibitory, j, (resting - desired) / (desired + 80.0))

    return {
        'parameters': {'tau_m': tau, 'e_leak': leak, 'theta': theta, 'beta': beta, 'input_gain': gain, 'bias': bias},
        'signs': signs,
        'chem_sources': np.asarray(sources, dtype=np.int32),
        'chem_destinations': np.asarray(destinations, dtype=np.int32),
        'chem_weights': np.asarray(weights, dtype=np.float64),
        'gap_u': np.asarray(gapu, dtype=np.int32),
        'gap_v': np.asarray(gapv, dtype=np.int32),
        'gap_weights': np.asarray(gapw, dtype=np.float64)
    }
