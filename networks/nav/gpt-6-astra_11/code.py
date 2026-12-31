def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    parameters = {
        'tau_m': np.full(n, 20.0),
        'e_leak': np.full(n, -65.0),
        'theta': np.full(n, -30.0),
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
    reserved = [i for i in range(n) if bool(context['input_mask'][i])]
    for key in ['idx_motor_fwd', 'idx_motor_bwd', 'idx_motor_dorsal', 'idx_motor_ventral']:
        for value in context[key]:
            reserved.append(int(value))
    used = []

    def configure(cell, tau, leak, threshold, slope, bias, gain=0.0):
        parameters['tau_m'][cell] = tau
        parameters['e_leak'][cell] = leak
        parameters['theta'][cell] = threshold
        parameters['beta'][cell] = slope
        parameters['bias'][cell] = bias
        parameters['input_gain'][cell] = gain

    def allocate(polarity):
        candidates = [i for i in range(n) if i not in reserved and i not in used and int(fixed[i]) == polarity]
        if len(candidates) == 0:
            candidates = [i for i in range(n) if i not in reserved and i not in used and int(fixed[i]) == 0]
        cell = candidates[0]
        used.append(cell)
        signs[cell] = polarity
        return cell

    def connect(source, destination, weight):
        if source != destination and weight > 0.0:
            sources.append(int(source))
            destinations.append(int(destination))
            weights.append(float(weight))

    def electrical(a, b, weight):
        gapu.append(int(a))
        gapv.append(int(b))
        gapw.append(float(weight))

    def digital(polarity):
        cell = allocate(polarity)
        configure(cell, 20.0, -65.0, -30.0, 0.8, 0.0)
        return cell

    def tonic(polarity, slope=0.3, resting=-20.0):
        cell = allocate(polarity)
        configure(cell, 20.0, -35.0, -40.0, slope, resting + 35.0)
        return cell

    def relay(polarity, inputs, strength=2.2):
        cell = digital(polarity)
        for source in inputs:
            connect(source, cell, strength)
        return cell

    def memory(inputs):
        a = digital(1)
        b = digital(1)
        connect(a, b, 2.5)
        connect(b, a, 2.5)
        for source in inputs:
            connect(source, a, 2.5)
            connect(source, b, 2.5)
        inhibitory = relay(-1, [a, b], 1.3)
        return (a, b, inhibitory)

    def sensory(cell):
        cell = int(cell)
        configure(cell, 20.0, -65.0, -40.0, 0.8, 0.0, 60.0)
        if int(fixed[cell]) != -1:
            signs[cell] = 1
            return cell
        copy = allocate(1)
        configure(copy, 20.0, -65.0, -48.0, 0.8, 0.0)
        electrical(cell, copy, 50.0)
        return copy

    def pooled_touch(indices):
        cells = [sensory(int(i)) for i in indices]
        output = digital(1)
        for cell in cells:
            connect(cell, output, 2.2 / len(cells))
        return output

    anterior = pooled_touch(context['idx_ant_touch'])
    posterior = pooled_touch(context['idx_post_touch'])
    highcue = sensory(context['idx_cue'][0])
    lowcue = sensory(context['idx_cue'][1])
    keepcue = sensory(context['idx_cue_b'][0])
    swapcue = sensory(context['idx_cue_b'][1])

    # Independent recurrent attractors store cue presence, target and mapping.
    cued = memory([highcue, lowcue])
    lowmemory = memory([lowcue])
    swapmemory = memory([swapcue])
    burstmemory = memory([])
    highreset = relay(-1, [highcue])
    keepreset = relay(-1, [keepcue])
    postreset = relay(-1, [posterior])
    for cell in lowmemory[:2]:
        connect(highreset, cell, 3.5)
    for cell in swapmemory[:2]:
        connect(keepreset, cell, 3.5)
    for cell in burstmemory[:2]:
        connect(postreset, cell, 3.5)

    uncued = tonic(-1, 0.8)
    uncuedpositive = tonic(1, 0.8)
    connect(cued[2], uncued, 3.5)
    connect(cued[2], uncuedpositive, 3.5)
    lowtarget = relay(1, [lowmemory[0], burstmemory[0]])
    lowtargeti = relay(-1, [lowtarget])
    hightargeti = tonic(-1, 0.8)
    connect(lowtargeti, hightargeti, 3.5)

    # Cue B gates the reflex routes independently of target memory.
    antkeep = relay(1, [anterior], 1.8)
    postkeep = relay(1, [posterior], 1.8)
    connect(swapmemory[2], antkeep, 3.5)
    connect(swapmemory[2], postkeep, 3.5)
    antswap = digital(1)
    postswap = digital(1)
    connect(anterior, antswap, 0.85)
    connect(swapmemory[0], antswap, 0.85)
    connect(posterior, postswap, 0.85)
    connect(swapmemory[0], postswap, 0.85)
    reversal = [antkeep, postswap]
    acceleration = [postkeep, antswap]
    reversali = relay(-1, reversal)

    # Distributed recurrent integration retains a transient trace between taps.
    population = 24
    operating = -50.0
    release = 0.30
    slope = 0.10
    feedback = 0.94
    recurrent = feedback / ((-operating) * slope * release * (1.0 - release) - feedback * release)
    threshold = operating - np.log(release / (1.0 - release)) / slope
    equilibrium_drive = operating * (1.0 + recurrent * release)
    accumulator = []
    for index in range(population):
        cell = allocate(1)
        configure(cell, 250.0, -65.0, threshold, slope, equilibrium_drive + 65.0)
        accumulator.append(cell)
        connect(anterior, cell, 0.055)
    for source in accumulator:
        for destination in accumulator:
            if source != destination:
                connect(source, destination, recurrent / (population - 1))
    burstlevel = allocate(1)
    configure(burstlevel, 20.0, -75.0, -30.0, 0.8, -15.0)
    # Increase separation between isolated half-second touches and tap bursts.
    for source in accumulator:
        connect(source, burstlevel, (2.0 / 0.422) / population)
    bursttrigger = relay(1, [burstlevel], 2.333333333333333)
    for cell in burstmemory[:2]:
        connect(bursttrigger, cell, 2.5)

    # Broad salt release curves support opponent conductance comparators.
    salt = []
    voltagefollowers = []
    for index in range(2):
        raw = int(context['idx_salt'][index])
        polarity = -1 if index == 0 else 1
        configure(raw, 120.0, -65.0, -55.0, 0.05, 2.4 / 51.0, 60.0)
        load = 1.0
        if int(fixed[raw]) == 0 or int(fixed[raw]) == polarity:
            signs[raw] = polarity
            salt.append(raw)
        else:
            copy = allocate(polarity)
            ratio = 50.0 / 101.0
            configure(copy, 120.0, -65.0, -65.0 + 10.0 * ratio, 0.05 / ratio, 0.0)
            electrical(raw, copy, 50.0)
            salt.append(copy)
            load = 101.0 / 51.0
        follower = allocate(polarity)
        configure(follower, 250.0, -65.0, -64.6, 0.8, 0.0)
        coupling = load / (51.0 - load)
        electrical(raw, follower, coupling)
        voltagefollowers.append(follower)
    asel = salt[0]
    aser = salt[1]

    # Cue absence enables the separate homing comparator.
    opponent = allocate(1)
    configure(opponent, 250.0, -40.0, -41.1, 0.8, 0.0)
    connect(voltagefollowers[0], opponent, 8.0)
    connect(voltagefollowers[1], opponent, 8.0)
    homingturn = allocate(-1)
    configure(homingturn, 20.0, -65.0, -40.0, 0.8, 0.0)
    connect(opponent, homingturn, 1.25)
    connect(cued[2], homingturn, 3.5)

    # These calculations are closed-form equilibrium calibrations.
    def logit(value):
        return np.log(value / (1.0 - value))

    def salt_release(concentration):
        voltage = -65.0 + (51.0 / 52.0) * (12.0 * concentration + 2.4 / 51.0)
        return 1.0 / (1.0 + np.exp(-0.05 * (voltage + 55.0)))

    def opponent_voltage(concentration):
        left = salt_release(concentration)
        right = salt_release(1.0 - concentration)
        return (-40.0 - 640.0 * left) / (1.0 + 8.0 * (left + right))

    target = 0.80
    radius = np.sqrt(-50.0 * np.log(target))
    desired_phi = 1.0 / (7.2 * radius)
    dorsal_release = 1.0 / (1.0 + np.exp(-4.0))
    ventral_release = dorsal_release - desired_phi / 0.9
    ventral_voltage = -40.0 + logit(ventral_release) / 0.2
    ventral_inhibition = (-22.0 - ventral_voltage) / (80.0 + ventral_voltage)
    turn_release = ventral_inhibition / 1.05
    turn_voltage = -40.0 + logit(turn_release) / 0.8
    comparator_release = (65.0 / (-turn_voltage) - 1.0) / 1.25
    highthreshold = opponent_voltage(target) - logit(comparator_release) / 0.8
    highopponent = allocate(1)
    configure(highopponent, 250.0, -40.0, highthreshold, 0.8, 0.0)
    connect(asel, highopponent, 8.0)
    connect(aser, highopponent, 8.0)
    highturn = allocate(-1)
    configure(highturn, 20.0, -65.0, -40.0, 0.8, 0.0)
    connect(highopponent, highturn, 1.25)
    connect(lowtargeti, highturn, 3.5)
    connect(uncued, highturn, 3.5)

    # Downhill steering is bounded by a separate low-concentration detector.
    flee_release = 0.05
    flee_voltage = -40.0 + logit(flee_release) / 0.8
    flee_inhibition = (-20.0 - flee_voltage) / (80.0 + flee_voltage)
    low_comparator_release = flee_inhibition / 1.2
    lowthreshold = opponent_voltage(0.02) - logit(low_comparator_release) / 0.8
    lowopponent = allocate(-1)
    configure(lowopponent, 250.0, -40.0, lowthreshold, 0.8, 0.0)
    connect(asel, lowopponent, 8.0)
    connect(aser, lowopponent, 8.0)
    lowturn = tonic(-1, 0.8)
    connect(lowopponent, lowturn, 1.2)
    connect(hightargeti, lowturn, 3.5)
    connect(uncued, lowturn, 3.5)

    boundary_readers = []
    boundary_weight = 0.5 / salt_release(0.18)
    for index in range(4):
        cell = allocate(1)
        configure(cell, 250.0, -35.0, -40.0, 0.8, 15.0)
        connect(asel, cell, boundary_weight)
        boundary_readers.append(cell)
    boundary_gate = digital(1)
    for cell in boundary_readers:
        connect(cell, boundary_gate, 2.333333333333333 / len(boundary_readers))
    lowboundary = relay(-1, [boundary_gate], 2.333333333333333)
    connect(hightargeti, lowboundary, 3.5)
    connect(uncued, lowboundary, 3.5)

    # Faster cued cruising leaves more travel time after target switches.
    # Uncued inhibition compensates the bias increase at the homing equilibrium.
    cruise_bias = 4.0
    homing_voltage = (-50.0 + 1.4) / 1.04
    homing_compensation = (cruise_bias - 1.4) / (80.0 + homing_voltage)
    for value in context['idx_motor_fwd']:
        cell = int(value)
        configure(cell, 20.0, -50.0, -50.0, 0.2, cruise_bias)
        connect(reversali, cell, 1.2)
        connect(uncuedpositive, cell, 0.04)
        connect(uncued, cell, homing_compensation)
        for source in acceleration:
            connect(source, cell, 0.35)
    for value in context['idx_motor_bwd']:
        cell = int(value)
        configure(cell, 20.0, -65.0, -35.0, 0.6, 0.0)
        for source in reversal:
            connect(source, cell, 2.3)
    for value in context['idx_motor_dorsal']:
        cell = int(value)
        configure(cell, 40.0, -35.0, -40.0, 0.2, 15.0)
    for value in context['idx_motor_ventral']:
        cell = int(value)
        configure(cell, 40.0, -35.0, -40.0, 0.2, 13.0)
        connect(highturn, cell, 1.05)
        connect(lowturn, cell, 1.05)
        connect(lowboundary, cell, 1.0)
        connect(homingturn, cell, 1.05)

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
