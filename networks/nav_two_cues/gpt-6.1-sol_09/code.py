def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'])
    signs = np.where(fixed < 0, -1, 1).astype(np.int8)
    pool = [int(cell) for cell in context['idx_interneurons']]
    used = []
    sources = []
    destinations = []
    weights = []

    tau = np.full(n, 100.0, dtype=np.float64)
    leak = np.full(n, -65.0, dtype=np.float64)
    threshold = np.full(n, -40.0, dtype=np.float64)
    slope = np.full(n, 0.8, dtype=np.float64)
    gain = np.zeros(n, dtype=np.float64)
    bias = np.zeros(n, dtype=np.float64)

    def population(count, polarity=1):
        candidates = [cell for cell in pool if fixed[cell] == polarity]
        candidates = candidates + [cell for cell in pool if fixed[cell] != 1 and fixed[cell] != -1]
        cells = []
        for cell in candidates:
            if len(cells) < count and cell not in used:
                cells.append(cell)
                used.append(cell)
                signs[cell] = polarity
        return cells

    def link(origin, target, strength):
        for destination in target:
            count = len(origin) - int(destination in origin)
            if count > 0:
                weight = strength / count
                for source in origin:
                    if source != destination:
                        sources.append(source)
                        destinations.append(destination)
                        weights.append(weight)

    saltL = [int(context['idx_salt'][0])]
    saltR = [int(context['idx_salt'][1])]
    cueL = [int(context['idx_cue'][0])]
    cueR = [int(context['idx_cue'][1])]
    anterior = [int(cell) for cell in context['idx_ant_touch']]
    posterior = [int(cell) for cell in context['idx_post_touch']]
    forward = [int(cell) for cell in context['idx_motor_fwd']]
    backward = [int(cell) for cell in context['idx_motor_bwd']]
    dorsal = [int(cell) for cell in context['idx_motor_dorsal']]
    ventral = [int(cell) for cell in context['idx_motor_ventral']]

    for cell in saltL + saltR:
        tau[cell] = 60.0
        threshold[cell] = -53.0
        gain[cell] = 60.0
    for cell in cueL + cueR:
        tau[cell] = 40.0
        threshold[cell] = -45.0
        gain[cell] = 60.0
    for cell in anterior + posterior:
        tau[cell] = 30.0
        threshold[cell] = -45.0
        gain[cell] = 60.0

    for cell in forward:
        tau[cell] = 80.0
        leak[cell] = -50.0
        bias[cell] = 10.0
        threshold[cell] = -42.0
        slope[cell] = 0.2
    for cell in backward:
        tau[cell] = 80.0
        threshold[cell] = -40.0
        slope[cell] = 0.4
    for cell in dorsal + ventral:
        tau[cell] = 80.0
        leak[cell] = -65.0
        bias[cell] = 0.0
        threshold[cell] = -40.0
        slope[cell] = 0.25
        gain[cell] = 0.0

    firstL = population(8)
    firstR = population(8)
    firstLi = population(6, -1)
    firstRi = population(6, -1)

    differentLR = population(6)
    differentRL = population(6)
    different = population(10)
    differenti = population(6, -1)

    reverseL = population(6)
    reverseR = population(6)
    accelerateL = population(6)
    accelerateR = population(6)

    reverse = population(10)
    reversei = population(10, -1)
    accelerate = population(12)

    pinch = population(8)
    pinchSet = population(8)
    bothCues = population(8)
    cueReset = population(8, -1)
    arrest = population(12)
    arresti = population(12, -1)

    goodMatch = population(5)
    badMatch = population(5)
    goodDifferent = population(5)
    badDifferent = population(5)
    good = population(10)
    bad = population(10)
    run = population(10)
    runi = population(8, -1)
    turn = population(10)
    turni = population(8, -1)

    # First-letter memory: recurrent winners resist subsequent cue pulses.
    link(firstL, firstL, 1.6)
    link(firstR, firstR, 1.6)
    link(cueL, firstL, 3.0)
    link(cueR, firstR, 3.0)
    link(firstL, firstLi, 1.4)
    link(firstR, firstRi, 1.4)
    link(firstLi, firstR, 8.0)
    link(firstRi, firstL, 8.0)

    # An opposite later cue sets a persistent mismatch bit.
    link(firstL, differentLR, 0.44)
    link(cueR, differentLR, 0.44)
    link(firstR, differentRL, 0.44)
    link(cueL, differentRL, 0.44)
    link(differentLR, different, 3.0)
    link(differentRL, different, 3.0)
    link(different, different, 1.6)
    link(different, differenti, 1.4)

    # Context selects the meaning of each touch site.
    link(firstL, reverseL, 0.44)
    link(anterior, reverseL, 0.44)
    link(firstR, reverseR, 0.44)
    link(posterior, reverseR, 0.44)
    link(firstL, accelerateL, 0.44)
    link(posterior, accelerateL, 0.44)
    link(firstR, accelerateR, 0.44)
    link(anterior, accelerateR, 0.44)
    link(reverseL, reverse, 1.4)
    link(reverseR, reverse, 1.4)
    link(reverse, reversei, 1.4)
    link(reverse, backward, 1.2)
    link(reversei, forward, 2.0)
    link(accelerateL, accelerate, 1.4)
    link(accelerateR, accelerate, 1.4)
    link(accelerate, forward, 1.2)

    # Independent coincidence detectors set and clear the arrest memory.
    link(anterior, pinch, 0.44)
    link(posterior, pinch, 0.44)
    link(pinch, pinchSet, 1.4)
    link(pinchSet, arrest, 3.0)
    link(arrest, arrest, 1.6)
    link(arrest, arresti, 1.4)
    link(arresti, forward, 2.0)
    link(arresti, backward, 4.0)
    link(cueL, bothCues, 0.44)
    link(cueR, bothCues, 0.44)
    link(bothCues, cueReset, 1.4)
    link(cueReset, arrest, 10.0)

    # The mismatch memory exchanges favorable and unfavorable salt signals.
    link(saltL, goodMatch, 1.1)
    link(saltR, badMatch, 1.1)
    link(differenti, goodMatch, 4.0)
    link(differenti, badMatch, 4.0)
    link(saltR, goodDifferent, 0.40)
    link(different, goodDifferent, 0.40)
    link(saltL, badDifferent, 0.40)
    link(different, badDifferent, 0.40)

    # A static relay chain delays favorable evidence during a turn.
    # Sustained evidence reaches its end; brief head-motion transients fade.
    for cell in good:
        tau[cell] = 250.0
    link(goodMatch, [good[0]], 1.3)
    link(goodDifferent, [good[0]], 1.3)
    for stage in range(1, len(good)):
        link([good[stage - 1]], [good[stage]], 1.0)
    link(badMatch, bad, 1.3)
    link(badDifferent, bad, 1.3)

    # Recurrent run/turn selection retains decisions between sensory events.
    for cell in turn:
        leak[cell] = -35.0
        threshold[cell] = -45.0
    link(run, run, 1.6)
    link(run, runi, 1.4)
    link(runi, turn, 6.0)
    link(turn, turni, 1.4)
    link(turni, run, 6.0)
    link([good[len(good) - 1]], run, 12.0)
    link(bad, turn, 12.0)
    link(turn, dorsal, 0.78)

    groups = [
        {'family': 'B1', 'cells': differentLR + differentRL + different + differenti},
        {'family': 'B1', 'cells': goodMatch + badMatch + goodDifferent + badDifferent + good + bad + run + runi + turn + turni},
        {'family': 'B2', 'cells': firstL + firstR + firstLi + firstRi},
        {'family': 'B2', 'cells': reverseL + reverseR + accelerateL + accelerateR},
        {'family': 'B3', 'cells': pinch + pinchSet + bothCues + cueReset},
        {'family': 'B3', 'cells': arrest + arresti},
        {'family': 'B4', 'cells': reverse + reversei},
        {'family': 'B4', 'cells': accelerate}
    ]

    gain = np.where(np.asarray(context['input_mask'], dtype=np.bool_), gain, 0.0)
    return {
        'parameters': {
            'tau_m': tau,
            'e_leak': leak,
            'theta': threshold,
            'beta': slope,
            'input_gain': gain,
            'bias': bias
        },
        'signs': signs,
        'chem_sources': np.asarray(sources, dtype=np.int32),
        'chem_destinations': np.asarray(destinations, dtype=np.int32),
        'chem_weights': np.asarray(weights, dtype=np.float64),
        'gap_u': np.zeros(0, dtype=np.int32),
        'gap_v': np.zeros(0, dtype=np.int32),
        'gap_weights': np.zeros(0, dtype=np.float64),
        'groups': groups
    }
