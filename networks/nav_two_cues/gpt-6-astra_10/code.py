def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    used = np.zeros(n, dtype=np.bool_)
    times = np.full(n, 80.0)
    leak = np.full(n, -65.0)
    threshold = np.full(n, -40.0)
    slope = np.full(n, 0.6)
    gain = np.zeros(n)
    offset = np.zeros(n)
    sources = []
    destinations = []
    weights = []
    interneurons = [int(j) for j in context['idx_interneurons']]

    def allocate(count, polarity):
        candidates = [j for j in interneurons if not used[j] and fixed[j] == polarity]
        candidates = candidates + [j for j in interneurons if not used[j] and fixed[j] == 0]
        result = candidates[:count]
        for j in result:
            used[j] = True
            signs[j] = polarity
        return result

    def tune(nodes, tm=60.0, resting=-65.0, midpoint=-40.0, steepness=0.6, current=0.0):
        for j in nodes:
            times[j] = tm
            leak[j] = resting
            threshold[j] = midpoint
            slope[j] = steepness
            offset[j] = current

    def connect(origin, target, conductance):
        for j in target:
            count = len(origin) - (1 if j in origin else 0)
            if count > 0:
                strength = conductance / count
                for i in origin:
                    if i != j:
                        sources.append(int(i))
                        destinations.append(int(j))
                        weights.append(float(strength))

    salt = [int(j) for j in context['idx_salt']]
    anterior = [int(j) for j in context['idx_ant_touch']]
    posterior = [int(j) for j in context['idx_post_touch']]
    cues = [int(j) for j in context['idx_cue']]
    forward = [int(j) for j in context['idx_motor_fwd']]
    backward = [int(j) for j in context['idx_motor_bwd']]
    dorsal = [int(j) for j in context['idx_motor_dorsal']]
    ventral = [int(j) for j in context['idx_motor_ventral']]

    for j in salt + anterior + posterior + cues:
        gain[j] = 60.0
    tune(anterior + posterior + cues, tm=20.0)
    tune(salt, tm=20.0, midpoint=-50.0, steepness=0.4)
    tune(forward, tm=80.0, resting=-50.0, midpoint=-40.0, steepness=0.25, current=11.3)
    tune(backward, tm=80.0)
    tune(dorsal, tm=120.0, resting=-40.0, midpoint=-40.0, steepness=0.1)
    tune(ventral, tm=120.0, resting=-65.0, midpoint=-40.0, steepness=0.1)

    seenL = allocate(8, 1)
    seenR = allocate(8, 1)
    firstL = allocate(4, 1)
    firstLI = allocate(4, -1)
    firstR = allocate(4, 1)
    firstRI = allocate(4, -1)
    arrested = allocate(8, 1)
    pinch = allocate(4, 1)
    bothCues = allocate(4, 1)
    falling = allocate(8, 1)
    rising = allocate(8, 1)
    gateL = allocate(4, 1)
    gateR = allocate(4, 1)
    mismatch = allocate(4, 1)
    mismatchI = allocate(4, -1)
    matchI = allocate(4, -1)
    defaultContextI = allocate(4, -1)
    reverseAnterior = allocate(4, 1)
    reversePosterior = allocate(4, 1)
    accelerateAnterior = allocate(4, 1)
    acceleratePosterior = allocate(4, 1)
    reverseI = allocate(4, -1)
    arrestI = allocate(4, -1)
    resetI = allocate(4, -1)
    straightenI = allocate(4, -1)

    # Distributed recurrent populations retain the cue and arrest states.
    for population in [seenL, seenR, firstL, firstR, arrested]:
        tune(population, tm=100.0)
        connect(population, population, 1.3)

    for population in [firstLI, firstRI, mismatchI, reverseI, arrestI, resetI, straightenI]:
        tune(population, tm=40.0, midpoint=-45.0)

    for population in [matchI, defaultContextI]:
        tune(population, tm=40.0, resting=-35.0, midpoint=-45.0)

    for population in [gateL, gateR, reverseAnterior, reversePosterior, accelerateAnterior, acceleratePosterior]:
        tune(population, tm=40.0)

    for population in [mismatch, pinch, bothCues]:
        tune(population, tm=40.0, midpoint=-30.0, steepness=0.8)

    for population in [falling, rising]:
        tune(population, tm=60.0, midpoint=-45.0, steepness=0.7)

    # Either cue can set its presence latch. Both presence latches
    # activate the mismatch conjunction after a mixed word.
    connect([cues[0]], seenL, 1.4)
    connect([cues[1]], seenR, 1.4)
    connect(seenL, mismatch, 0.7)
    connect(seenR, mismatch, 0.7)
    connect(mismatch, mismatchI, 1.6)
    connect(mismatchI, matchI, 4.0)

    # The first letter closes the write gate for the opposite context.
    connect([cues[0]], gateL, 1.5)
    connect([cues[1]], gateR, 1.5)
    connect(gateL, firstL, 1.5)
    connect(gateR, firstR, 1.5)
    connect(firstL, firstLI, 1.4)
    connect(firstR, firstRI, 1.4)
    connect(firstLI, gateR, 4.0)
    connect(firstRI, gateL, 4.0)
    connect(firstRI, defaultContextI, 4.0)

    # Tonic curvature initiates exploration. A favorable concentration
    # change suppresses curvature: increases for matches, decreases
    # for mismatches. Thus straight runs require favorable evidence.
    connect([salt[1]], falling, 1.0)
    connect([salt[0]], rising, 1.0)
    connect(matchI, falling, 4.0)
    connect(mismatchI, rising, 4.0)
    connect(falling, straightenI, 1.6)
    connect(rising, straightenI, 1.6)
    connect(straightenI, dorsal, 1.7)

    # First-letter context selects reversal or acceleration by site.
    connect(anterior, reverseAnterior, 1.5)
    connect(posterior, reversePosterior, 1.5)
    connect(anterior, accelerateAnterior, 1.5)
    connect(posterior, acceleratePosterior, 1.5)
    connect(firstRI, reverseAnterior, 4.0)
    connect(firstRI, acceleratePosterior, 4.0)
    connect(defaultContextI, reversePosterior, 4.0)
    connect(defaultContextI, accelerateAnterior, 4.0)

    connect(reverseAnterior, backward, 2.0)
    connect(reversePosterior, backward, 2.0)
    connect(reverseAnterior, reverseI, 1.5)
    connect(reversePosterior, reverseI, 1.5)
    connect(reverseI, forward, 3.0)
    connect(accelerateAnterior, forward, 1.0)
    connect(acceleratePosterior, forward, 1.0)

    # Touch coincidence writes the arrest latch; cue coincidence clears
    # it. Individual sites and individual cue channels stay subthreshold.
    connect(anterior, pinch, 0.7)
    connect(posterior, pinch, 0.7)
    connect([cues[0]], bothCues, 0.7)
    connect([cues[1]], bothCues, 0.7)
    connect(pinch, arrested, 1.5)
    connect(arrested, arrestI, 1.5)
    connect(arrestI, forward, 5.0)
    connect(arrestI, backward, 5.0)
    connect(bothCues, resetI, 1.5)
    connect(resetI, arrested, 4.0)
    connect(resetI, arrestI, 4.0)

    groups = [
        {'family': 'B1', 'cells': seenL},
        {'family': 'B1', 'cells': seenR},
        {'family': 'B2', 'cells': firstL + firstLI},
        {'family': 'B2', 'cells': firstR + firstRI},
        {'family': 'B3', 'cells': arrested},
        {'family': 'B3', 'cells': pinch + bothCues},
        {'family': 'B4', 'cells': falling},
        {'family': 'B4', 'cells': rising}
    ]

    gain = np.where(np.asarray(context['input_mask'], dtype=np.bool_), gain, 0.0)
    return {
        'parameters': {
            'tau_m': times,
            'e_leak': leak,
            'theta': threshold,
            'beta': slope,
            'input_gain': gain,
            'bias': offset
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
