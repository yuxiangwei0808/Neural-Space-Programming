def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'])
    inter = [int(cell) for cell in context['idx_interneurons']]
    free = [cell for cell in inter if fixed[cell] != 1 and fixed[cell] != -1]
    negative = ([cell for cell in inter if fixed[cell] == -1] + free)[:27]
    reserved = set(negative)
    positive = [cell for cell in inter if fixed[cell] == 1]
    positive = positive + [cell for cell in free if cell not in reserved]
    signs = np.where(fixed == -1, -1, 1).astype(np.int8)
    for cell in negative:
        signs[cell] = -1
    cursor = [0, 0]

    def allocate(count, polarity):
        slot = 0 if polarity == 1 else 1
        pool = positive if polarity == 1 else negative
        start = cursor[slot]
        result = pool[start:start + count]
        cursor[slot] = start + count
        return result

    mismatch = allocate(16, 1)
    turning = allocate(16, 1)
    anterior = allocate(16, 1)
    posterior = allocate(16, 1)
    coincidence = allocate(16, 1)
    pinchRelay = allocate(16, 1)
    reversal = allocate(16, 1)
    acceleration = allocate(16, 1)
    firstL = allocate(20, 1)
    firstR = allocate(20, 1)
    writerL = allocate(1, 1)
    writerR = allocate(1, 1)
    readyGate = allocate(1, 1)
    ready = allocate(8, 1)
    mismatchLR = allocate(1, 1)
    mismatchRL = allocate(1, 1)
    rising = allocate(4, 1)
    falling = allocate(4, 1)
    reverseAnterior = allocate(4, 1)
    reversePosterior = allocate(4, 1)
    acceleratePosterior = allocate(4, 1)
    accelerateAnterior = allocate(4, 1)
    arrested = allocate(12, 1)
    writeLock = allocate(1, -1)
    cueBrake = allocate(2, -1)
    mismatchBrake = allocate(2, -1)
    attractiveGood = allocate(4, -1)
    repulsiveGood = allocate(4, -1)
    contextBrake = allocate(2, -1)
    reverseBrake = allocate(4, -1)
    arrestBrake = allocate(4, -1)
    clearArrest = allocate(4, -1)

    tau = np.full(n, 20.0, dtype=np.float64)
    leak = np.full(n, -65.0, dtype=np.float64)
    threshold = np.full(n, -40.0, dtype=np.float64)
    slope = np.full(n, 0.8, dtype=np.float64)
    gain = np.zeros(n, dtype=np.float64)
    bias = np.zeros(n, dtype=np.float64)
    sources = []
    destinations = []
    weights = []
    gapU = []
    gapV = []
    gapWeights = []

    def tune(pool, rest, level, steepness=0.8, time=20.0):
        for cell in pool:
            leak[cell] = rest
            threshold[cell] = level
            slope[cell] = steepness
            tau[cell] = time

    def wire(origin, target, total):
        strength = total / len(origin)
        for source in origin:
            for destination in target:
                if source != destination:
                    sources.append(source)
                    destinations.append(destination)
                    weights.append(strength)

    def recurrent(pool):
        strength = 1.3 / (len(pool) - 1)
        for source in pool:
            for destination in pool:
                if source != destination:
                    sources.append(source)
                    destinations.append(destination)
                    weights.append(strength)

    def electricalRing(pool):
        for position, cell in enumerate(pool):
            other = pool[(position + 1) % len(pool)]
            gapU.append(min(cell, other))
            gapV.append(max(cell, other))
            gapWeights.append(0.08)

    salt = [int(cell) for cell in context['idx_salt']]
    ant = [int(cell) for cell in context['idx_ant_touch']]
    post = [int(cell) for cell in context['idx_post_touch']]
    cue = [int(cell) for cell in context['idx_cue']]
    forward = [int(cell) for cell in context['idx_motor_fwd']]
    backward = [int(cell) for cell in context['idx_motor_bwd']]
    dorsal = [int(cell) for cell in context['idx_motor_dorsal']]
    ventral = [int(cell) for cell in context['idx_motor_ventral']]

    tune(forward, -45.0, -45.0, 0.4, 60.0)
    tune(backward, -65.0, -50.0, 0.6, 40.0)
    tune(dorsal, -65.0, -35.0, 0.12, 60.0)
    tune(ventral, -65.0, -35.0, 0.12, 60.0)
    tune(cue, -65.0, -40.0)
    tune(ant, -65.0, -40.0)
    tune(post, -65.0, -40.0)
    tune([salt[0]], -65.0, -53.0)
    tune([salt[1]], -65.0, -50.0)
    for pool in (salt, ant, post, cue):
        for cell in pool:
            gain[cell] = 60.0
    gain = gain * np.asarray(context['input_mask'], dtype=np.float64)

    # First-letter registers close their own write window.
    tune(writeLock, -65.0, -40.0, 0.8, 200.0)
    wire([cue[0]], writerL, 1.4)
    wire([cue[1]], writerR, 1.4)
    wire(writeLock, writerL, 4.0)
    wire(writeLock, writerR, 4.0)
    wire(writerL, firstL, 1.3)
    wire(writerR, firstR, 1.3)
    wire(firstL, writeLock, 1.3)
    wire(firstR, writeLock, 1.3)
    recurrent(firstL)
    recurrent(firstR)

    # A separate recurrent register becomes ready after the first cue ends.
    wire([cue[0]], cueBrake, 1.3)
    wire([cue[1]], cueBrake, 1.3)
    wire(firstL, readyGate, 1.3)
    wire(firstR, readyGate, 1.3)
    wire(cueBrake, readyGate, 4.0)
    wire(readyGate, ready, 1.3)
    recurrent(ready)

    # Three-input conjunctions recognize the two unequal words.
    tune(mismatchLR, -75.0, -34.0)
    tune(mismatchRL, -75.0, -34.0)
    wire(firstL, mismatchLR, 0.5)
    wire([cue[1]], mismatchLR, 0.5)
    wire(ready, mismatchLR, 0.5)
    wire(firstR, mismatchRL, 0.5)
    wire([cue[0]], mismatchRL, 0.5)
    wire(ready, mismatchRL, 0.5)
    wire(mismatchLR, mismatch, 1.3)
    wire(mismatchRL, mismatch, 1.3)
    recurrent(mismatch)

    # Favorable salt changes suppress a tonic, consistently directed turn.
    tune(rising, -75.0, -40.0)
    tune(falling, -75.0, -40.0)
    tune(turning, -35.0, -40.0, 0.8, 60.0)
    tune(repulsiveGood, -75.0, -35.0)
    wire([salt[0]], rising, 3.0)
    wire([salt[1]], falling, 3.0)
    wire(mismatch, mismatchBrake, 1.3)
    wire(rising, attractiveGood, 1.3)
    wire(mismatchBrake, attractiveGood, 4.0)
    wire(falling, repulsiveGood, 0.75)
    wire(mismatch, repulsiveGood, 0.75)
    wire(attractiveGood, turning, 2.0)
    wire(repulsiveGood, turning, 2.0)
    wire(turning, dorsal, 0.8)

    # The retained first letter independently permutes touch responses.
    wire(ant, anterior, 1.3)
    wire(post, posterior, 1.3)
    wire(firstR, contextBrake, 1.3)
    wire(anterior, reverseAnterior, 1.3)
    wire(contextBrake, reverseAnterior, 4.0)
    wire(posterior, acceleratePosterior, 1.3)
    wire(contextBrake, acceleratePosterior, 4.0)
    tune(reversePosterior, -75.0, -35.0)
    tune(accelerateAnterior, -75.0, -35.0)
    wire(posterior, reversePosterior, 0.75)
    wire(firstR, reversePosterior, 0.75)
    wire(anterior, accelerateAnterior, 0.75)
    wire(firstR, accelerateAnterior, 0.75)
    wire(reverseAnterior, reversal, 1.3)
    wire(reversePosterior, reversal, 1.3)
    wire(acceleratePosterior, acceleration, 1.3)
    wire(accelerateAnterior, acceleration, 1.3)
    wire(reversal, backward, 1.4)
    wire(reversal, reverseBrake, 1.3)
    wire(reverseBrake, forward, 2.8)
    wire(acceleration, forward, 0.9)

    # Pinch coincidence sets an arrest attractor; cue coincidence clears it.
    tune(coincidence, -75.0, -35.0)
    wire(ant, coincidence, 0.75)
    wire(post, coincidence, 0.75)
    wire(coincidence, pinchRelay, 1.3)
    wire(pinchRelay, arrested, 1.3)
    recurrent(arrested)
    tune(clearArrest, -75.0, -35.0)
    wire([cue[0]], clearArrest, 0.75)
    wire([cue[1]], clearArrest, 0.75)
    wire(clearArrest, arrested, 4.0)
    wire(arrested, arrestBrake, 1.3)
    wire(arrestBrake, forward, 4.0)
    wire(arrestBrake, backward, 4.0)

    for pool in (firstL, firstR, ready, mismatch, arrested):
        electricalRing(pool)

    groups = [
        {'family': 'B1', 'cells': mismatch},
        {'family': 'B1', 'cells': turning},
        {'family': 'B2', 'cells': anterior},
        {'family': 'B2', 'cells': posterior},
        {'family': 'B3', 'cells': coincidence},
        {'family': 'B3', 'cells': pinchRelay},
        {'family': 'B4', 'cells': reversal},
        {'family': 'B4', 'cells': acceleration}
    ]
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
        'chem_sources': np.array(sources, dtype=np.int32),
        'chem_destinations': np.array(destinations, dtype=np.int32),
        'chem_weights': np.array(weights, dtype=np.float64),
        'gap_u': np.array(gapU, dtype=np.int32),
        'gap_v': np.array(gapV, dtype=np.int32),
        'gap_weights': np.array(gapWeights, dtype=np.float64),
        'groups': groups
    }
