def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    tau = np.full(n, 60.0)
    leak = np.full(n, -65.0)
    theta = np.full(n, -35.0)
    beta = np.full(n, 0.8)
    gain = np.zeros(n)
    bias = np.zeros(n)
    interneurons = [int(c) for c in context['idx_interneurons']]
    positive = [c for c in interneurons if fixed[c] == 1]
    negative = [c for c in interneurons if fixed[c] == -1]
    free = [c for c in interneurons if fixed[c] == 0]
    used = []
    sources = []
    destinations = []
    weights = []

    def configure(cells, resting, threshold, slope, time, sensitivity=0.0):
        for c in cells:
            leak[c] = resting
            theta[c] = threshold
            beta[c] = slope
            tau[c] = time
            gain[c] = sensitivity

    def population(count, polarity, resting=-65.0, threshold=-35.0, slope=0.8, time=60.0):
        candidates = positive + free if polarity == 1 else negative + free
        cells = [c for c in candidates if c not in used][:count]
        for c in cells:
            used.append(c)
            signs[c] = polarity
        configure(cells, resting, threshold, slope, time)
        return cells

    def wire(pre, post, conductance):
        weight = float(conductance) / len(pre)
        for a in pre:
            for b in post:
                if a != b:
                    sources.append(int(a))
                    destinations.append(int(b))
                    weights.append(weight)

    def recurrent(cells, conductance):
        wire(cells, cells, conductance * len(cells) / (len(cells) - 1))

    salt = [int(c) for c in context['idx_salt']]
    anterior = [int(c) for c in context['idx_ant_touch']]
    posterior = [int(c) for c in context['idx_post_touch']]
    cues = [int(c) for c in context['idx_cue']]
    forward = [int(c) for c in context['idx_motor_fwd']]
    backward = [int(c) for c in context['idx_motor_bwd']]
    dorsal = [int(c) for c in context['idx_motor_dorsal']]
    ventral = [int(c) for c in context['idx_motor_ventral']]
    cueL = [cues[0]]
    cueR = [cues[1]]

    configure(salt, -65.0, -50.0, 0.25, 20.0, 60.0)
    configure(anterior + posterior + cues, -65.0, -35.0, 0.8, 20.0, 60.0)
    configure(forward, -45.0, -46.0, 0.2, 60.0)
    configure(backward, -65.0, -40.0, 0.5, 60.0)
    configure(dorsal, -45.0, -45.0, 0.2, 20.0)
    configure(ventral, -65.0, -45.0, 0.2, 20.0)

    # First-letter memory: mutually protected excitatory attractors.
    firstL = population(12, 1, time=120.0)
    firstR = population(12, 1, time=120.0)
    leftLock = population(8, -1, time=40.0)
    rightLock = population(8, -1, time=40.0)
    wire(cueL, firstL, 2.0)
    wire(cueR, firstR, 2.0)
    recurrent(firstL, 1.6)
    recurrent(firstR, 1.6)
    wire(firstL, leftLock, 1.8)
    wire(firstR, rightLock, 1.8)
    wire(leftLock, firstR, 3.5)
    wire(rightLock, firstL, 3.5)

    # An opposite cue sets a separate persistent mismatch bit.
    oppositeL = population(6, 1, threshold=-30.0, time=40.0)
    oppositeR = population(6, 1, threshold=-30.0, time=40.0)
    mismatch = population(12, 1, time=120.0)
    wire(cueL, oppositeL, 0.75)
    wire(firstR, oppositeL, 0.75)
    wire(cueR, oppositeR, 0.75)
    wire(firstL, oppositeR, 0.75)
    wire(oppositeL, mismatch, 2.2)
    wire(oppositeR, mismatch, 2.2)
    recurrent(mismatch, 1.6)

    # Complementary mode inhibition selects the favorable salt derivative.
    blockAttract = population(8, -1, time=40.0)
    blockRepel = population(8, -1, resting=-35.0, threshold=-45.0, time=40.0)
    wire(mismatch, blockAttract, 1.8)
    wire(blockAttract, blockRepel, 3.0)
    upRun = population(16, -1, slope=0.3, time=20.0)
    downRun = population(16, -1, slope=0.3, time=20.0)
    wire([salt[0]], upRun, 2.0)
    wire([salt[1]], downRun, 2.0)
    wire(blockAttract, upRun, 3.0)
    wire(blockRepel, downRun, 3.0)
    wire(upRun, dorsal, 1.5)
    wire(downRun, dorsal, 1.5)

    # Four distinct context-dependent touch pathways.
    antReverse = population(16, 1, time=40.0)
    postReverse = population(16, 1, threshold=-30.0, time=40.0)
    postFast = population(16, 1, time=40.0)
    antFast = population(16, 1, threshold=-30.0, time=40.0)
    wire(anterior, antReverse, 1.8)
    wire(posterior, postFast, 1.8)
    wire(rightLock, antReverse, 3.0)
    wire(rightLock, postFast, 3.0)
    wire(posterior, postReverse, 0.75)
    wire(firstR, postReverse, 0.75)
    wire(anterior, antFast, 0.75)
    wire(firstR, antFast, 0.75)

    reverseBrake = population(12, -1, time=40.0)
    wire(antReverse, backward, 2.0)
    wire(postReverse, backward, 2.0)
    wire(antReverse, reverseBrake, 2.0)
    wire(postReverse, reverseBrake, 2.0)
    wire(reverseBrake, forward, 1.5)
    wire(postFast, forward, 0.6)
    wire(antFast, forward, 0.6)

    # Arrest requires two mutually sustaining populations, without within-population feedback.
    arrestA = population(16, 1, time=120.0)
    arrestB = population(16, 1, time=120.0)
    pinch = population(8, 1, threshold=-30.0, time=40.0)
    resume = population(8, -1, threshold=-30.0, time=40.0)
    halt = population(8, -1, time=40.0)
    wire(anterior, pinch, 0.75)
    wire(posterior, pinch, 0.75)
    wire(pinch, arrestA, 2.4)
    wire(pinch, arrestB, 2.4)
    wire(arrestA, arrestB, 1.6)
    wire(arrestB, arrestA, 1.6)
    wire(cueL, resume, 0.75)
    wire(cueR, resume, 0.75)
    wire(resume, arrestA, 4.0)
    wire(resume, arrestB, 4.0)
    wire(arrestA, halt, 0.8)
    wire(arrestB, halt, 0.8)
    wire(halt, forward, 4.0)
    wire(halt, backward, 4.0)

    groups = [
        {'family': 'B1', 'cells': upRun},
        {'family': 'B1', 'cells': downRun},
        {'family': 'B2', 'cells': antReverse},
        {'family': 'B2', 'cells': postReverse},
        {'family': 'B4', 'cells': postFast},
        {'family': 'B4', 'cells': antFast},
        {'family': 'B3', 'cells': arrestA},
        {'family': 'B3', 'cells': arrestB}
    ]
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
        'chem_sources': np.array(sources, dtype=np.int32),
        'chem_destinations': np.array(destinations, dtype=np.int32),
        'chem_weights': np.array(weights, dtype=np.float64),
        'gap_u': np.zeros(0, dtype=np.int32),
        'gap_v': np.zeros(0, dtype=np.int32),
        'gap_weights': np.zeros(0, dtype=np.float64),
        'groups': groups
    }
