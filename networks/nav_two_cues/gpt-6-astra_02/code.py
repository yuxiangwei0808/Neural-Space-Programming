def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'])
    signs = np.where(fixed < 0, -1, 1).astype(np.int8)
    interneurons = [int(i) for i in context['idx_interneurons']]
    inhibitory = ([i for i in interneurons if fixed[i] < 0] + [i for i in interneurons if fixed[i] == 0])[:36]
    excitatory = [i for i in interneurons if i not in inhibitory]
    signs[inhibitory] = -1

    seenL = excitatory[0:16]
    seenR = excitatory[16:32]
    firstL = excitatory[32:52]
    firstR = excitatory[52:72]
    pinch = excitatory[72:92]
    arrest = excitatory[92:112]
    reverse = excitatory[112:132]
    accelerate = excitatory[132:152]
    mismatch = excitatory[152:160]
    seek = excitatory[160:168]
    avoid = excitatory[168:184]
    turning = excitatory[184:192]
    delayCells = excitatory[192:208]
    delayStages = [delayCells[2 * k:2 * k + 2] for k in range(8)]

    inhibitL = inhibitory[0:4]
    inhibitR = inhibitory[4:8]
    inhibitMismatch = inhibitory[8:12]
    inhibitMatch = inhibitory[12:16]
    inhibitReverse = inhibitory[16:20]
    inhibitArrest = inhibitory[20:24]
    releaseArrest = inhibitory[24:28]
    resetTurn = inhibitory[28:32]
    falling = inhibitory[32:36]

    salt = [int(i) for i in context['idx_salt']]
    cues = [int(i) for i in context['idx_cue']]
    anterior = [int(i) for i in context['idx_ant_touch']]
    posterior = [int(i) for i in context['idx_post_touch']]
    forward = [int(i) for i in context['idx_motor_fwd']]
    backward = [int(i) for i in context['idx_motor_bwd']]
    dorsal = [int(i) for i in context['idx_motor_dorsal']]
    ventral = [int(i) for i in context['idx_motor_ventral']]

    tau = np.full(n, 60.0)
    leak = np.full(n, -65.0)
    theta = np.full(n, -45.0)
    beta = np.full(n, 0.8)
    gain = np.zeros(n)
    bias = np.zeros(n)

    def configure(cells, resting, threshold, slope, time):
        for cell in cells:
            leak[cell] = resting
            theta[cell] = threshold
            beta[cell] = slope
            tau[cell] = time

    configure(cues + anterior + posterior, -65.0, -45.0, 0.8, 20.0)
    configure(salt, -65.0, -54.0, 0.8, 80.0)
    for cell in salt + cues + anterior + posterior:
        gain[cell] = 60.0
    configure(forward, -47.5, -50.0, 0.2, 60.0)
    configure(backward, -65.0, -45.0, 0.3, 60.0)
    configure(dorsal + ventral, -65.0, -45.0, 0.3, 60.0)
    for population in [seenL, seenR, firstL, firstR, arrest]:
        configure(population, -65.0, -45.0, 0.8, 100.0)
    configure(pinch, -65.0, -46.0, 0.8, 30.0)
    configure(mismatch, -65.0, -46.0, 0.8, 50.0)
    configure(reverse + accelerate, -65.0, -45.0, 0.8, 25.0)
    configure(inhibitory, -65.0, -45.0, 0.8, 30.0)
    configure(inhibitMatch, -35.0, -45.0, 0.8, 40.0)
    configure(releaseArrest, -65.0, -46.0, 0.8, 40.0)
    configure(falling, -65.0, -46.0, 0.8, 250.0)
    configure(seek + avoid + turning, -65.0, -45.0, 0.8, 80.0)
    configure(delayCells, -65.0, -45.0, 0.8, 250.0)

    sources = []
    destinations = []
    weights = []
    gapU = []
    gapV = []
    gapW = []

    def project(source, destination, conductance):
        weight = float(conductance) / float(len(source))
        for pre in source:
            for post in destination:
                if pre != post:
                    sources.append(int(pre))
                    destinations.append(int(post))
                    weights.append(weight)

    def recurrent(population, conductance):
        weight = float(conductance) / float(len(population) - 1)
        for pre in population:
            for post in population:
                if pre != post:
                    sources.append(int(pre))
                    destinations.append(int(post))
                    weights.append(weight)

    def electricalRing(population, conductance):
        for position in range(len(population)):
            left = int(population[position])
            right = int(population[(position + 1) % len(population)])
            if left != right and (len(population) != 2 or position == 0):
                gapU.append(left)
                gapV.append(right)
                gapW.append(float(conductance))

    # Cue occurrence and first-letter memories persist through recurrent excitation.
    for population in [seenL, seenR, firstL, firstR, arrest]:
        recurrent(population, 0.8)
    project([cues[0]], seenL, 0.65)
    project([cues[1]], seenR, 0.65)
    project([cues[0]], firstL, 0.65)
    project([cues[1]], firstR, 0.65)
    project(firstL, inhibitL, 0.8)
    project(firstR, inhibitR, 0.8)
    project(inhibitL, firstR, 1.5)
    project(inhibitR, firstL, 1.5)

    # Both identities select avoidance; otherwise attraction remains enabled.
    project(seenL, mismatch, 0.26)
    project(seenR, mismatch, 0.26)
    project(mismatch, inhibitMismatch, 0.8)
    project(inhibitMismatch, inhibitMatch, 1.6)
    project(inhibitMismatch, seek, 2.5)
    project(inhibitMismatch, turning, 2.5)
    project(inhibitMatch, avoid, 2.5)

    # Attraction: unfavorable salt change initiates a committed turning bout.
    # Eight feedforward stages terminate the recurrent turn and briefly suppress
    # retriggering. Head-induced salt transients cannot cancel the bout early.
    project([salt[1]], seek, 0.85)
    project(seek, turning, 0.65)
    recurrent(turning, 0.75)
    project(turning, delayStages[0], 0.65)
    for stage in range(7):
        project(delayStages[stage], delayStages[stage + 1], 0.65)
    project(delayStages[7], resetTurn, 0.85)
    project(resetTurn, turning, 2.5)
    project(resetTurn, seek, 2.5)
    project(turning, dorsal, 0.50)

    # Preserve the previous avoidance circuit: uphill starts a turn and
    # a favorable downhill change releases its recurrent state.
    recurrent(avoid, 0.75)
    project([salt[0]], avoid, 0.85)
    project([salt[1]], falling, 0.75)
    project(falling, avoid, 1.8)
    project(avoid, dorsal, 0.50)

    # First-letter memory routes each touch site to reversal or acceleration.
    reverseAnterior = reverse[0:10]
    reversePosterior = reverse[10:20]
    accelerateAnterior = accelerate[0:10]
    acceleratePosterior = accelerate[10:20]
    project(anterior, reverseAnterior, 0.65)
    project(posterior, reversePosterior, 0.65)
    project(anterior, accelerateAnterior, 0.65)
    project(posterior, acceleratePosterior, 0.65)
    project(inhibitR, reverseAnterior, 1.5)
    project(inhibitL, reversePosterior, 1.5)
    project(inhibitL, accelerateAnterior, 1.5)
    project(inhibitR, acceleratePosterior, 1.5)
    project(reverse, inhibitReverse, 1.6)
    project(reverse, backward, 1.9)
    project(inhibitReverse, forward, 0.9)
    project(accelerate, forward, 0.60)

    # Coincident touch sets arrest; coincident cues clear the persistent latch.
    project(anterior, pinch, 0.28)
    project(posterior, pinch, 0.28)
    project(pinch, arrest, 0.65)
    project([cues[0]], releaseArrest, 0.28)
    project([cues[1]], releaseArrest, 0.28)
    project(releaseArrest, arrest, 1.8)
    project(arrest, inhibitArrest, 0.85)
    project(inhibitArrest, forward, 2.0)
    project(inhibitArrest, backward, 2.0)

    populations = [seenL, seenR, firstL, firstR, pinch, arrest,
                   reverseAnterior, reversePosterior,
                   accelerateAnterior, acceleratePosterior,
                   mismatch, seek, avoid, turning, inhibitL, inhibitR,
                   inhibitMismatch, inhibitMatch, inhibitReverse,
                   inhibitArrest, releaseArrest, resetTurn, falling]
    for population in populations + delayStages:
        electricalRing(population, 0.08)
    for population in [forward, backward, dorsal, ventral]:
        electricalRing(population, 0.10)

    groups = []
    for family, population in zip(['B1', 'B1', 'B2', 'B2', 'B3', 'B3', 'B4', 'B4'],
                                  [seenL, seenR, firstL, firstR, pinch, arrest, reverse, accelerate]):
        groups.append({'family': family, 'cells': population.copy()})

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
        'chem_sources': np.asarray(sources, dtype=np.int32),
        'chem_destinations': np.asarray(destinations, dtype=np.int32),
        'chem_weights': np.asarray(weights, dtype=np.float64),
        'gap_u': np.asarray(gapU, dtype=np.int32),
        'gap_v': np.asarray(gapV, dtype=np.int32),
        'gap_weights': np.asarray(gapW, dtype=np.float64),
        'groups': groups
    }
