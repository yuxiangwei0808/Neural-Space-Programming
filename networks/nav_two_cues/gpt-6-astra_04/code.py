def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    interneurons = [int(i) for i in context['idx_interneurons']]
    positive = ([i for i in interneurons if fixed[i] == 1] + [i for i in interneurons if fixed[i] == 0])[:172]
    negative = [i for i in interneurons if fixed[i] == -1] + [i for i in interneurons if fixed[i] == 0 and i not in positive]
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    signs[positive] = 1
    signs[negative] = -1

    seenL = positive[0:12]
    seenR = positive[12:24]
    firstL = positive[24:36]
    firstR = positive[36:48]
    pinch = positive[48:60]
    arrest = positive[60:72]
    reverseL = positive[72:78]
    reverseR = positive[78:84]
    accelerateL = positive[84:90]
    accelerateR = positive[90:96]
    different = positive[96:104]
    attraction = positive[104:138]
    repulsion = positive[138:172]

    firstLn = negative[0:6]
    firstRn = negative[6:12]
    differentN = negative[12:20]
    equalN = negative[20:28]
    saltLn = negative[28:36]
    saltRn = negative[36:44]
    release = negative[44:56]
    arrestN = negative[56:64]
    reverseN = negative[64:72]

    salt = [int(i) for i in context['idx_salt']]
    anterior = [int(i) for i in context['idx_ant_touch']]
    posterior = [int(i) for i in context['idx_post_touch']]
    cues = [int(i) for i in context['idx_cue']]
    forward = [int(i) for i in context['idx_motor_fwd']]
    backward = [int(i) for i in context['idx_motor_bwd']]
    dorsal = [int(i) for i in context['idx_motor_dorsal']]
    ventral = [int(i) for i in context['idx_motor_ventral']]

    tau = np.full(n, 20.0, dtype=np.float64)
    leak = np.full(n, -65.0, dtype=np.float64)
    threshold = np.full(n, -40.0, dtype=np.float64)
    slope = np.full(n, 0.8, dtype=np.float64)
    gain = np.zeros(n, dtype=np.float64)
    bias = np.zeros(n, dtype=np.float64)

    # Saturating event inputs and graded, approximately linear salt inputs.
    gain[anterior + posterior + cues + salt] = 60.0
    tau[salt] = 100.0
    threshold[salt] = -53.0
    slope[salt] = 0.05

    # Distributed bistable populations retain the cue word and arrest state.
    for population in [seenL, seenR, firstL, firstR, arrest]:
        threshold[population] = -42.0
        tau[population] = 80.0

    # Coincidence gates reject either input presented alone.
    for population in [pinch, release, different, reverseR, accelerateR]:
        threshold[population] = -36.0
    tau[release] = 250.0

    # Complement of the word-mismatch signal.
    leak[equalN] = -35.0
    threshold[equalN] = -45.0

    # Inhibitory analog copies of the two salt channels.
    saltRest = 1.0 / (1.0 + np.exp(0.3))
    copyThreshold = -65.0 / (1.0 + 2.0 * saltRest) + 3.0
    for population in [saltLn, saltRn]:
        threshold[population] = copyThreshold
        slope[population] = 0.1

    # Opponent salt controllers: curvature increases for an adverse trend.
    for population in [attraction, repulsion]:
        leak[population] = -55.0
        bias[population] = 10.0
        threshold[population] = -44.8
        slope[population] = 0.75
        tau[population] = 80.0

    leak[forward] = -55.0
    threshold[forward] = -55.0
    slope[forward] = 0.2
    tau[forward] = 50.0
    threshold[backward] = -45.0
    slope[backward] = 0.4
    tau[backward] = 50.0
    threshold[dorsal] = -35.0
    slope[dorsal] = 0.2
    tau[dorsal] = 50.0
    threshold[ventral] = -40.0
    slope[ventral] = 0.8
    tau[ventral] = 50.0

    sources = []
    destinations = []
    weights = []

    def wire(presynaptic, postsynaptic, conductance):
        for destination in postsynaptic:
            count = len(presynaptic) - (1 if destination in presynaptic else 0)
            if count > 0:
                weight = conductance / count
                for source in presynaptic:
                    if source != destination:
                        sources.append(int(source))
                        destinations.append(int(destination))
                        weights.append(float(weight))

    # Each recurrent population has the same total recurrent conductance.
    for population in [seenL, seenR, firstL, firstR, arrest]:
        wire(population, population, 1.4)

    wire([cues[0]], seenL, 0.9)
    wire([cues[1]], seenR, 0.9)
    wire([cues[0]], firstL, 0.9)
    wire([cues[1]], firstR, 0.9)

    # Mutual exclusion makes the first cue persistent despite the second.
    wire(firstL, firstLn, 0.9)
    wire(firstR, firstRn, 0.9)
    wire(firstLn, firstR, 4.0)
    wire(firstRn, firstL, 4.0)

    # Seeing both identities denotes LR or RL; one identity denotes a match.
    wire(seenL, different, 0.5)
    wire(seenR, different, 0.5)
    wire(different, differentN, 0.9)
    wire(differentN, equalN, 3.0)
    wire(differentN, attraction, 4.0)
    wire(equalN, repulsion, 4.0)

    wire([salt[0]], saltLn, 2.0)
    wire([salt[1]], saltRn, 2.0)
    wire([salt[1]], attraction, 1.0)
    wire(saltLn, attraction, 45.0 / 35.0)
    wire([salt[0]], repulsion, 1.0)
    wire(saltRn, repulsion, 45.0 / 35.0)
    wire(attraction, dorsal, 2.0)
    wire(repulsion, dorsal, 2.0)

    # Default context: anterior reverses and posterior accelerates.
    wire(anterior, reverseL, 0.9)
    wire(posterior, accelerateL, 0.9)
    wire(firstRn, reverseL, 3.0)
    wire(firstRn, accelerateL, 3.0)

    # First-R context exchanges the two touch responses.
    wire(posterior, reverseR, 0.5)
    wire(firstR, reverseR, 0.5)
    wire(anterior, accelerateR, 0.5)
    wire(firstR, accelerateR, 0.5)

    reversing = reverseL + reverseR
    accelerating = accelerateL + accelerateR
    wire(reversing, backward, 3.2)
    wire(reversing, reverseN, 1.8)
    wire(reverseN, forward, 2.0)
    wire(accelerating, forward, 1.6)

    # A simultaneous pinch sets arrest; simultaneous cues clear it.
    wire(anterior, pinch, 0.5)
    wire(posterior, pinch, 0.5)
    wire(pinch, arrest, 1.0)
    wire([cues[0]], release, 0.5)
    wire([cues[1]], release, 0.5)
    wire(release, arrest, 4.0)
    wire(arrest, arrestN, 0.9)
    wire(arrestN, forward, 4.0)
    wire(arrestN, backward, 4.0)

    groups = [
        {'family': 'B1', 'cells': seenL},
        {'family': 'B1', 'cells': seenR},
        {'family': 'B2', 'cells': firstL},
        {'family': 'B2', 'cells': firstR},
        {'family': 'B3', 'cells': pinch},
        {'family': 'B3', 'cells': release},
        {'family': 'B4', 'cells': reversing},
        {'family': 'B4', 'cells': accelerating}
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
        'gap_u': np.zeros(0, dtype=np.int32),
        'gap_v': np.zeros(0, dtype=np.int32),
        'gap_weights': np.zeros(0, dtype=np.float64),
        'groups': groups
    }
