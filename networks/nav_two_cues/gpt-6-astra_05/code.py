def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    occupied = np.zeros(n, dtype=np.bool_)
    interneurons = list(context['idx_interneurons'])
    tau = np.full(n, 50.0)
    leak = np.full(n, -60.0)
    theta = np.full(n, -35.0)
    beta = np.full(n, 0.8)
    gain = np.zeros(n)
    bias = np.zeros(n)
    sources = []
    destinations = []
    weights = []

    def take(count, polarity):
        result = []
        for category in (polarity, 0):
            for cell in interneurons:
                cell = int(cell)
                if len(result) < count and not occupied[cell] and fixed[cell] == category:
                    occupied[cell] = True
                    signs[cell] = polarity
                    result.append(cell)
        return result

    def connect(pre, post, conductance):
        for destination in post:
            for source in pre:
                if source != destination:
                    sources.append(int(source))
                    destinations.append(int(destination))
                    weights.append(float(conductance) / len(pre))

    def sustain(population, conductance):
        for destination in population:
            for source in population:
                if source != destination:
                    sources.append(int(source))
                    destinations.append(int(destination))
                    weights.append(float(conductance) / (len(population) - 1))

    firstL = take(8, 1)
    firstR = take(8, 1)
    firstLi = take(4, -1)
    firstRi = take(4, -1)
    differentLR = take(4, 1)
    differentRL = take(4, 1)
    different = take(8, 1)
    differentI = take(4, -1)
    sameI = take(4, -1)
    goodL = take(4, -1)
    goodR = take(4, -1)
    reverseAnterior = take(4, 1)
    reversePosterior = take(4, 1)
    accelerateAnterior = take(4, 1)
    acceleratePosterior = take(4, 1)
    reverse = take(8, 1)
    accelerate = take(8, 1)
    reverseI = take(4, -1)
    pinch = take(8, 1)
    arrest = take(8, 1)
    arrestI = take(4, -1)
    releaseBoth = take(4, 1)
    releaseI = take(4, -1)

    cueL = [int(context['idx_cue'][0])]
    cueR = [int(context['idx_cue'][1])]
    saltL = [int(context['idx_salt'][0])]
    saltR = [int(context['idx_salt'][1])]
    anterior = [int(cell) for cell in context['idx_ant_touch']]
    posterior = [int(cell) for cell in context['idx_post_touch']]
    forward = [int(cell) for cell in context['idx_motor_fwd']]
    backward = [int(cell) for cell in context['idx_motor_bwd']]
    dorsal = [int(cell) for cell in context['idx_motor_dorsal']]
    ventral = [int(cell) for cell in context['idx_motor_ventral']]

    digitalInputs = cueL + cueR + anterior + posterior
    tau[digitalInputs] = 20.0
    theta[digitalInputs] = -30.0
    gain[digitalInputs] = 60.0
    tau[saltL + saltR] = 50.0
    theta[saltL + saltR] = -50.0
    beta[saltL + saltR] = 0.2
    gain[saltL + saltR] = 60.0
    tau[firstL + firstR + different + arrest] = 150.0
    tau[goodL + goodR] = 120.0

    # Mutually exclusive recurrent populations retain the first letter.
    connect(cueL, firstL, 1.2)
    connect(cueR, firstR, 1.2)
    sustain(firstL, 1.25)
    sustain(firstR, 1.25)
    connect(firstL, firstLi, 1.2)
    connect(firstR, firstRi, 1.2)
    connect(firstLi, firstR, 3.0)
    connect(firstRi, firstL, 3.0)

    # An opposite subsequent cue sets a persistent mismatch population.
    connect(firstL, differentLR, 0.5)
    connect(cueR, differentLR, 0.5)
    connect(firstR, differentRL, 0.5)
    connect(cueL, differentRL, 0.5)
    connect(differentLR, different, 1.2)
    connect(differentRL, different, 1.2)
    sustain(different, 1.25)
    connect(different, differentI, 1.2)
    leak[sameI] = -35.0
    theta[sameI] = -45.0
    connect(differentI, sameI, 3.0)

    # Desired salt changes suppress a tonic dorsal turn.
    connect(saltL, goodL, 1.1)
    connect(saltR, goodR, 1.1)
    connect(differentI, goodL, 3.0)
    connect(sameI, goodR, 3.0)
    connect(goodL, dorsal, 1.0)
    connect(goodR, dorsal, 1.0)

    # First-letter context selects the two touch-response pathways.
    connect(anterior, reverseAnterior, 1.2)
    connect(firstRi, reverseAnterior, 3.0)
    connect(posterior, reversePosterior, 0.5)
    connect(firstR, reversePosterior, 0.5)
    connect(anterior, accelerateAnterior, 0.5)
    connect(firstR, accelerateAnterior, 0.5)
    connect(posterior, acceleratePosterior, 1.2)
    connect(firstRi, acceleratePosterior, 3.0)
    connect(reverseAnterior, reverse, 1.2)
    connect(reversePosterior, reverse, 1.2)
    connect(accelerateAnterior, accelerate, 1.2)
    connect(acceleratePosterior, accelerate, 1.2)
    connect(reverse, reverseI, 1.2)
    connect(reverseI, forward, 2.0)
    connect(reverse, backward, 2.0)
    connect(accelerate, forward, 0.9)

    # Coincident touch sets arrest; coincident cues reset it.
    connect(anterior, pinch, 0.5)
    connect(posterior, pinch, 0.5)
    connect(pinch, arrest, 1.2)
    sustain(arrest, 1.25)
    connect(arrest, arrestI, 1.2)
    connect(arrestI, forward, 2.0)
    connect(arrestI, backward, 2.0)
    connect(cueL, releaseBoth, 0.5)
    connect(cueR, releaseBoth, 0.5)
    connect(releaseBoth, releaseI, 1.2)
    connect(releaseI, arrest, 3.0)

    # Tonic graded motor operating points leave acceleration headroom.
    tau[forward + backward + dorsal + ventral] = 60.0
    beta[forward + backward + dorsal + ventral] = 0.2
    leak[forward] = -40.0
    theta[forward] = -45.5
    leak[backward] = -60.0
    theta[backward] = -45.3
    leak[dorsal] = -40.0
    theta[dorsal] = -48.0
    leak[ventral] = -60.0
    theta[ventral] = -48.0
    gain = np.where(np.asarray(context['input_mask'], dtype=np.bool_), gain, 0.0)

    groups = [
        {'family': 'B1', 'cells': different},
        {'family': 'B1', 'cells': goodL + goodR},
        {'family': 'B2', 'cells': firstL},
        {'family': 'B2', 'cells': firstR},
        {'family': 'B3', 'cells': pinch},
        {'family': 'B3', 'cells': arrest},
        {'family': 'B4', 'cells': reverse},
        {'family': 'B4', 'cells': accelerate}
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
        'gap_u': np.array([], dtype=np.int32),
        'gap_v': np.array([], dtype=np.int32),
        'gap_weights': np.array([], dtype=np.float64),
        'groups': groups
    }
