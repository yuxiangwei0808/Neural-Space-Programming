def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed == -1, -1, 1).astype(np.int8)
    parameters = {
        'tau_m': np.full(n, 80.0),
        'e_leak': np.full(n, -65.0),
        'theta': np.full(n, -40.0),
        'beta': np.full(n, 0.8),
        'input_gain': np.zeros(n),
        'bias': np.zeros(n)
    }
    pools = {1: [], -1: [], 0: []}
    positions = {1: 0, -1: 0, 0: 0}
    for value in context['idx_interneurons']:
        cell = int(value)
        label = int(fixed[cell])
        if label != 1 and label != -1:
            label = 0
        pools[label].append(cell)

    def allocate(count, polarity):
        result = []
        for step in range(count):
            label = polarity
            if positions[label] >= len(pools[label]):
                label = 0
            cell = pools[label][positions[label]]
            positions[label] = positions[label] + 1
            signs[cell] = polarity
            result.append(cell)
        return result

    def configure(cells, leak, threshold, slope, tau):
        for cell in cells:
            parameters['e_leak'][cell] = leak
            parameters['theta'][cell] = threshold
            parameters['beta'][cell] = slope
            parameters['tau_m'][cell] = tau

    sources = []
    destinations = []
    weights = []

    def connect(pre, post, strength):
        weight = float(strength) / len(pre)
        for source in pre:
            for destination in post:
                if source != destination:
                    sources.append(int(source))
                    destinations.append(int(destination))
                    weights.append(weight)

    def recurrent(cells, strength):
        weight = float(strength) / (len(cells) - 1)
        for source in cells:
            for destination in cells:
                if source != destination:
                    sources.append(int(source))
                    destinations.append(int(destination))
                    weights.append(weight)

    # Persistent cue occurrence and independent first-letter memories.
    seenL = allocate(16, 1)
    seenR = allocate(16, 1)
    firstL = allocate(16, 1)
    firstR = allocate(16, 1)
    firstLi = allocate(8, -1)
    firstRi = allocate(8, -1)
    different = allocate(12, 1)
    differentI = allocate(8, -1)
    equalI = allocate(8, -1)

    # Context-selected sensory inhibition of a tonic steering command.
    uphillGood = allocate(8, -1)
    downhillGood = allocate(8, -1)

    # Contextual tactile routing and separate motor effectors.
    reverseAnterior = allocate(12, 1)
    reversePosterior = allocate(12, 1)
    accelerateAnterior = allocate(12, 1)
    acceleratePosterior = allocate(12, 1)
    reverseDrive = allocate(8, 1)
    reverseBrake = allocate(8, -1)
    accelerateDrive = allocate(8, 1)

    # Coincidence-triggered persistent arrest and coincidence reset.
    pinch = allocate(12, 1)
    stopped = allocate(12, 1)
    stopBrake = allocate(8, -1)
    unlock = allocate(12, 1)
    resetStop = allocate(4, -1)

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

    configure(saltL + saltR, -65.0, -50.0, 0.4, 80.0)
    configure(cueL + cueR + anterior + posterior, -65.0, -40.0, 0.8, 30.0)
    for cell in saltL + saltR + cueL + cueR + anterior + posterior:
        parameters['input_gain'][cell] = 60.0

    configure(forward, -45.0, -48.0, 0.18, 60.0)
    configure(backward, -65.0, -45.0, 0.4, 60.0)
    configure(dorsal, -45.0, -43.5, 0.3, 80.0)
    configure(ventral, -70.0, -45.0, 0.3, 80.0)

    for cells in [seenL, seenR, firstL, firstR, stopped]:
        configure(cells, -65.0, -40.0, 0.8, 150.0)
        recurrent(cells, 1.3)

    for cells in [different, reversePosterior, accelerateAnterior, pinch, unlock]:
        configure(cells, -70.0, -40.0, 0.8, 80.0)

    for cells in [reverseAnterior, reversePosterior, accelerateAnterior, acceleratePosterior, reverseDrive, reverseBrake, accelerateDrive]:
        for cell in cells:
            parameters['tau_m'][cell] = 60.0

    configure(equalI, -35.0, -45.0, 0.8, 80.0)
    configure(uphillGood + downhillGood, -65.0, -40.0, 0.5, 220.0)

    connect(cueL, seenL, 1.3)
    connect(cueR, seenR, 1.3)
    connect(cueL, firstL, 1.3)
    connect(cueR, firstR, 1.3)
    connect(firstL, firstLi, 1.3)
    connect(firstR, firstRi, 1.3)
    connect(firstLi, firstR, 4.0)
    connect(firstRi, firstL, 4.0)

    # Both occurrence memories are required to change navigation valence.
    connect(seenL, different, 0.5)
    connect(seenR, different, 0.5)
    connect(different, differentI, 1.3)
    connect(differentI, equalI, 4.0)
    connect(differentI, uphillGood, 6.0)
    connect(equalI, downhillGood, 6.0)
    connect(saltL, uphillGood, 2.0)
    connect(saltR, downhillGood, 2.0)
    connect(uphillGood, dorsal, 1.5)
    connect(downhillGood, dorsal, 1.5)

    # The absence of a first-R memory selects anterior reversal.
    connect(anterior, reverseAnterior, 1.3)
    connect(posterior, acceleratePosterior, 1.3)
    connect(firstRi, reverseAnterior, 4.0)
    connect(firstRi, acceleratePosterior, 4.0)

    # A first-R memory enables the opposite site-to-action mapping.
    connect(posterior, reversePosterior, 0.5)
    connect(firstR, reversePosterior, 0.5)
    connect(anterior, accelerateAnterior, 0.5)
    connect(firstR, accelerateAnterior, 0.5)

    for cells in [reverseAnterior, reversePosterior]:
        connect(cells, reverseDrive, 1.3)
        connect(cells, reverseBrake, 1.3)
    for cells in [accelerateAnterior, acceleratePosterior]:
        connect(cells, accelerateDrive, 1.3)
    connect(reverseDrive, backward, 1.6)
    connect(reverseBrake, forward, 2.5)
    connect(accelerateDrive, forward, 1.0)

    connect(anterior, pinch, 0.5)
    connect(posterior, pinch, 0.5)
    connect(pinch, stopped, 1.3)
    connect(stopped, stopBrake, 1.3)
    connect(stopBrake, forward, 3.0)
    connect(stopBrake, backward, 3.0)

    connect(cueL, unlock, 0.5)
    connect(cueR, unlock, 0.5)
    connect(unlock, resetStop, 1.3)
    connect(resetStop, stopped, 4.0)

    parameters['input_gain'] = parameters['input_gain'] * np.asarray(context['input_mask'], dtype=np.float64)
    groups = [
        {'family': 'B1', 'cells': seenL},
        {'family': 'B1', 'cells': seenR},
        {'family': 'B2', 'cells': firstL},
        {'family': 'B2', 'cells': firstR},
        {'family': 'B3', 'cells': stopped},
        {'family': 'B3', 'cells': unlock},
        {'family': 'B4', 'cells': uphillGood + downhillGood},
        {'family': 'B4', 'cells': reverseDrive + reverseBrake}
    ]
    return {
        'parameters': parameters,
        'signs': signs,
        'chem_sources': np.array(sources, dtype=np.int32),
        'chem_destinations': np.array(destinations, dtype=np.int32),
        'chem_weights': np.array(weights, dtype=np.float64),
        'gap_u': np.array([], dtype=np.int32),
        'gap_v': np.array([], dtype=np.int32),
        'gap_weights': np.array([], dtype=np.float64),
        'groups': groups
    }
