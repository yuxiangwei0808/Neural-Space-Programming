def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    parameters = {
        'tau_m': np.full(n, 40.0),
        'e_leak': np.full(n, -65.0),
        'theta': np.full(n, -38.0),
        'beta': np.full(n, 0.8),
        'input_gain': np.zeros(n),
        'bias': np.zeros(n)
    }
    positive = [int(c) for c in context['idx_interneurons'] if fixed[c] == 1]
    negative = [int(c) for c in context['idx_interneurons'] if fixed[c] == -1]
    selectable = [int(c) for c in context['idx_interneurons'] if fixed[c] == 0]
    cursors = [0, 0, 0]
    sources = []
    destinations = []
    weights = []

    def allocate(count, sign=1, threshold=-38.0, tau=40.0):
        result = []
        for k in range(count):
            if sign == 1 and cursors[0] < len(positive):
                cell = positive[cursors[0]]
                cursors[0] += 1
            elif sign == -1 and cursors[1] < len(negative):
                cell = negative[cursors[1]]
                cursors[1] += 1
            else:
                cell = selectable[cursors[2]]
                cursors[2] += 1
            signs[cell] = sign
            parameters['theta'][cell] = threshold
            parameters['tau_m'][cell] = tau
            result.append(cell)
        return result

    def connect(origin, target, strength):
        value = float(strength) / len(origin)
        for source in origin:
            for destination in target:
                if source != destination:
                    sources.append(int(source))
                    destinations.append(int(destination))
                    weights.append(value)

    def recurrent(cells, strength=1.4):
        value = float(strength) / (len(cells) - 1)
        for source in cells:
            for destination in cells:
                if source != destination:
                    sources.append(source)
                    destinations.append(destination)
                    weights.append(value)

    cueL = [int(context['idx_cue'][0])]
    cueR = [int(context['idx_cue'][1])]
    saltL = [int(context['idx_salt'][0])]
    saltR = [int(context['idx_salt'][1])]
    anterior = [int(c) for c in context['idx_ant_touch']]
    posterior = [int(c) for c in context['idx_post_touch']]
    forward = [int(c) for c in context['idx_motor_fwd']]
    backward = [int(c) for c in context['idx_motor_bwd']]
    dorsal = [int(c) for c in context['idx_motor_dorsal']]
    ventral = [int(c) for c in context['idx_motor_ventral']]

    for cell in cueL + cueR + anterior + posterior:
        parameters['input_gain'][cell] = 60.0
        parameters['e_leak'][cell] = -65.0
        parameters['theta'][cell] = -40.0
        parameters['beta'][cell] = 0.8
        parameters['tau_m'][cell] = 20.0
    for cell in saltL + saltR:
        parameters['input_gain'][cell] = 60.0
        parameters['e_leak'][cell] = -65.0
        parameters['theta'][cell] = -54.0
        parameters['beta'][cell] = 0.6
        parameters['tau_m'][cell] = 30.0
    for cell in forward:
        parameters['e_leak'][cell] = -60.0
        parameters['bias'][cell] = 15.0
        parameters['theta'][cell] = -45.0
        parameters['beta'][cell] = 0.4
        parameters['tau_m'][cell] = 80.0
    for cell in backward:
        parameters['e_leak'][cell] = -65.0
        parameters['theta'][cell] = -40.0
        parameters['beta'][cell] = 0.5
        parameters['tau_m'][cell] = 80.0
    for cell in dorsal:
        parameters['e_leak'][cell] = -45.0
        parameters['theta'][cell] = -50.0
        parameters['beta'][cell] = 0.4
        parameters['tau_m'][cell] = 60.0
    for cell in ventral:
        parameters['e_leak'][cell] = -65.0
        parameters['theta'][cell] = -50.0
        parameters['beta'][cell] = 0.4
        parameters['tau_m'][cell] = 60.0

    matched = allocate(16)
    mismatched = allocate(16)
    contextL = allocate(16)
    contextR = allocate(16)
    stopped = allocate(16)
    pinch = allocate(16, 1, -32.0, 25.0)
    approachSteering = allocate(16, -1, -24.0, 40.0)
    avoidanceSteering = allocate(16, -1, -24.0, 40.0)

    groups = [
        {'family': 'B1', 'cells': matched},
        {'family': 'B1', 'cells': mismatched},
        {'family': 'B2', 'cells': contextL},
        {'family': 'B2', 'cells': contextR},
        {'family': 'B3', 'cells': stopped},
        {'family': 'B3', 'cells': pinch},
        {'family': 'B4', 'cells': approachSteering},
        {'family': 'B4', 'cells': avoidanceSteering}
    ]

    firstL = allocate(4)
    firstR = allocate(4)
    contextInhibitL = allocate(2, -1)
    contextInhibitR = allocate(2, -1)
    firstInhibitL = allocate(2, -1)
    firstInhibitR = allocate(2, -1)
    cuePresent = allocate(2, -1, -38.0, 20.0)
    readySet = allocate(2)
    ready = allocate(4)
    compareLL = allocate(2, 1, -32.0)
    compareRR = allocate(2, 1, -32.0)
    compareLR = allocate(2, 1, -32.0)
    compareRL = allocate(2, 1, -32.0)
    matchSet = allocate(2, 1, -32.0)
    mismatchSet = allocate(2, 1, -32.0)
    bothCues = allocate(4, 1, -32.0, 25.0)
    resetStop = allocate(4, -1, -38.0, 25.0)
    leftAnterior = allocate(4, 1, -32.0, 25.0)
    rightPosterior = allocate(4, 1, -32.0, 25.0)
    leftPosterior = allocate(4, 1, -32.0, 25.0)
    rightAnterior = allocate(4, 1, -32.0, 25.0)
    reverseExcitation = allocate(4, 1, -38.0, 25.0)
    reverseInhibition = allocate(4, -1, -38.0, 25.0)
    acceleration = allocate(4, 1, -38.0, 25.0)
    stopInhibition = allocate(4, -1, -38.0, 25.0)

    for memory in [matched, mismatched, contextL, contextR, stopped, firstL, firstR, ready]:
        recurrent(memory)

    connect(cueL, contextL, 1.8)
    connect(cueR, contextR, 1.8)
    connect(contextL, contextInhibitL, 1.2)
    connect(contextR, contextInhibitR, 1.2)
    connect(contextInhibitL, contextR, 5.0)
    connect(contextInhibitR, contextL, 5.0)

    connect(cueL, firstL, 1.8)
    connect(cueR, firstR, 1.8)
    connect(firstL, firstInhibitL, 1.2)
    connect(firstR, firstInhibitR, 1.2)
    connect(firstInhibitL, firstR, 5.0)
    connect(firstInhibitR, firstL, 5.0)

    connect(cueL, cuePresent, 1.2)
    connect(cueR, cuePresent, 1.2)
    connect(firstL, readySet, 1.2)
    connect(firstR, readySet, 1.2)
    connect(cuePresent, readySet, 4.0)
    connect(readySet, ready, 1.8)

    connect(firstL, compareLL, 0.75)
    connect(cueL, compareLL, 0.75)
    connect(firstR, compareRR, 0.75)
    connect(cueR, compareRR, 0.75)
    connect(firstL, compareLR, 0.75)
    connect(cueR, compareLR, 0.75)
    connect(firstR, compareRL, 0.75)
    connect(cueL, compareRL, 0.75)
    connect(compareLL, matchSet, 0.75)
    connect(compareRR, matchSet, 0.75)
    connect(ready, matchSet, 0.75)
    connect(compareLR, mismatchSet, 0.75)
    connect(compareRL, mismatchSet, 0.75)
    connect(ready, mismatchSet, 0.75)
    connect(matchSet, matched, 1.8)
    connect(mismatchSet, mismatched, 1.8)

    connect(matched, approachSteering, 1.1)
    connect(saltL, approachSteering, 1.1)
    connect(mismatched, avoidanceSteering, 1.1)
    connect(saltR, avoidanceSteering, 1.1)
    connect(approachSteering, dorsal, 0.9)
    connect(avoidanceSteering, dorsal, 0.9)

    connect(anterior, pinch, 0.75)
    connect(posterior, pinch, 0.75)
    connect(pinch, stopped, 1.8)
    connect(cueL, bothCues, 0.75)
    connect(cueR, bothCues, 0.75)
    connect(bothCues, resetStop, 1.2)
    connect(resetStop, stopped, 4.0)
    connect(stopped, stopInhibition, 1.2)
    connect(stopInhibition, forward, 3.0)
    connect(stopInhibition, backward, 3.0)

    connect(contextL, leftAnterior, 0.75)
    connect(anterior, leftAnterior, 0.75)
    connect(contextR, rightPosterior, 0.75)
    connect(posterior, rightPosterior, 0.75)
    connect(contextL, leftPosterior, 0.75)
    connect(posterior, leftPosterior, 0.75)
    connect(contextR, rightAnterior, 0.75)
    connect(anterior, rightAnterior, 0.75)
    for gate in [leftAnterior, rightPosterior]:
        connect(gate, reverseExcitation, 1.2)
        connect(gate, reverseInhibition, 1.2)
    for gate in [leftPosterior, rightAnterior]:
        connect(gate, acceleration, 1.2)
    connect(reverseExcitation, backward, 2.0)
    connect(reverseInhibition, forward, 3.0)
    connect(acceleration, forward, 0.8)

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
