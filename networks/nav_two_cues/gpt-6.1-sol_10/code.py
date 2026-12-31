def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'])
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    parameters = {
        'tau_m': np.full(n, 40.0),
        'e_leak': np.full(n, -60.0),
        'theta': np.full(n, -40.0),
        'beta': np.full(n, 0.8),
        'input_gain': np.zeros(n),
        'bias': np.zeros(n)
    }
    used = []
    sources = []
    destinations = []
    weights = []
    groups = []

    def allocate(count, sign):
        chosen = []
        for kind in [sign, 0]:
            for raw in context['idx_interneurons']:
                cell = int(raw)
                if len(chosen) < count and cell not in used and int(fixed[cell]) == kind:
                    chosen.append(cell)
                    used.append(cell)
                    signs[cell] = sign
        return chosen

    def connect(origin, target, strength):
        for destination in target:
            denominator = len(origin) - int(destination in origin)
            for source in origin:
                if source != destination:
                    sources.append(int(source))
                    destinations.append(int(destination))
                    weights.append(float(strength) / denominator)

    def declare(family, cells):
        groups.append({'family': family, 'cells': cells})

    salt = [int(x) for x in context['idx_salt']]
    anterior = [int(x) for x in context['idx_ant_touch']]
    posterior = [int(x) for x in context['idx_post_touch']]
    cues = [int(x) for x in context['idx_cue']]
    sensory = salt + anterior + posterior + cues
    for cell in sensory:
        parameters['tau_m'][cell] = 20.0
        parameters['e_leak'][cell] = -65.0
        parameters['input_gain'][cell] = 60.0
        if int(fixed[cell]) == 0:
            signs[cell] = 1
    for cell in salt:
        parameters['theta'][cell] = -55.0

    forward = [int(x) for x in context['idx_motor_fwd']]
    backward = [int(x) for x in context['idx_motor_bwd']]
    dorsal = [int(x) for x in context['idx_motor_dorsal']]
    ventral = [int(x) for x in context['idx_motor_ventral']]
    for cell in forward:
        parameters['e_leak'][cell] = -50.0
        parameters['theta'][cell] = -51.0
        parameters['beta'][cell] = 0.2
    for cell in backward:
        parameters['e_leak'][cell] = -60.0
        parameters['theta'][cell] = -40.0
        parameters['beta'][cell] = 0.4
    for cell in dorsal:
        parameters['tau_m'][cell] = 80.0
        parameters['e_leak'][cell] = -58.4
        parameters['theta'][cell] = -40.0
        parameters['beta'][cell] = 0.25
    for cell in ventral:
        parameters['tau_m'][cell] = 80.0
        parameters['e_leak'][cell] = -65.0
        parameters['theta'][cell] = -40.0
        parameters['beta'][cell] = 0.4

    seenL = allocate(24, 1)
    seenR = allocate(24, 1)
    declare('B1', seenL)
    declare('B1', seenR)
    connect(seenL, seenL, 1.2)
    connect(seenR, seenR, 1.2)
    connect([cues[0]], seenL, 1.3)
    connect([cues[1]], seenR, 1.3)

    firstL = allocate(6, 1)
    firstR = allocate(6, 1)
    lockL = allocate(6, -1)
    lockR = allocate(6, -1)
    declare('B2', firstL + firstR + lockL + lockR)
    connect(firstL, firstL, 1.2)
    connect(firstR, firstR, 1.2)
    connect([cues[0]], firstL, 1.3)
    connect([cues[1]], firstR, 1.3)
    connect(firstL, lockL, 0.9)
    connect(firstR, lockR, 0.9)
    connect(lockL, firstR, 3.0)
    connect(lockR, firstL, 3.0)

    touchA = allocate(12, 1)
    touchP = allocate(12, 1)
    declare('B2', touchA + touchP)
    connect(anterior, touchA, 1.0)
    connect(posterior, touchP, 1.0)

    pinch = allocate(12, 1)
    coincidence = allocate(12, 1)
    declare('B3', pinch + coincidence)
    connect(anterior, pinch, 0.34)
    connect(posterior, pinch, 0.34)
    connect([cues[0]], coincidence, 0.34)
    connect([cues[1]], coincidence, 0.34)

    arrest = allocate(12, 1)
    arrestOutput = allocate(6, -1)
    releaseOutput = allocate(6, -1)
    declare('B3', arrest + arrestOutput + releaseOutput)
    connect(arrest, arrest, 1.2)
    connect(pinch, arrest, 1.3)
    connect(arrest, arrestOutput, 0.9)
    connect(coincidence, releaseOutput, 0.9)
    connect(releaseOutput, arrest, 4.0)
    connect(arrestOutput, forward, 10.0)
    connect(arrestOutput, backward, 10.0)

    reverseA = allocate(6, 1)
    reverseP = allocate(6, 1)
    reverse = allocate(6, 1)
    reverseInhibition = allocate(6, -1)
    declare('B4', reverseA + reverseP + reverse + reverseInhibition)
    connect(touchA, reverseA, 0.36)
    connect(firstL, reverseA, 0.36)
    connect(touchP, reverseP, 0.36)
    connect(firstR, reverseP, 0.36)
    connect(reverseA, reverse, 0.85)
    connect(reverseP, reverse, 0.85)
    connect(reverse, reverseInhibition, 0.9)
    connect(reverse, backward, 1.2)
    connect(reverseInhibition, forward, 4.0)

    accelerateA = allocate(6, 1)
    accelerateP = allocate(6, 1)
    accelerate = allocate(12, 1)
    declare('B4', accelerateA + accelerateP + accelerate)
    connect(touchA, accelerateA, 0.36)
    connect(firstR, accelerateA, 0.36)
    connect(touchP, accelerateP, 0.36)
    connect(firstL, accelerateP, 0.36)
    connect(accelerateA, accelerate, 0.85)
    connect(accelerateP, accelerate, 0.85)
    connect(accelerate, forward, 0.8)

    mixed = allocate(12, 1)
    mixedInhibition = allocate(8, -1)
    matching = allocate(8, 1)
    unfavorableR = allocate(8, 1)
    unfavorableL = allocate(8, 1)
    turn = allocate(8, 1)
    connect(seenL, mixed, 0.34)
    connect(seenR, mixed, 0.34)
    connect(mixed, mixedInhibition, 0.9)
    for cell in matching:
        parameters['e_leak'][cell] = -35.0
    connect(mixedInhibition, matching, 1.1)
    connect(matching, unfavorableR, 0.36)
    connect([salt[1]], unfavorableR, 0.44)
    connect(mixed, unfavorableL, 0.36)
    connect([salt[0]], unfavorableL, 0.44)
    connect(unfavorableR, turn, 0.9)
    connect(unfavorableL, turn, 0.9)
    connect(matching, dorsal, 0.18)
    connect(turn, dorsal, 1.2)

    return {
        'parameters': parameters,
        'signs': signs,
        'chem_sources': np.array(sources, dtype=np.int32),
        'chem_destinations': np.array(destinations, dtype=np.int32),
        'chem_weights': np.array(weights, dtype=np.float64),
        'gap_u': np.zeros(0, dtype=np.int32),
        'gap_v': np.zeros(0, dtype=np.int32),
        'gap_weights': np.zeros(0, dtype=np.float64),
        'groups': groups
    }
