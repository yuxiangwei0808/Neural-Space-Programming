def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    inter = [int(i) for i in context['idx_interneurons']]
    negative = [i for i in inter if int(fixed[i]) == -1]
    flexible = [i for i in inter if int(fixed[i]) == 0]
    negative = negative + flexible[:80 - len(negative)]
    negativeSet = set(negative)
    positive = [i for i in inter if i not in negativeSet]
    for i in negative:
        signs[i] = -1

    tau = np.full(n, 50.0)
    leak = np.full(n, -60.0)
    theta = np.full(n, -35.0)
    beta = np.full(n, 0.8)
    gain = np.zeros(n)
    bias = np.zeros(n)

    specifications = [
        ('rememberL', 16, 1),
        ('rememberR', 16, 1),
        ('firstL', 16, 1),
        ('firstR', 16, 1),
        ('arrest', 16, 1),
        ('release', 16, -1),
        ('reverse', 16, 1),
        ('accelerate', 16, 1),
        ('lockL', 6, -1),
        ('lockR', 6, -1),
        ('different', 12, 1),
        ('differentInh', 6, -1),
        ('sameInh', 6, -1),
        ('uphill', 12, -1),
        ('downhill', 12, -1),
        ('antL', 8, 1),
        ('postL', 8, 1),
        ('antR', 8, 1),
        ('postR', 8, 1),
        ('reverseInh', 8, -1),
        ('pinch', 8, 1),
        ('arrestInh', 8, -1)
    ]
    populations = {}
    positivePosition = 0
    negativePosition = 0
    for name, count, polarity in specifications:
        if polarity == 1:
            populations[name] = positive[positivePosition:positivePosition + count]
            positivePosition = positivePosition + count
        else:
            populations[name] = negative[negativePosition:negativePosition + count]
            negativePosition = negativePosition + count

    salt = [int(i) for i in context['idx_salt']]
    anterior = [int(i) for i in context['idx_ant_touch']]
    posterior = [int(i) for i in context['idx_post_touch']]
    cue = [int(i) for i in context['idx_cue']]
    forward = [int(i) for i in context['idx_motor_fwd']]
    backward = [int(i) for i in context['idx_motor_bwd']]
    dorsal = [int(i) for i in context['idx_motor_dorsal']]
    ventral = [int(i) for i in context['idx_motor_ventral']]

    for i in anterior + posterior + cue:
        gain[i] = 60.0
        tau[i] = 25.0
    for i in salt:
        gain[i] = 60.0
        tau[i] = 60.0
        theta[i] = -50.0
        beta[i] = 0.35
    for i in forward:
        leak[i] = -40.0
        theta[i] = -41.5
        beta[i] = 0.4
        tau[i] = 45.0
    for i in backward:
        leak[i] = -60.0
        theta[i] = -35.0
        beta[i] = 0.6
        tau[i] = 45.0
    for i in dorsal:
        leak[i] = -40.0
        theta[i] = -39.2
        beta[i] = 0.5
        tau[i] = 80.0
    for i in ventral:
        leak[i] = -60.0
        theta[i] = -35.0
        beta[i] = 0.5
        tau[i] = 80.0
    for name in ['rememberL', 'rememberR', 'firstL', 'firstR', 'arrest']:
        for i in populations[name]:
            tau[i] = 100.0
    for name in ['uphill', 'downhill']:
        for i in populations[name]:
            tau[i] = 160.0
    for i in populations['sameInh']:
        leak[i] = -35.0
        theta[i] = -45.0
    gain[np.logical_not(np.asarray(context['input_mask'], dtype=np.bool_))] = 0.0

    sources = []
    destinations = []
    weights = []
    gapU = []
    gapV = []
    gapWeights = []

    def wire(source, destination, total):
        for d in destination:
            count = len(source) - int(d in source)
            if count > 0:
                weight = float(total) / count
                for s in source:
                    if s != d:
                        sources.append(int(s))
                        destinations.append(int(d))
                        weights.append(weight)

    def couple(cells, total):
        count = len(cells)
        if count > 1:
            weight = float(total) / (count - 1)
            for a in range(count):
                for b in range(a + 1, count):
                    gapU.append(int(cells[a]))
                    gapV.append(int(cells[b]))
                    gapWeights.append(weight)

    for cells in populations.values():
        couple(cells, 0.12)
    couple(dorsal, 0.20)
    couple(ventral, 0.20)

    # Distributed recurrent latches retain cue history and arrest state.
    for name in ['rememberL', 'rememberR', 'firstL', 'firstR', 'arrest']:
        wire(populations[name], populations[name], 1.40)
    wire([cue[0]], populations['rememberL'], 1.50)
    wire([cue[1]], populations['rememberR'], 1.50)
    wire([cue[0]], populations['firstL'], 1.50)
    wire([cue[1]], populations['firstR'], 1.50)

    # Mutual exclusion stores the first letter independently of word equality.
    wire(populations['firstL'], populations['lockL'], 1.50)
    wire(populations['firstR'], populations['lockR'], 1.50)
    wire(populations['lockL'], populations['firstR'], 4.50)
    wire(populations['lockR'], populations['firstL'], 4.50)

    # Both channels having been encountered identifies a mismatching word.
    wire(populations['rememberL'], populations['different'], 0.50)
    wire(populations['rememberR'], populations['different'], 0.50)
    wire(populations['different'], populations['differentInh'], 1.50)
    wire(populations['differentInh'], populations['sameInh'], 3.00)
    wire(populations['differentInh'], populations['uphill'], 5.00)
    wire(populations['sameInh'], populations['downhill'], 5.00)

    # The selected temporal salt signal suppresses a tonic head bend.
    # Improved concentration in the selected direction therefore lengthens runs.
    wire([salt[0]], populations['uphill'], 0.84)
    wire([salt[1]], populations['downhill'], 0.84)
    wire(populations['uphill'], dorsal, 1.20)
    wire(populations['downhill'], dorsal, 1.20)

    # Default L context and explicitly enabled R context route touch separately.
    wire(anterior, populations['antL'], 1.50)
    wire(posterior, populations['postL'], 1.50)
    wire(populations['lockR'], populations['antL'], 4.00)
    wire(populations['lockR'], populations['postL'], 4.00)
    wire(anterior, populations['antR'], 0.50)
    wire(posterior, populations['postR'], 0.50)
    wire(populations['firstR'], populations['antR'], 0.50)
    wire(populations['firstR'], populations['postR'], 0.50)
    wire(populations['antL'], populations['reverse'], 1.50)
    wire(populations['postR'], populations['reverse'], 1.50)
    wire(populations['postL'], populations['accelerate'], 1.50)
    wire(populations['antR'], populations['accelerate'], 1.50)

    wire(populations['reverse'], backward, 1.70)
    wire(populations['reverse'], populations['reverseInh'], 1.50)
    wire(populations['reverseInh'], forward, 2.80)
    wire(populations['accelerate'], forward, 0.65)

    # Coincidence sets arrest; a separate cue coincidence resets it.
    wire(anterior, populations['pinch'], 0.50)
    wire(posterior, populations['pinch'], 0.50)
    wire(populations['pinch'], populations['arrest'], 1.50)
    wire([cue[0]], populations['release'], 0.50)
    wire([cue[1]], populations['release'], 0.50)
    wire(populations['release'], populations['arrest'], 5.00)
    wire(populations['arrest'], populations['arrestInh'], 1.50)
    wire(populations['arrestInh'], forward, 3.00)
    wire(populations['arrestInh'], backward, 3.00)

    groups = []
    for family, name in [
        ('B1', 'rememberL'), ('B1', 'rememberR'),
        ('B2', 'firstL'), ('B2', 'firstR'),
        ('B3', 'arrest'), ('B3', 'release'),
        ('B4', 'reverse'), ('B4', 'accelerate')
    ]:
        groups.append({'family': family, 'cells': list(populations[name])})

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
        'gap_weights': np.asarray(gapWeights, dtype=np.float64),
        'groups': groups
    }
