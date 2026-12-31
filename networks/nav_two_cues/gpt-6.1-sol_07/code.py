def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'])
    inter = [int(x) for x in context['idx_interneurons']]
    positive = [x for x in inter if fixed[x] == 1] + [x for x in inter if fixed[x] == 0]
    positive = positive[:100]
    used = set(positive)
    negative = [x for x in inter if fixed[x] == -1] + [x for x in inter if fixed[x] == 0 and x not in used]
    negative = negative[:29]
    signs = np.where(fixed == -1, -1, 1).astype(np.int8)
    for x in negative:
        signs[x] = -1

    tau = np.full(n, 40.0)
    leak = np.full(n, -65.0)
    theta = np.full(n, -30.0)
    beta = np.full(n, 0.8)
    gain = np.zeros(n)
    bias = np.zeros(n)
    chemSources = []
    chemDestinations = []
    chemWeights = []
    gapU = []
    gapV = []
    gapWeights = []

    def tune(cells, membrane=40.0, resting=-65.0, threshold=-30.0, slope=0.8, sensitivity=0.0, offset=0.0):
        for x in cells:
            tau[x] = membrane
            leak[x] = resting
            theta[x] = threshold
            beta[x] = slope
            gain[x] = sensitivity
            bias[x] = offset

    def fan(sources, destinations, total):
        weight = float(total) / len(sources)
        for destination in destinations:
            for source in sources:
                if source != destination:
                    chemSources.append(int(source))
                    chemDestinations.append(int(destination))
                    chemWeights.append(weight)

    def recurrent(cells):
        weight = 2.2 / (len(cells) - 1)
        for destination in cells:
            for source in cells:
                if source != destination:
                    chemSources.append(int(source))
                    chemDestinations.append(int(destination))
                    chemWeights.append(weight)

    seenL = positive[0:8]
    seenR = positive[8:16]
    firstL = positive[16:24]
    firstR = positive[24:32]
    pinch = positive[32:40]
    arrest = positive[40:48]
    integrationOne = positive[48:56]
    integrationTwo = positive[56:64]
    reverseOne = integrationOne[:4]
    accelerateOne = integrationOne[4:]
    reverseTwo = integrationTwo[:4]
    accelerateTwo = integrationTwo[4:]
    approachTurn = positive[64:70]
    escapeTurn = positive[70:76]
    reverseAnterior = positive[76:79]
    reversePosterior = positive[79:82]
    accelerateAnterior = positive[82:85]
    acceleratePosterior = positive[85:88]
    riseDetector = positive[88:94]
    fallDetector = positive[94:100]

    saltCopyL = negative[0:1]
    saltCopyR = negative[1:2]
    firstLInhibitor = negative[2:5]
    firstRInhibitor = negative[5:8]
    mismatch = negative[8:11]
    match = negative[11:14]
    arrestInhibitor = negative[14:17]
    arrestReset = negative[17:20]
    reverseInhibitor = negative[20:23]
    riseInhibitor = negative[23:26]
    fallInhibitor = negative[26:29]

    saltL = [int(context['idx_salt'][0])]
    saltR = [int(context['idx_salt'][1])]
    cueL = [int(context['idx_cue'][0])]
    cueR = [int(context['idx_cue'][1])]
    anterior = [int(x) for x in context['idx_ant_touch']]
    posterior = [int(x) for x in context['idx_post_touch']]
    forward = [int(x) for x in context['idx_motor_fwd']]
    backward = [int(x) for x in context['idx_motor_bwd']]
    dorsal = [int(x) for x in context['idx_motor_dorsal']]
    ventral = [int(x) for x in context['idx_motor_ventral']]

    for cells in [anterior, posterior, cueL, cueR]:
        tune(cells, membrane=20.0, threshold=-40.0, sensitivity=60.0)

    for cells in [saltL, saltR]:
        tune(cells, membrane=50.0, threshold=-61.72727272727273, slope=0.3666666666666667, sensitivity=60.0)
    for cells in [saltCopyL, saltCopyR]:
        tune(cells, membrane=50.0, threshold=-62.27272727227273, slope=0.44)
    for sensory, copy in [(saltL, saltCopyL), (saltR, saltCopyR)]:
        gapU.append(sensory[0])
        gapV.append(copy[0])
        gapWeights.append(5.0)

    for cells in [seenL, seenR, firstL, firstR, arrest]:
        tune(cells)
        recurrent(cells)
    fan(cueL, seenL, 3.0)
    fan(cueR, seenR, 3.0)
    fan(cueL, firstL, 3.0)
    fan(cueR, firstR, 3.0)

    for cells in [firstLInhibitor, firstRInhibitor]:
        tune(cells, membrane=20.0)
    fan(firstL, firstLInhibitor, 3.0)
    fan(firstR, firstRInhibitor, 3.0)
    fan(firstLInhibitor, firstR, 8.0)
    fan(firstRInhibitor, firstL, 8.0)

    tune(mismatch, membrane=30.0)
    fan(seenL, mismatch, 0.8)
    fan(seenR, mismatch, 0.8)
    tune(match, membrane=30.0, resting=-35.0, threshold=-30.0, offset=15.0)
    fan(mismatch, match, 4.0)

    tune(riseDetector, membrane=50.0)
    tune(fallDetector, membrane=50.0)
    tune(riseInhibitor, membrane=30.0)
    tune(fallInhibitor, membrane=30.0)
    fan(saltL, riseDetector, 1.4)
    fan(saltR, fallDetector, 1.3)
    fan(riseDetector, riseInhibitor, 3.0)
    fan(fallDetector, fallInhibitor, 3.0)

    tune(approachTurn, membrane=30.0, threshold=-45.0)
    tune(escapeTurn, membrane=30.0, threshold=-45.0)
    fan(saltR, approachTurn, 3.0)
    fan(saltL, escapeTurn, 3.0)
    fan(riseInhibitor, approachTurn, 6.0)
    fan(fallInhibitor, escapeTurn, 6.0)
    fan(mismatch, approachTurn, 6.0)
    fan(match, escapeTurn, 6.0)

    for cells in [reverseAnterior, reversePosterior, accelerateAnterior, acceleratePosterior]:
        tune(cells, membrane=20.0)
    fan(anterior, reverseAnterior, 3.0)
    fan(firstRInhibitor, reverseAnterior, 6.0)
    fan(posterior, reversePosterior, 0.8)
    fan(firstR, reversePosterior, 0.8)
    fan(anterior, accelerateAnterior, 0.8)
    fan(firstR, accelerateAnterior, 0.8)
    fan(posterior, acceleratePosterior, 3.0)
    fan(firstRInhibitor, acceleratePosterior, 6.0)

    tune(integrationOne, membrane=20.0)
    tune(integrationTwo, membrane=20.0)
    fan(reverseAnterior, reverseOne, 3.0)
    fan(reversePosterior, reverseOne, 3.0)
    fan(accelerateAnterior, accelerateOne, 3.0)
    fan(acceleratePosterior, accelerateOne, 3.0)
    fan(reverseOne, reverseTwo, 3.0)
    fan(accelerateOne, accelerateTwo, 3.0)
    tune(reverseInhibitor, membrane=20.0)
    fan(reverseTwo, reverseInhibitor, 3.0)

    tune(pinch, membrane=20.0)
    fan(anterior, pinch, 0.8)
    fan(posterior, pinch, 0.8)
    fan(pinch, arrest, 3.0)
    tune(arrestReset, membrane=20.0)
    fan(cueL, arrestReset, 0.8)
    fan(cueR, arrestReset, 0.8)
    fan(arrestReset, arrest, 6.0)
    tune(arrestInhibitor, membrane=20.0)
    fan(arrest, arrestInhibitor, 3.0)

    tune(forward, membrane=60.0, resting=-50.0, threshold=-50.0, slope=0.2)
    tune(backward, membrane=60.0, threshold=-40.0)
    fan(accelerateTwo, forward, 1.0)
    fan(reverseInhibitor, forward, 4.0)
    fan(reverseTwo, backward, 3.0)
    fan(arrestInhibitor, forward, 6.0)
    fan(arrestInhibitor, backward, 6.0)

    tune(dorsal, membrane=60.0, threshold=-35.0, slope=0.15)
    tune(ventral, membrane=60.0, threshold=-35.0, slope=0.15)
    fan(approachTurn, dorsal, 1.0)
    fan(escapeTurn, dorsal, 1.0)

    groups = [
        {'family': 'B1', 'cells': seenL},
        {'family': 'B1', 'cells': seenR},
        {'family': 'B2', 'cells': firstL},
        {'family': 'B2', 'cells': firstR},
        {'family': 'B3', 'cells': pinch},
        {'family': 'B3', 'cells': arrest},
        {'family': 'B4', 'cells': integrationOne},
        {'family': 'B4', 'cells': integrationTwo}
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
        'chem_sources': np.array(chemSources, dtype=np.int32),
        'chem_destinations': np.array(chemDestinations, dtype=np.int32),
        'chem_weights': np.array(chemWeights, dtype=np.float64),
        'gap_u': np.array(gapU, dtype=np.int32),
        'gap_v': np.array(gapV, dtype=np.int32),
        'gap_weights': np.array(gapWeights, dtype=np.float64),
        'groups': groups
    }
