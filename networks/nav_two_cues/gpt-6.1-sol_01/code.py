def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    parameters = {
        'tau_m': np.full(n, 30.0),
        'e_leak': np.full(n, -65.0),
        'theta': np.full(n, -40.0),
        'beta': np.full(n, 0.8),
        'input_gain': np.zeros(n),
        'bias': np.zeros(n)
    }
    inter = [int(i) for i in context['idx_interneurons']]
    used = {}
    populations = []
    chemSources = []
    chemDestinations = []
    chemWeights = []
    gapU = []
    gapV = []
    gapWeights = []

    def make(count, polarity, leak=-75.0, offset=-15.0, threshold=-40.0, slope=0.8, tau=30.0):
        candidates = [i for i in inter if i not in used and int(fixed[i]) == polarity]
        candidates = candidates + [i for i in inter if i not in used and int(fixed[i]) == 0]
        cells = candidates[:count]
        for i in cells:
            used[i] = True
            signs[i] = polarity
            parameters['e_leak'][i] = leak
            parameters['bias'][i] = offset
            parameters['theta'][i] = threshold
            parameters['beta'][i] = slope
            parameters['tau_m'][i] = tau
        populations.append(cells)
        return cells

    def wire(sources, destinations, strength):
        for destination in destinations:
            count = len(sources) - int(destination in sources)
            for source in sources:
                if source != destination:
                    chemSources.append(source)
                    chemDestinations.append(destination)
                    chemWeights.append(strength / count)

    def conjunction(first, second, destinations):
        wire(first, destinations, 0.85)
        wire(second, destinations, 0.85)

    def store(positive, negative, stimulus):
        wire(stimulus, positive, 2.0)
        wire(positive, positive, 2.0)
        wire(positive, negative, 2.0)

    ant = [int(i) for i in context['idx_ant_touch']]
    post = [int(i) for i in context['idx_post_touch']]
    cue = [int(i) for i in context['idx_cue']]
    salt = [int(i) for i in context['idx_salt']]
    forward = [int(i) for i in context['idx_motor_fwd']]
    backward = [int(i) for i in context['idx_motor_bwd']]
    dorsal = [int(i) for i in context['idx_motor_dorsal']]
    ventral = [int(i) for i in context['idx_motor_ventral']]

    for i in ant + post + cue:
        parameters['tau_m'][i] = 20.0
        parameters['e_leak'][i] = -65.0
        parameters['bias'][i] = 0.0
        parameters['theta'][i] = -40.0
        parameters['beta'][i] = 0.8
        parameters['input_gain'][i] = 60.0
    for i in salt:
        parameters['tau_m'][i] = 20.0
        parameters['e_leak'][i] = -60.0
        parameters['bias'][i] = 0.0
        parameters['theta'][i] = -50.0
        parameters['beta'][i] = 0.05
        parameters['input_gain'][i] = 60.0
    for i in forward:
        parameters['tau_m'][i] = 20.0
        parameters['e_leak'][i] = -40.0
        parameters['theta'][i] = -40.0
        parameters['bias'][i] = 0.0
        parameters['beta'][i] = 0.8
    for i in backward:
        parameters['tau_m'][i] = 20.0
        parameters['e_leak'][i] = -65.0
        parameters['theta'][i] = -40.0
        parameters['bias'][i] = 0.0
        parameters['beta'][i] = 0.8
    for i in dorsal + ventral:
        parameters['tau_m'][i] = 50.0
        parameters['e_leak'][i] = -65.0
        parameters['theta'][i] = -40.0
        parameters['bias'][i] = 0.0
        parameters['beta'][i] = 0.8

    saltLE = make(8, 1, -75.0, -15.0, -50.0, 0.1, 20.0)
    saltLI = make(8, -1, -75.0, -15.0, -50.0, 0.1, 20.0)
    saltRE = make(8, 1, -75.0, -15.0, -50.0, 0.1, 20.0)
    saltRI = make(8, -1, -75.0, -15.0, -50.0, 0.1, 20.0)

    firstLE = make(10, 1)
    firstLI = make(4, -1)
    firstRE = make(10, 1)
    firstRI = make(4, -1)
    pinch = make(12, 1, tau=20.0)
    stopE = make(10, 1)
    stopI = make(4, -1, tau=20.0)

    reverseLE = make(4, 1, tau=20.0)
    reverseLI = make(4, -1, tau=20.0)
    reverseRE = make(4, 1, tau=20.0)
    reverseRI = make(4, -1, tau=20.0)
    accelerateL = make(8, 1, tau=20.0)
    accelerateR = make(8, 1, tau=20.0)

    navLE = make(6, 1)
    navLI = make(3, -1)
    navRE = make(6, 1)
    navRI = make(3, -1)
    crossLR = make(4, 1, tau=20.0)
    crossRL = make(4, 1, tau=20.0)
    mismatchE = make(12, 1)
    mismatchI = make(6, -1, tau=20.0)
    equalI = make(6, -1, -35.0, 15.0, -40.0, 0.8, 20.0)

    towardCompare = make(8, 1, -40.0, 0.0, -40.0, 0.8, 20.0)
    awayCompare = make(8, 1, -40.0, 0.0, -40.0, 0.8, 20.0)
    towardTurn = make(10, 1)
    awayTurn = make(10, 1)
    releaseStop = make(12, -1, tau=20.0)
    tonic = make(28, 1, -35.0, 15.0, -40.0, 0.8, 20.0)

    saltWeight = 0.8 * (1.0 + np.exp(0.2))
    wire([salt[0]], saltLE, saltWeight)
    wire([salt[0]], saltLI, saltWeight)
    wire([salt[1]], saltRE, saltWeight)
    wire([salt[1]], saltRI, saltWeight)

    store(firstLE, firstLI, [cue[0]])
    store(firstRE, firstRI, [cue[1]])
    wire(firstLI, firstRE, 8.0)
    wire(firstRI, firstLE, 8.0)

    store(navLE, navLI, [cue[0]])
    store(navRE, navRI, [cue[1]])
    wire(navLI, navRE, 8.0)
    wire(navRI, navLE, 8.0)
    conjunction(navLE, [cue[1]], crossLR)
    conjunction(navRE, [cue[0]], crossRL)
    wire(crossLR, mismatchE, 2.0)
    wire(crossRL, mismatchE, 2.0)
    wire(mismatchE, mismatchE, 2.0)
    wire(mismatchE, mismatchI, 2.0)
    wire(mismatchI, equalI, 2.0)

    wire(saltRE, towardCompare, 20.0)
    wire(saltLI, towardCompare, 20.0)
    wire(saltLE, awayCompare, 20.0)
    wire(saltRI, awayCompare, 20.0)
    wire(tonic, towardCompare, 2.8)
    wire(tonic, awayCompare, 2.8)
    wire(towardCompare, towardTurn, 2.0)
    wire(awayCompare, awayTurn, 2.0)
    wire(mismatchI, towardTurn, 4.0)
    wire(equalI, awayTurn, 4.0)
    wire(towardTurn, dorsal, 0.65)
    wire(awayTurn, dorsal, 0.65)

    conjunction(firstLE, ant, reverseLE)
    conjunction(firstLE, ant, reverseLI)
    conjunction(firstRE, post, reverseRE)
    conjunction(firstRE, post, reverseRI)
    conjunction(firstLE, post, accelerateL)
    conjunction(firstRE, ant, accelerateR)
    wire(reverseLE, backward, 0.60)
    wire(reverseRE, backward, 0.60)
    wire(reverseLI, forward, 2.0)
    wire(reverseRI, forward, 2.0)
    wire(accelerateL, forward, 0.30)
    wire(accelerateR, forward, 0.30)

    conjunction(ant, post, pinch)
    wire(pinch, stopE, 2.0)
    wire(stopE, stopE, 2.0)
    wire(stopE, stopI, 2.0)
    conjunction([cue[0]], [cue[1]], releaseStop)
    wire(releaseStop, stopE, 8.0)
    wire(stopI, forward, 2.0)
    wire(stopI, backward, 2.0)

    for cells in populations:
        for a in range(len(cells)):
            for b in range(a + 1, len(cells)):
                gapU.append(cells[a])
                gapV.append(cells[b])
                gapWeights.append(0.1 / (len(cells) - 1))

    groups = [
        {'family': 'B1', 'cells': saltLE + saltLI},
        {'family': 'B1', 'cells': saltRE + saltRI},
        {'family': 'B2', 'cells': firstLE + firstLI},
        {'family': 'B2', 'cells': firstRE + firstRI},
        {'family': 'B3', 'cells': pinch},
        {'family': 'B3', 'cells': stopE + stopI},
        {'family': 'B4', 'cells': reverseLE + reverseLI + reverseRE + reverseRI},
        {'family': 'B4', 'cells': accelerateL + accelerateR}
    ]
    return {
        'parameters': parameters,
        'signs': signs,
        'chem_sources': np.asarray(chemSources, dtype=np.int32),
        'chem_destinations': np.asarray(chemDestinations, dtype=np.int32),
        'chem_weights': np.asarray(chemWeights, dtype=np.float64),
        'gap_u': np.asarray(gapU, dtype=np.int32),
        'gap_v': np.asarray(gapV, dtype=np.int32),
        'gap_weights': np.asarray(gapWeights, dtype=np.float64),
        'groups': groups
    }
