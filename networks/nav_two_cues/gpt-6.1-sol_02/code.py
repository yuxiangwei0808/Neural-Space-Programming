def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    inter = [int(c) for c in context['idx_interneurons']]
    used = []
    parameters = {
        'tau_m': np.full(n, 100.0),
        'e_leak': np.full(n, -65.0),
        'theta': np.full(n, -40.0),
        'beta': np.full(n, 0.8),
        'input_gain': np.zeros(n),
        'bias': np.zeros(n)
    }
    sources = []
    destinations = []
    weights = []

    def take(count, polarity):
        candidates = [c for c in inter if c not in used and int(fixed[c]) == polarity]
        candidates = candidates + [c for c in inter if c not in used and int(fixed[c]) == 0]
        result = []
        for k in range(count):
            c = candidates[k]
            used.append(c)
            result.append(c)
            signs[c] = polarity
        return result

    def configure(cells, tau=100.0, leak=-65.0, threshold=-40.0, slope=0.8, gain=0.0, drive=0.0):
        for c in cells:
            parameters['tau_m'][c] = tau
            parameters['e_leak'][c] = leak
            parameters['theta'][c] = threshold
            parameters['beta'][c] = slope
            parameters['input_gain'][c] = gain
            parameters['bias'][c] = drive

    def connect(pre, post, total):
        for target in post:
            count = len(pre) - int(target in pre)
            if count > 0:
                weight = float(total) / float(count)
                for source in pre:
                    if source != target:
                        sources.append(int(source))
                        destinations.append(int(target))
                        weights.append(weight)

    tonic = take(8, 1)
    firstL = take(12, 1)
    inhibitL = take(8, -1)
    firstR = take(12, 1)
    inhibitR = take(8, -1)
    different = take(12, 1)
    inhibitDifferent = take(8, -1)
    sameGate = take(8, -1)
    detectLR = take(6, 1)
    detectRL = take(6, 1)
    saltAttractExc = take(10, 1)
    saltAttractInh = take(10, -1)
    saltRepelExc = take(10, 1)
    saltRepelInh = take(10, -1)
    pinch = take(16, 1)
    arrest = take(12, 1)
    arrestOutput = take(8, -1)
    releaseGate = take(8, 1)
    releaseOutput = take(8, -1)
    reverseAnterior = take(12, 1)
    reversePosterior = take(12, 1)
    reverseOutput = take(12, -1)
    accelerateAnterior = take(12, 1)
    acceleratePosterior = take(12, 1)

    salt = [int(c) for c in context['idx_salt']]
    ant = [int(c) for c in context['idx_ant_touch']]
    post = [int(c) for c in context['idx_post_touch']]
    cue = [int(c) for c in context['idx_cue']]
    fwd = [int(c) for c in context['idx_motor_fwd']]
    bwd = [int(c) for c in context['idx_motor_bwd']]
    headD = [int(c) for c in context['idx_motor_dorsal']]
    headV = [int(c) for c in context['idx_motor_ventral']]

    configure(tonic, tau=20.0, leak=-35.0, threshold=-55.0, slope=0.8, drive=15.0)
    configure(salt, tau=180.0, leak=-65.0, threshold=-55.0, slope=0.1, gain=60.0)
    configure(ant + post + cue, tau=20.0, leak=-65.0, threshold=-35.0, slope=0.8, gain=60.0)

    # Competing recurrent populations retain the first cue identity.
    configure(firstL + firstR + different + arrest, tau=100.0)
    configure(inhibitL + inhibitR + inhibitDifferent + sameGate, tau=40.0)
    connect(firstL, firstL, 1.4)
    connect(firstR, firstR, 1.4)
    connect([cue[0]], firstL, 1.0)
    connect([cue[1]], firstR, 1.0)
    connect(firstL, inhibitL, 1.1)
    connect(firstR, inhibitR, 1.1)
    connect(inhibitL, firstR, 3.0)
    connect(inhibitR, firstL, 3.0)

    # A later cue on the opposite channel sets a separate persistent bit.
    configure(detectLR + detectRL, tau=40.0, threshold=-38.5)
    connect(firstL, detectLR, 0.45)
    connect([cue[1]], detectLR, 0.45)
    connect(firstR, detectRL, 0.45)
    connect([cue[0]], detectRL, 0.45)
    connect(detectLR, different, 1.2)
    connect(detectRL, different, 1.2)
    connect(different, different, 1.4)
    connect(different, inhibitDifferent, 1.1)
    connect(tonic, sameGate, 1.1)
    connect(inhibitDifferent, sameGate, 4.0)

    # Matched analog pathways exchange salt preference under the stored bit.
    saltRelays = saltAttractExc + saltAttractInh + saltRepelExc + saltRepelInh
    configure(saltRelays, tau=60.0, threshold=-30.0, slope=0.12)
    connect([salt[0]], saltAttractExc, 2.0)
    connect([salt[1]], saltAttractInh, 2.0)
    connect([salt[1]], saltRepelExc, 2.0)
    connect([salt[0]], saltRepelInh, 2.0)
    connect(inhibitDifferent, saltAttractExc + saltAttractInh, 6.0)
    connect(sameGate, saltRepelExc + saltRepelInh, 6.0)

    # A bounded, one-sided head sweep slows when the preferred salt signal rises.
    headCount = max(1, int(0.70 * len(headV)))
    activeHead = [headV[k] for k in range(headCount)]
    quietHead = [headV[k] for k in range(headCount, len(headV))]
    fraction = float(headCount) / float(len(headV))
    dorsalRelease = 0.9995 * fraction
    dorsalVoltage = -40.0 + float(np.log(dorsalRelease / (1.0 - dorsalRelease))) / 0.2
    dorsalConductance = -65.0 / dorsalVoltage - 1.0
    configure(headD, tau=250.0, threshold=-40.0, slope=0.2)
    configure(activeHead, tau=120.0, threshold=-40.0, slope=0.8)
    configure(quietHead, tau=100.0, leak=-75.0, threshold=-15.0, slope=0.8)
    connect(tonic, headD, dorsalConductance)
    connect(saltAttractExc, activeHead, 8.0)
    connect(saltRepelExc, activeHead, 8.0)
    connect(saltAttractInh, activeHead, 8.0)
    connect(saltRepelInh, activeHead, 8.0)

    # Context gates route each touch to reversal or acceleration.
    touchGates = reverseAnterior + reversePosterior + accelerateAnterior + acceleratePosterior
    configure(touchGates, tau=40.0, threshold=-38.5)
    connect(ant, reverseAnterior, 0.45)
    connect(firstL, reverseAnterior, 0.45)
    connect(post, reversePosterior, 0.45)
    connect(firstR, reversePosterior, 0.45)
    connect(ant, accelerateAnterior, 0.45)
    connect(firstR, accelerateAnterior, 0.45)
    connect(post, acceleratePosterior, 0.45)
    connect(firstL, acceleratePosterior, 0.45)
    configure(reverseOutput, tau=30.0)
    connect(reverseAnterior, reverseOutput, 1.2)
    connect(reversePosterior, reverseOutput, 1.2)

    configure(fwd, tau=80.0, threshold=-40.0, slope=0.2)
    configure(bwd, tau=60.0, threshold=-35.0, slope=0.35)
    connect(tonic, fwd, 0.58)
    connect(accelerateAnterior, fwd, 1.5)
    connect(acceleratePosterior, fwd, 1.5)
    connect(reverseOutput, fwd, 4.0)
    connect(reverseAnterior, bwd, 1.4)
    connect(reversePosterior, bwd, 1.4)

    # Coincidence sets an arrest attractor; bilateral cue coincidence clears it.
    configure(pinch + releaseGate, tau=40.0, threshold=-38.5)
    configure(arrestOutput + releaseOutput, tau=40.0)
    connect(ant, pinch, 0.45)
    connect(post, pinch, 0.45)
    connect(pinch, arrest, 1.2)
    connect(arrest, arrest, 1.4)
    connect(arrest, arrestOutput, 1.1)
    connect(arrestOutput, fwd, 5.0)
    connect(arrestOutput, bwd, 5.0)
    connect([cue[0]], releaseGate, 0.45)
    connect([cue[1]], releaseGate, 0.45)
    connect(releaseGate, releaseOutput, 1.2)
    connect(releaseOutput, arrest, 5.0)

    groups = [
        {'family': 'B1', 'cells': different + inhibitDifferent},
        {'family': 'B1', 'cells': saltRelays},
        {'family': 'B2', 'cells': firstL + inhibitL},
        {'family': 'B2', 'cells': firstR + inhibitR},
        {'family': 'B3', 'cells': pinch},
        {'family': 'B3', 'cells': arrest + arrestOutput + releaseGate + releaseOutput},
        {'family': 'B4', 'cells': reverseAnterior + reversePosterior + reverseOutput},
        {'family': 'B4', 'cells': accelerateAnterior + acceleratePosterior}
    ]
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
