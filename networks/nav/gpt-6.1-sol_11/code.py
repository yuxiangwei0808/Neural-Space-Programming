def build(context):
    n = int(context['n'])
    p = {
        'tau_m': np.full(n, 30.0),
        'e_leak': np.full(n, -75.0),
        'theta': np.full(n, -15.0),
        'beta': np.full(n, 0.8),
        'input_gain': np.zeros(n),
        'bias': np.full(n, -15.0)
    }
    fixed = np.asarray(context['fixed_signs'])
    signs = np.ones(n, dtype=np.int8)
    for j in range(n):
        if fixed[j] != 0:
            signs[j] = int(fixed[j])
    mask = np.asarray(context['input_mask'], dtype=np.bool_)
    forward = set(int(j) for j in context['idx_motor_fwd'])
    backward = set(int(j) for j in context['idx_motor_bwd'])
    dorsal = set(int(j) for j in context['idx_motor_dorsal'])
    ventral = set(int(j) for j in context['idx_motor_ventral'])
    motors = forward | backward | dorsal | ventral
    occupied = set(int(j) for j in np.flatnonzero(mask)) | motors
    positive = []
    negative = []
    flexible = []
    for j in range(n):
        if j not in occupied:
            if fixed[j] == 0:
                flexible.append(j)
            elif fixed[j] > 0:
                positive.append(j)
            else:
                negative.append(j)
    reserve = max(0, 18 - len(negative))
    for k, j in enumerate(flexible):
        if k < reserve:
            signs[j] = -1
            negative.append(j)
        else:
            signs[j] = 1
            positive.append(j)
    position = [0, 0]
    sources = []
    destinations = []
    weights = []

    def node(sign, rest=-65.0, threshold=-40.0, steep=0.8, tau=30.0):
        if sign > 0:
            j = positive[position[0]]
            position[0] += 1
        else:
            j = negative[position[1]]
            position[1] += 1
        leak = max(-75.0, min(-35.0, rest))
        p['e_leak'][j] = leak
        p['bias'][j] = rest - leak
        p['theta'][j] = threshold
        p['beta'][j] = steep
        p['tau_m'][j] = tau
        return j

    def edge(a, b, weight):
        sources.append(int(a))
        destinations.append(int(b))
        weights.append(float(weight))

    def configure(j, rest, threshold, steep, tau, gain):
        p['e_leak'][j] = rest
        p['bias'][j] = 0.0
        p['theta'][j] = threshold
        p['beta'][j] = steep
        p['tau_m'][j] = tau
        p['input_gain'][j] = gain
        if fixed[j] == 0:
            signs[j] = 1

    for j in np.flatnonzero(mask):
        configure(int(j), -65.0, -40.0, 0.5, 20.0, 60.0)
    for key in ['idx_proprio_dorsal', 'idx_proprio_ventral']:
        for j in context[key]:
            p['input_gain'][int(j)] = 0.0
    saltleft = int(context['idx_salt'][0])
    saltright = int(context['idx_salt'][1])
    configure(saltleft, -60.0, -54.0, 0.08, 80.0, 60.0)
    configure(saltright, -60.0, -54.0, 0.08, 80.0, 60.0)
    cuehigh = int(context['idx_cue'][0])
    cuelow = int(context['idx_cue'][1])
    cueswap = int(context['idx_cue_b'][1])

    def memory():
        a = node(1, tau=60.0)
        b = node(1, tau=60.0)
        edge(a, b, 2.0)
        edge(b, a, 2.0)
        return [a, b]

    highmemory = memory()
    lowmemory = memory()
    swapmemory = memory()
    burstmemory = memory()
    for j in highmemory:
        edge(cuehigh, j, 1.4)
    for j in lowmemory:
        edge(cuelow, j, 1.4)
    for j in swapmemory:
        edge(cueswap, j, 1.4)

    def inhibitorycopy(a):
        b = node(-1, tau=20.0)
        edge(a, b, 1.5)
        return b

    highinhib = inhibitorycopy(highmemory[0])
    lowinhib = inhibitorycopy(lowmemory[0])
    swapinhib = inhibitorycopy(swapmemory[0])
    burstinhib = inhibitorycopy(burstmemory[0])
    keepinhib = node(-1, rest=-35.0, threshold=-45.0, tau=20.0)
    edge(swapinhib, keepinhib, 2.0)
    absentcue = node(-1, rest=-35.0, threshold=-45.0, tau=30.0)
    edge(highinhib, absentcue, 2.0)
    edge(lowinhib, absentcue, 2.0)

    anterior = node(1, tau=20.0)
    posterior = node(1, tau=20.0)
    for j in context['idx_ant_touch']:
        edge(int(j), anterior, 1.5 / len(context['idx_ant_touch']))
    for j in context['idx_post_touch']:
        edge(int(j), posterior, 1.5 / len(context['idx_post_touch']))
    posteriorinhib = inhibitorycopy(posterior)
    for j in burstmemory:
        edge(posteriorinhib, j, 3.5)

    reverseant = node(1, tau=20.0)
    reversepost = node(1, tau=20.0)
    acceleratepost = node(1, tau=20.0)
    accelerateant = node(1, tau=20.0)
    edge(anterior, reverseant, 1.5)
    edge(swapinhib, reverseant, 2.0)
    edge(posterior, reversepost, 1.5)
    edge(keepinhib, reversepost, 2.0)
    edge(posterior, acceleratepost, 1.5)
    edge(swapinhib, acceleratepost, 2.0)
    edge(anterior, accelerateant, 1.5)
    edge(keepinhib, accelerateant, 2.0)
    reverseinhib = node(-1, tau=20.0)
    accelerateinhib = node(-1, tau=20.0)
    for j in [reverseant, reversepost]:
        edge(j, reverseinhib, 1.5)
    for j in [accelerateant, acceleratepost]:
        edge(j, accelerateinhib, 1.5)

    eligibility = node(1, threshold=-50.0, tau=250.0)
    edge(anterior, eligibility, 1.5)
    accumulator = []
    feedback = 0.96 / 0.77
    accumulatorrest = -50.0 * (1.0 + feedback * 0.5)
    for k in range(24):
        j = node(1, rest=accumulatorrest, threshold=-50.0, steep=0.1, tau=250.0)
        p['e_leak'][j] = -70.0
        p['bias'][j] = accumulatorrest + 70.0
        accumulator.append(j)
        edge(anterior, j, 0.04)
        edge(cuehigh, j, 0.4)
        edge(cuelow, j, 0.4)
    for a in accumulator:
        for b in accumulator:
            if a != b:
                edge(a, b, feedback / (len(accumulator) - 1))
    criticalrelease = 1.0 / (1.0 + np.exp(-0.355))
    burstdetector = node(1, rest=-80.0, tau=20.0)
    for j in accumulator:
        edge(j, burstdetector, 1.0 / (criticalrelease * len(accumulator)))
    burstamplifier = node(1, tau=20.0)
    edge(burstdetector, burstamplifier, 1.25)
    burstset = node(1, tau=20.0)
    edge(burstamplifier, burstset, 0.4)
    edge(eligibility, burstset, 0.4)
    edge(lowinhib, burstset, 2.0)
    for j in burstmemory:
        edge(burstset, j, 2.2)

    def saltrelease(concentration):
        return 1.0 / (1.0 + np.exp(0.48 - 0.96 * concentration))

    leftthreshold = saltrelease(0.795)
    rightthreshold = saltrelease(0.195)
    lowleftthreshold = saltrelease(0.195)
    lowrightthreshold = saltrelease(0.795)
    goodleft = node(-1, rest=-80.0, tau=60.0)
    goodright = node(-1, rest=-80.0, tau=60.0)
    edge(saltleft, goodleft, 1.0 / leftthreshold)
    edge(saltright, goodright, 1.0 / rightthreshold)
    leftshift = (leftthreshold - lowleftthreshold) / leftthreshold
    rightshift = (lowrightthreshold - rightthreshold) / rightthreshold
    for j in [lowmemory[0], burstmemory[0]]:
        edge(j, goodleft, leftshift)
    for j in [lowinhib, burstinhib]:
        edge(j, goodright, rightshift)
    steering = []
    for good in [goodleft, goodright]:
        bad = node(1, rest=-35.0, threshold=-50.0, tau=40.0)
        edge(good, bad, 1.0)
        gate = node(1, tau=30.0)
        edge(bad, gate, 0.625 / 0.65)
        edge(absentcue, gate, 2.0)
        steering.append(gate)

    saltmirror = node(-1, rest=-80.0, threshold=-50.0, steep=0.12, tau=250.0)
    edge(saltleft, saltmirror, 1.0)
    defaultdetector = node(1, rest=-46.4, tau=250.0)
    edge(saltright, defaultdetector, 4.0)
    edge(saltmirror, defaultdetector, 4.0)
    defaultamplifier = node(1, tau=100.0)
    edge(defaultdetector, defaultamplifier, 1.25)
    defaultgate = node(1, tau=30.0)
    edge(defaultamplifier, defaultgate, 1.3)
    edge(highinhib, defaultgate, 2.0)
    edge(lowinhib, defaultgate, 2.0)
    steering.append(defaultgate)

    steeringinhib = []
    for j in steering:
        steeringinhib.append(inhibitorycopy(j))

    for j in sorted(motors):
        if j in forward:
            basal = 0.78
        elif j in backward:
            basal = 0.025
        else:
            basal = 0.035
        voltage = -50.0 + np.log(basal / (1.0 - basal)) / 0.18
        p['e_leak'][j] = max(-75.0, min(-35.0, voltage))
        p['bias'][j] = voltage - p['e_leak'][j]
        p['theta'][j] = -50.0
        p['beta'][j] = 0.18
        p['tau_m'][j] = 30.0
        if j in forward:
            edge(reverseinhib, j, 4.0)
            for a in [accelerateant, acceleratepost]:
                edge(a, j, 2.0)
        if j in backward:
            for a in [reverseant, reversepost]:
                edge(a, j, 1.2)
            edge(accelerateinhib, j, 0.8)
        if j in dorsal and j not in ventral:
            drive = 0.12 if j in backward else 1.15
            for a in steering:
                edge(a, j, drive)
        if j in ventral and j not in dorsal:
            if j in forward:
                drive = 0.65
            elif j in backward:
                drive = 0.2
            else:
                drive = 0.5
            for a in steeringinhib:
                edge(a, j, drive)

    return {
        'parameters': p,
        'signs': signs,
        'chem_sources': np.asarray(sources, dtype=np.int32),
        'chem_destinations': np.asarray(destinations, dtype=np.int32),
        'chem_weights': np.asarray(weights, dtype=np.float64),
        'gap_u': np.asarray([], dtype=np.int32),
        'gap_v': np.asarray([], dtype=np.int32),
        'gap_weights': np.asarray([], dtype=np.float64)
    }
