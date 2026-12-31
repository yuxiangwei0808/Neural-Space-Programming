def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'])
    interneurons = [int(i) for i in context['idx_interneurons']]
    positivefixed = [i for i in interneurons if fixed[i] == 1]
    negativefixed = [i for i in interneurons if fixed[i] == -1]
    free = [i for i in interneurons if fixed[i] != 1 and fixed[i] != -1]
    take = 188 - len(positivefixed)
    positive = positivefixed + free[:take]
    negative = negativefixed + free[take:]
    signs = np.where(fixed == -1, -1, 1).astype(np.int8)
    for cell in positive:
        signs[cell] = 1
    for cell in negative:
        signs[cell] = -1

    tau = np.full(n, 20.0, dtype=np.float64)
    leak = np.full(n, -60.0, dtype=np.float64)
    theta = np.full(n, -30.0, dtype=np.float64)
    beta = np.full(n, 0.8, dtype=np.float64)
    gain = np.zeros(n, dtype=np.float64)
    bias = np.zeros(n, dtype=np.float64)

    def configure(cells, resting, threshold, slope, duration):
        for cell in cells:
            leak[cell] = resting
            theta[cell] = threshold
            beta[cell] = slope
            tau[cell] = duration

    everl = positive[0:12]
    everr = positive[12:24]
    firstl = positive[24:36]
    firstr = positive[36:48]
    pinch = positive[48:60]
    arrest = positive[60:72]
    reversal = positive[72:84]
    acceleration = positive[84:96]
    attract = positive[96:126]
    avoid = positive[126:156]
    reverseleft = positive[156:164]
    reverseright = positive[164:172]
    accelerateleft = positive[172:180]
    accelerateright = positive[180:188]

    lockl = negative[0:8]
    lockr = negative[8:16]
    different = negative[16:24]
    same = negative[24:32]
    stopped = negative[32:40]
    resume = negative[40:48]
    retreat = negative[48:56]

    salt = [int(i) for i in context['idx_salt']]
    anterior = [int(i) for i in context['idx_ant_touch']]
    posterior = [int(i) for i in context['idx_post_touch']]
    cue = [int(i) for i in context['idx_cue']]
    forward = [int(i) for i in context['idx_motor_fwd']]
    backward = [int(i) for i in context['idx_motor_bwd']]
    dorsal = [int(i) for i in context['idx_motor_dorsal']]
    ventral = [int(i) for i in context['idx_motor_ventral']]

    sensory = salt + anterior + posterior + cue
    configure(sensory, -65.0, -30.0, 0.8, 20.0)
    for cell in sensory:
        gain[cell] = 60.0
    configure(salt, -65.0, -53.0, 0.30, 80.0)
    for pool in [everl, everr, firstl, firstr, arrest]:
        configure(pool, -60.0, -30.0, 0.8, 100.0)
    configure(attract, -65.0, -40.0, 0.15, 60.0)
    configure(avoid, -65.0, -40.0, 0.15, 60.0)
    configure(same, -35.0, -45.0, 0.8, 20.0)
    configure(forward, -35.0, -37.0, 0.18, 40.0)
    configure(backward, -65.0, -35.0, 0.5, 40.0)
    configure(dorsal, -35.0, -25.0, 0.30, 60.0)
    configure(ventral, -65.0, -25.0, 0.4, 60.0)

    sources = []
    destinations = []
    weights = []
    gapu = []
    gapv = []
    gapweights = []

    def wire(presynaptic, postsynaptic, strength):
        weight = strength / len(presynaptic)
        for source in presynaptic:
            for destination in postsynaptic:
                if source != destination:
                    sources.append(int(source))
                    destinations.append(int(destination))
                    weights.append(float(weight))

    def sustain(cells, strength):
        weight = strength / (len(cells) - 1)
        for source in cells:
            for destination in cells:
                if source != destination:
                    sources.append(int(source))
                    destinations.append(int(destination))
                    weights.append(float(weight))

    for pool in [everl, everr, firstl, firstr, arrest]:
        sustain(pool, 2.3)

    wire(cue[0:1], everl, 1.8)
    wire(cue[1:2], everr, 1.8)
    wire(cue[0:1], firstl, 1.8)
    wire(cue[1:2], firstr, 1.8)
    wire(firstl, lockl, 2.0)
    wire(firstr, lockr, 2.0)
    wire(lockl, firstr, 4.0)
    wire(lockr, firstl, 4.0)

    wire(everl, different, 0.7)
    wire(everr, different, 0.7)
    wire(different, same, 4.0)
    wire(different, attract, 10.0)
    wire(same, avoid, 10.0)
    wire(salt[1:2], attract, 2.0)
    wire(salt[0:1], avoid, 2.0)
    wire(attract, dorsal, 1.0)
    wire(avoid, dorsal, 3.0)
    wire(different, dorsal, 0.8)

    wire(anterior, pinch, 0.7)
    wire(posterior, pinch, 0.7)
    wire(pinch, arrest, 2.0)
    wire(cue[0:1], resume, 0.7)
    wire(cue[1:2], resume, 0.7)
    wire(resume, arrest, 4.0)
    wire(arrest, stopped, 2.0)
    wire(stopped, forward, 5.0)
    wire(stopped, backward, 5.0)

    wire(firstl, reverseleft, 0.7)
    wire(anterior, reverseleft, 0.7)
    wire(firstr, reverseright, 0.7)
    wire(posterior, reverseright, 0.7)
    wire(firstl, accelerateleft, 0.7)
    wire(posterior, accelerateleft, 0.7)
    wire(firstr, accelerateright, 0.7)
    wire(anterior, accelerateright, 0.7)
    wire(reverseleft, reversal, 2.0)
    wire(reverseright, reversal, 2.0)
    wire(accelerateleft, acceleration, 2.0)
    wire(accelerateright, acceleration, 2.0)
    wire(reversal, backward, 2.3)
    wire(reversal, retreat, 2.0)
    wire(retreat, forward, 1.5)
    wire(acceleration, forward, 0.8)

    pools = [everl, everr, firstl, firstr, pinch, arrest,
             reversal, acceleration, attract, avoid,
             reverseleft, reverseright, accelerateleft, accelerateright,
             lockl, lockr, different, same, stopped, resume, retreat]
    for pool in pools:
        for a in range(len(pool)):
            for b in range(a + 1, len(pool)):
                gapu.append(int(pool[a]))
                gapv.append(int(pool[b]))
                gapweights.append(0.025)

    groups = [
        {'family': 'B1', 'cells': everl.copy()},
        {'family': 'B1', 'cells': everr.copy()},
        {'family': 'B2', 'cells': firstl.copy()},
        {'family': 'B2', 'cells': firstr.copy()},
        {'family': 'B3', 'cells': pinch.copy()},
        {'family': 'B3', 'cells': arrest.copy()},
        {'family': 'B4', 'cells': reversal.copy()},
        {'family': 'B4', 'cells': acceleration.copy()}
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
        'chem_sources': np.asarray(sources, dtype=np.int32),
        'chem_destinations': np.asarray(destinations, dtype=np.int32),
        'chem_weights': np.asarray(weights, dtype=np.float64),
        'gap_u': np.asarray(gapu, dtype=np.int32),
        'gap_v': np.asarray(gapv, dtype=np.int32),
        'gap_weights': np.asarray(gapweights, dtype=np.float64),
        'groups': groups
    }
