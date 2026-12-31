def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'])
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    tau = np.full(n, 20.0)
    leak = np.full(n, -65.0)
    theta = np.full(n, -43.3333333333333)
    beta = np.full(n, 0.8)
    gain = np.zeros(n)
    bias = np.zeros(n)
    inter = [int(i) for i in context['idx_interneurons']]
    positive = [i for i in inter if fixed[i] == 1] + [i for i in inter if fixed[i] == 0]
    negative = [i for i in inter if fixed[i] == -1] + [i for i in inter if fixed[i] == 0]
    used = []
    sources = []
    destinations = []
    weights = []

    def tune(i, tm=20.0, el=-65.0, th=-43.3333333333333, be=0.8):
        tau[i] = tm
        leak[i] = el
        theta[i] = th
        beta[i] = be

    def fresh(polarity=1, tm=20.0, el=-65.0, th=-43.3333333333333, be=0.8):
        pool = positive if polarity == 1 else negative
        candidates = [i for i in pool if i not in used]
        i = int(candidates[0])
        used.append(i)
        signs[i] = polarity
        tune(i, tm, el, th, be)
        return i

    def wire(a, b, w):
        if a != b and w > 0.0:
            sources.append(int(a))
            destinations.append(int(b))
            weights.append(float(w))

    def chain(cells, w=1.0):
        for j in range(len(cells) - 1):
            wire(cells[j], cells[j + 1], w)

    labels = ['F1', 'F2', 'F3', 'F2', 'F3', 'F5', 'F5', 'F6']
    blocks = []
    groups = []
    for family in labels:
        block = [fresh() for j in range(8)]
        blocks.append(block)
        groups.append({'family': family, 'cells': block.copy()})
    gradient = blocks[0]
    highmem = blocks[1]
    lowmem = blocks[2]
    highgate = blocks[3]
    lowgate = blocks[4]
    touchrelay = blocks[5]
    reset = blocks[6]
    lowboundary = blocks[7]
    anterior = [fresh() for j in range(8)]
    posterior = [fresh() for j in range(8)]
    history = [fresh() for j in range(8)]

    salt = [int(i) for i in context['idx_salt']]
    ant = [int(i) for i in context['idx_ant_touch']]
    post = [int(i) for i in context['idx_post_touch']]
    cue = [int(i) for i in context['idx_cue']]
    for i in salt:
        tune(i, 20.0, -60.0, -54.0, 0.2)
        gain[i] = 60.0
    for i in ant + post + cue:
        tune(i, 20.0, -65.0, -40.0, 0.5)
        gain[i] = 60.0

    chain(highgate)
    chain(lowgate)
    wire(cue[0], highgate[0], 1.0)
    wire(cue[1], lowgate[0], 1.0)
    for block, gate in [(highmem, highgate), (lowmem, lowgate)]:
        for j in range(8):
            tune(block[j], 60.0, -65.0, -45.0, 0.8)
            wire(block[j], block[(j + 1) % 8], 1.15)
            wire(gate[-1], block[j], 1.2)

    chain(touchrelay)
    chain(anterior)
    chain(posterior)
    chain(reset)
    for i in ant:
        wire(i, touchrelay[0], 1.0 / len(ant))
    wire(touchrelay[-1], anterior[0], 1.0)
    for i in post:
        wire(i, posterior[0], 1.0 / len(post))
    wire(posterior[-1], reset[0], 1.0)

    # A completed anterior pulse arms a recurrent memory. A subsequent
    # pulse switches valence; a continuous single pulse cannot arm itself.
    firstmem = [history[0], history[1], history[2], history[3]]
    primemem = [history[4], history[5]]
    quiet = history[6]
    primegate = history[7]
    for j in range(4):
        tune(firstmem[j], 100.0, -65.0, -45.0)
        wire(firstmem[j], firstmem[(j + 1) % 4], 1.15)
        wire(touchrelay[-1], firstmem[j], 1.2)
    tune(quiet, 20.0, -35.0, -50.0)
    tune(primegate, 70.0, -65.0, -37.1428571428571)
    wire(firstmem[-1], primegate, 0.5)
    wire(quiet, primegate, 0.5)
    for j in range(2):
        tune(primemem[j], 60.0, -65.0, -45.0)
        wire(primemem[j], primemem[(j + 1) % 2], 1.15)
        wire(primegate, primemem[j], 1.2)
    coincidence = fresh(1, 40.0, -65.0, -37.1428571428571)
    wire(primemem[-1], coincidence, 0.5)
    wire(touchrelay[-1], coincidence, 0.5)
    burst = [fresh(1, 40.0, -65.0, -45.0) for j in range(2)]
    wire(burst[0], burst[1], 1.15)
    wire(burst[1], burst[0], 1.15)
    for i in burst:
        wire(coincidence, i, 1.2)
    burstreset = fresh(-1)
    wire(reset[-1], burstreset, 1.0)
    for i in burst + firstmem + primemem:
        wire(burstreset, i, 3.0)

    lowmode = fresh()
    wire(lowmem[-1], lowmode, 1.0)
    wire(burst[0], lowmode, 1.0)
    lowinh = fresh(-1)
    wire(lowmode, lowinh, 1.0)
    cued = fresh()
    wire(highmem[-1], cued, 1.0)
    wire(lowmem[-1], cued, 1.0)
    wire(burst[0], cued, 1.0)

    contextinh = fresh(-1)
    wire(cued, contextinh, 1.0)
    exploration = fresh(1, 50.0, -35.0, -50.0)
    wire(contextinh, exploration, 2.5)

    direction = [fresh(1, 40.0, -65.0, -45.0) for j in range(2)]
    wire(direction[0], direction[1], 1.15)
    wire(direction[1], direction[0], 1.15)
    descending = fresh(-1)
    wire(direction[0], descending, 1.0)
    ascending = fresh(-1, 20.0, -35.0, -50.0)
    wire(descending, ascending, 1.0)

    def basal(c):
        return float(1.0 / (1.0 + np.exp(-2.4 * (c - 0.5))))

    def below(sensor, level, block=None):
        detector = fresh(-1, 250.0, -75.0, -45.0)
        wire(sensor, detector, (75.0 / 45.0 - 1.0) / level)
        if block is None:
            output = fresh(1, 150.0, -35.0, -50.0)
            wire(detector, output, 1.0)
            return output
        tune(block[0], 150.0, -35.0, -50.0)
        wire(detector, block[0], 1.0)
        chain(block)
        return block[-1]

    def conjunction(a, b, suppressor=None):
        output = fresh(1, 70.0, -65.0, -37.1428571428571)
        wire(a, output, 0.5)
        wire(b, output, 0.5)
        if suppressor is not None:
            wire(suppressor, output, 2.5)
        return output

    highupper = below(salt[1], basal(1.0 - 0.810))
    highlower = below(salt[0], basal(0.775))
    lowupper = below(salt[1], basal(1.0 - 0.215))
    lowlower = below(salt[0], basal(0.185), lowboundary)
    sethigh = conjunction(highupper, highmem[-1], lowinh)
    resethigh = conjunction(highlower, highmem[-1], lowinh)
    setlow = conjunction(lowupper, lowmode)
    resetlow = conjunction(lowlower, lowmode)
    directionreset = fresh(-1)
    wire(resethigh, directionreset, 1.0)
    wire(resetlow, directionreset, 1.0)
    for i in direction:
        wire(sethigh, i, 1.15)
        wire(setlow, i, 1.15)
        wire(directionreset, i, 3.0)

    tune(gradient[0], 30.0, -75.0, -45.0)
    gradientweight = (75.0 / 45.0 - 1.0) / 0.68
    wire(salt[1], gradient[0], gradientweight)
    wire(exploration, gradient[0], gradientweight * (0.68 - 0.62))
    chain(gradient)
    risingbad = fresh(1, 30.0, -75.0, -45.0)
    wire(salt[0], risingbad, (75.0 / 45.0 - 1.0) / 0.68)
    risinggood = fresh(1, 40.0, -75.0, -45.0)
    risingweight = (75.0 / 45.0 - 1.0) / 0.92
    wire(salt[0], risinggood, risingweight)
    wire(cued, risinggood, (75.0 / 45.0 - 1.0) - 0.70 * risingweight)
    fallinggood = fresh(1, 40.0, -75.0, -45.0)
    wire(salt[1], fallinggood, (75.0 / 45.0 - 1.0) / 0.70)

    def routed(signal, suppressor):
        output = fresh()
        wire(signal, output, 1.0)
        wire(suppressor, output, 2.5)
        return output

    badascent = routed(gradient[-1], descending)
    baddescent = routed(risingbad, ascending)
    goodascent = routed(risinggood, descending)
    gooddescent = routed(fallinggood, ascending)
    turnreset = fresh(-1, 40.0)
    wire(goodascent, turnreset, 1.0)
    wire(gooddescent, turnreset, 1.0)
    turning = [fresh(1, 40.0, -65.0, -45.0) for j in range(2)]
    wire(turning[0], turning[1], 1.15)
    wire(turning[1], turning[0], 1.15)
    for i in turning:
        wire(badascent, i, 1.15)
        wire(baddescent, i, 1.15)
        wire(turnreset, i, 3.0)

    reverseinh = fresh(-1)
    wire(anterior[-1], reverseinh, 1.0)
    pulseinh = fresh(-1)
    wire(touchrelay[-1], pulseinh, 2.0)
    wire(pulseinh, quiet, 3.0)

    for item in context['idx_motor_fwd']:
        i = int(item)
        tune(i, 50.0, -50.0, -55.0, 0.2)
        wire(reverseinh, i, 2.0)
        wire(reset[-1], i, 0.6)
        wire(exploration, i, 0.13)
    for item in context['idx_motor_bwd']:
        i = int(item)
        tune(i, 50.0, -65.0, -45.0, 0.3)
        wire(anterior[-1], i, 1.2)

    dorsalrest = -45.0 + float(np.log(0.12 / 0.88)) / 0.2
    ventralrest = -45.0 + float(np.log(0.075 / 0.925)) / 0.2
    for item in context['idx_motor_dorsal']:
        i = int(item)
        tune(i, 60.0, dorsalrest, -45.0, 0.2)
        wire(turning[0], i, 0.45)
        wire(lowinh, i, 0.06)
    for item in context['idx_motor_ventral']:
        i = int(item)
        tune(i, 60.0, ventralrest, -45.0, 0.2)
        wire(exploration, i, 0.015)

    gain = np.where(np.asarray(context['input_mask']), gain, 0.0)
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
        'gap_u': np.zeros(0, dtype=np.int32),
        'gap_v': np.zeros(0, dtype=np.int32),
        'gap_weights': np.zeros(0, dtype=np.float64),
        'groups': groups
    }
