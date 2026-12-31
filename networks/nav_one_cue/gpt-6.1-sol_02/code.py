def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    parameters = {
        'tau_m': np.full(n, 20.0, dtype=np.float64),
        'e_leak': np.full(n, -65.0, dtype=np.float64),
        'theta': np.full(n, -35.0, dtype=np.float64),
        'beta': np.full(n, 0.8, dtype=np.float64),
        'input_gain': np.zeros(n, dtype=np.float64),
        'bias': np.zeros(n, dtype=np.float64)
    }
    sources = []
    destinations = []
    weights = []
    positive = [int(i) for i in context['idx_interneurons'] if fixed[int(i)] == 1]
    negative = [int(i) for i in context['idx_interneurons'] if fixed[int(i)] == -1]
    flexible = [int(i) for i in context['idx_interneurons'] if fixed[int(i)] == 0]
    cursor = [0, 0, 0]
    mirrors = {}

    def put(i, t=20.0, e=-65.0, h=-35.0, b=0.8, g=0.0, d=0.0):
        i = int(i)
        parameters['tau_m'][i] = t
        parameters['e_leak'][i] = e
        parameters['theta'][i] = h
        parameters['beta'][i] = b
        parameters['input_gain'][i] = g
        parameters['bias'][i] = d
        return i

    def node(sign=1, t=20.0, e=-65.0, h=-35.0, b=0.8, d=0.0):
        if sign == 1 and cursor[0] < len(positive):
            i = positive[cursor[0]]
            cursor[0] += 1
        elif sign == -1 and cursor[1] < len(negative):
            i = negative[cursor[1]]
            cursor[1] += 1
        else:
            i = flexible[cursor[2]]
            cursor[2] += 1
        signs[i] = sign
        return put(i, t, e, h, b, 0.0, d)

    def wire(a, b, w):
        sources.append(int(a))
        destinations.append(int(b))
        weights.append(float(w))

    def neg(a):
        a = int(a)
        if signs[a] == -1:
            return a
        q = mirrors.get(a, -1)
        if q < 0:
            q = node(-1)
            wire(a, q, 3.0)
            mirrors[a] = q
        return q

    def both(a, b):
        q = node(1, h=-30.5)
        wire(a, q, 0.8)
        wire(b, q, 0.8)
        return q

    def either(a, b):
        q = node(1)
        wire(a, q, 3.0)
        wire(b, q, 3.0)
        return q

    def invert(a):
        q = node(1, e=-35.0, h=-50.0, d=15.0)
        wire(neg(a), q, 3.0)
        return q

    def veto(a, b):
        q = node(1)
        wire(a, q, 3.0)
        wire(neg(b), q, 10.0)
        return q

    def latch(setter, reset=-1):
        a = node(1, t=60.0)
        b = node(1, t=60.0)
        wire(a, b, 3.0)
        wire(b, a, 3.0)
        wire(setter, a, 3.0)
        wire(setter, b, 3.0)
        if reset >= 0:
            r = neg(reset)
            wire(r, a, 12.0)
            wire(r, b, 12.0)
        return a

    groups = []
    enables = []
    labels = ['F1', 'F2', 'F3', 'F4', 'F4', 'F5', 'F5', 'F6']
    for family in labels:
        cells = []
        for j in range(8):
            if j == 0:
                q = node(1, e=-35.0, h=-50.0, d=15.0)
            else:
                q = node(1)
                wire(cells[j - 1], q, 3.0)
            cells.append(q)
        groups.append({'family': family, 'cells': cells})
        enables.append(cells[7])

    salts = []
    transformed = []
    for i in context['idx_salt']:
        i = int(i)
        put(i, t=40.0, e=-65.0, h=-59.0, b=0.12, g=60.0)
        if fixed[i] == 0:
            signs[i] = -1
        if signs[i] == -1:
            salts.append(i)
            transformed.append(False)
        else:
            q = node(-1, b=0.12)
            wire(i, q, 12.0 / 7.0)
            salts.append(q)
            transformed.append(True)

    def level(j, x):
        if transformed[j]:
            v = -65.0 / (1.0 + (12.0 / 7.0) * x)
            return 1.0 / (1.0 + np.exp(-0.12 * (v + 35.0)))
        return x

    def inputcell(i):
        i = int(i)
        put(i, t=20.0, e=-65.0, h=-35.0, b=0.8, g=60.0)
        if fixed[i] == 0:
            signs[i] = 1
        if signs[i] == 1:
            return i
        a = node(-1, e=-35.0, h=-50.0, d=15.0)
        b = node(1, e=-35.0, h=-50.0, d=15.0)
        wire(i, a, 3.0)
        wire(a, b, 3.0)
        return b

    antcells = [inputcell(i) for i in context['idx_ant_touch']]
    postcells = [inputcell(i) for i in context['idx_post_touch']]
    cuecells = [inputcell(i) for i in context['idx_cue']]
    ant = node(1)
    post = node(1)
    for i in antcells:
        wire(i, ant, 3.0)
    for i in postcells:
        wire(i, post, 3.0)

    highmemory = latch(cuecells[0])
    lowmemory = latch(both(cuecells[1], enables[2]))
    cued = either(highmemory, lowmemory)

    primed = latch(ant)
    ready = veto(primed, ant)
    armed = latch(ready)
    bursttrigger = both(both(armed, ant), enables[5])
    burstreset = both(post, enables[6])
    burstmemory = latch(bursttrigger, burstreset)
    lowmode = either(lowmemory, burstmemory)

    def less(j, fraction):
        x = 1.0 / (1.0 + np.exp(-1.44 * (fraction - 0.5)))
        q = node(1, t=150.0, e=-35.0, h=-50.0, d=15.0)
        wire(salts[j], q, 1.0 / level(j, x))
        for k in range(3):
            r = node(1)
            wire(q, r, 12.0 / 7.0)
            q = r
        return q

    highabove = less(1, 0.192)
    highbelow = less(0, 0.792)
    lowabove = less(1, 0.792)
    lowbelow = less(0, 0.192)
    highside = latch(highabove, highbelow)
    lowside = latch(lowabove, lowbelow)

    highout = veto(both(both(highmemory, highside), enables[1]), lowmode)
    lowcorrection = both(invert(lowside), enables[7])
    lowout = veto(lowmode, lowcorrection)
    outward = either(highout, lowout)

    def rising(j):
        quiet = node(-1, t=60.0, e=-35.0, h=-50.0, d=15.0)
        wire(salts[j], quiet, 1.0 / level(j, 0.70))
        rise = node(1, e=-35.0, h=-50.0, d=15.0)
        wire(quiet, rise, 2.0)
        return rise

    risea = rising(0)
    riser = rising(1)
    inwardgood = veto(risea, outward)
    outwardgood = both(riser, outward)
    good = either(inwardgood, outwardgood)
    primary = neg(both(both(good, enables[0]), cued))
    fallback = neg(both(good, cued))

    standardfilters = []
    for j in range(2):
        reference = level(j, 0.85)
        slope = 1.0
        if transformed[j]:
            slope = 0.12 * reference * (1.0 - reference) * 65.0 * (12.0 / 7.0) / ((1.0 + (12.0 / 7.0) * 0.85) * (1.0 + (12.0 / 7.0) * 0.85))
        w = 0.17 / reference
        b = min(0.8, 0.04 / (w * slope))
        resting = (-20.0 - 80.0 * 0.17) / 1.17
        h = resting - np.log(0.45 / 0.55) / b
        polarity = -1 if j == 0 else 1
        q = node(polarity, t=250.0, e=-35.0, h=h, b=b, d=15.0)
        wire(salts[j], q, w)
        standardfilters.append(q)

    opponent = node(1, t=250.0, e=-35.0, h=-20.0, b=0.05, d=15.0)
    wire(standardfilters[0], opponent, 5.0)
    wire(standardfilters[1], opponent, 15.0)

    relayweight = 0.1
    relaycenter = 1.0 / (2.0 + relayweight)
    relaydenom = 1.0 + relayweight * relaycenter
    relayvoltage = -65.0 / relaydenom
    relaybeta = relaydenom * relaydenom / (65.0 * relayweight * relaycenter * (1.0 - relaycenter))
    relaytheta = relayvoltage - np.log(relaycenter / (1.0 - relaycenter)) / relaybeta
    feedweight = 0.005
    recurweight = relayweight - feedweight
    statebias = relayvoltage * (recurweight * relaycenter + feedweight * 0.5)
    slowfirst = node(1, t=250.0, e=relayvoltage, h=relaytheta, b=relaybeta, d=statebias)
    slowsecond = node(1, t=250.0, e=relayvoltage, h=relaytheta, b=relaybeta, d=statebias)
    wire(slowfirst, slowsecond, recurweight)
    wire(slowsecond, slowfirst, recurweight)
    wire(opponent, slowfirst, feedweight)
    wire(opponent, slowsecond, feedweight)
    slownegative = node(-1, t=20.0, e=relayvoltage, h=relaytheta, b=relaybeta, d=relayvoltage * relayweight * relaycenter)
    wire(slowfirst, slownegative, relayweight)

    comparisonenergy = -20.0 - 300.0 * (0.5 - relaycenter)
    comparison = node(1, t=80.0, e=-35.0, h=-20.0, b=0.8, d=comparisonenergy + 35.0)
    wire(opponent, comparison, 15.0)
    wire(slownegative, comparison, 5.0)
    standardrise = node(1, t=40.0)
    wire(comparison, standardrise, (6.0 / 7.0) / 0.515)
    standardsharp = node(1, t=40.0)
    wire(standardrise, standardsharp, 12.0 / 7.0)
    standardgood = veto(both(standardsharp, enables[0]), cued)
    standardinhibition = neg(standardgood)
    standarddrive = invert(cued)

    antresponse = both(ant, enables[3])
    postresponse = both(post, enables[4])
    antinhibition = neg(antresponse)

    ftheta = -20.0 - np.log(0.70 / 0.30) / 0.20
    vtheta = -65.0 - np.log(0.01 / 0.99) / 0.40
    for i in context['idx_motor_fwd']:
        i = put(i, t=30.0, e=-35.0, h=ftheta, b=0.20, d=13.6)
        wire(enables[3], i, 0.07)
        wire(antinhibition, i, 6.0)
        wire(postresponse, i, 3.0)
        wire(standarddrive, i, 0.40)
    for i in context['idx_motor_bwd']:
        i = put(i, t=30.0, e=-65.0, h=-35.0, b=0.20)
        wire(antresponse, i, 3.0)
    for i in context['idx_motor_dorsal']:
        i = put(i, t=30.0, e=-35.0, h=-45.0, b=0.40, d=15.0)
        wire(primary, i, 1.55)
        wire(fallback, i, 1.15)
        wire(standardinhibition, i, 1.70)
    for i in context['idx_motor_ventral']:
        put(i, t=30.0, e=-65.0, h=vtheta, b=0.40)

    parameters['input_gain'] = np.where(np.asarray(context['input_mask'], dtype=np.bool_), parameters['input_gain'], 0.0)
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
