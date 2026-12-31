def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'])
    interneurons = [int(c) for c in context['idx_interneurons']]
    positive = [c for c in interneurons if fixed[c] == 1] + [c for c in interneurons if fixed[c] == 0]
    negative = [c for c in interneurons if fixed[c] == -1] + [c for c in interneurons if fixed[c] == 0]
    taken = np.zeros(n, dtype=np.bool_)
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    tau = np.full(n, 40.0)
    leak = np.full(n, -70.0)
    threshold = np.full(n, -40.0)
    slope = np.full(n, 0.8)
    gain = np.zeros(n)
    bias = np.zeros(n)
    populations = []
    sources = []
    destinations = []
    weights = []
    gapU = []
    gapV = []
    gapWeights = []

    def population(count, polarity):
        cells = []
        candidates = positive if polarity == 1 else negative
        for cell in candidates:
            if len(cells) < count and not taken[cell]:
                cells.append(cell)
                taken[cell] = True
                signs[cell] = polarity
        populations.append(cells)
        return cells

    def wire(source, destination, strength):
        weight = float(strength) / len(source)
        for a in source:
            for b in destination:
                if a != b:
                    sources.append(int(a))
                    destinations.append(int(b))
                    weights.append(weight)

    firstL = population(12, 1)
    firstR = population(12, 1)
    firstLi = population(5, -1)
    firstRi = population(5, -1)
    oppositeR = population(12, 1)
    oppositeL = population(12, 1)
    different = population(12, 1)
    differentI = population(6, -1)
    rising = population(12, 1)
    falling = population(12, 1)
    favourable = population(12, -1)
    anteriorL = population(12, 1)
    anteriorR = population(12, 1)
    posteriorL = population(12, 1)
    posteriorR = population(12, 1)
    pinch = population(12, 1)
    release = population(12, -1)
    arrest = population(12, 1)
    arrestI = population(12, -1)
    reverse = population(12, 1)
    reverseI = population(12, -1)
    accelerate = population(12, 1)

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
        tau[cell] = 20.0
        leak[cell] = -65.0
        threshold[cell] = -40.0
        slope[cell] = 0.8
        gain[cell] = 60.0
    for cell in saltL + saltR:
        tau[cell] = 60.0
        leak[cell] = -60.0
        threshold[cell] = -47.0
        slope[cell] = 0.5
        gain[cell] = 60.0

    for cells in [firstL, firstR, different, arrest]:
        for cell in cells:
            tau[cell] = 60.0
            leak[cell] = -65.0
            threshold[cell] = -45.0
            slope[cell] = 0.8
        wire(cells, cells, 1.3 * len(cells) / (len(cells) - 1))

    wire(cueL, firstL, 1.5)
    wire(cueR, firstR, 1.5)
    wire(firstL, firstLi, 1.5)
    wire(firstR, firstRi, 1.5)
    wire(firstLi, firstR, 5.0)
    wire(firstRi, firstL, 5.0)

    wire(firstL, oppositeR, 0.55)
    wire(cueR, oppositeR, 0.55)
    wire(firstR, oppositeL, 0.55)
    wire(cueL, oppositeL, 0.55)
    wire(oppositeR, different, 1.5)
    wire(oppositeL, different, 1.5)
    wire(different, differentI, 1.5)

    wire(saltL, rising, 1.6)
    wire(differentI, rising, 5.0)
    wire(saltR, falling, 0.55)
    wire(different, falling, 0.55)
    wire(rising, favourable, 1.5)
    wire(falling, favourable, 1.5)
    for cell in favourable:
        tau[cell] = 80.0

    wire(anterior, anteriorL, 0.55)
    wire(firstL, anteriorL, 0.55)
    wire(anterior, anteriorR, 0.55)
    wire(firstR, anteriorR, 0.55)
    wire(posterior, posteriorL, 0.55)
    wire(firstL, posteriorL, 0.55)
    wire(posterior, posteriorR, 0.55)
    wire(firstR, posteriorR, 0.55)

    wire(anteriorL, reverse, 1.5)
    wire(posteriorR, reverse, 1.5)
    wire(reverse, reverseI, 1.5)
    wire(anteriorR, accelerate, 1.5)
    wire(posteriorL, accelerate, 1.5)

    wire(anterior, pinch, 0.55)
    wire(posterior, pinch, 0.55)
    wire(pinch, arrest, 1.5)
    wire(cueL, release, 0.55)
    wire(cueR, release, 0.55)
    wire(release, arrest, 5.0)
    wire(arrest, arrestI, 1.5)
    for cells in [pinch, release, arrestI, reverse, reverseI, accelerate]:
        for cell in cells:
            tau[cell] = 30.0

    for cell in forward:
        tau[cell] = 60.0
        leak[cell] = -45.0
        threshold[cell] = -46.0
        slope[cell] = 0.4
    for cell in backward:
        tau[cell] = 50.0
        leak[cell] = -65.0
        threshold[cell] = -45.0
        slope[cell] = 0.4
    for cell in dorsal:
        tau[cell] = 60.0
        leak[cell] = -35.0
        threshold[cell] = -45.0
        slope[cell] = 0.4
    for cell in ventral:
        tau[cell] = 60.0
        leak[cell] = -65.0
        threshold[cell] = -45.0
        slope[cell] = 0.4

    wire(favourable, dorsal, 4.0)
    wire(reverse, backward, 2.0)
    wire(reverseI, forward, 4.0)
    wire(accelerate, forward, 1.2)
    wire(arrestI, forward, 4.0)
    wire(arrestI, backward, 4.0)

    for cells in populations:
        for a in range(len(cells)):
            for b in range(a + 1, len(cells)):
                gapU.append(cells[a])
                gapV.append(cells[b])
                gapWeights.append(0.12)

    groups = [
        {'family': 'B1', 'cells': oppositeR + oppositeL + different + differentI},
        {'family': 'B1', 'cells': rising + falling + favourable},
        {'family': 'B2', 'cells': anteriorL + anteriorR},
        {'family': 'B2', 'cells': posteriorL + posteriorR},
        {'family': 'B3', 'cells': pinch + release},
        {'family': 'B3', 'cells': arrest + arrestI},
        {'family': 'B4', 'cells': reverse + reverseI},
        {'family': 'B4', 'cells': accelerate}
    ]
    return {
        'parameters': {
            'tau_m': tau,
            'e_leak': leak,
            'theta': threshold,
            'beta': slope,
            'input_gain': gain,
            'bias': bias
        },
        'signs': signs,
        'chem_sources': np.array(sources, dtype=np.int32),
        'chem_destinations': np.array(destinations, dtype=np.int32),
        'chem_weights': np.array(weights, dtype=np.float64),
        'gap_u': np.array(gapU, dtype=np.int32),
        'gap_v': np.array(gapV, dtype=np.int32),
        'gap_weights': np.array(gapWeights, dtype=np.float64),
        'groups': groups
    }
