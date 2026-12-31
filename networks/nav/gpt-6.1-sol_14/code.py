def build(context):
    n = 302
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(np.isin(fixed, [-1, 1]), fixed, 1).astype(np.int8)
    tau = np.full(n, 100.0)
    leak = np.full(n, -65.0)
    theta = np.full(n, -40.0)
    beta = np.full(n, 0.2)
    gain = np.zeros(n)
    bias = np.zeros(n)
    sources = []
    destinations = []
    weights = []
    gapu = []
    gapv = []
    gapw = []
    reservedlist = [int(j) for j in np.flatnonzero(context['input_mask'])]
    motorlabels = ['idx_motor_fwd', 'idx_motor_bwd', 'idx_motor_dorsal', 'idx_motor_ventral']
    for label in motorlabels:
        for j in context[label]:
            reservedlist.append(int(j))
    reserved = set(reservedlist)
    free = [j for j in range(n) if j not in reserved and fixed[j] != 1 and fixed[j] != -1]
    positive = [j for j in range(n) if j not in reserved and fixed[j] == 1] + free
    negative = [j for j in range(n) if j not in reserved and fixed[j] == -1] + free
    pools = {1: positive, -1: negative}
    used = []

    def configure(j, rest, threshold, slope, duration):
        leak[j] = float(np.clip(rest, -75.0, -35.0))
        bias[j] = float(rest - leak[j])
        theta[j] = float(threshold)
        beta[j] = float(slope)
        tau[j] = float(duration)

    def unit(kind, rest=-60.0, threshold=-40.0, slope=0.8, duration=25.0):
        for j in pools[kind]:
            if j not in used:
                used.append(j)
                signs[j] = kind
                configure(j, rest, threshold, slope, duration)
                return j

    def link(a, b, strength):
        if a != b and strength > 0.0:
            sources.append(int(a))
            destinations.append(int(b))
            weights.append(float(min(50.0, strength)))

    def electrical(a, b, strength):
        if a != b:
            gapu.append(int(a))
            gapv.append(int(b))
            gapw.append(float(strength))

    def either(inputs, kind=1):
        j = unit(kind)
        for a in inputs:
            link(a, j, 1.0)
        return j

    def both(a, b):
        j = unit(1, -55.0, -25.0, 0.8, 25.0)
        link(a, j, 0.8)
        link(b, j, 0.8)
        return j

    def veto(a, negativeinput):
        j = unit(1)
        link(a, j, 1.0)
        link(negativeinput, j, 2.0)
        return j

    def latch(setter, resetter=None, duration=35.0):
        a = unit(1, -65.0, -45.0, 0.8, duration)
        b = unit(1, -65.0, -45.0, 0.8, duration)
        link(a, b, 1.1)
        link(b, a, 1.1)
        link(setter, a, 1.0)
        link(setter, b, 1.0)
        if resetter is not None:
            link(resetter, a, 3.0)
            link(resetter, b, 3.0)
        return a

    def pulse(j):
        j = int(j)
        if fixed[j] != 1 and fixed[j] != -1:
            signs[j] = 1
        configure(j, -60.0, -35.0, 0.8, 40.0)
        gain[j] = 60.0
        if signs[j] == 1:
            return j
        configure(j, -60.0, -48.0, 0.8, 100.0)
        duplicate = unit(1, -60.0, -48.0, 0.8, 100.0)
        electrical(j, duplicate, 20.0)
        return duplicate

    saltpositive = []
    saltnegative = []
    for position, value in enumerate(context['idx_salt']):
        j = int(value)
        desired = -1 if position == 0 else 1
        if fixed[j] != 1 and fixed[j] != -1:
            signs[j] = desired
        ratio = 21.0 / 41.0
        configure(j, -60.0, -60.0 + 6.0 * ratio, 0.1 / ratio, 150.0)
        gain[j] = 60.0
        ratio = 20.0 / 41.0
        duplicate = unit(-int(signs[j]), -60.0, -60.0 + 6.0 * ratio, 0.1 / ratio, 150.0)
        electrical(j, duplicate, 20.0)
        if signs[j] == 1:
            saltpositive.append(j)
            saltnegative.append(duplicate)
        else:
            saltpositive.append(duplicate)
            saltnegative.append(j)

    anteriorinputs = [pulse(j) for j in context['idx_ant_touch']]
    posteriorinputs = [pulse(j) for j in context['idx_post_touch']]
    cueinputs = [pulse(j) for j in context['idx_cue']]
    secondinputs = [pulse(j) for j in context['idx_cue_b']]
    anterior = either(anteriorinputs)
    anteriornegative = either(anteriorinputs, -1)
    posterior = either(posteriorinputs)
    posteriornegative = either(posteriorinputs, -1)
    tonic = unit(1, -20.0, -50.0, 0.8, 25.0)

    seeninput = either(cueinputs)
    seen = latch(seeninput)
    lowmemory = latch(cueinputs[1])
    swapmemory = latch(secondinputs[1])
    seennegative = either([seen], -1)
    swapnegative = either([swapmemory], -1)

    masterone = latch(anterior, posteriornegative)
    firstoff = veto(masterone, anteriornegative)
    slaveone = latch(firstoff, posteriornegative, 60.0)
    secondon = both(anterior, slaveone)
    mastertwo = latch(secondon, posteriornegative)
    secondoff = veto(mastertwo, anteriornegative)
    slavetwo = latch(secondoff, posteriornegative, 60.0)
    thirdon = both(anterior, slavetwo)
    burst = latch(thirdon, posteriornegative)
    lowpositive = either([lowmemory, burst])
    lownegative = either([lowmemory, burst], -1)

    keepanterior = veto(anterior, swapnegative)
    keepposterior = veto(posterior, swapnegative)
    swapanterior = both(anterior, swapmemory)
    swapposterior = both(posterior, swapmemory)
    reversepositive = either([keepanterior, swapposterior])
    reversenegative = either([keepanterior, swapposterior], -1)
    acceleratepositive = either([keepposterior, swapanterior])
    acceleratenegative = either([keepposterior, swapanterior], -1)

    def release(c):
        return float(1.0 / (1.0 + np.exp(-1.2 * (c - 0.5))))

    lowerdefault = release(0.985)
    lowerhigh = release(0.79)
    lowerlow = release(0.19)
    upperdefault = release(1.0 - 1.005)
    upperhigh = release(1.0 - 0.81)
    upperlow = release(1.0 - 0.21)

    below = unit(1, -40.0, -45.0, 0.8, 45.0)
    link(tonic, below, (140.0 * lowerdefault - 5.0) / 45.0)
    link(saltnegative[0], below, 4.0)
    link(seennegative, below, 4.0 * (lowerdefault - lowerhigh))
    link(lownegative, below, 4.0 * (lowerhigh - lowerlow))
    above = unit(1, -40.0, -45.0, 0.8, 45.0)
    link(tonic, above, (140.0 * upperdefault - 5.0) / 45.0)
    link(saltnegative[1], above, 4.0)
    link(seen, above, 140.0 * (upperhigh - upperdefault) / 45.0)
    link(lowpositive, above, 140.0 * (upperlow - upperhigh) / 45.0)
    belownegative = either([below], -1)
    abovepositive = either([above])
    seeklow = latch(abovepositive, belownegative, 40.0)
    seeklownegative = either([seeklow], -1)
    seekhighnegative = unit(-1, -20.0, -45.0, 0.8, 25.0)
    link(seeklownegative, seekhighnegative, 2.0)

    commandrelease = 0.075
    commandvoltage = -45.0 + float(np.log(commandrelease / (1.0 - commandrelease))) / 0.8
    defaultrelease = release(1.0)
    highrelease = release(0.8)
    lowrelease = release(0.2)
    attractrest = 1.8 * commandvoltage + 64.0 * defaultrelease
    repelrest = 1.8 * commandvoltage + 64.0 * (1.0 - defaultrelease)
    attractseen = 64.0 * (defaultrelease - highrelease) / (80.0 + commandvoltage)
    attractlow = 64.0 * (highrelease - lowrelease) / (80.0 + commandvoltage)
    repelseen = 64.0 * (defaultrelease - highrelease) / (-commandvoltage)
    repellow = 64.0 * (highrelease - lowrelease) / (-commandvoltage)
    turnpositive = []
    turnnegative = []
    for kind in [1, -1]:
        attract = unit(kind, attractrest, -45.0, 0.8, 70.0)
        link(saltpositive[1], attract, 0.8)
        link(saltnegative[0], attract, 0.8)
        link(seennegative, attract, attractseen)
        link(lownegative, attract, attractlow)
        link(seeklownegative, attract, 4.0)
        repel = unit(kind, repelrest, -45.0, 0.8, 70.0)
        link(saltpositive[0], repel, 0.8)
        link(saltnegative[1], repel, 0.8)
        link(seen, repel, repelseen)
        link(lowpositive, repel, repellow)
        link(seekhighnegative, repel, 4.0)
        if kind == 1:
            turnpositive.append(attract)
            turnpositive.append(repel)
        else:
            turnnegative.append(attract)
            turnnegative.append(repel)

    forward = set(int(j) for j in context['idx_motor_fwd'])
    backward = set(int(j) for j in context['idx_motor_bwd'])
    dorsal = set(int(j) for j in context['idx_motor_dorsal'])
    ventral = set(int(j) for j in context['idx_motor_ventral'])
    motors = sorted(set([int(j) for label in motorlabels for j in context[label]]))
    for j in motors:
        direction = int(j in forward) - int(j in backward)
        basal = 0.5
        if direction > 0:
            basal = 0.72
        if direction < 0:
            basal = 0.06
        rest = -40.0 + float(np.log(basal / (1.0 - basal))) / 0.2
        configure(j, rest, -40.0, 0.2, 70.0)
        if direction > 0:
            link(acceleratepositive, j, 1.2)
            link(reversenegative, j, 3.0)
        if direction < 0:
            link(acceleratenegative, j, 1.2)
            link(reversepositive, j, 1.5)
        bend = int(j in dorsal) - int(j in ventral)
        sensitivity = 0.2 * basal * (1.0 - basal)
        if bend > 0:
            strength = min(0.28, 0.55 / (sensitivity * (-rest)))
            for a in turnpositive:
                link(a, j, strength)
        if bend < 0:
            strength = min(0.28, 0.55 / (sensitivity * (80.0 + rest)))
            for a in turnnegative:
                link(a, j, strength)

    gain = np.where(np.asarray(context['input_mask'], dtype=np.bool_), gain, 0.0)
    parameters = {'tau_m': tau, 'e_leak': leak, 'theta': theta, 'beta': beta, 'input_gain': gain, 'bias': bias}
    return {'parameters': parameters, 'signs': signs, 'chem_sources': np.asarray(sources, dtype=np.int32), 'chem_destinations': np.asarray(destinations, dtype=np.int32), 'chem_weights': np.asarray(weights, dtype=np.float64), 'gap_u': np.asarray(gapu, dtype=np.int32), 'gap_v': np.asarray(gapv, dtype=np.int32), 'gap_weights': np.asarray(gapw, dtype=np.float64)}
