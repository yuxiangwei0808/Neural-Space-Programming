def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    p = {
        'tau_m': np.full(n, 80.0),
        'e_leak': np.full(n, -65.0),
        'theta': np.full(n, -40.0),
        'beta': np.full(n, 0.8),
        'input_gain': np.zeros(n),
        'bias': np.zeros(n)
    }
    forward = set(int(j) for j in context['idx_motor_fwd'])
    backward = set(int(j) for j in context['idx_motor_bwd'])
    dorsal = set(int(j) for j in context['idx_motor_dorsal'])
    ventral = set(int(j) for j in context['idx_motor_ventral'])
    motors = forward | backward | dorsal | ventral
    inputs = set(int(j) for j in np.flatnonzero(context['input_mask']))
    used = [False] * n
    for j in motors | inputs:
        used[j] = True
    sources = []
    destinations = []
    weights = []
    gapu = []
    gapv = []
    gapw = []

    def neuron(sign=1, tau=80.0, leak=-65.0, threshold=-40.0, beta=0.8, bias=0.0):
        for preference in (True, False):
            for j in range(n):
                eligible = fixed[j] == sign if preference else fixed[j] == 0
                if not used[j] and eligible:
                    used[j] = True
                    signs[j] = sign
                    p['tau_m'][j] = tau
                    p['e_leak'][j] = leak
                    p['theta'][j] = threshold
                    p['beta'][j] = beta
                    p['bias'][j] = bias
                    return j
        return 0

    def edge(source, destination, weight):
        if source != destination and weight > 0.000000001:
            sources.append(int(source))
            destinations.append(int(destination))
            weights.append(float(min(50.0, weight)))

    def relay(source, sign=1, tau=30.0):
        destination = neuron(sign=sign, tau=tau)
        edge(source, destination, 1.2)
        return destination

    def latch(trigger):
        first = neuron(tau=70.0)
        second = neuron(tau=70.0)
        edge(first, second, 1.2)
        edge(second, first, 1.2)
        edge(trigger, first, 1.4)
        edge(trigger, second, 1.4)
        return (first, second)

    def clear(pair, inhibitor):
        for destination in pair:
            edge(inhibitor, destination, 3.0)

    def both(first, second, tau=30.0):
        destination = neuron(tau=tau, leak=-70.0, threshold=-40.0)
        edge(first, destination, 0.5)
        edge(second, destination, 0.5)
        return destination

    def opposite(source):
        inhibitor = relay(source, sign=-1, tau=25.0)
        destination = neuron(tau=35.0, leak=-35.0, threshold=-40.0, bias=15.0)
        edge(inhibitor, destination, 1.0)
        return destination

    tonic = neuron(tau=20.0, leak=-35.0, threshold=-60.0, bias=15.0)
    salt = [int(j) for j in context['idx_salt']]
    anterior = [int(j) for j in context['idx_ant_touch']]
    posterior = [int(j) for j in context['idx_post_touch']]
    cuea = [int(j) for j in context['idx_cue']]
    cueb = [int(j) for j in context['idx_cue_b']]
    for j in salt + anterior + posterior + cuea + cueb:
        if fixed[j] == 0:
            signs[j] = 1
        p['input_gain'][j] = 60.0
        p['tau_m'][j] = 20.0
        p['e_leak'][j] = -65.0
        p['theta'][j] = -40.0
        p['beta'][j] = 0.8
        p['bias'][j] = 0.0

    # Electrical copies preserve analog receptor activity with inhibitory outputs.
    copies = []
    for j in salt:
        p['tau_m'][j] = 250.0
        p['theta'][j] = -60.0
        p['beta'][j] = 0.3
        copy = neuron(sign=-1, tau=250.0, leak=-65.0,
                      threshold=-65.0 + 5.0 * 50.0 / 51.0,
                      beta=0.3 * 51.0 / 50.0)
        copies.append(copy)
        gapu.append(j)
        gapv.append(copy)
        gapw.append(50.0)

    highmemory = latch(cuea[0])
    lowmemory = latch(cuea[1])
    swapmemory = latch(cueb[1])
    highreset = relay(cuea[0], sign=-1)
    lowreset = relay(cuea[1], sign=-1)
    keepreset = relay(cueb[0], sign=-1)
    clear(lowmemory, highreset)
    clear(highmemory, lowreset)
    clear(swapmemory, keepreset)
    swapinhibitor = relay(swapmemory[0], sign=-1)

    ant = neuron(tau=20.0)
    post = neuron(tau=20.0)
    for j in anterior:
        edge(j, ant, 1.2)
    for j in posterior:
        edge(j, post, 1.2)

    # Remembered SWAP gates the complementary touch pathways.
    antreverse = neuron(tau=20.0)
    postaccelerate = neuron(tau=20.0)
    edge(ant, antreverse, 1.2)
    edge(post, postaccelerate, 1.2)
    edge(swapinhibitor, antreverse, 3.0)
    edge(swapinhibitor, postaccelerate, 3.0)
    antaccelerate = both(ant, swapmemory[0], tau=20.0)
    postreverse = both(post, swapmemory[0], tau=20.0)
    reverse = neuron(tau=50.0)
    accelerate = neuron(tau=40.0)
    edge(antreverse, reverse, 1.2)
    edge(postreverse, reverse, 1.2)
    edge(postaccelerate, accelerate, 1.2)
    edge(antaccelerate, accelerate, 1.2)
    reverseinhibitor = relay(reverse, sign=-1, tau=20.0)
    accelerateinhibitor = relay(accelerate, sign=-1, tau=20.0)

    # Temporal coincidence distinguishes repeated taps from an isolated touch.
    delayed = ant
    for stage in range(6):
        destination = neuron(tau=250.0, leak=-60.0, threshold=-50.0)
        edge(delayed, destination, 0.45)
        delayed = destination
    coincidence = both(ant, delayed, tau=20.0)
    burstmemory = latch(coincidence)
    postreset = relay(post, sign=-1, tau=20.0)
    clear(burstmemory, postreset)

    lowtarget = neuron(tau=40.0)
    edge(lowmemory[0], lowtarget, 1.2)
    edge(burstmemory[0], lowtarget, 1.2)
    lowtargetinhibitor = relay(lowtarget, sign=-1)
    hightarget = neuron(tau=40.0)
    edge(highmemory[0], hightarget, 1.2)
    edge(lowtargetinhibitor, hightarget, 3.0)
    hightargetinhibitor = relay(hightarget, sign=-1)

    # The uncued steering reference is disabled by either remembered target.
    defaulttarget = neuron(tau=40.0, leak=-35.0, threshold=-40.0, bias=15.0)
    edge(hightargetinhibitor, defaulttarget, 1.0)
    edge(lowtargetinhibitor, defaulttarget, 1.0)
    defaulttargetinhibitor = relay(defaulttarget, sign=-1)

    # Closed-form receptor equilibria, without simulation or parameter search.
    effectivegain = 60.0 * 51.0 / 101.0
    def sensoryrelease(drive):
        return 1.0 / (1.0 + np.exp(-0.3 * (effectivegain * drive - 5.0)))

    defaultx = sensoryrelease(0.20 * 0.98)
    defaulty = sensoryrelease(0.20 * 0.02)
    highx = sensoryrelease(0.20 * 0.80)
    highy = sensoryrelease(0.20 * 0.20)
    lowx = sensoryrelease(0.20 * 0.20)
    lowy = sensoryrelease(0.20 * 0.80)
    xweight = 50.0 / (40.0 * defaultx)
    yweight = 50.0 / (40.0 * defaulty)
    xabove = neuron(sign=-1, tau=100.0, leak=-75.0, threshold=-40.0, bias=-15.0)
    yabove = neuron(sign=-1, tau=100.0, leak=-75.0, threshold=-40.0, bias=-15.0)
    edge(salt[0], xabove, xweight)
    edge(salt[1], yabove, yweight)
    edge(hightarget, xabove, xweight * (defaultx - highx))
    edge(lowtarget, xabove, xweight * (defaultx - lowx))
    edge(hightargetinhibitor, yabove, yweight * (highy - defaulty))
    edge(lowtargetinhibitor, yabove, yweight * (lowy - defaulty))
    belowtarget = neuron(tau=80.0, leak=-35.0, threshold=-40.0, bias=15.0)
    abovetarget = neuron(sign=-1, tau=80.0, leak=-35.0, threshold=-40.0, bias=15.0)
    edge(xabove, belowtarget, 1.0)
    edge(yabove, abovetarget, 1.0)

    # Persistent side memory combines the unperturbed receptor baselines.
    uphillmemory = latch(belowtarget)
    clear(uphillmemory, abovetarget)
    downhill = opposite(uphillmemory[0])

    positive = neuron(tau=80.0, leak=-40.0, threshold=-40.0)
    negative = neuron(tau=80.0, leak=-40.0, threshold=-40.0)
    gradientweight = 5.0
    edge(salt[0], positive, gradientweight)
    edge(copies[1], positive, gradientweight)
    edge(salt[1], negative, gradientweight)
    edge(copies[0], negative, gradientweight)
    highoffset = gradientweight * (highx - highy)
    lowoffset = gradientweight * (lowy - lowx)
    edge(hightargetinhibitor, positive, highoffset)
    edge(hightarget, negative, highoffset)
    edge(lowtarget, positive, lowoffset)
    edge(lowtargetinhibitor, negative, lowoffset)

    # Rectification of filtered concentration noise adds a common receptor drive.
    # Account for its mean when setting the uncued differential reference.
    noisebaseline = 8.0 * 0.015 / (0.2 * np.sqrt(2.0 * np.pi))
    defaultgradientx = sensoryrelease(0.20 * 0.98 + noisebaseline)
    defaultgradienty = sensoryrelease(0.20 * 0.02 + noisebaseline)
    defaultoffset = gradientweight * (defaultgradientx - defaultgradienty)
    edge(defaulttargetinhibitor, positive, defaultoffset)
    edge(defaulttarget, negative, defaultoffset)

    baduphill = both(uphillmemory[0], negative, tau=30.0)
    baddownhill = both(downhill, positive, tau=30.0)
    turn = neuron(tau=40.0)
    edge(baduphill, turn, 1.2)
    edge(baddownhill, turn, 1.2)
    turninhibitor = relay(turn, sign=-1, tau=25.0)

    # Solve output conductances directly for the desired graded motor releases.
    steerbackward = not (any(j not in backward for j in dorsal) and
                         any(j not in backward for j in ventral))
    for j in sorted(motors):
        p['tau_m'][j] = 60.0
        p['e_leak'][j] = -65.0
        p['theta'][j] = -40.0
        p['beta'][j] = 0.35
        p['bias'][j] = 0.0
        p['input_gain'][j] = 0.0
        if j in forward and j not in backward:
            base = 0.74
        elif j in backward and j not in forward:
            base = 0.02
        else:
            base = 0.50
        side = 0
        if j in dorsal and j not in ventral:
            side = 1
        elif j in ventral and j not in dorsal:
            side = -1
        base = min(0.998, max(0.002, base + 0.002 * side))
        turning = base
        if side != 0:
            if j in forward and j not in backward:
                turning = 0.995 if side > 0 else 0.04
            elif j in backward and j not in forward:
                if steerbackward:
                    turning = 0.35 if side > 0 else 0.002
            else:
                turning = 0.985 if side > 0 else 0.015
        basevoltage = -40.0 + np.log(base / (1.0 - base)) / 0.35
        turnvoltage = -40.0 + np.log(turning / (1.0 - turning)) / 0.35
        restingconductance = (-65.0 - basevoltage) / basevoltage
        edge(tonic, j, restingconductance)
        total = 1.0 + restingconductance
        if turnvoltage > basevoltage:
            conductance = total * (turnvoltage - basevoltage) / (-turnvoltage)
            edge(turn, j, conductance)
        elif turnvoltage < basevoltage:
            conductance = total * (basevoltage - turnvoltage) / (80.0 + turnvoltage)
            edge(turninhibitor, j, conductance)
        if j in forward and j not in backward:
            edge(reverseinhibitor, j, 4.0)
            edge(accelerate, j, 2.0)
        elif j in backward and j not in forward:
            edge(reverse, j, 3.0)
            edge(accelerateinhibitor, j, 2.0)

    p['input_gain'] = np.where(np.asarray(context['input_mask'], dtype=np.bool_),
                               p['input_gain'], 0.0)
    return {
        'parameters': p,
        'signs': signs,
        'chem_sources': np.asarray(sources, dtype=np.int32),
        'chem_destinations': np.asarray(destinations, dtype=np.int32),
        'chem_weights': np.asarray(weights, dtype=np.float64),
        'gap_u': np.asarray(gapu, dtype=np.int32),
        'gap_v': np.asarray(gapv, dtype=np.int32),
        'gap_weights': np.asarray(gapw, dtype=np.float64)
    }
