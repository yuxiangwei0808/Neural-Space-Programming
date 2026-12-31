def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'])
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    tau = np.full(n, 60.0)
    leak = np.full(n, -65.0)
    theta = np.full(n, -35.0)
    beta = np.full(n, 0.8)
    gain = np.zeros(n)
    bias = np.zeros(n)
    sources = []
    destinations = []
    weights = []
    groups = [np.asarray(context[key], dtype=np.int32) for key in ('idx_motor_fwd', 'idx_motor_bwd', 'idx_motor_dorsal', 'idx_motor_ventral')]
    reserved = list(np.flatnonzero(context['input_mask']))
    for group in groups:
        reserved += list(group)
    used = sorted(set(int(j) for j in reserved))

    def cell(polarity, effective=-60.0, threshold=-35.0, slope=0.8, time=60.0):
        for preference in (polarity, 0):
            for j in range(n):
                if fixed[j] == preference and j not in used:
                    used.append(j)
                    signs[j] = polarity
                    leak[j] = max(-75.0, min(-35.0, effective))
                    bias[j] = effective - leak[j]
                    theta[j] = threshold
                    beta[j] = slope
                    tau[j] = time
                    return j
        return 0

    def wire(source, destination, weight):
        if source != destination and weight > 0.00000001:
            sources.append(int(source))
            destinations.append(int(destination))
            weights.append(float(min(50.0, weight)))

    def negative(source, time=20.0):
        result = cell(-1, time=time)
        wire(source, result, 2.0)
        return result

    def memory(setters):
        first = cell(1, time=100.0)
        second = cell(1, time=100.0)
        wire(first, second, 2.2)
        wire(second, first, 2.2)
        for source in setters:
            wire(source, first, 3.0)
            wire(source, second, 3.0)
        inverse = negative(first)
        return (first, second, inverse)

    def setmemory(source, state, weight=3.0):
        wire(source, state[0], weight)
        wire(source, state[1], weight)

    def resetmemory(source, state, weight=4.0):
        wire(source, state[0], weight)
        wire(source, state[1], weight)

    # Solve the two motor readout coordinates using their actual overlap.
    forwardgroup, backwardgroup, dorsalgroup, ventralgroup = groups
    locomotion = np.zeros(n)
    steering = np.zeros(n)
    locomotion[forwardgroup] += 1.0
    locomotion[backwardgroup] -= 1.0
    steering[dorsalgroup] += 1.0
    steering[ventralgroup] -= 1.0

    def difference(vector, left, right):
        return float(np.mean(vector[left]) - np.mean(vector[right]))

    aa = difference(locomotion, forwardgroup, backwardgroup)
    ab = difference(steering, forwardgroup, backwardgroup)
    ba = difference(locomotion, dorsalgroup, ventralgroup)
    bb = difference(steering, dorsalgroup, ventralgroup)
    determinant = aa * bb - ab * ba
    if abs(determinant) < 0.00000001:
        determinant = 0.00000001

    def targetrelease(speeddifference, headdifference):
        first = (speeddifference * bb - ab * headdifference) / determinant
        second = (aa * headdifference - ba * speeddifference) / determinant
        return np.clip(0.5 + first * locomotion + second * steering, 0.012, 0.988)

    baseline = targetrelease(0.70, 0.0)
    searching = targetrelease(0.66, 0.36)
    circling = targetrelease(0.44, 0.90)
    reversing = targetrelease(-0.90, 0.0)
    accelerating = targetrelease(0.98, 0.0)
    basespeed = difference(baseline, forwardgroup, backwardgroup)
    circlespeed = difference(circling, forwardgroup, backwardgroup)
    if circlespeed < 0.24 and basespeed > 0.24:
        fraction = (basespeed - 0.24) / (basespeed - circlespeed)
        circling = fraction * circling + (1.0 - fraction) * baseline
    searchspeed = difference(searching, forwardgroup, backwardgroup)
    searchhead = difference(searching, dorsalgroup, ventralgroup)
    searchomega = max(0.05, 3.24 * searchspeed * searchhead)
    completionlength = max(8, min(24, int(round(1.25 / (0.12 * searchomega)))))

    salt = list(context['idx_salt'])
    for j in salt:
        leak[j] = -60.0
        bias[j] = 0.0
        theta[j] = -52.0
        beta[j] = 0.18
        gain[j] = 60.0
        tau[j] = 120.0
    for key in ('idx_ant_touch', 'idx_post_touch', 'idx_cue', 'idx_cue_b'):
        for j in context[key]:
            leak[j] = -65.0
            bias[j] = 0.0
            theta[j] = -40.0
            beta[j] = 0.8
            gain[j] = 60.0
            tau[j] = 20.0

    high = memory([context['idx_cue'][0]])
    low = memory([context['idx_cue'][1]])
    swap = memory([context['idx_cue_b'][1]])
    burst = memory([])
    orbit = memory([])
    prime = memory([])
    search = memory([])

    anterior = cell(1, time=120.0)
    posterior = cell(1, time=120.0)
    for j in context['idx_ant_touch']:
        wire(j, anterior, 2.4 / len(context['idx_ant_touch']))
    for j in context['idx_post_touch']:
        wire(j, posterior, 2.4 / len(context['idx_post_touch']))
    anteriornegative = negative(anterior)
    posteriornegative = negative(posterior)

    lowstate = cell(1, time=20.0)
    wire(low[0], lowstate, 2.0)
    wire(burst[0], lowstate, 2.0)
    lownegative = negative(lowstate)
    notlow = cell(-1, effective=-20.0, time=20.0)
    wire(lownegative, notlow, 1.5)
    nothigh = cell(-1, effective=-20.0, time=20.0)
    wire(high[2], nothigh, 1.5)

    # A short edge pulse sets a temporary recurrent primer. A later edge
    # arriving during that primer switches the persistent behavioral state.
    edgedelay = cell(-1, time=250.0)
    wire(anterior, edgedelay, 1.1)
    edge = cell(1, time=20.0)
    wire(anterior, edge, 3.0)
    wire(edgedelay, edge, 4.0)
    setmemory(edge, prime)
    delayone = cell(1, time=250.0)
    delaytwo = cell(1, time=250.0)
    delaythree = cell(1, time=250.0)
    delayfour = cell(-1, time=250.0)
    wire(prime[0], delayone, 1.1)
    wire(delayone, delaytwo, 1.1)
    wire(delaytwo, delaythree, 1.1)
    wire(delaythree, delayfour, 1.1)
    resetmemory(delayfour, prime)
    repeatedge = cell(1, threshold=-24.0, time=30.0)
    wire(edge, repeatedge, 1.0)
    wire(delaytwo, repeatedge, 1.0)
    setmemory(repeatedge, burst)
    resetmemory(posteriornegative, burst)

    # Cue B controls routing, independently of the remembered salt target.
    reversekeep = cell(1, time=30.0)
    wire(anterior, reversekeep, 2.0)
    wire(swap[2], reversekeep, 4.0)
    reverseswap = cell(1, threshold=-24.0, time=30.0)
    wire(posterior, reverseswap, 1.0)
    wire(swap[0], reverseswap, 1.0)
    boostkeep = cell(1, time=30.0)
    wire(posterior, boostkeep, 2.0)
    wire(swap[2], boostkeep, 4.0)
    boostswap = cell(1, threshold=-24.0, time=30.0)
    wire(anterior, boostswap, 1.0)
    wire(swap[0], boostswap, 1.0)
    reverse = cell(1, time=30.0)
    boost = cell(1, time=30.0)
    wire(reversekeep, reverse, 2.0)
    wire(reverseswap, reverse, 2.0)
    wire(boostkeep, boost, 2.0)
    wire(boostswap, boost, 2.0)
    reversenegative = negative(reverse)
    boostnegative = negative(boost)

    # Matched excitatory and inhibitory copies allow subtraction of the
    # opponent salt channels. Shared rectified sensory fluctuations then
    # contribute much less than they do to a single-channel threshold.
    saltpositive = []
    saltnegative = []
    for j in salt:
        positivecopy = cell(1, threshold=-35.0, slope=0.10, time=120.0)
        negativecopy = cell(-1, threshold=-35.0, slope=0.10, time=120.0)
        wire(j, positivecopy, 1.0)
        wire(j, negativecopy, 1.0)
        saltpositive.append(positivecopy)
        saltnegative.append(negativecopy)

    adverse = []
    favorable = []
    for wanted, unwanted in ((0, 1), (1, 0)):
        badsignal = cell(1, effective=-23.0, time=100.0)
        wire(saltpositive[unwanted], badsignal, 4.0)
        wire(saltnegative[wanted], badsignal, 4.0 * 35.0 / 45.0)
        goodsignal = cell(1, effective=-47.0, time=100.0)
        wire(saltpositive[wanted], goodsignal, 4.0)
        wire(saltnegative[unwanted], goodsignal, 4.0 * 35.0 / 45.0)
        adverse.append(badsignal)
        favorable.append(goodsignal)

    badhigh = cell(1, time=60.0)
    wire(adverse[0], badhigh, 1.5)
    wire(lownegative, badhigh, 4.0)
    badlow = cell(1, threshold=-24.0, time=60.0)
    wire(adverse[1], badlow, 1.0)
    wire(lowstate, badlow, 1.0)
    setmemory(badhigh, search)
    setmemory(badlow, search)

    goodhigh = cell(1, time=40.0)
    wire(favorable[0], goodhigh, 1.5)
    wire(lownegative, goodhigh, 4.0)
    goodlow = cell(1, threshold=-24.0, time=40.0)
    wire(favorable[1], goodlow, 1.0)
    wire(lowstate, goodlow, 1.0)
    gooddrive = cell(1, time=30.0)
    wire(goodhigh, gooddrive, 2.0)
    wire(goodlow, gooddrive, 2.0)

    # A turn continues beyond the first favorable nose sweep. The chain
    # delays completion without relying on a long membrane time constant.
    previous = gooddrive
    for stage in range(completionlength):
        follower = cell(1, time=250.0)
        wire(previous, follower, 1.7)
        previous = follower
    goodnegative = negative(previous)
    resetmemory(goodnegative, search, 6.0)
    resetmemory(orbit[2], search, 6.0)
    resetmemory(reversenegative, search, 6.0)
    resetmemory(boostnegative, search, 6.0)

    # During favorable travel the opponent receptor reports concentration
    # without a derivative increment. Two confirmation cells reject brief
    # threshold crossings before committing to a small persistent orbit.
    targetinhibitors = []
    for side, current in ((1, 2.25), (0, 2.16), (1, 0.48)):
        detector = cell(-1, time=150.0)
        release = 1.0 / (1.0 + np.exp(-0.18 * (current - 8.0)))
        wire(salt[side], detector, (60.0 / 35.0 - 1.0) / release)
        targetinhibitors.append(detector)
    targethigh = cell(1, effective=-20.0, time=40.0)
    targetlow = cell(1, effective=-20.0, time=40.0)
    targetdefault = cell(1, effective=-20.0, time=40.0)
    wire(nothigh, targethigh, 2.0)
    wire(lownegative, targethigh, 2.0)
    wire(notlow, targetlow, 2.0)
    wire(high[2], targetdefault, 2.0)
    wire(lownegative, targetdefault, 2.0)
    for detector, target in zip(targetinhibitors, (targethigh, targetlow, targetdefault)):
        wire(detector, target, 0.75)
        wire(anteriornegative, target, 4.0)
        wire(posteriornegative, target, 4.0)
        confirmfirst = cell(1, time=250.0)
        confirmsecond = cell(1, time=250.0)
        wire(target, confirmfirst, 1.2)
        wire(confirmfirst, confirmsecond, 1.2)
        for confirmation in (confirmfirst, confirmsecond):
            wire(anteriornegative, confirmation, 4.0)
            wire(posteriornegative, confirmation, 4.0)
        setmemory(confirmsecond, orbit)
    resetmemory(anteriornegative, orbit)
    resetmemory(posteriornegative, orbit)

    startup = cell(-1, effective=-50.0, threshold=-42.0, time=250.0)
    leak[startup] = -35.0
    bias[startup] = -15.0
    resetmemory(startup, orbit, 8.0)

    searchmotion = cell(1, time=40.0)
    wire(search[0], searchmotion, 2.0)
    wire(orbit[2], searchmotion, 4.0)
    wire(reversenegative, searchmotion, 4.0)
    wire(boostnegative, searchmotion, 4.0)
    searchmotionnegative = negative(searchmotion)
    orbitmotion = cell(1, time=40.0)
    wire(orbit[0], orbitmotion, 2.0)
    wire(reversenegative, orbitmotion, 4.0)
    wire(boostnegative, orbitmotion, 4.0)
    orbitmotionnegative = negative(orbitmotion)

    motors = sorted(set(int(j) for group in groups for j in group))
    for j in motors:
        basevoltage = -40.0 + np.log(baseline[j] / (1.0 - baseline[j])) / 0.25
        leak[j] = max(-75.0, min(-35.0, float(basevoltage)))
        bias[j] = basevoltage - leak[j]
        theta[j] = -40.0
        beta[j] = 0.25
        tau[j] = 20.0
        gain[j] = 0.0
        for releases, positive, inhibitory in ((searching, searchmotion, searchmotionnegative), (circling, orbitmotion, orbitmotionnegative), (reversing, reverse, reversenegative), (accelerating, boost, boostnegative)):
            voltage = -40.0 + np.log(releases[j] / (1.0 - releases[j])) / 0.25
            if voltage > basevoltage:
                wire(positive, j, (voltage - basevoltage) / (-voltage))
            elif voltage < basevoltage:
                wire(inhibitory, j, (basevoltage - voltage) / (80.0 + voltage))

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
        'gap_weights': np.zeros(0, dtype=np.float64)
    }
