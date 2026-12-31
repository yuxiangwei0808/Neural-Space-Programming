def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = fixed.copy()
    signs[signs == 0] = 1
    tau = np.full(n, 20.0)
    leak = np.full(n, -65.0)
    theta = np.full(n, -45.0)
    beta = np.full(n, 0.8)
    gain = np.zeros(n)
    bias = np.zeros(n)
    positive = [int(i) for i in context['idx_interneurons'] if fixed[i] == 1]
    negative = [int(i) for i in context['idx_interneurons'] if fixed[i] == -1]
    flexible = [int(i) for i in context['idx_interneurons'] if fixed[i] == 0]
    cursors = [0, 0, 0]
    sources = []
    destinations = []
    weights = []
    gapu = []
    gapv = []
    gapw = []
    groups = []
    copies = {}

    def cell(sign=1, rest=-65.0, threshold=-45.0, time=20.0, slope=0.8, drive=0.0):
        if sign == 1 and cursors[0] < len(positive):
            result = positive[cursors[0]]
            cursors[0] += 1
        elif sign == -1 and cursors[1] < len(negative):
            result = negative[cursors[1]]
            cursors[1] += 1
        else:
            result = flexible[cursors[2]]
            cursors[2] += 1
        signs[result] = sign
        leak[result] = rest
        theta[result] = threshold
        tau[result] = time
        beta[result] = slope
        bias[result] = drive
        return result

    def wire(source, destination, weight):
        sources.append(int(source))
        destinations.append(int(destination))
        weights.append(float(weight))

    def gap(first, second, weight):
        gapu.append(int(first))
        gapv.append(int(second))
        gapw.append(float(weight))

    def relay(source, time=20.0, strength=0.8888888888888888):
        result = cell(time=time)
        wire(source, result, strength)
        return result

    def inhibitory(source):
        old = copies.get(int(source), -1)
        if old >= 0:
            return old
        result = cell(sign=-1)
        wire(source, result, 0.9)
        copies[int(source)] = result
        return result

    def complement(source):
        result = cell(rest=-35.0)
        wire(inhibitory(source), result, 3.0)
        return result

    def either(inputs):
        result = cell()
        for source in inputs:
            wire(source, result, 0.9)
        return result

    def gate(inputs, blockers):
        result = cell()
        strength = 0.8888888888888888
        if len(inputs) == 2:
            strength = 0.32
        elif len(inputs) >= 3:
            strength = 0.22
        for source in inputs:
            wire(source, result, strength)
        for source in blockers:
            wire(inhibitory(source), result, 3.0)
        return result

    def latch(trigger, reset=-1):
        first = cell()
        second = cell()
        wire(first, second, 1.0)
        wire(second, first, 1.0)
        wire(trigger, first, 1.2)
        wire(trigger, second, 1.2)
        if reset >= 0:
            stop = inhibitory(reset)
            wire(stop, first, 3.5)
            wire(stop, second, 3.5)
        return first

    def module(source, family, calibrated=False):
        members = []
        current = source
        for step in range(8):
            strength = 1.6
            if calibrated and step < 3:
                strength = 0.8888888888888888
            current = relay(current, strength=strength)
            members.append(int(current))
        groups.append({'family': family, 'cells': members})
        return current

    def inputport(index):
        index = int(index)
        leak[index] = -65.0
        theta[index] = -45.0
        beta[index] = 0.8
        tau[index] = 20.0
        gain[index] = 60.0
        if signs[index] == 1:
            return index
        result = cell(threshold=-50.0)
        gap(index, result, 2.0)
        return result

    saltpositive = []
    saltnegative = []
    for index in context['idx_salt']:
        index = int(index)
        leak[index] = -65.0
        theta[index] = -65.0 + 20.0 / 7.0
        beta[index] = 0.175
        tau[index] = 120.0
        gain[index] = 60.0
        excitation = cell(rest=-65.0, threshold=-65.0 + 20.0 / 7.0, time=120.0, slope=0.175)
        inhibition = cell(sign=-1, rest=-65.0, threshold=-65.0 + 20.0 / 7.0, time=120.0, slope=0.175)
        gap(index, excitation, 2.0)
        gap(index, inhibition, 2.0)
        gap(excitation, inhibition, 2.0)
        saltpositive.append(excitation)
        saltnegative.append(inhibition)

    highcue = inputport(context['idx_cue'][0])
    lowcue = inputport(context['idx_cue'][1])
    highmemory = latch(highcue)
    lowmemory = latch(lowcue)
    rememberedlow = module(lowmemory, 'F3')

    anteriorports = [inputport(i) for i in context['idx_ant_touch']]
    posteriorports = [inputport(i) for i in context['idx_post_touch']]
    anterior = either(anteriorports)
    posterior = either(posteriorports)
    reversal = module(anterior, 'F4')
    acceleration = module(posterior, 'F4')
    burstreset = module(posterior, 'F5')

    delayedtouch = cell(sign=-1, time=250.0)
    wire(anterior, delayedtouch, 0.9)
    onset = cell()
    wire(anterior, onset, 0.9)
    wire(delayedtouch, onset, 3.0)
    countone = latch(onset, burstreset)
    readyone = relay(relay(countone, time=250.0), time=250.0)
    secondpulse = gate([onset, readyone], [])
    counttwo = latch(secondpulse, burstreset)
    readytwo = relay(relay(counttwo, time=250.0), time=250.0)
    thirdpulse = gate([onset, readytwo], [])
    countthree = latch(thirdpulse, burstreset)
    burststate = module(countthree, 'F5')
    lowmode = either([rememberedlow, burststate])
    nothigh = complement(highmemory)
    notlow = complement(lowmode)

    def quietthreshold(sensor, current):
        release = 1.0 / (1.0 + np.exp(-0.05 * (current - 10.0)))
        result = cell(rest=-35.0, threshold=-50.0, time=200.0, drive=15.0)
        wire(saltnegative[sensor], result, 1.0 / release)
        return result

    highupper = module(quietthreshold(1, 12.0 * (1.0 - 0.80)), 'F2', True)
    highlower = quietthreshold(0, 12.0 * 0.79)
    for step in range(3):
        highlower = relay(highlower)
    lowupper = quietthreshold(1, 12.0 * (1.0 - 0.215))
    for step in range(3):
        lowupper = relay(lowupper)
    lowlower = module(quietthreshold(0, 12.0 * 0.19), 'F6', True)

    sethigh = gate([highmemory, highupper], [lowmode])
    resethigh = gate([highmemory, highlower], [lowmode])
    setlow = gate([lowmode, lowupper], [])
    resetlow = gate([lowmode, lowlower], [])
    outwardset = either([sethigh, setlow])
    outwardreset = either([resethigh, resetlow])
    outward = latch(outwardset, outwardreset)
    inward = complement(outward)

    def gradient(target, increasing):
        first = 1.0 / (1.0 + np.exp(-0.05 * (12.0 * target - 10.0)))
        second = 1.0 / (1.0 + np.exp(-0.05 * (12.0 * (1.0 - target) - 10.0)))
        difference = first - second
        if increasing:
            voltage = -45.0 - 90.0 * difference
            excitation = saltpositive[0]
            inhibition = saltnegative[1]
        else:
            voltage = -45.0 + 90.0 * difference
            excitation = saltpositive[1]
            inhibition = saltnegative[0]
        rest = max(-75.0, min(-35.0, voltage))
        result = cell(rest=rest, time=20.0, drive=voltage - rest)
        wire(excitation, result, 2.0)
        wire(inhibition, result, 18.0 / 7.0)
        return relay(result)

    defaultbad = gradient(0.72, False)
    highinbad = gradient(1.0, False)
    highoutbad = gradient(0.60, True)
    lowinbad = gradient(0.40, False)
    lowoutbad = gradient(0.0, True)
    defaultturn = gate([defaultbad], [highmemory, lowmode])
    highinturn = gate([highinbad], [nothigh, lowmode, outward])
    highoutturn = gate([highoutbad], [nothigh, lowmode, inward])
    lowinturn = gate([lowinbad], [notlow, outward])
    lowoutturn = gate([lowoutbad], [notlow, inward])
    approach = either([defaultturn, highinturn, highoutturn])
    approach = module(approach, 'F1', True)
    turning = either([approach, lowinturn, lowoutturn])
    turninhibition = inhibitory(turning)
    reverseinhibition = inhibitory(reversal)
    accelerateinhibition = inhibitory(acceleration)

    for index in context['idx_motor_fwd']:
        index = int(index)
        leak[index] = -50.0 + np.log(4.0) / 0.2
        theta[index] = -50.0
        beta[index] = 0.2
        tau[index] = 60.0
        bias[index] = 0.0
        wire(reverseinhibition, index, 3.0)
        wire(acceleration, index, 1.0)
    for index in context['idx_motor_bwd']:
        index = int(index)
        leak[index] = -50.0 + np.log(1.0 / 9.0) / 0.2
        theta[index] = -50.0
        beta[index] = 0.2
        tau[index] = 60.0
        bias[index] = 0.0
        wire(reversal, index, 2.0)
        wire(accelerateinhibition, index, 2.0)
    for index in context['idx_motor_dorsal']:
        index = int(index)
        leak[index] = -50.0 + np.log(0.52 / 0.48) / 0.2
        theta[index] = -50.0
        beta[index] = 0.2
        tau[index] = 60.0
        bias[index] = 0.0
        wire(turning, index, 0.4)
    for index in context['idx_motor_ventral']:
        index = int(index)
        leak[index] = -50.0
        theta[index] = -50.0
        beta[index] = 0.2
        tau[index] = 60.0
        bias[index] = 0.0
        wire(turninhibition, index, 0.5)

    gain[np.logical_not(np.asarray(context['input_mask'], dtype=np.bool_))] = 0.0
    parameters = {'tau_m': tau, 'e_leak': leak, 'theta': theta, 'beta': beta, 'input_gain': gain, 'bias': bias}
    return {'parameters': parameters, 'signs': signs, 'chem_sources': np.asarray(sources, dtype=np.int32), 'chem_destinations': np.asarray(destinations, dtype=np.int32), 'chem_weights': np.asarray(weights, dtype=np.float64), 'gap_u': np.asarray(gapu, dtype=np.int32), 'gap_v': np.asarray(gapv, dtype=np.int32), 'gap_weights': np.asarray(gapw, dtype=np.float64), 'groups': groups}
