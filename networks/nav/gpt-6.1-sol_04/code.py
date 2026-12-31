def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = fixed.copy()
    for i in range(n):
        if signs[i] == 0:
            signs[i] = 1
    parameters = {
        'tau_m': np.full(n, 100.0),
        'e_leak': np.full(n, -65.0),
        'theta': np.full(n, -40.0),
        'beta': np.full(n, 0.2),
        'input_gain': np.zeros(n),
        'bias': np.zeros(n)
    }
    forward = [int(i) for i in context['idx_motor_fwd']]
    backward = [int(i) for i in context['idx_motor_bwd']]
    dorsal = [int(i) for i in context['idx_motor_dorsal']]
    ventral = [int(i) for i in context['idx_motor_ventral']]
    forwardSet = set(forward)
    backwardSet = set(backward)
    motors = set(forward + backward + dorsal + ventral)
    occupied = np.asarray(context['input_mask'], dtype=np.bool_).copy()
    for i in motors:
        occupied[i] = True
    sources = []
    destinations = []
    weights = []

    def pick(polarity):
        for i in range(n):
            if not occupied[i] and int(fixed[i]) == polarity:
                occupied[i] = True
                signs[i] = polarity
                return i
        for i in range(n):
            if not occupied[i] and int(fixed[i]) == 0:
                occupied[i] = True
                signs[i] = polarity
                return i
        return -1

    def neuron(polarity, rest, threshold, slope, tau, biasval):
        i = pick(polarity)
        parameters['e_leak'][i] = rest
        parameters['theta'][i] = threshold
        parameters['beta'][i] = slope
        parameters['tau_m'][i] = tau
        parameters['bias'][i] = biasval
        return i

    def node(ne=1, ni=1, rest=-65.0, threshold=-40.0, slope=0.8, tau=20.0, biasval=0.0):
        positive = []
        negative = []
        for j in range(ne):
            positive.append(neuron(1, rest, threshold, slope, tau, biasval))
        for j in range(ni):
            negative.append(neuron(-1, rest, threshold, slope, tau, biasval))
        return {'p': positive, 'm': negative}

    def cells(signal):
        return signal['p'] + signal['m']

    def edge(source, destination, weight):
        if source != destination and weight > 0.0:
            sources.append(int(source))
            destinations.append(int(destination))
            weights.append(float(weight))

    def link(signal, targets, gain, polarity=1):
        presynaptic = signal['p'] if polarity == 1 else signal['m']
        for destination in targets:
            eligible = [i for i in presynaptic if i != destination]
            if len(eligible) > 0:
                weight = gain / len(eligible)
                for source in eligible:
                    edge(source, destination, weight)

    tonic = node(rest=-35.0, threshold=-65.0, slope=0.8, tau=20.0, biasval=15.0)

    def basal(targets, voltage, scale):
        extra = scale - 1.0
        link(tonic, targets, extra * (80.0 + voltage) / 80.0, 1)
        link(tonic, targets, extra * (-voltage) / 80.0, -1)

    def logic(excitatory, inhibitory):
        result = node()
        targets = cells(result)
        basal(targets, -65.0, 2.0)
        for signal, gain in excitatory:
            link(signal, targets, 2.0 * gain, 1)
        for signal, gain in inhibitory:
            link(signal, targets, 2.0 * gain, -1)
        return result

    def memory():
        result = node(ne=2, ni=1)
        targets = cells(result)
        basal(targets, -65.0, 2.0)
        link(result, targets, 2.4, 1)
        return result

    def digitalSource(index):
        if signs[index] == 1:
            return {'p': [index], 'm': []}
        inverse = node(rest=-35.0, biasval=15.0)
        basal(cells(inverse), -20.0, 2.0)
        for destination in cells(inverse):
            edge(index, destination, 4.0)
        result = node(rest=-35.0, biasval=15.0)
        basal(cells(result), -20.0, 2.0)
        link(inverse, cells(result), 4.0, -1)
        return result

    digitalInputs = []
    for key in ['idx_ant_touch', 'idx_post_touch', 'idx_cue', 'idx_cue_b']:
        for value in context[key]:
            i = int(value)
            digitalInputs.append(i)
            parameters['e_leak'][i] = -65.0
            parameters['theta'][i] = -40.0
            parameters['beta'][i] = 0.8
            parameters['tau_m'][i] = 20.0
            parameters['bias'][i] = 0.0
            parameters['input_gain'][i] = 60.0

    def touchSignal(indices):
        inputs = []
        for value in indices:
            inputs.append(digitalSource(int(value)))
        excitatory = []
        for signal in inputs:
            excitatory.append((signal, 1.0 / len(inputs)))
        return logic(excitatory, [])

    anterior = touchSignal(context['idx_ant_touch'])
    posterior = touchSignal(context['idx_post_touch'])
    high = memory()
    low = memory()
    swap = memory()
    burst = memory()
    cueHigh = digitalSource(int(context['idx_cue'][0]))
    cueLow = digitalSource(int(context['idx_cue'][1]))
    cueSwap = digitalSource(int(context['idx_cue_b'][1]))
    link(cueHigh, cells(high), 2.8, 1)
    link(cueLow, cells(low), 2.8, 1)
    link(cueSwap, cells(swap), 2.8, 1)

    reverseKeep = logic([(anterior, 1.0)], [(swap, 2.0)])
    reverseSwap = logic([(posterior, 0.45), (swap, 0.45)], [])
    accelerateKeep = logic([(posterior, 1.0)], [(swap, 2.0)])
    accelerateSwap = logic([(anterior, 0.45), (swap, 0.45)], [])
    reverse = logic([(reverseKeep, 0.9), (reverseSwap, 0.9)], [])
    accelerate = logic([(accelerateKeep, 0.9), (accelerateSwap, 0.9)], [])

    integralPlus = node(ne=8, ni=8, rest=-40.0, threshold=-40.0, slope=0.1, tau=250.0)
    integralMinus = node(ne=8, ni=8, rest=-40.0, threshold=-40.0, slope=0.1, tau=250.0)
    link(integralPlus, cells(integralPlus), 0.875, 1)
    link(integralMinus, cells(integralPlus), 0.875, -1)
    link(integralMinus, cells(integralMinus), 0.875, 1)
    link(integralPlus, cells(integralMinus), 0.875, -1)
    link(anterior, cells(integralPlus), 0.08, 1)
    link(anterior, cells(integralMinus), 0.08, -1)

    criticalVoltage = 5.48
    criticalRate = 1.0 / (1.0 + np.exp(-0.1 * criticalVoltage))
    saddleRate = 0.1
    saddleVoltage = float(np.log(saddleRate / (1.0 - saddleRate)) / 0.8)
    contrast = 1.5
    recurrence = (1.0 + contrast) / ((40.0 - saddleVoltage) * 0.8 * saddleRate * (1.0 - saddleRate) - saddleRate)
    detectorRest = -40.0 - 40.0 * contrast * (2.0 * criticalRate - 1.0) - 40.0 * recurrence * saddleRate + (1.0 + contrast + recurrence * saddleRate) * saddleVoltage
    detector = node(ne=2, ni=1, rest=detectorRest, threshold=-40.0, slope=0.8, tau=20.0)
    basal(cells(detector), detectorRest, 4.0)
    link(integralPlus, cells(detector), 4.0 * contrast, 1)
    link(integralMinus, cells(detector), 4.0 * contrast, -1)
    link(detector, cells(detector), 4.0 * recurrence, 1)
    link(detector, cells(burst), 2.8, 1)
    link(posterior, cells(burst), 6.0, -1)

    def saltBuffer(index):
        result = node(rest=-40.0, threshold=-40.0, slope=0.8, tau=20.0)
        if signs[index] == 1:
            link(tonic, cells(result), 34.5, 1)
            link(tonic, cells(result), 39.5, -1)
            for destination in cells(result):
                edge(index, destination, 10.0)
            return result
        link(tonic, cells(result), 39.5, 1)
        link(tonic, cells(result), 34.5, -1)
        for destination in cells(result):
            edge(index, destination, 10.0)
        positive = node(rest=-40.0, threshold=-40.0, slope=0.8, tau=20.0)
        link(tonic, cells(positive), 39.5, 1)
        link(tonic, cells(positive), 34.5, -1)
        link(result, cells(positive), 10.0, -1)
        return positive

    saltIndices = [int(i) for i in context['idx_salt']]
    for i in saltIndices:
        parameters['e_leak'][i] = -65.0
        parameters['theta'][i] = -50.0
        parameters['beta'][i] = 0.05
        parameters['tau_m'][i] = 20.0
        parameters['bias'][i] = 0.0
        parameters['input_gain'][i] = 60.0
        link(tonic, [i], 0.4875, 1)
        link(tonic, [i], 0.5125, -1)
    saltLeft = saltBuffer(saltIndices[0])
    saltRight = saltBuffer(saltIndices[1])

    for i in motors:
        rate = 0.5
        if i in forwardSet and i not in backwardSet:
            rate = 0.8
        if i in backwardSet and i not in forwardSet:
            rate = 0.2
        parameters['e_leak'][i] = -40.0
        parameters['bias'][i] = 0.0
        parameters['theta'][i] = -40.0 - float(np.log(rate / (1.0 - rate))) / 0.4
        parameters['beta'][i] = 0.4
        parameters['tau_m'][i] = 30.0
        parameters['input_gain'][i] = 0.0

    link(reverse, forward, 6.0, -1)
    link(reverse, backward, 6.0, 1)
    link(accelerate, forward, 3.0, 1)
    link(accelerate, backward, 3.0, -1)

    link(saltRight, dorsal, 4.0, 1)
    link(saltLeft, dorsal, 4.0, -1)
    link(saltLeft, ventral, 4.0, 1)
    link(saltRight, ventral, 4.0, -1)
    link(tonic, dorsal, 0.45, 1)
    link(tonic, ventral, 0.45, -1)
    link(high, dorsal, 0.186, -1)
    link(high, ventral, 0.186, 1)
    link(low, dorsal, 0.642, -1)
    link(low, ventral, 0.642, 1)
    link(burst, dorsal, 0.624, -1)
    link(burst, ventral, 0.624, 1)

    mask = np.asarray(context['input_mask'], dtype=np.bool_)
    for i in range(n):
        if not mask[i]:
            parameters['input_gain'][i] = 0.0

    return {
        'parameters': parameters,
        'signs': signs,
        'chem_sources': np.asarray(sources, dtype=np.int32),
        'chem_destinations': np.asarray(destinations, dtype=np.int32),
        'chem_weights': np.asarray(weights, dtype=np.float64),
        'gap_u': np.zeros(0, dtype=np.int32),
        'gap_v': np.zeros(0, dtype=np.int32),
        'gap_weights': np.zeros(0, dtype=np.float64)
    }
