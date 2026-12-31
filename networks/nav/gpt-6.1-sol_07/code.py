def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    used = np.asarray(context['input_mask'], dtype=np.bool_).copy()
    groups = ['idx_motor_fwd', 'idx_motor_bwd', 'idx_motor_dorsal', 'idx_motor_ventral']
    for group in groups:
        for cell in context[group]:
            used[int(cell)] = True

    parameters = {
        'tau_m': np.full(n, 20.0),
        'e_leak': np.full(n, -65.0),
        'theta': np.full(n, -40.0),
        'beta': np.full(n, 0.8),
        'input_gain': np.zeros(n),
        'bias': np.zeros(n)
    }
    sources = []
    destinations = []
    weights = []

    def connect(source, destination, weight):
        if source != destination and weight > 0.0:
            sources.append(int(source))
            destinations.append(int(destination))
            weights.append(float(weight))

    def configure(cell, leak=-65.0, threshold=-40.0, bias=0.0, tau=20.0, beta=0.8):
        parameters['e_leak'][cell] = leak
        parameters['theta'][cell] = threshold
        parameters['bias'][cell] = bias
        parameters['tau_m'][cell] = tau
        parameters['beta'][cell] = beta

    def neuron(sign=1, leak=-65.0, threshold=-40.0, bias=0.0, tau=20.0, beta=0.8):
        for cell in range(n):
            if not used[cell] and fixed[cell] == sign:
                used[cell] = True
                configure(cell, leak, threshold, bias, tau, beta)
                return cell
        for cell in range(n):
            if not used[cell] and fixed[cell] == 0:
                used[cell] = True
                signs[cell] = sign
                configure(cell, leak, threshold, bias, tau, beta)
                return cell
        return 0

    def memory(source, resets=()):
        first = neuron()
        second = neuron()
        connect(first, second, 1.5)
        connect(second, first, 1.5)
        connect(source, first, 1.2)
        connect(source, second, 1.2)
        for reset in resets:
            connect(reset, first, 4.0)
            connect(reset, second, 4.0)
        return first

    saltA = int(context['idx_salt'][0])
    saltB = int(context['idx_salt'][1])
    for cell, sign in [(saltA, 1), (saltB, -1)]:
        configure(cell, leak=-65.0, threshold=-65.0, beta=0.05)
        parameters['input_gain'][cell] = 60.0
        if fixed[cell] == 0:
            signs[cell] = sign

    for group in ['idx_ant_touch', 'idx_post_touch', 'idx_cue', 'idx_cue_b']:
        for value in context[group]:
            cell = int(value)
            configure(cell, leak=-65.0, threshold=-38.0)
            parameters['input_gain'][cell] = 60.0
            if fixed[cell] == 0:
                signs[cell] = 1

    tonicExc = neuron(1, leak=-35.0, bias=15.0)
    tonicInh = neuron(-1, leak=-35.0, bias=15.0)

    ant = neuron()
    post = neuron()
    for cell in context['idx_ant_touch']:
        connect(cell, ant, 1.5 / len(context['idx_ant_touch']))
    for cell in context['idx_post_touch']:
        connect(cell, post, 1.5 / len(context['idx_post_touch']))
    antInh = neuron(-1)
    postInh = neuron(-1)
    connect(ant, antInh, 1.2)
    connect(post, postInh, 1.2)

    highMemory = memory(int(context['idx_cue'][0]))
    lowMemory = memory(int(context['idx_cue'][1]))
    swapMemory = memory(int(context['idx_cue_b'][1]))
    swapInh = neuron(-1)
    connect(swapMemory, swapInh, 1.2)

    reverseKeep = neuron()
    reverseSwap = neuron()
    accelerateKeep = neuron()
    accelerateSwap = neuron()
    connect(ant, reverseKeep, 1.2)
    connect(swapInh, reverseKeep, 4.0)
    connect(post, accelerateKeep, 1.2)
    connect(swapInh, accelerateKeep, 4.0)
    connect(post, reverseSwap, 0.43)
    connect(swapMemory, reverseSwap, 0.43)
    connect(ant, accelerateSwap, 0.43)
    connect(swapMemory, accelerateSwap, 0.43)

    reverse = neuron()
    accelerate = neuron()
    connect(reverseKeep, reverse, 1.2)
    connect(reverseSwap, reverse, 1.2)
    connect(accelerateKeep, accelerate, 1.2)
    connect(accelerateSwap, accelerate, 1.2)
    reverseInh = neuron(-1)
    accelerateInh = neuron(-1)
    connect(reverse, reverseInh, 1.2)
    connect(accelerate, accelerateInh, 1.2)

    countOne = memory(ant, (postInh,))
    readyOneGate = neuron(tau=50.0)
    connect(countOne, readyOneGate, 1.2)
    connect(antInh, readyOneGate, 4.0)
    readyOne = memory(readyOneGate, (postInh,))
    countTwoGate = neuron()
    connect(ant, countTwoGate, 0.43)
    connect(readyOne, countTwoGate, 0.43)
    countTwo = memory(countTwoGate, (postInh,))
    readyTwoGate = neuron(tau=50.0)
    connect(countTwo, readyTwoGate, 1.2)
    connect(antInh, readyTwoGate, 4.0)
    readyTwo = memory(readyTwoGate, (postInh,))
    burstGate = neuron()
    connect(ant, burstGate, 0.43)
    connect(readyTwo, burstGate, 0.43)
    burstMemory = memory(burstGate, (postInh,))
    burstInh = neuron(-1)
    connect(burstMemory, burstInh, 1.2)

    lowMode = neuron()
    connect(lowMemory, lowMode, 1.2)
    connect(burstMemory, lowMode, 1.2)
    lowModeInh = neuron(-1)
    connect(lowMode, lowModeInh, 1.2)
    notLowInh = neuron(-1, leak=-35.0, bias=15.0)
    connect(lowModeInh, notLowInh, 4.0)

    cuePresentInh = neuron(-1)
    connect(highMemory, cuePresentInh, 1.2)
    connect(lowMemory, cuePresentInh, 1.2)
    defaultDrive = neuron(1, leak=-35.0, bias=15.0)
    connect(cuePresentInh, defaultDrive, 4.0)

    saltContrast = neuron(1, leak=-40.0, threshold=-40.0, tau=50.0)
    connect(saltA, saltContrast, 12.0)
    connect(saltB, saltContrast, 12.0)
    contrastInh = neuron(-1)
    connect(saltContrast, contrastInh, 1.25)
    highGood = neuron(-1)
    connect(saltContrast, highGood, 1.25)
    connect(lowModeInh, highGood, 4.0)
    lowGood = neuron(-1, leak=-35.0, bias=15.0)
    connect(contrastInh, lowGood, 1.0)
    connect(notLowInh, lowGood, 4.0)

    highSaltThreshold = 1.0 / (1.0 + np.exp(-0.6 * (1.0 - 0.86)))
    highDetector = neuron(1, leak=-35.0, bias=15.0, tau=250.0)
    connect(saltB, highDetector, 0.5 / highSaltThreshold)
    highSharp = neuron()
    connect(highDetector, highSharp, 20.0)
    connect(tonicInh, highSharp, 9.375)
    highOrbitGate = neuron()
    connect(highMemory, highOrbitGate, 0.43)
    connect(highSharp, highOrbitGate, 0.43)
    connect(burstInh, highOrbitGate, 4.0)
    highOrbit = memory(highOrbitGate, (burstInh,))

    lowSaltThreshold = 1.0 / (1.0 + np.exp(-0.6 * 0.17))
    lowDetector = neuron(-1, tau=250.0)
    connect(saltA, lowDetector, 2.0)
    connect(tonicInh, lowDetector, 2.0 * lowSaltThreshold - 0.625)
    lowBelow = neuron(1, leak=-35.0, bias=15.0, tau=100.0)
    connect(lowDetector, lowBelow, 1.0)
    lowSharp = neuron()
    connect(lowBelow, lowSharp, 20.0)
    connect(tonicInh, lowSharp, 9.375)
    lowOrbitGate = neuron()
    connect(lowMode, lowOrbitGate, 0.43)
    connect(lowSharp, lowOrbitGate, 0.43)
    lowOrbit = memory(lowOrbitGate, (postInh,))
    orbit = neuron()
    connect(highOrbit, orbit, 1.2)
    connect(lowOrbit, orbit, 1.2)

    # The detector voltages initially differ from their settled values.
    # Block commitment throughout cue A, allowing those transients to settle.
    # Starting this relay above threshold also covers cue transmission latency.
    cueGuard = neuron(-1, leak=-35.0, threshold=-38.0, bias=-15.0)
    for cell in context['idx_cue']:
        connect(cell, cueGuard, 1.2)
    connect(cueGuard, highOrbitGate, 4.0)
    connect(cueGuard, lowOrbitGate, 4.0)

    forwardVoltage = -40.0 + np.log(0.8 / 0.2) / 0.2
    backwardVoltage = -40.0 + np.log(0.1 / 0.9) / 0.2
    for value in context['idx_motor_fwd']:
        cell = int(value)
        configure(cell, leak=-35.0, threshold=-40.0,
                  bias=forwardVoltage + 35.0, tau=50.0, beta=0.2)
        connect(reverseInh, cell, 2.0)
        connect(accelerate, cell, 1.0)
        connect(defaultDrive, cell, 0.25)
    for value in context['idx_motor_bwd']:
        cell = int(value)
        configure(cell, leak=-55.0, threshold=-40.0,
                  bias=backwardVoltage + 55.0, tau=50.0, beta=0.2)
        connect(reverse, cell, 1.3)
        connect(accelerateInh, cell, 1.5)
    for value in context['idx_motor_dorsal']:
        cell = int(value)
        configure(cell, leak=-65.0, threshold=-46.35, tau=50.0)
        parameters['input_gain'][cell] = 0.0
        connect(tonicExc, cell, 1.5)
        connect(highGood, cell, 2.0)
        connect(lowGood, cell, 2.0)
        connect(orbit, cell, 6.0)
        connect(defaultDrive, cell, 0.05)
    for value in context['idx_motor_ventral']:
        cell = int(value)
        configure(cell, leak=-75.0, threshold=-15.0)
        parameters['input_gain'][cell] = 0.0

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
