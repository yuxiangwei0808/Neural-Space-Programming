def build(context):
    n = 302
    fixed = np.asarray(context['fixed_signs'])
    signs = np.where(fixed == -1, -1, 1).astype(np.int8)
    parameters = {
        'tau_m': np.full(n, 100.0),
        'e_leak': np.full(n, -65.0),
        'theta': np.full(n, -40.0),
        'beta': np.full(n, 0.6),
        'input_gain': np.zeros(n),
        'bias': np.zeros(n)
    }
    used = np.asarray(context['input_mask'], dtype=np.bool_).copy()
    motor_groups = [context['idx_motor_fwd'], context['idx_motor_bwd'], context['idx_motor_dorsal'], context['idx_motor_ventral']]
    for group in motor_groups:
        for index in group:
            used[int(index)] = True
    sources = []
    destinations = []
    weights = []

    def connect(source, destination, weight):
        sources.append(int(source))
        destinations.append(int(destination))
        weights.append(float(weight))

    def neuron(sign=1, tau=60.0, leak=-60.0, threshold=-40.0, slope=0.8, offset=0.0):
        preferred = [i for i in range(n) if not used[i] and fixed[i] == sign]
        flexible = [i for i in range(n) if not used[i] and fixed[i] != 1 and fixed[i] != -1]
        candidates = preferred + flexible
        index = candidates[0]
        used[index] = True
        signs[index] = sign
        parameters['tau_m'][index] = tau
        parameters['e_leak'][index] = leak
        parameters['theta'][index] = threshold
        parameters['beta'][index] = slope
        parameters['bias'][index] = offset
        return index

    def relay(source, sign=1, tau=20.0):
        result = neuron(sign, tau)
        connect(source, result, 1.0)
        return result

    def union(inputs, sign=1, tau=20.0):
        result = neuron(sign, tau)
        for source in inputs:
            connect(source, result, 1.0)
        return result

    def conjunction(first, second, tau=30.0):
        result = neuron(1, tau, -60.0, -35.0)
        connect(first, result, 0.5)
        connect(second, result, 0.5)
        return result

    def latch(inputs, tau=60.0):
        first = neuron(1, tau, -60.0, -35.0)
        second = neuron(1, tau, -60.0, -35.0)
        connect(first, second, 2.0)
        connect(second, first, 2.0)
        for source in inputs:
            connect(source, first, 2.0)
        return [first, second]

    def reset(memory, inhibitor, strength=5.0):
        for destination in memory:
            connect(inhibitor, destination, strength)

    def complement(inhibitor, tau=20.0):
        result = neuron(-1, tau, -35.0, -45.0, 0.8, 15.0)
        connect(inhibitor, result, 2.0)
        return result

    def configure_input(index, tau=20.0, threshold=-40.0, slope=0.8):
        index = int(index)
        parameters['tau_m'][index] = tau
        parameters['e_leak'][index] = -65.0
        parameters['theta'][index] = threshold
        parameters['beta'][index] = slope
        parameters['input_gain'][index] = 60.0
        parameters['bias'][index] = 0.0
        if fixed[index] != 1 and fixed[index] != -1:
            signs[index] = 1
        return index

    def positive_input(index):
        if signs[index] == 1:
            return index
        inverse = neuron(-1, 20.0, -60.0, -50.0, 0.8, 15.0)
        result = neuron(1, 40.0, -60.0, -50.0, 0.8, 15.0)
        connect(index, inverse, 1.0)
        connect(inverse, result, 1.0)
        return result

    anterior_inputs = []
    posterior_inputs = []
    for index in context['idx_ant_touch']:
        anterior_inputs.append(positive_input(configure_input(index)))
    for index in context['idx_post_touch']:
        posterior_inputs.append(positive_input(configure_input(index)))
    cue_a = []
    cue_b = []
    for index in context['idx_cue']:
        cue_a.append(positive_input(configure_input(index)))
    for index in context['idx_cue_b']:
        cue_b.append(positive_input(configure_input(index)))

    anterior = union(anterior_inputs)
    posterior = union(posterior_inputs)
    anterior_negative = relay(anterior, -1)
    posterior_negative = relay(posterior, -1)

    high_reset = relay(cue_a[0], -1)
    keep_reset = relay(cue_b[0], -1)
    low_memory = latch([cue_a[1]])
    reset(low_memory, high_reset)
    seen_memory = latch(cue_a)
    swap_memory = latch([cue_b[1]])
    reset(swap_memory, keep_reset)
    swap_negative = relay(swap_memory[0], -1)

    keep_anterior = relay(anterior)
    keep_posterior = relay(posterior)
    connect(swap_negative, keep_anterior, 3.0)
    connect(swap_negative, keep_posterior, 3.0)
    swap_anterior = conjunction(anterior, swap_memory[0], 20.0)
    swap_posterior = conjunction(posterior, swap_memory[0], 20.0)
    reversal = union([keep_anterior, swap_posterior])
    acceleration = union([keep_posterior, swap_anterior])
    reversal_negative = relay(reversal, -1)

    first_tap = latch([anterior])
    between_taps = neuron(1, 40.0)
    connect(first_tap[0], between_taps, 1.0)
    connect(anterior_negative, between_taps, 3.0)
    completed_tap = latch([between_taps])
    repeated_tap = conjunction(completed_tap[0], anterior, 30.0)
    burst_memory = latch([repeated_tap])
    reset(burst_memory, posterior_negative)
    reset(first_tap, posterior_negative)
    reset(completed_tap, posterior_negative)
    timer = first_tap[0]
    for stage in range(12):
        timer = relay(timer, 1, 250.0)
    timer_reset = relay(timer, -1)
    reset(first_tap, timer_reset)
    reset(completed_tap, timer_reset)

    low_mode = union([low_memory[0], burst_memory[0]])
    low_negative = relay(low_mode, -1)
    high_negative = complement(low_negative)

    salt_positive = []
    salt_negative = []
    salt_inverted = []
    for index in context['idx_salt']:
        sensor = configure_input(index, 80.0, -45.0, 0.05)
        inverted = signs[sensor] == -1
        salt_inverted.append(bool(inverted))
        positive = sensor
        if inverted:
            inverse = neuron(-1, 20.0, -35.0, -40.0, 0.15, 15.0)
            positive = neuron(1, 20.0, -35.0, -40.0, 0.15, 15.0)
            connect(sensor, inverse, 1.0)
            connect(inverse, positive, 1.0)
        negative = neuron(-1, 20.0, -60.0, -40.0, 0.16)
        connect(positive, negative, 1.0)
        salt_positive.append(positive)
        salt_negative.append(negative)

    def sigmoid(value):
        return 1.0 / (1.0 + np.exp(-value))

    def salt_proxy_release(which, current):
        release = sigmoid(0.05 * (current - 20.0))
        if salt_inverted[which]:
            voltage = (-20.0 - 80.0 * release) / (1.0 + release)
            release = sigmoid(0.15 * (voltage + 40.0))
            voltage = (-20.0 - 80.0 * release) / (1.0 + release)
            release = sigmoid(0.15 * (voltage + 40.0))
        voltage = -60.0 / (1.0 + release)
        return sigmoid(0.16 * (voltage + 40.0))

    uphill_turn = neuron(1, 250.0, -45.0, -45.0, 0.8, 5.0)
    downhill_turn = neuron(1, 250.0, -45.0, -45.0, 0.8, 5.0)
    connect(salt_positive[1], uphill_turn, 1.6)
    connect(salt_negative[0], uphill_turn, 2.0)
    connect(salt_positive[0], downhill_turn, 1.6)
    connect(salt_negative[1], downhill_turn, 2.0)
    connect(low_negative, uphill_turn, 3.0)
    connect(high_negative, downhill_turn, 3.0)

    armed = seen_memory[0]
    for stage in range(4):
        armed = relay(armed, 1, 250.0)

    def capture_signal(which, current, mode_inhibitor):
        desired_release = 0.36
        desired_voltage = -45.0 + np.log(desired_release / (1.0 - desired_release)) / 0.8
        conductance = (-20.0 - desired_voltage) / (80.0 + desired_voltage)
        sensory_weight = conductance / salt_proxy_release(which, current)
        detectors = []
        for copy in range(4):
            detector = neuron(1, 250.0, -35.0, -45.0, 0.8, 15.0)
            connect(salt_negative[which], detector, sensory_weight)
            detectors.append(detector)
        result = neuron(1, 60.0, -60.0, -35.0)
        connect(armed, result, 0.5)
        for detector in detectors:
            connect(detector, result, 0.125)
        connect(mode_inhibitor, result, 3.0)
        return result

    high_capture = capture_signal(1, 12.0 * (1.0 - 0.835), low_negative)
    low_capture = capture_signal(0, 12.0 * 0.155, high_negative)
    high_orbit = latch([high_capture])
    low_orbit = latch([low_capture])
    reset(high_orbit, low_negative)
    reset(low_orbit, high_negative)
    orbit = union([high_orbit[0], low_orbit[0]])

    for index in context['idx_motor_fwd']:
        index = int(index)
        parameters['tau_m'][index] = 60.0
        parameters['e_leak'][index] = -45.0
        parameters['theta'][index] = -45.0 - np.log(0.7 / 0.3) / 0.2
        parameters['beta'][index] = 0.2
        parameters['bias'][index] = 0.0
        connect(reversal_negative, index, 3.0)
        connect(acceleration, index, 1.0)
    for index in context['idx_motor_bwd']:
        index = int(index)
        parameters['tau_m'][index] = 50.0
        parameters['e_leak'][index] = -65.0
        parameters['theta'][index] = -40.0
        parameters['beta'][index] = 0.6
        parameters['bias'][index] = 0.0
        connect(reversal, index, 2.0)
    for index in context['idx_motor_dorsal']:
        index = int(index)
        parameters['tau_m'][index] = 60.0
        parameters['e_leak'][index] = -60.0
        parameters['theta'][index] = -40.0
        parameters['beta'][index] = 0.8
        parameters['bias'][index] = 0.0
        connect(uphill_turn, index, 1.0)
        connect(downhill_turn, index, 1.0)
        connect(orbit, index, 2.0)
    for index in context['idx_motor_ventral']:
        index = int(index)
        parameters['tau_m'][index] = 60.0
        parameters['e_leak'][index] = -60.0
        parameters['theta'][index] = -40.0
        parameters['beta'][index] = 0.8
        parameters['bias'][index] = 0.0

    parameters['input_gain'] = np.where(np.asarray(context['input_mask'], dtype=np.bool_), parameters['input_gain'], 0.0)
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
