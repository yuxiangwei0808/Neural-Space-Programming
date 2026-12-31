def build(context):
    n = 302
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    used = np.asarray(context['input_mask'], dtype=np.bool_).copy()
    tau = np.full(n, 100.0)
    leak = np.full(n, -65.0)
    theta = np.full(n, -40.0)
    beta = np.full(n, 0.8)
    gain = np.zeros(n)
    bias = np.zeros(n)
    sources = []
    destinations = []
    weights = []

    for key in ['idx_motor_fwd', 'idx_motor_bwd', 'idx_motor_dorsal', 'idx_motor_ventral']:
        for item in context[key]:
            used[int(item)] = True

    def wire(source, destination, weight):
        if source != destination and weight > 0.0:
            sources.append(int(source))
            destinations.append(int(destination))
            weights.append(float(weight))

    def fan(group, destination, total):
        for source in group:
            wire(source, destination, total / len(group))

    def cell(sign, resting=-65.0, threshold=-40.0, slope=0.8, duration=100.0):
        for preference in [sign, 0]:
            for index in range(n):
                if not used[index] and fixed[index] == preference:
                    used[index] = True
                    signs[index] = sign
                    leak[index] = max(-75.0, min(-35.0, resting))
                    bias[index] = resting - leak[index]
                    theta[index] = threshold
                    beta[index] = slope
                    tau[index] = duration
                    return index

    for item in context['idx_motor_fwd']:
        index = int(item)
        leak[index] = -43.0
        theta[index] = -49.0
        beta[index] = 0.2
        tau[index] = 80.0
    for item in context['idx_motor_bwd']:
        index = int(item)
        leak[index] = -65.0
        theta[index] = -51.0
        beta[index] = 0.2
        tau[index] = 80.0
    for key in ['idx_motor_dorsal', 'idx_motor_ventral']:
        for item in context[key]:
            index = int(item)
            leak[index] = -65.0
            theta[index] = -40.0
            beta[index] = 0.3
            tau[index] = 60.0

    for item in context['idx_salt']:
        index = int(item)
        leak[index] = -65.0
        theta[index] = -55.0
        beta[index] = 0.12
        tau[index] = 250.0
        gain[index] = 60.0
    for key in ['idx_ant_touch', 'idx_post_touch', 'idx_cue', 'idx_cue_b']:
        for item in context[key]:
            index = int(item)
            leak[index] = -65.0
            theta[index] = -40.0
            beta[index] = 0.8
            tau[index] = 20.0
            gain[index] = 60.0

    def binary_sources(group):
        result = []
        for item in group:
            index = int(item)
            if signs[index] == 1:
                result.append(index)
            else:
                inverse = cell(-1, -25.0, duration=20.0)
                positive = cell(1, -25.0, duration=20.0)
                wire(index, inverse, 2.5)
                wire(inverse, positive, 2.5)
                result.append(positive)
        return result

    anterior = binary_sources(context['idx_ant_touch'])
    posterior = binary_sources(context['idx_post_touch'])
    cue = binary_sources(context['idx_cue'])
    cue_b = binary_sources(context['idx_cue_b'])
    salt_left = int(context['idx_salt'][0])
    salt_right = int(context['idx_salt'][1])

    def inhibitory_detector(group, duration=40.0):
        output = cell(-1, duration=duration)
        fan(group, output, 1.3)
        return output

    def latch(setters, resetters):
        first = cell(1, duration=60.0)
        second = cell(1, duration=60.0)
        wire(first, second, 1.6)
        wire(second, first, 1.6)
        for setter in setters:
            wire(setter, first, 1.3)
            wire(setter, second, 1.3)
        for resetter in resetters:
            wire(resetter, first, 3.5)
            wire(resetter, second, 3.5)
        negative = cell(-1, duration=40.0)
        fan([first, second], negative, 1.3)
        return first, second, negative

    high_reset = inhibitory_detector([cue[0]])
    keep_reset = inhibitory_detector([cue_b[0]])
    posterior_reset = inhibitory_detector(posterior)
    anterior_reset = inhibitory_detector(anterior)
    cued = latch(cue, [])
    low = latch([cue[1]], [high_reset])
    swapped = latch([cue_b[1]], [keep_reset])

    not_cued = cell(-1, -25.0, duration=40.0)
    wire(cued[2], not_cued, 2.0)
    not_swapped = cell(-1, -25.0, duration=40.0)
    wire(swapped[2], not_swapped, 2.0)

    # A propagated touch echo coincides with the later taps of a burst.
    # A single half-second touch has ended before its echo arrives.
    # Keep the same cell allocation count and signs as the previous circuit.
    evidence = []
    for index in range(12):
        duration = 250.0 if index < 10 else 20.0
        evidence.append(cell(1, duration=duration))
    fan(anterior, evidence[0], 1.8)
    for index in range(1, 10):
        wire(evidence[index - 1], evidence[index], 1.8)
    for index in range(10, 12):
        fan(anterior, evidence[index], 0.42)
        wire(evidence[9], evidence[index], 0.42)
    burst_threshold = cell(1, duration=20.0)
    fan([evidence[10], evidence[11]], burst_threshold, 1.3)
    burst_trigger = cell(1, duration=20.0)
    wire(burst_threshold, burst_trigger, 1.3)
    burst = latch([burst_trigger], [posterior_reset])

    low_mode = cell(-1, duration=40.0)
    wire(low[0], low_mode, 1.3)
    wire(burst[0], low_mode, 1.3)
    high_mode = cell(-1, -25.0, duration=40.0)
    wire(low_mode, high_mode, 2.0)

    # Cue B routes physical touch sites independently of target memory.
    def touch_path(group, blocker, reverse):
        positive = cell(1, duration=60.0)
        negative = cell(-1, duration=60.0)
        for destination in [positive, negative]:
            fan(group, destination, 1.25)
            wire(blocker, destination, 2.5)
        if reverse:
            for destination in context['idx_motor_fwd']:
                wire(negative, int(destination), 2.0)
            for destination in context['idx_motor_bwd']:
                wire(positive, int(destination), 1.6)
        else:
            for destination in context['idx_motor_fwd']:
                wire(positive, int(destination), 1.1)
            for destination in context['idx_motor_bwd']:
                wire(negative, int(destination), 0.7)

    touch_path(anterior, swapped[2], True)
    touch_path(posterior, not_swapped, True)
    touch_path(posterior, swapped[2], False)
    touch_path(anterior, not_swapped, False)

    # Adverse sensory events initiate a complete turn.
    bad_threshold = 1.0 / (1.0 + np.exp(-0.12 * (9.0 - 10.0)))
    high_bad = cell(1, duration=80.0)
    low_bad = cell(1, duration=80.0)
    wire(salt_right, high_bad, 0.625 / bad_threshold)
    wire(salt_left, low_bad, 0.625 / bad_threshold)
    wire(low_mode, high_bad, 4.0)
    wire(not_cued, high_bad, 4.0)
    wire(high_mode, low_bad, 4.0)

    # Opponent comparison reduces shared sensory-noise drive in the uncued assay.
    left_analog = cell(-1, -65.0, -65.0 / 1.06, 0.69, 40.0)
    wire(salt_left, left_analog, 0.1)
    uncued_bad = cell(1, -58.0, duration=100.0)
    wire(salt_right, uncued_bad, 3.0)
    wire(left_analog, uncued_bad, 3.0)
    wire(cued[2], uncued_bad, 8.0)
    wire(low_mode, uncued_bad, 8.0)

    turn = latch([high_bad, low_bad, uncued_bad], [])

    # The chain ends each turn and supplies a straight refractory interval.
    previous = turn[0]
    for index in range(7):
        stage = cell(1, duration=250.0)
        wire(previous, stage, 1.3)
        previous = stage
    turn_timeout = inhibitory_detector([previous], duration=40.0)
    wire(turn_timeout, turn[0], 3.5)
    wire(turn_timeout, turn[1], 3.5)

    calibration_voltage = -40.0 + np.log(0.375 / 0.625) / 0.8
    calibration_conductance = -65.0 / calibration_voltage - 1.0

    def arrival(sensor, adverse_concentration, blockers):
        sensory_release = 1.0 / (1.0 + np.exp(-0.12 * (12.0 * adverse_concentration - 10.0)))
        above = cell(-1, duration=60.0)
        wire(sensor, above, calibration_conductance / sensory_release)
        output = cell(1, -25.0, duration=60.0)
        wire(above, output, 1.0)
        for blocker in blockers:
            wire(blocker, output, 4.0)
        return output

    # Low activity in the adverse receptor detects crossing the target.
    high_blockers = [low_mode, not_cued]
    low_blockers = [high_mode]
    peak_blockers = [cued[2], low_mode]
    high_arrival = arrival(salt_right, 0.18, high_blockers)
    low_arrival = arrival(salt_left, 0.18, low_blockers)
    peak_arrival = arrival(salt_right, 0.035, peak_blockers)

    def orbit_memory(detector, blockers):
        resetters = list(blockers)
        resetters.append(anterior_reset)
        resetters.append(posterior_reset)
        confirmed = cell(1, duration=250.0)
        wire(detector, confirmed, 1.2)
        for resetter in resetters:
            wire(resetter, confirmed, 3.5)
        memory = latch([confirmed], resetters)
        wire(memory[2], turn[0], 3.5)
        wire(memory[2], turn[1], 3.5)
        return memory

    high_orbit = orbit_memory(high_arrival, high_blockers)
    low_orbit = orbit_memory(low_arrival, low_blockers)
    peak_orbit = orbit_memory(peak_arrival, peak_blockers)

    # Bounded curvature maintains compact target orbits and forward path.
    steering = [turn[0], high_orbit[0], low_orbit[0], peak_orbit[0]]
    for destination in context['idx_motor_dorsal']:
        for source in steering:
            wire(source, int(destination), 1.6)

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
