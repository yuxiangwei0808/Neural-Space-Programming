def build(context):
    n = 302
    fixed = np.asarray(context['fixed_signs'])
    signs = np.where(fixed < 0, -1, 1).astype(np.int8)
    parameters = {
        'tau_m': np.full(n, 100.0),
        'e_leak': np.full(n, -65.0),
        'theta': np.full(n, -40.0),
        'beta': np.full(n, 0.1),
        'input_gain': np.zeros(n),
        'bias': np.zeros(n)
    }
    sources = []
    destinations = []
    weights = []
    input_ids = [int(j) for j in np.flatnonzero(context['input_mask'])]
    forward = [int(j) for j in context['idx_motor_fwd']]
    backward = [int(j) for j in context['idx_motor_bwd']]
    dorsal = [int(j) for j in context['idx_motor_dorsal']]
    ventral = [int(j) for j in context['idx_motor_ventral']]
    motors = sorted(set(forward + backward + dorsal + ventral))
    excluded = set(input_ids + motors)
    pool = [j for j in range(n) if j not in excluded]
    used = []

    def configure(j, leak=-60.0, threshold=-35.0, slope=0.8, tau=20.0, bias=0.0):
        parameters['e_leak'][j] = leak
        parameters['theta'][j] = threshold
        parameters['beta'][j] = slope
        parameters['tau_m'][j] = tau
        parameters['bias'][j] = bias

    def cell(sign=1, leak=-60.0, threshold=-35.0, slope=0.8, tau=20.0, bias=0.0):
        for j in pool:
            if j not in used and int(fixed[j]) == sign:
                used.append(j)
                signs[j] = sign
                configure(j, leak, threshold, slope, tau, bias)
                return j
        for j in pool:
            if j not in used and int(fixed[j]) == 0:
                used.append(j)
                signs[j] = sign
                configure(j, leak, threshold, slope, tau, bias)
                return j

    def edge(source, destination, weight):
        if weight > 0.0 and source != destination:
            sources.append(int(source))
            destinations.append(int(destination))
            weights.append(float(weight))

    def memory(initial=False):
        leak = -35.0 if initial else -60.0
        bias = -15.0 if initial else 0.0
        pair = [cell(1, leak, -40.0, 0.8, 100.0, bias),
                cell(1, leak, -40.0, 0.8, 100.0, bias)]
        edge(pair[0], pair[1], 1.0)
        edge(pair[1], pair[0], 1.0)
        return pair

    def set_memory(source, pair, weight=2.0):
        for destination in pair:
            edge(source, destination, weight)

    def copy_signal(source, sign=1):
        result = cell(sign)
        edge(source, result, 2.0)
        return result

    def invert(negative_source):
        result = cell(-1, -35.0, -40.0, 0.8, 20.0, 15.0)
        edge(negative_source, result, 3.0)
        return result

    def any_signal(entries, sign=1):
        result = cell(sign)
        for source in entries:
            edge(source, result, 2.0)
        return result

    def gate(source, inhibitors, sign=1):
        result = cell(sign, -60.0, -40.0)
        edge(source, result, 2.0)
        for inhibitor in inhibitors:
            edge(inhibitor, result, 3.0)
        return result

    def conjunction(first, second):
        result = cell(1, -60.0, -25.0)
        edge(first, result, 1.0)
        edge(second, result, 1.0)
        return result

    salt = [int(j) for j in context['idx_salt']]
    anterior = [int(j) for j in context['idx_ant_touch']]
    posterior = [int(j) for j in context['idx_post_touch']]
    cue_a = [int(j) for j in context['idx_cue']]
    cue_b = [int(j) for j in context['idx_cue_b']]
    for j in anterior + posterior + cue_a + cue_b:
        configure(j, -65.0, -35.0, 0.8, 20.0)
        parameters['input_gain'][j] = 60.0
    for j in salt:
        configure(j, -65.0, -59.0, 0.2, 250.0)
        parameters['input_gain'][j] = 60.0

    present = memory()
    low_memory = memory()
    swapped = memory()
    burst_memory = memory()
    seek_up = memory(True)
    for source in cue_a:
        set_memory(source, present)
    set_memory(cue_a[1], low_memory)
    set_memory(cue_b[1], swapped)
    high_reset = copy_signal(cue_a[0], -1)
    keep_reset = copy_signal(cue_b[0], -1)
    set_memory(high_reset, low_memory, 3.0)
    set_memory(high_reset, burst_memory, 3.0)
    set_memory(keep_reset, swapped, 3.0)

    ant_signal = cell()
    post_signal = cell()
    for source in anterior:
        edge(source, ant_signal, 2.0 / len(anterior))
    for source in posterior:
        edge(source, post_signal, 2.0 / len(posterior))

    delayed_ant = ant_signal
    for stage in range(12):
        next_stage = cell(1, -60.0, -35.0, 0.8, 250.0)
        edge(delayed_ant, next_stage, 2.0)
        delayed_ant = next_stage
    burst_detector = conjunction(ant_signal, delayed_ant)
    set_memory(burst_detector, burst_memory)
    posterior_reset = copy_signal(post_signal, -1)
    set_memory(posterior_reset, burst_memory, 3.0)

    low_target = any_signal([low_memory[0], burst_memory[0]])
    low_target_negative = any_signal([low_memory[0], burst_memory[0]], -1)
    high_target_negative = invert(low_target_negative)
    up_negative = copy_signal(seek_up[0], -1)
    down_negative = invert(up_negative)
    swapped_negative = copy_signal(swapped[0], -1)

    reverse_keep = gate(ant_signal, [swapped_negative])
    reverse_swap = conjunction(post_signal, swapped[0])
    accelerate_keep = gate(post_signal, [swapped_negative])
    accelerate_swap = conjunction(ant_signal, swapped[0])
    reverse_positive = any_signal([reverse_keep, reverse_swap])
    reverse_negative = any_signal([reverse_keep, reverse_swap], -1)
    accelerate_positive = any_signal([accelerate_keep, accelerate_swap])
    accelerate_negative = any_signal([accelerate_keep, accelerate_swap], -1)

    def above_threshold(source, threshold):
        first = cell(1, -75.0, -75.0 / (1.0 + 2.0 * threshold))
        edge(source, first, 2.0)
        result = cell(-1, -60.0, -30.0)
        edge(first, result, 2.0)
        return result

    high_release = 1.0 / (1.0 + np.exp(-0.72))
    low_release = 1.0 - high_release
    above_a_high = above_threshold(salt[0], high_release)
    above_a_low = above_threshold(salt[0], low_release)
    above_r_high = above_threshold(salt[1], high_release)
    above_r_low = above_threshold(salt[1], low_release)

    set_up_high = gate(present[0], [above_a_high, low_target_negative])
    set_up_low = gate(present[0], [above_a_low, high_target_negative])
    set_down_high = gate(present[0], [above_r_low, low_target_negative], -1)
    set_down_low = gate(present[0], [above_r_high, high_target_negative], -1)
    set_memory(set_up_high, seek_up)
    set_memory(set_up_low, seek_up)
    set_memory(set_down_high, seek_up, 3.0)
    set_memory(set_down_low, seek_up, 3.0)

    salt_negative = []
    for source in salt:
        proxy = cell(-1, -75.0, -23.7, 0.05, 20.0, -15.0)
        edge(source, proxy, 1.5)
        salt_negative.append(proxy)
    reference_voltage = -90.0 / 1.75
    reference_release = 1.0 / (1.0 + np.exp(-0.05 * (reference_voltage + 23.7)))
    reference_slope = 0.05 * reference_release * (1.0 - reference_release) * 135.0 / (1.75 * 1.75)
    inhibitory_weight = 3.0 / reference_slope
    comparator_leak = -40.0 - 40.0 * 3.0 * 0.8 + 40.0 * inhibitory_weight * reference_release

    def comparison(positive_source, negative_source):
        first = cell(1, comparator_leak, -40.0)
        edge(positive_source, first, 3.0)
        edge(negative_source, first, inhibitory_weight)
        positive = cell(1, -60.0, -30.0)
        negative = cell(-1, -60.0, -30.0)
        edge(first, positive, 2.0)
        edge(first, negative, 2.0)
        return [positive, negative]

    high_good = comparison(salt[0], salt_negative[1])
    low_good = comparison(salt[1], salt_negative[0])
    bad_high_up = gate(seek_up[0], [high_good[1], low_target_negative])
    bad_high_down = gate(high_good[0], [up_negative, low_target_negative])
    bad_low_down = gate(low_target, [up_negative, low_good[1]])
    bad_low_up = gate(low_good[0], [down_negative, high_target_negative])
    bad_signals = [bad_high_up, bad_high_down, bad_low_down, bad_low_up]

    # Cue presence persistently selects the set-point controller.
    present_negative = copy_signal(present[0], -1)
    uncued_positive = cell(1, -35.0, -40.0, 0.8, 20.0, 15.0)
    uncued_negative = cell(-1, -35.0, -40.0, 0.8, 20.0, 15.0)
    edge(present_negative, uncued_positive, 3.0)
    edge(present_negative, uncued_negative, 3.0)
    for source in bad_signals:
        edge(uncued_negative, source, 3.0)

    # Uncued salt cells receive balanced shunting to reduce nonlinear
    # distortion of the opponent signal under concentration noise.
    for destination in salt:
        edge(uncued_positive, destination, 2.1875)
        edge(uncued_negative, destination, 6.8125)

    # Six near-linear physical relays smooth each opponent channel.
    # The operating release is 0.3; local gain is one and quadratic
    # curvature is zero. Their combined lag is about 0.8 seconds.
    analog_rate = 0.3
    analog_beta = 1.0 / 7.0
    analog_theta = -35.0 - np.log(analog_rate / (1.0 - analog_rate)) / analog_beta
    relay_weight = 4.0 / 3.0
    filtered = []
    for channel in range(2):
        source = salt[channel]
        for stage in range(6):
            if stage == 0:
                coupling = 20.0 / 11.0
                effective_leak = -35.0 * (1.0 + 0.5 * coupling)
                destination = cell(1, -55.0, analog_theta, analog_beta, 200.0, effective_leak + 55.0)
            else:
                coupling = relay_weight
                destination = cell(1, -35.0, analog_theta, analog_beta, 200.0, -14.0)
            edge(source, destination, coupling)
            source = destination
        filtered.append(source)

    # A fast inhibitory relay preserves the analog release of ASER's
    # filtered channel while respecting the presynaptic Dale sign.
    filtered_r_negative = cell(-1, -35.0, analog_theta, analog_beta, 20.0, -14.0)
    edge(filtered[1], filtered_r_negative, relay_weight)

    # Retain the tonic opponent component instead of subtracting a slow
    # reference. A positive improvement threshold favors inward runs
    # and makes outward motion near the peak recruit turning promptly.
    opponent_threshold = 0.045
    gradient_comparator = cell(1, -40.0 - 40.0 * opponent_threshold, -40.0, 0.8, 20.0)
    edge(filtered[0], gradient_comparator, 1.0)
    edge(filtered_r_negative, gradient_comparator, 1.0)
    gradient_amplifier = cell(1, -60.0, -30.0, 0.8, 20.0)
    gradient_good_negative = cell(-1, -60.0, -30.0, 0.8, 20.0)
    edge(gradient_comparator, gradient_amplifier, 2.0)
    edge(gradient_amplifier, gradient_good_negative, 2.0)
    uncued_turn = cell(1, -35.0, -40.0, 0.8, 20.0, 15.0)
    edge(gradient_good_negative, uncued_turn, 3.0)
    edge(present_negative, uncued_turn, 3.0)

    turn_positive = any_signal(bad_signals + [uncued_turn])
    turn_negative = any_signal(bad_signals + [uncued_turn], -1)

    motor_rates = np.full(n, 0.5)
    for j in motors:
        if j in forward and j not in backward:
            motor_rates[j] = 0.8
        if j in backward and j not in forward:
            motor_rates[j] = 0.2
    dorsal_count = max(1, len(dorsal))
    ventral_count = max(1, len(ventral))
    baseline_difference = sum(motor_rates[j] for j in dorsal) / dorsal_count - sum(motor_rates[j] for j in ventral) / ventral_count
    correction_denominator = 0.0
    for j in motors:
        if j not in forward and j not in backward and j not in input_ids:
            coefficient = (1.0 / dorsal_count if j in dorsal else 0.0) - (1.0 / ventral_count if j in ventral else 0.0)
            correction_denominator = correction_denominator + coefficient * coefficient
    if correction_denominator > 0.0:
        for j in motors:
            if j not in forward and j not in backward and j not in input_ids:
                coefficient = (1.0 / dorsal_count if j in dorsal else 0.0) - (1.0 / ventral_count if j in ventral else 0.0)
                motor_rates[j] = min(0.9, max(0.1, motor_rates[j] - baseline_difference * coefficient / correction_denominator))

    for j in motors:
        if j not in input_ids:
            base_rate = float(motor_rates[j])
            base_voltage = -40.0 + np.log(base_rate / (1.0 - base_rate)) / 0.8
            configure(j, base_voltage, -40.0, 0.8, 20.0)
            direction = (1 if j in dorsal else 0) - (1 if j in ventral else 0)
            amplitude = 0.18 if j in forward or j in backward else 0.46
            turn_rate = min(0.98, max(0.02, base_rate + direction * amplitude))
            turn_voltage = -40.0 + np.log(turn_rate / (1.0 - turn_rate)) / 0.8
            if turn_voltage > base_voltage:
                conductance = (turn_voltage - base_voltage) / (-turn_voltage)
                edge(turn_positive, j, conductance)
            if turn_voltage < base_voltage:
                conductance = (base_voltage - turn_voltage) / (turn_voltage + 80.0)
                edge(turn_negative, j, conductance)
            if j in forward and j not in backward:
                edge(reverse_negative, j, 3.0)
                edge(accelerate_positive, j, 3.0)
            if j in backward and j not in forward:
                edge(reverse_positive, j, 3.0)
                edge(accelerate_negative, j, 3.0)

    parameters['input_gain'] = np.where(context['input_mask'], parameters['input_gain'], 0.0)
    return {
        'parameters': parameters,
        'signs': signs,
        'chem_sources': np.array(sources, dtype=np.int32),
        'chem_destinations': np.array(destinations, dtype=np.int32),
        'chem_weights': np.array(weights, dtype=np.float64),
        'gap_u': np.array([], dtype=np.int32),
        'gap_v': np.array([], dtype=np.int32),
        'gap_weights': np.array([], dtype=np.float64)
    }
