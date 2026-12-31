def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    parameters = {
        'tau_m': np.full(n, 20.0),
        'e_leak': np.full(n, -65.0),
        'theta': np.full(n, -45.0),
        'beta': np.full(n, 0.8),
        'input_gain': np.zeros(n),
        'bias': np.zeros(n)
    }
    motor_groups = [list(context[key]) for key in ['idx_motor_fwd', 'idx_motor_bwd', 'idx_motor_dorsal', 'idx_motor_ventral']]
    motor_indices = sorted(set(motor_groups[0] + motor_groups[1] + motor_groups[2] + motor_groups[3]))
    reserved = set(list(np.flatnonzero(context['input_mask'])) + motor_indices)
    used = []
    sources = []
    destinations = []
    weights = []

    def configure(index, tau=20.0, leak=-65.0, theta=-45.0, beta=0.8, bias=0.0):
        parameters['tau_m'][index] = tau
        parameters['e_leak'][index] = leak
        parameters['theta'][index] = theta
        parameters['beta'][index] = beta
        parameters['bias'][index] = bias

    def cell(polarity=1, tau=20.0, leak=-65.0, theta=-45.0, beta=0.8, bias=0.0):
        candidates = [i for i in range(n) if i not in reserved and i not in used and int(fixed[i]) == polarity]
        if len(candidates) == 0:
            candidates = [i for i in range(n) if i not in reserved and i not in used and int(fixed[i]) == 0]
        index = candidates[0]
        used.append(index)
        signs[index] = polarity
        configure(index, tau, leak, theta, beta, bias)
        return index

    def edge(source, destination, weight):
        if source != destination and weight > 0.0:
            sources.append(int(source))
            destinations.append(int(destination))
            weights.append(float(weight))

    def input_port(index):
        index = int(index)
        configure(index, tau=20.0, leak=-65.0, theta=-40.0, beta=0.8)
        parameters['input_gain'][index] = 60.0
        if fixed[index] == 0:
            signs[index] = 1
        if signs[index] == 1:
            return index
        inverse = cell(-1, leak=-35.0, bias=15.0)
        edge(index, inverse, 2.0)
        positive = cell(1, leak=-65.0, theta=-60.0, bias=15.0)
        edge(inverse, positive, 2.0)
        return positive

    def relay(source, polarity=1):
        result = cell(polarity)
        edge(source, result, 1.3)
        return result

    def conjunction(first, second):
        result = cell(1, theta=-40.5)
        edge(first, result, 0.42)
        edge(second, result, 0.42)
        return result

    def latch():
        first = cell(1)
        second = cell(1)
        edge(first, second, 1.3)
        edge(second, first, 1.3)
        return (first, second)

    def set_latch(pair, source):
        for destination in pair:
            edge(source, destination, 0.9)

    def reset_latch(pair, source):
        for destination in pair:
            edge(source, destination, 3.0)

    anterior_inputs = [input_port(i) for i in context['idx_ant_touch']]
    posterior_inputs = [input_port(i) for i in context['idx_post_touch']]
    cue_a = [input_port(i) for i in context['idx_cue']]
    cue_b = [input_port(i) for i in context['idx_cue_b']]
    anterior = cell(1)
    posterior = cell(1)
    for source in anterior_inputs:
        edge(source, anterior, 1.3 / len(anterior_inputs))
    for source in posterior_inputs:
        edge(source, posterior, 1.3 / len(posterior_inputs))

    high_memory = latch()
    low_memory = latch()
    swap_memory = latch()
    burst_memory = latch()
    direction_memory = latch()
    set_latch(high_memory, cue_a[0])
    set_latch(low_memory, cue_a[1])
    set_latch(swap_memory, cue_b[1])
    keep_reset = relay(cue_b[0], -1)
    reset_latch(swap_memory, keep_reset)
    posterior_reset = relay(posterior, -1)
    reset_latch(burst_memory, posterior_reset)

    delayed_touch = anterior
    for stage in range(20):
        next_stage = cell(1, tau=100.0, theta=-45.0)
        edge(delayed_touch, next_stage, 1.0)
        delayed_touch = next_stage
    burst_coincidence = conjunction(anterior, delayed_touch)
    set_latch(burst_memory, burst_coincidence)

    low_mode = cell(1)
    edge(low_memory[0], low_mode, 1.3)
    edge(burst_memory[0], low_mode, 1.3)
    low_inhibition = relay(low_mode, -1)
    high_mode = cell(1)
    edge(high_memory[0], high_mode, 1.3)
    edge(low_inhibition, high_mode, 2.0)
    cue_present = cell(-1)
    edge(high_memory[0], cue_present, 1.3)
    edge(low_memory[0], cue_present, 1.3)

    salt_ports = []
    salt_copied = []
    for value in context['idx_salt']:
        index = int(value)
        configure(index, tau=200.0, leak=-60.0, theta=-48.0, beta=0.12)
        parameters['input_gain'][index] = 60.0
        if fixed[index] == 0:
            signs[index] = -1
        if signs[index] == -1:
            salt_ports.append(index)
            salt_copied.append(False)
        else:
            copy = cell(-1, tau=20.0, theta=-45.0, beta=0.12)
            edge(index, copy, 1.0)
            salt_ports.append(copy)
            salt_copied.append(True)

    def salt_level(side, amount):
        voltage = -60.0 + 60.0 * amount
        release = 1.0 / (1.0 + np.exp(-0.12 * (voltage + 48.0)))
        if salt_copied[side]:
            voltage = -65.0 / (1.0 + release)
            release = 1.0 / (1.0 + np.exp(-0.12 * (voltage + 45.0)))
        return float(release)

    def low_signal(side, amount, cued_amount=None):
        detector = cell(1, tau=180.0, leak=-35.0, theta=-45.0, beta=0.8, bias=15.0)
        level = salt_level(side, amount)
        edge(salt_ports[side], detector, (25.0 / 35.0) / level)
        if cued_amount is not None:
            cued_level = salt_level(side, cued_amount)
            edge(cue_present, detector, (25.0 / 35.0) * (1.0 - cued_level / level))
        sharp = cell(1, theta=-65.0 / 1.65)
        edge(detector, sharp, 1.3)
        return sharp

    high_upper = low_signal(1, 0.20 * (1.0 - 0.80))
    high_lower = low_signal(0, 0.20 * 0.78)
    low_upper = low_signal(1, 0.20 * (1.0 - 0.22))
    low_lower = low_signal(0, 0.20 * 0.20)
    set_high_direction = conjunction(high_upper, high_mode)
    reset_high_direction = conjunction(high_lower, high_mode)
    set_low_direction = conjunction(low_upper, low_mode)
    reset_low_direction = conjunction(low_lower, low_mode)
    set_latch(direction_memory, set_high_direction)
    set_latch(direction_memory, set_low_direction)
    direction_reset = cell(-1)
    edge(reset_high_direction, direction_reset, 1.3)
    edge(reset_low_direction, direction_reset, 1.3)
    reset_latch(direction_memory, direction_reset)
    direction_inhibition = relay(direction_memory[0], -1)

    uphill_poor = low_signal(0, 0.45, 0.32)
    downhill_poor = low_signal(1, 0.32)
    attraction_turn = cell(1)
    edge(uphill_poor, attraction_turn, 1.3)
    edge(direction_inhibition, attraction_turn, 2.0)
    repulsion_turn = conjunction(downhill_poor, direction_memory[0])

    swap_inhibition = relay(swap_memory[0], -1)
    anterior_keep = cell(1)
    posterior_keep = cell(1)
    edge(anterior, anterior_keep, 1.3)
    edge(posterior, posterior_keep, 1.3)
    edge(swap_inhibition, anterior_keep, 2.0)
    edge(swap_inhibition, posterior_keep, 2.0)
    anterior_swap = conjunction(anterior, swap_memory[0])
    posterior_swap = conjunction(posterior, swap_memory[0])
    reverse = cell(1)
    accelerate = cell(1)
    edge(anterior_keep, reverse, 1.3)
    edge(posterior_swap, reverse, 1.3)
    edge(posterior_keep, accelerate, 1.3)
    edge(anterior_swap, accelerate, 1.3)
    reverse_inhibition = relay(reverse, -1)
    accelerate_inhibition = relay(accelerate, -1)

    turn = cell(1)
    edge(attraction_turn, turn, 1.3)
    edge(repulsion_turn, turn, 1.3)
    edge(reverse_inhibition, turn, 2.0)
    edge(accelerate_inhibition, turn, 2.0)
    turn_inhibition = relay(turn, -1)

    patterns = [np.full(n, 0.5) for pattern in range(4)]
    separate = sum(len(group) for group in motor_groups) == len(motor_indices)
    if separate:
        for index in motor_groups[0]:
            patterns[0][index] = 0.80
            patterns[1][index] = 0.80
            patterns[2][index] = 0.02
            patterns[3][index] = 0.99
        for index in motor_groups[1]:
            patterns[0][index] = 0.10
            patterns[1][index] = 0.10
            patterns[2][index] = 0.98
            patterns[3][index] = 0.01
        for index in motor_groups[2]:
            patterns[0][index] = 0.005
            patterns[1][index] = 0.995
            patterns[2][index] = 0.005
            patterns[3][index] = 0.005
        for index in motor_groups[3]:
            for pattern in patterns:
                pattern[index] = 0.005
    else:
        speed_axis = np.zeros(n)
        head_axis = np.zeros(n)
        for index in motor_groups[0]:
            speed_axis[index] = speed_axis[index] + 1.0 / len(motor_groups[0])
        for index in motor_groups[1]:
            speed_axis[index] = speed_axis[index] - 1.0 / len(motor_groups[1])
        for index in motor_groups[2]:
            head_axis[index] = head_axis[index] + 1.0 / len(motor_groups[2])
        for index in motor_groups[3]:
            head_axis[index] = head_axis[index] - 1.0 / len(motor_groups[3])
        speed_norm = float(np.sum(speed_axis * speed_axis))
        head_norm = float(np.sum(head_axis * head_axis))
        cross = float(np.sum(speed_axis * head_axis))
        determinant = speed_norm * head_norm - cross * cross
        desired_speed = [0.70, 0.70, -0.95, 0.98]
        desired_head = [0.0, 0.98, 0.0, 0.0]
        for position in range(4):
            if determinant > 0.000000000001:
                speed_scale = (desired_speed[position] * head_norm - desired_head[position] * cross) / determinant
                head_scale = (desired_head[position] * speed_norm - desired_speed[position] * cross) / determinant
            else:
                speed_scale = desired_speed[position] / max(speed_norm, 0.000000001)
                head_scale = 0.0
            patterns[position] = np.clip(0.5 + speed_scale * speed_axis + head_scale * head_axis, 0.005, 0.995)

    commands = [(turn, turn_inhibition), (reverse, reverse_inhibition), (accelerate, accelerate_inhibition)]
    for index in motor_indices:
        baseline_release = float(patterns[0][index])
        baseline_voltage = -45.0 + float(np.log(baseline_release / (1.0 - baseline_release))) / 0.25
        leak = min(-35.0, max(-75.0, baseline_voltage))
        configure(index, tau=20.0, leak=leak, theta=-45.0, beta=0.25, bias=baseline_voltage - leak)
        for position in range(3):
            target_release = float(patterns[position + 1][index])
            target_voltage = -45.0 + float(np.log(target_release / (1.0 - target_release))) / 0.25
            if target_voltage > baseline_voltage:
                edge(commands[position][0], index, baseline_voltage / target_voltage - 1.0)
            elif target_voltage < baseline_voltage:
                edge(commands[position][1], index, (baseline_voltage - target_voltage) / (80.0 + target_voltage))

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
