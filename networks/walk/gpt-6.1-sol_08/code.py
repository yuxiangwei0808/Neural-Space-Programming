def build(context):
    n = int(context['n'])
    kind = np.full(n, 'graded')
    signs = np.ones(n, dtype=np.int8)
    defaults = {'rest': -65.0, 'reset': -65.0, 'threshold': -55.0, 'tau_m': 20.0, 'tau_e': 20.0, 'tau_i': 20.0, 'tau_a': 100.0, 'adapt_jump': 0.0, 'refractory': 2.0, 'input_weight': 0.0, 'graded_gain': 0.0}
    parameters = {}
    for name, value in defaults.items():
        parameters[name] = np.full(n, value, dtype=np.float64)
    edges = {}

    def connect(origins, targets, strength):
        if strength > 0.0:
            for target in targets:
                target = int(target)
                count = len(origins) - int(target in origins)
                if count > 0:
                    weight = float(strength) / count
                    for origin in origins:
                        origin = int(origin)
                        if origin != target:
                            pair = (origin, target)
                            edges[pair] = edges.get(pair, 0.0) + weight

    def population(start, width, positive_count):
        cells = np.arange(start, start + width)
        positive = np.arange(start, start + positive_count)
        negative = np.arange(start + positive_count, start + width)
        signs[negative] = -1
        parameters['graded_gain'][cells] = 10.0
        parameters['tau_m'][cells] = 80.0
        return (cells, positive, negative)

    def spike_cells(cells):
        kind[cells] = 'spike'
        parameters['rest'][cells] = -65.0
        parameters['reset'][cells] = -65.0
        parameters['threshold'][cells] = -40.0
        parameters['tau_m'][cells] = 5.0
        parameters['tau_e'][cells] = 1.0
        parameters['tau_i'][cells] = 2.0
        parameters['refractory'][cells] = 2.0
        parameters['graded_gain'][cells] = 0.0

    sensory = np.arange(234)
    spike_cells(sensory)
    parameters['input_weight'][sensory] = 5.0
    eyes = np.arange(226, 234)
    signs[eyes] = -1

    proprio_relays = np.arange(402, 570)
    spike_cells(proprio_relays)
    signs[proprio_relays] = -1
    for index in range(168):
        connect([index], [402 + index], 5.0)

    tonic = population(570, 16, 8)
    parameters['tau_m'][tonic[0]] = 20.0
    parameters['graded_gain'][tonic[0]] = 20.0
    connect(np.arange(84), tonic[0], 1.4)

    balance = 45.0 / 35.0
    oscillator = []
    oscillator_rests = [-62.0, -68.0, -64.0, -66.0]
    for index in range(4):
        group = population(586 + 24 * index, 24, 12)
        oscillator.append(group)
        rest = oscillator_rests[index]
        parameters['rest'][group[0]] = rest
        connect(tonic[1], group[0], (-45.0 - rest) / (45.0 * 6.0))
    routing = [(0, 1, 3, 2), (1, 0, 2, 3), (2, 3, 0, 1), (3, 2, 1, 0)]
    for index, route in enumerate(routing):
        targets = oscillator[index][0]
        connect(oscillator[route[0]][1], targets, 0.14)
        connect(oscillator[route[1]][2], targets, 0.14 * balance)
        connect(oscillator[route[2]][1], targets, 0.18)
        connect(oscillator[route[3]][2], targets, 0.18 * balance)

    memory = []
    cue_glomeruli = [(6, 13, 17, 20), (10, 15, 21, 22)]
    for index in range(2):
        group = population(682 + 32 * index, 32, 20)
        memory.append(group)
        parameters['threshold'][group[0]] = -50.0
        parameters['graded_gain'][group[0]] = 20.0
        cue_inputs = []
        for antenna in range(2):
            for glomerulus in cue_glomeruli[index]:
                cue_inputs.append(180 + 23 * antenna + glomerulus)
        connect(cue_inputs, group[0], 0.90)
        connect(group[1], group[0], 0.25)
    connect(memory[0][2], memory[1][0], 0.25)
    connect(memory[1][2], memory[0][0], 0.25)

    odor_relays = np.arange(746, 792)
    spike_cells(odor_relays)
    signs[odor_relays] = -1
    for index in range(46):
        connect([180 + index], [746 + index], 5.0)

    source_glomeruli = [(4, 8, 11, 18), (2, 3, 7, 19)]
    readouts = []
    odor_balance = 53.5 / 26.5
    readout_bias = (58.0 - 53.5) / 53.5
    for target_type in range(2):
        for antenna in range(2):
            index = 2 * target_type + antenna
            group = population(792 + 12 * index, 12, 6)
            readouts.append(group)
            parameters['rest'][group[0]] = -58.0
            parameters['threshold'][group[0]] = -55.0
            parameters['graded_gain'][group[0]] = 100.0
            connect(tonic[1], group[0], readout_bias / 6.0)
            positive_inputs = []
            negative_inputs = []
            for glomerulus in source_glomeruli[target_type]:
                positive_inputs.append(180 + 23 * antenna + glomerulus)
            for glomerulus in source_glomeruli[1 - target_type]:
                negative_inputs.append(746 + 23 * antenna + glomerulus)
            connect(positive_inputs, group[0], 0.05)
            connect(negative_inputs, group[0], 0.05 * odor_balance)
            connect(memory[1 - target_type][2], group[0], 0.50)

    source_filter = population(840, 16, 8)
    parameters['rest'][source_filter[0]] = -58.0
    parameters['threshold'][source_filter[0]] = -55.0
    parameters['graded_gain'][source_filter[0]] = 50.0
    source_inputs = []
    carrier_opponents = []
    source_carrier = 0.0
    cue_carrier = 0.0
    for target_type in range(2):
        for glomerulus in source_glomeruli[target_type]:
            source_carrier = source_carrier + 150.0 * float(context['odor_profile_carrier'][glomerulus]) / 8.0
        for glomerulus in cue_glomeruli[target_type]:
            cue_carrier = cue_carrier + 150.0 * float(context['odor_profile_carrier'][glomerulus]) / 8.0
        for antenna in range(2):
            for glomerulus in source_glomeruli[target_type]:
                source_inputs.append(180 + 23 * antenna + glomerulus)
            for glomerulus in cue_glomeruli[target_type]:
                carrier_opponents.append(746 + 23 * antenna + glomerulus)
    connect(source_inputs, source_filter[0], 0.25)
    connect(carrier_opponents, source_filter[0], 0.25 * (53.0 / 27.0) * source_carrier / cue_carrier)
    connect(tonic[1], source_filter[0], ((58.0 - 53.0) / 53.0) / 6.0)

    source_gate = population(856, 16, 8)
    parameters['rest'][source_gate[0]] = -58.0
    parameters['threshold'][source_gate[0]] = -55.0
    parameters['graded_gain'][source_gate[0]] = 100.0
    connect(source_filter[2], source_gate[0], 0.50)
    connect(tonic[1], source_gate[0], ((58.0 + 80.0) / 54.0 - 2.0) / 6.0)

    source_slow = np.array([192, 194, 196, 215, 217, 219], dtype=np.int32)
    kind[source_slow] = 'graded'
    signs[source_slow] = -1
    parameters['input_weight'][source_slow] = 0.0
    parameters['rest'][source_slow] = -58.0
    parameters['threshold'][source_slow] = -55.0
    parameters['tau_m'][source_slow] = 80.0
    parameters['tau_e'][source_slow] = 20.0
    parameters['tau_i'][source_slow] = 20.0
    parameters['graded_gain'][source_slow] = 100.0
    connect(source_filter[1], source_slow, 0.10)
    connect(tonic[2], source_slow, 0.43 / 6.0)

    source_brakes = []
    source_profiles = [context['odor_profile_A'], context['odor_profile_B']]
    for target_type in range(2):
        group = population(168 + 6 * target_type, 6, 3)
        source_brakes.append(group)
        kind[group[0]] = 'graded'
        parameters['input_weight'][group[0]] = 0.0
        parameters['rest'][group[0]] = -55.0
        parameters['threshold'][group[0]] = -52.0
        parameters['tau_e'][group[0]] = 20.0
        parameters['tau_i'][group[0]] = 20.0
        parameters['graded_gain'][group[0]] = 100.0
        target_reference = 0.0
        opponent_reference = 0.0
        for glomerulus in source_glomeruli[target_type]:
            target_reference = target_reference + 150.0 * (0.72 * float(source_profiles[target_type][glomerulus]) + 0.28 * float(context['odor_profile_carrier'][glomerulus])) / 4.0
        for glomerulus in source_glomeruli[1 - target_type]:
            opponent_reference = opponent_reference + 150.0 * (0.72 * float(source_profiles[target_type][glomerulus]) + 0.28 * float(context['odor_profile_carrier'][glomerulus])) / 4.0
        reference_ge = 0.05 * 0.020 * target_reference
        reference_gi = 0.05 * odor_balance * 0.020 * opponent_reference
        reference_voltage = (58.0 + 80.0 * reference_gi) / (1.0 + readout_bias + reference_ge + reference_gi)
        reference_rate = 100.0 * (55.0 - reference_voltage)
        brake_inhibition = (52.0 * 0.004 * reference_rate - 3.0) / 28.0
        target_readouts = []
        for antenna in range(2):
            for cell in readouts[2 * target_type + antenna][1]:
                target_readouts.append(int(cell))
        connect(target_readouts, group[0], 0.20)
        connect(tonic[2], group[0], brake_inhibition / 6.0)
        connect(memory[1 - target_type][2], group[0], 0.40)
        connect(group[1], group[0], 0.10)

    steering = []
    steering_inhibition = 0.20
    steering_excitation = (58.0 + 80.0 * (0.792 + steering_inhibition)) / 55.35 - (1.0 + 0.36 + 0.792 + steering_inhibition)
    for side in range(2):
        group = population(1000 + 12 * side, 12, 6)
        steering.append(group)
        parameters['rest'][group[0]] = -58.0
        parameters['threshold'][group[0]] = -55.0
        parameters['graded_gain'][group[0]] = 50.0
        connect(tonic[2], group[0], steering_inhibition / 6.0)
        connect(memory[0][1], group[0], steering_excitation / 6.0)
        connect(memory[1][1], group[0], steering_excitation / 6.0)
        connect(source_gate[2], group[0], 0.12)
        for target_type in range(2):
            connect(readouts[2 * target_type + side][1], group[0], 0.12)
            connect(readouts[2 * target_type + 1 - side][2], group[0], 0.264)

    premotor = []
    for side in range(2):
        for polarity in range(2):
            group = population(872 + 40 * side + 20 * polarity, 20, 10)
            premotor.append(group)
            parameters['tau_m'][group[0]] = 10.0
            connect(tonic[1], group[0], 0.30 / 6.0)
            connect(oscillator[polarity][1], group[0], 0.16)
            connect(oscillator[1 - polarity][2], group[0], 0.16 * 50.0 / 30.0)
            connect(steering[side][2], group[0], 0.50)
            connect(source_slow, group[0], 0.10)
            connect(eyes, group[0], 4.0)
            for brake in source_brakes:
                connect(brake[2], group[0], 1.0)

    vertical = []
    for polarity in range(2):
        group = population(952 + 24 * polarity, 24, 12)
        vertical.append(group)
        parameters['tau_m'][group[0]] = 10.0
        connect(tonic[1], group[0], 0.30 / 6.0)
        connect(oscillator[2 + polarity][1], group[0], 0.16)
        connect(oscillator[3 - polarity][2], group[0], 0.16 * 50.0 / 30.0)
        connect(eyes, group[0], 4.0)
        for brake in source_brakes:
            connect(brake[2], group[0], 1.0)

    motor = np.arange(234, 402)
    parameters['rest'][motor] = -58.0
    parameters['threshold'][motor] = -55.0
    parameters['graded_gain'][motor] = 10.0
    parameters['tau_m'][motor] = 10.0
    parameters['tau_e'][motor] = 20.0
    parameters['tau_i'][motor] = 20.0
    motor_scale = 1.0
    position_weight = 0.30
    velocity_weight = 0.44
    connect(tonic[1], motor, motor_scale * ((58.0 - 45.0) / 45.0) / 6.0)

    def push(positive_sources, negative_sources, positive_targets, negative_targets, strength):
        if strength > 0.0:
            connect(positive_sources, positive_targets, motor_scale * strength)
            connect(negative_sources, negative_targets, motor_scale * balance * strength)
        if strength < 0.0:
            connect(positive_sources, negative_targets, -motor_scale * strength)
            connect(negative_sources, positive_targets, -motor_scale * balance * strength)

    pools = context['motor_pool_cells']
    jacobian = context['foot_jacobian_mm_per_rad']
    feet = context['neutral_foot_positions_body_mm']
    body_weight = float(context['body_weight_uN'])
    full_load = np.zeros(6)
    for tripod in [(0, 4, 2), (3, 1, 5)]:
        first = tripod[0]
        second = tripod[1]
        third = tripod[2]
        x0 = float(feet[first, 0])
        y0 = float(feet[first, 1])
        x1 = float(feet[second, 0])
        y1 = float(feet[second, 1])
        x2 = float(feet[third, 0])
        y2 = float(feet[third, 1])
        determinant = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        first_share = ((y1 - y2) * (-x2) + (x2 - x1) * (-y2)) / determinant
        second_share = ((y2 - y0) * (-x2) + (x0 - x2) * (-y2)) / determinant
        third_share = 1.0 - first_share - second_share
        full_load[first] = body_weight * first_share
        full_load[second] = body_weight * second_share
        full_load[third] = body_weight * third_share

    base_denominator = 58.0 / 45.0 + 0.8 * (1.0 + balance) * (position_weight + velocity_weight)
    feedback_numerator = 324.0 * position_weight
    standing_conductance = 3.0 * (1.0 + balance)

    for leg in range(6):
        block = jacobian[leg, :, 7 * leg:7 * leg + 7]
        jx = block[0]
        jy = block[1]
        jz = block[2]
        a = float(np.sum(jx * jx)) + 0.01
        b = float(np.sum(jx * jy))
        c = float(np.sum(jx * jz))
        d = float(np.sum(jy * jy)) + 0.01
        e = float(np.sum(jy * jz))
        f = float(np.sum(jz * jz)) + 0.01
        determinant = a * (d * f - e * e) - b * (b * f - c * e) + c * (b * e - c * d)
        inverse_x = ((d * f - e * e) * jx + (c * e - b * f) * jy + (b * e - c * d) * jz) / determinant
        inverse_z = ((b * e - c * d) * jx + (b * c - a * e) * jy + (a * d - b * b) * jz) / determinant
        phase = 1.0 if leg in (0, 2, 4) else -1.0
        side = 0 if leg < 3 else 1
        stride_positive = premotor[2 * side]
        stride_negative = premotor[2 * side + 1]

        for local_joint in range(7):
            joint = 7 * leg + local_joint
            positive_targets = pools[2 * joint]
            negative_targets = pools[2 * joint + 1]
            connect([2 * joint + 1], positive_targets, motor_scale * position_weight)
            connect([402 + 2 * joint], positive_targets, motor_scale * balance * position_weight)
            connect([2 * joint], negative_targets, motor_scale * position_weight)
            connect([403 + 2 * joint], negative_targets, motor_scale * balance * position_weight)
            connect([85 + 2 * joint], positive_targets, motor_scale * velocity_weight)
            connect([486 + 2 * joint], positive_targets, motor_scale * balance * velocity_weight)
            connect([84 + 2 * joint], negative_targets, motor_scale * velocity_weight)
            connect([487 + 2 * joint], negative_targets, motor_scale * balance * velocity_weight)

            x_amplitude = phase * 0.33 * float(inverse_x[local_joint])
            z_amplitude = -phase * 0.22 * float(inverse_z[local_joint])
            standing_angle = -0.14 * float(inverse_z[local_joint])
            gravity_torque = -0.5 * float(full_load[leg]) * float(jz[local_joint])
            command_factor = 4.0 * (abs(x_amplitude) + abs(z_amplitude)) / 594.0 + standing_conductance * abs(standing_angle) / 810.0
            load_factor = 4.0 * abs(gravity_torque) / 594.0 + standing_conductance * abs(gravity_torque) / 810.0
            denominator = (base_denominator + feedback_numerator * command_factor) / (1.0 - 10.0 * command_factor - load_factor)
            stiffness_numerator = 10.0 * denominator + feedback_numerator
            x_strength = stiffness_numerator * x_amplitude / 594.0
            z_strength = (stiffness_numerator * z_amplitude + denominator * phase * gravity_torque) / 594.0
            standing_strength = (stiffness_numerator * standing_angle + denominator * gravity_torque) / 810.0

            push(stride_positive[1], stride_positive[2], positive_targets, negative_targets, x_strength)
            push(stride_negative[1], stride_negative[2], positive_targets, negative_targets, -x_strength)
            push(vertical[0][1], vertical[0][2], positive_targets, negative_targets, z_strength)
            push(vertical[1][1], vertical[1][2], positive_targets, negative_targets, -z_strength)
            push(tonic[1], tonic[2], positive_targets, negative_targets, standing_strength)

    sources = []
    destinations = []
    weights = []
    for pair, weight in edges.items():
        sources.append(pair[0])
        destinations.append(pair[1])
        weights.append(weight)
    return {'kind': kind, 'signs': signs, 'parameters': parameters, 'sources': np.array(sources, dtype=np.int32), 'destinations': np.array(destinations, dtype=np.int32), 'weights': np.array(weights, dtype=np.float64)}
