def build(context):
    n = 1024
    kind = np.full(n, 'graded')
    signs = np.ones(n, dtype=np.int8)
    p = {
        'rest': np.full(n, -60.0),
        'reset': np.full(n, -65.0),
        'threshold': np.full(n, -55.0),
        'tau_m': np.full(n, 20.0),
        'tau_e': np.full(n, 20.0),
        'tau_i': np.full(n, 20.0),
        'tau_a': np.full(n, 100.0),
        'adapt_jump': np.zeros(n),
        'refractory': np.full(n, 3.0),
        'input_weight': np.zeros(n),
        'graded_gain': np.zeros(n)
    }
    edges = {}

    def add(source, destination, weight):
        source = int(source)
        destination = int(destination)
        if source != destination and weight > 0.0:
            pair = (source, destination)
            edges[pair] = edges.get(pair, 0.0) + float(weight)

    def wire(sources, destinations, weight):
        for source in sources:
            for destination in destinations:
                add(source, destination, weight)

    def configure(cells, threshold, gain, membrane, inhibition=20.0):
        p['threshold'][cells] = threshold
        p['graded_gain'][cells] = gain
        p['tau_m'][cells] = membrane
        p['tau_i'][cells] = inhibition

    sensory = np.arange(234)
    kind[sensory] = 'spike'
    p['rest'][sensory] = -65.0
    p['threshold'][sensory] = -50.0
    p['tau_m'][sensory] = 5.0
    p['tau_e'][sensory] = 1.0
    p['tau_i'][sensory] = 5.0
    p['input_weight'][sensory] = 3.0
    signs[:84] = -1
    signs[226:234] = -1

    angles = np.arange(84)
    velocities = np.arange(84, 168)
    for cells in (angles, velocities):
        kind[cells] = 'graded'
        p['rest'][cells] = -60.0
        configure(cells, -57.0, 10.0, 20.0)
        p['tau_e'][cells] = 20.0
        p['input_weight'][cells] = 0.15

    tonic = np.arange(402, 410)
    configure(tonic, -55.0, 50.0, 5.0)
    wire(velocities, tonic, 0.01)

    def bias(cells, conductance):
        wire(tonic, cells, conductance / 48.0)

    source_glomeruli = [[1, 4, 5, 8, 11, 18], [0, 2, 3, 7, 9, 19]]
    source_contrast = np.abs(context['odor_profile_A'] - context['odor_profile_B'])
    reference_contrast = sum(float(source_contrast[g]) for g in (4, 8, 11, 18))
    odor_receptors = []
    for antenna in (180, 203):
        for identity in range(2):
            cells = np.array([antenna + g for g in source_glomeruli[identity]], dtype=np.int32)
            for cell in cells:
                odor_receptors.append(int(cell))
            kind[cells] = 'graded'
            p['rest'][cells] = -60.0
            configure(cells, -57.0, 10.0, 80.0)
            p['tau_e'][cells] = 20.0
            p['input_weight'][cells] = 0.20
            bias(cells, 0.10)

    ring = [np.arange(410 + 12 * k, 422 + 12 * k) for k in range(3)]
    for k in range(3):
        configure(ring[k], -50.0, 50.0, 80.0, 50.0)
        signs[ring[k]] = -1
        bias(ring[k], [0.5004, 0.5000, 0.4996][k])
        wire(ring[k], ring[(k + 1) % 3], 1.2 / 180.0)

    previous = tonic
    for stage in range(3):
        cells = np.arange(966 + 6 * stage, 972 + 6 * stage)
        configure(cells, -57.0, 20.0, 80.0)
        wire(previous, cells, 0.48 / (0.02 * 300.0 * len(previous)))
        previous = cells
    gait_enable = previous

    inverse_inhibition = [np.arange(446 + 8 * k, 454 + 8 * k) for k in range(3)]
    inverse_excitation = [np.arange(984 + 8 * k, 992 + 8 * k) for k in range(3)]
    swing_excitation = [np.arange(470 + 8 * k, 478 + 8 * k) for k in range(3)]
    swing_inhibition = [np.arange(494 + 8 * k, 502 + 8 * k) for k in range(3)]
    eyes = np.arange(226, 234)
    for k in range(3):
        signs[inverse_inhibition[k]] = -1
        signs[swing_inhibition[k]] = -1
        for cells in (inverse_inhibition[k], inverse_excitation[k]):
            configure(cells, -50.0, 20.0, 10.0)
            bias(cells, 0.70)
            wire(ring[k], cells, 0.012)
            wire(eyes, cells, 0.12)
        for cells in (swing_excitation[k], swing_inhibition[k]):
            configure(cells, -50.0, 50.0, 10.0)
            wire(gait_enable, cells, 0.365 / 36.0)
            wire(inverse_inhibition[k], cells, 0.021)
            wire(eyes, cells, 0.12)

    cue = [np.arange(518, 526), np.arange(526, 534)]
    memory = [np.arange(534, 558), np.arange(558, 582)]
    memory_inhibition = [np.arange(582, 590), np.arange(590, 598)]
    gates = [np.arange(598, 606), np.arange(606, 614)]
    cue_glomeruli = [[6, 13, 17, 20], [10, 15, 21, 22]]
    for state in range(2):
        configure(cue[state], -48.0, 40.0, 80.0)
        receptors = [180 + g for g in cue_glomeruli[state]]
        receptors = receptors + [203 + g for g in cue_glomeruli[state]]
        wire(receptors, cue[state], 0.10)
        configure(memory[state], -50.0, 50.0, 30.0, 50.0)
        wire(cue[state], memory[state], 0.015)
        wire(memory[state], memory[state], 0.0024 / (23.0 * 0.02))
        configure(memory_inhibition[state], -50.0, 50.0, 10.0)
        signs[memory_inhibition[state]] = -1
        wire(memory[state], memory_inhibition[state], 0.008)
        wire(memory_inhibition[state], memory[1 - state], 0.015)
        configure(gates[state], -50.0, 50.0, 10.0)
        signs[gates[state]] = -1
        bias(gates[state], 0.50)
        wire(memory_inhibition[state], gates[state], 0.025)

    odor_excitation = []
    odor_inhibition = []
    decoder_total = 60.0 / (57.0 - 100.0 / 10.0)
    decoder_slope = 10.0 * 47.0 / decoder_total
    decoder_recurrence = 0.70 / decoder_slope
    for channel in range(4):
        first = 614 + 32 * channel
        relay = np.arange(first, first + 16)
        relay_excitation = np.arange(first, first + 8)
        filtered = np.arange(first + 16, first + 32)
        excitation = np.arange(first + 16, first + 24)
        inhibition = np.arange(first + 24, first + 32)
        odor_excitation.append(excitation)
        odor_inhibition.append(inhibition)
        signs[first + 8:first + 16] = -1
        signs[inhibition] = -1
        antenna = 180 if channel % 2 == 0 else 203
        identity = channel // 2
        configure(relay, -57.0, 10.0, 80.0)
        receptor_background = 0.0
        contrast_norm = reference_contrast / sum(float(source_contrast[g]) ** 2 for g in source_glomeruli[identity])
        for g in source_glomeruli[identity]:
            carrier_rate = 150.0 * float(context['odor_profile_carrier'][g])
            receptor_total = 1.10 + 0.004 * carrier_rate
            receptor_rate = 10.0 * (57.0 - 60.0 / receptor_total)
            receptor_slope = 2.4 / (receptor_total * receptor_total)
            receptor_weight = 0.0411 * contrast_norm * float(source_contrast[g]) / receptor_slope
            receptor_background = receptor_background + 0.02 * receptor_rate * receptor_weight
            wire([antenna + g], relay, receptor_weight)
        bias(relay, decoder_total - 1.0 - receptor_background - 100.0 * decoder_recurrence)
        for destination in relay:
            available_count = sum(1 for source in relay_excitation if int(source) != int(destination))
            wire(relay_excitation, [destination], decoder_recurrence / (0.02 * available_count))
        configure(filtered, -57.0, 10.0, 80.0)
        bias(filtered, 60.0 / 47.0 - 1.0)
        wire(relay_excitation, filtered, 0.005 / (0.02 * 8.0))
        other_channel = channel + 2 if channel < 2 else channel - 2
        opposite_relay = np.arange(622 + 32 * other_channel, 630 + 32 * other_channel)
        wire(opposite_relay, filtered, (0.005 * 47.0 / 33.0) / (0.02 * 8.0))
        wire(gates[identity], filtered, 0.08)

    steering = [np.arange(742, 774), np.arange(774, 806)]
    steering_excitation = [np.arange(742, 758), np.arange(774, 790)]
    steering_inhibition = [np.arange(758, 774), np.arange(790, 806)]
    for direction in range(2):
        configure(steering[direction], -57.0, 20.0, 80.0)
        signs[steering_inhibition[direction]] = -1
        bias(steering[direction], 60.0 / 54.0 - 1.0)
        for identity in range(2):
            own = 2 * identity + direction
            opposite = 2 * identity + 1 - direction
            wire(odor_excitation[own], steering[direction], 0.10)
            wire(odor_inhibition[opposite], steering[direction], 0.10 * 54.0 / 26.0)
        wire(eyes, steering[direction], 0.12)

    delay_cells = []
    delay_excitation = []
    delay_inhibition = []
    for direction in range(2):
        cell_stages = []
        excitation_stages = []
        inhibition_stages = []
        for stage in range(4):
            first = 806 + 64 * direction + 16 * stage
            cells = np.arange(first, first + 16)
            excitation = np.arange(first, first + 8)
            inhibition = np.arange(first + 8, first + 16)
            cell_stages.append(cells)
            excitation_stages.append(excitation)
            inhibition_stages.append(inhibition)
            configure(cells, -57.0, 20.0, 80.0)
            signs[inhibition] = -1
            bias(cells, 3.0 / 34.0)
            wire(eyes, cells, 0.12)
        delay_cells.append(cell_stages)
        delay_excitation.append(excitation_stages)
        delay_inhibition.append(inhibition_stages)

    delay_slope = 1.0 / 1360.0
    recurrence = 0.40
    for direction in range(2):
        for stage in range(4):
            cells = delay_cells[direction][stage]
            if stage == 0:
                upstream_excitation = steering_excitation[direction]
                upstream_inhibition = steering_inhibition[1 - direction]
            else:
                upstream_excitation = delay_excitation[direction][stage - 1]
                upstream_inhibition = delay_inhibition[1 - direction][stage - 1]
            wire(upstream_excitation, cells, (1.0 - recurrence) * delay_slope / (0.02 * len(upstream_excitation)))
            wire(upstream_inhibition, cells, (1.0 - recurrence) * delay_slope / (0.02 * len(upstream_inhibition)))
            recurrent_excitation = delay_excitation[direction][stage]
            recurrent_inhibition = delay_inhibition[1 - direction][stage]
            for destination in cells:
                available_count = sum(1 for source in recurrent_excitation if int(source) != int(destination))
                wire(recurrent_excitation, [destination], recurrence * delay_slope / (0.02 * available_count))
            wire(recurrent_inhibition, cells, recurrence * delay_slope / (0.02 * len(recurrent_inhibition)))

    approach_brake = np.arange(934, 966)
    configure(approach_brake, -49.0, 100.0, 80.0)
    signs[approach_brake] = -1
    for channel in range(4):
        wire(odor_excitation[channel], approach_brake, 0.0038)
    for k in range(3):
        for cells in (inverse_excitation[k], inverse_inhibition[k], swing_excitation[k], swing_inhibition[k]):
            wire(approach_brake, cells, 0.018)

    motors = np.arange(234, 402)
    configure(motors, -57.0, 10.0, 10.0)
    motor_voltage = np.zeros(84)
    motor_total = np.zeros(84)
    navigation_excitation = np.zeros(84)
    navigation_inhibition = np.zeros(84)
    previous_navigation_excitation = np.zeros(84)
    previous_navigation_inhibition = np.zeros(84)

    def motor_torque(population, actuator, coefficient, reference_rate=300.0, baseline_rate=0.0):
        if abs(coefficient) > 0.000000001:
            excitatory = signs[int(population[0])] > 0
            if excitatory:
                direction = 0 if coefficient > 0.0 else 1
            else:
                direction = 1 if coefficient > 0.0 else 0
            pool = 2 * actuator + direction
            voltage = motor_voltage[pool]
            total = motor_total[pool]
            delta_voltage = abs(coefficient) / 1.5
            if excitatory:
                target_voltage = min(-20.0, voltage + delta_voltage)
                conductance = total * (voltage / target_voltage - 1.0)
                navigation_excitation[pool] = navigation_excitation[pool] + conductance * baseline_rate / reference_rate
            else:
                target_voltage = max(-74.0, voltage - delta_voltage)
                conductance = total * (voltage - target_voltage) / (80.0 + target_voltage)
                navigation_inhibition[pool] = navigation_inhibition[pool] + conductance * baseline_rate / reference_rate
            weight = conductance / (0.02 * reference_rate * len(population))
            targets = [234 + 2 * pool, 235 + 2 * pool]
            wire(population, targets, weight)

    def motor_pair(excitation, inhibition, actuator, coefficient, reference_rate=300.0, baseline_rate=0.0):
        motor_torque(excitation, actuator, 0.5 * coefficient, reference_rate, baseline_rate)
        motor_torque(inhibition, actuator, 0.5 * coefficient, reference_rate, baseline_rate)

    jacobian = context['foot_jacobian_mm_per_rad']
    feet = context['neutral_foot_positions_body_mm']
    support_force = [1.8, 2.3, 3.4]
    leg_phase = [0, 1, 2, 2, 0, 1]
    sensory_rest_rate = 10.0 * (57.0 - 60.0 / 1.12)
    angle_weight = 0.15
    velocity_weight = 0.08
    angle_inhibition = sensory_rest_rate * 0.02 * angle_weight
    velocity_excitation = sensory_rest_rate * 0.02 * velocity_weight
    angle_rate_slope = 10.0 * 60.0 * 0.15 * 0.02 * 60.0 / (1.12 * 1.12)
    inverse_peak_rate = 20.0 * (50.0 - 60.0 / 1.70)

    for leg in range(6):
        position = leg % 3
        phase = leg_phase[leg]
        preceding = (phase + 1) % 3
        following = (phase + 2) % 3
        foot_x = float(feet[leg, 0])
        foot_y = float(feet[leg, 1])
        radius = math.sqrt(foot_x * foot_x + foot_y * foot_y)
        contacts = [168 + 2 * leg, 169 + 2 * leg]
        x = jacobian[leg, 0, 7 * leg:7 * leg + 7]
        y = jacobian[leg, 1, 7 * leg:7 * leg + 7]
        z = jacobian[leg, 2, 7 * leg:7 * leg + 7]
        xx = float(np.sum(x * x))
        xy = float(np.sum(x * y))
        xz = float(np.sum(x * z))
        yy = float(np.sum(y * y))
        yz = float(np.sum(y * z))
        zz = float(np.sum(z * z))
        determinant = xx * (yy * zz - yz * yz) - xy * (xy * zz - yz * xz) + xz * (xy * yz - yy * xz)
        determinant = max(determinant, 0.000001)
        inverse_xx = (yy * zz - yz * yz) / determinant
        inverse_xy = (xz * yz - xy * zz) / determinant
        inverse_xz = (xy * yz - xz * yy) / determinant
        inverse_yz = (xy * xz - xx * yz) / determinant
        inverse_zz = (xx * yy - xy * xy) / determinant
        horizontal_joint = inverse_xx * x + inverse_xy * y + inverse_xz * z
        vertical_joint = inverse_xz * x + inverse_yz * y + inverse_zz * z
        horizontal_target = 0.18 * horizontal_joint
        vertical_target = 0.55 * vertical_joint
        largest_command = float(np.max(np.abs(horizontal_target) + np.abs(vertical_target)))
        trajectory_scale = min(1.0, 0.75 / max(largest_command, 0.000001))
        horizontal_target = trajectory_scale * horizontal_target
        vertical_target = trajectory_scale * vertical_target

        for local in range(7):
            actuator = 7 * leg + local
            jx = float(x[local])
            jy = float(y[local])
            jz = float(z[local])
            standing_torque = -support_force[position] * jz
            inhibitory_slope_sum = 0.0
            for direction in range(2):
                polarity = 1.0 if direction == 0 else -1.0
                desired_rate = 110.0 + polarity * standing_torque / 0.30
                voltage = -57.0 + desired_rate / 10.0
                total = (-60.0 - 80.0 * angle_inhibition) / voltage
                excitation = total - 1.0 - angle_inhibition - velocity_excitation
                pool = 2 * actuator + direction
                motor_voltage[pool] = voltage
                motor_total[pool] = total
                inhibitory_slope_sum = inhibitory_slope_sum + 10.0 * (80.0 + voltage) / total
                cells = [234 + 2 * pool, 235 + 2 * pool]
                bias(cells, excitation)
                wire([2 * actuator + direction], cells, angle_weight)
                wire([84 + 2 * actuator + 1 - direction], cells, velocity_weight)
            stiffness = 10.0 + 0.15 * angle_weight * 0.02 * angle_rate_slope * inhibitory_slope_sum
            lift_torque = stiffness * float(vertical_target[local])
            sweep_torque = stiffness * float(horizontal_target[local])
            motor_pair(swing_excitation[phase], swing_inhibition[phase], actuator, lift_torque)
            motor_pair(inverse_excitation[preceding], inverse_inhibition[preceding], actuator, sweep_torque, inverse_peak_rate)
            motor_pair(inverse_excitation[following], inverse_inhibition[following], actuator, -sweep_torque, inverse_peak_rate)
            motor_torque(contacts, actuator, -0.15 * jz, 100.0)
            turning = (jx * foot_y - jy * foot_x) / radius
            motor_pair(steering_excitation[0], steering_inhibition[0], actuator, 18.0 * turning, 300.0, 60.0)
            motor_pair(steering_excitation[1], steering_inhibition[1], actuator, -18.0 * turning, 300.0, 60.0)
            motor_pair(delay_excitation[0][3], delay_inhibition[0][3], actuator, -11.0 * turning, 300.0, 60.0)
            motor_pair(delay_excitation[1][3], delay_inhibition[1][3], actuator, 11.0 * turning, 300.0, 60.0)
            for direction in range(2):
                pool = 2 * actuator + direction
                voltage = motor_voltage[pool]
                total = motor_total[pool]
                excitation_delta = abs(10.0 * turning) / 1.5
                inhibition_delta = abs(7.5 * turning) / 1.5
                excitation_target = min(-20.0, voltage + excitation_delta)
                inhibition_target = max(-74.0, voltage - inhibition_delta)
                previous_navigation_excitation[pool] = total * (voltage / excitation_target - 1.0) * 40.0 / 300.0
                previous_navigation_inhibition[pool] = total * (voltage - inhibition_target) / (80.0 + inhibition_target) * 35.1 / 300.0

    shunt_inhibition = np.arange(1008, 1024)
    signs[shunt_inhibition] = -1
    configure(shunt_inhibition, -55.0, 50.0, 5.0)
    p['tau_e'][shunt_inhibition] = 1.0
    wire(tonic, shunt_inhibition, 0.8 / 2.4)

    stabilized = np.concatenate((np.arange(168), motors))
    scale = 4.0
    p['tau_m'][stabilized] = p['tau_m'][stabilized] * scale
    p['input_weight'][stabilized] = p['input_weight'][stabilized] * scale
    existing_pairs = list(edges.keys())
    for pair in existing_pairs:
        destination = pair[1]
        if destination < 168 or (destination >= 234 and destination < 402):
            edges[pair] = edges[pair] * scale
    for destination in stabilized:
        extra_excitation = 0.25 * (scale - 1.0)
        extra_inhibition = 0.75 * (scale - 1.0)
        if destination >= 234:
            pool = (int(destination) - 234) // 2
            extra_excitation = extra_excitation - scale * (navigation_excitation[pool] - previous_navigation_excitation[pool])
            extra_inhibition = extra_inhibition - scale * (navigation_inhibition[pool] - previous_navigation_inhibition[pool])
        excitatory_weight = extra_excitation / (0.001 * p['tau_e'][destination] * 300.0 * len(tonic))
        inhibitory_weight = extra_inhibition / (0.001 * p['tau_i'][destination] * 300.0 * len(shunt_inhibition))
        wire(tonic, [destination], excitatory_weight)
        wire(shunt_inhibition, [destination], inhibitory_weight)

    sensory_stabilization = np.array(odor_receptors, dtype=np.int32)
    steering_stabilization = np.concatenate((steering[0], steering[1]))
    for cells, conductance_scale in ((sensory_stabilization, 4.0), (steering_stabilization, 4.0)):
        selected = set(int(cell) for cell in cells)
        p['input_weight'][cells] = p['input_weight'][cells] * conductance_scale
        existing_pairs = list(edges.keys())
        for pair in existing_pairs:
            if pair[1] in selected:
                edges[pair] = edges[pair] * conductance_scale
        for destination in cells:
            extra_excitation = 0.25 * (conductance_scale - 1.0)
            extra_inhibition = 0.75 * (conductance_scale - 1.0)
            excitatory_weight = extra_excitation / (0.001 * p['tau_e'][destination] * 300.0 * len(tonic))
            inhibitory_weight = extra_inhibition / (0.001 * p['tau_i'][destination] * 300.0 * len(shunt_inhibition))
            wire(tonic, [destination], excitatory_weight)
            wire(shunt_inhibition, [destination], inhibitory_weight)

    pairs = list(edges.keys())
    return {
        'kind': kind,
        'signs': signs,
        'parameters': p,
        'sources': np.array([pair[0] for pair in pairs], dtype=np.int32),
        'destinations': np.array([pair[1] for pair in pairs], dtype=np.int32),
        'weights': np.array([edges[pair] for pair in pairs], dtype=np.float64)
    }
