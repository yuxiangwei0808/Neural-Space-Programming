def build(context):
    n = 1024
    kind = np.full(n, 'graded')
    signs = np.ones(n, dtype=np.int8)
    parameters = {
        'rest': np.full(n, -65.0),
        'reset': np.full(n, -70.0),
        'threshold': np.full(n, -50.0),
        'tau_m': np.full(n, 20.0),
        'tau_e': np.full(n, 20.0),
        'tau_i': np.full(n, 20.0),
        'tau_a': np.full(n, 100.0),
        'adapt_jump': np.zeros(n),
        'refractory': np.full(n, 2.0),
        'input_weight': np.zeros(n),
        'graded_gain': np.zeros(n)
    }
    matrix = np.zeros((n, n))

    def configure(cells, rest, threshold, membrane, excitation, inhibition, gain):
        parameters['rest'][cells] = rest
        parameters['threshold'][cells] = threshold
        parameters['tau_m'][cells] = membrane
        parameters['tau_e'][cells] = excitation
        parameters['tau_i'][cells] = inhibition
        parameters['graded_gain'][cells] = gain

    def wire(origins, targets, magnitude):
        if magnitude > 0.0:
            for origin in origins:
                for target in targets:
                    if origin != target:
                        matrix[origin, target] += magnitude

    angle_cells = list(range(84))
    velocity_cells = list(range(84, 168))
    motor_cells = list(range(234, 402))
    odor_cells = list(range(180, 226))
    event_cells = list(range(168, 180)) + list(range(226, 234))
    configure(angle_cells, -60.0, -57.0, 20.0, 20.0, 20.0, 5.0)
    configure(velocity_cells, -60.0, -57.0, 20.0, 20.0, 20.0, 5.0)
    parameters['input_weight'][angle_cells] = 0.15
    parameters['input_weight'][velocity_cells] = 0.15
    configure(odor_cells, -60.0, -57.0, 80.0, 20.0, 20.0, 20.0)
    parameters['input_weight'][odor_cells] = 0.20
    configure(event_cells, -60.0, -45.0, 5.0, 1.0, 20.0, 0.0)
    kind[event_cells] = 'spike'
    parameters['reset'][event_cells] = -65.0
    parameters['refractory'][event_cells] = 3.0
    parameters['input_weight'][event_cells] = 5.0
    configure(motor_cells, -60.0, -57.0, 5.0, 20.0, 20.0, 10.0)

    cursor = 402
    tonic = list(range(cursor, cursor + 8))
    cursor += 8
    tonic_i = list(range(cursor, cursor + 8))
    cursor += 8
    configure(tonic, -60.0, -57.0, 10.0, 20.0, 20.0, 100.0)
    configure(tonic_i, -60.0, -57.0, 10.0, 20.0, 20.0, 100.0)
    signs[tonic_i] = -1
    wire(angle_cells, tonic, 0.003)
    wire(tonic, tonic, 0.020)
    wire(tonic, tonic_i, 0.020)
    tonic_emission = 8.0 * 300.0 * 0.020
    wire(tonic, odor_cells, 0.15 / tonic_emission)

    ring = []
    phase_e = [[], []]
    phase_i = [[], []]
    phase_tonic_emission = 8.0 * 300.0 * 0.016
    for phase in range(3):
        cells = list(range(cursor, cursor + 8))
        cursor += 8
        ring.append(cells)
        signs[cells] = -1
        configure(cells, -60.0, -55.0, 65.0, 16.0, 40.0, 30.0)
        wire(tonic, cells, 0.30 / phase_tonic_emission)
        for side in range(2):
            excitatory = list(range(cursor, cursor + 8))
            cursor += 8
            inhibitory = list(range(cursor, cursor + 8))
            cursor += 8
            phase_e[side].append(excitatory)
            phase_i[side].append(inhibitory)
            signs[inhibitory] = -1
            configure(excitatory + inhibitory, -60.0, -55.0, 65.0, 16.0, 40.0, 30.0)
            wire(tonic, excitatory + inhibitory, 0.30 / phase_tonic_emission)
    for phase in range(3):
        following = (phase + 1) % 3
        wire(ring[phase], ring[following], 0.0175)
        for side in range(2):
            wire(ring[phase], phase_e[side][following] + phase_i[side][following], 0.0175)

    carrier = context['odor_profile_carrier']
    odor_baseline = 20.0 * (57.0 - 60.0 / (1.15 + 150.0 * carrier * 0.20 * 0.020))
    cue_channels = [[6, 13, 17, 20], [10, 15, 21, 22]]
    source_channels = [[4, 8, 11, 18], [2, 3, 7, 19]]
    memory_e = []
    memory_i = []
    memory_rates = []
    memory_input_weight = 0.016
    memory_recurrence_weight = 0.0265
    memory_recurrence = 11.0 * memory_recurrence_weight * 0.020
    for target in range(2):
        cells = list(range(cursor, cursor + 12))
        cursor += 12
        memory_e.append(cells)
        configure(cells, -65.0, -50.0, 80.0, 20.0, 20.0, 10.0)
        cells = list(range(cursor, cursor + 6))
        cursor += 6
        memory_i.append(cells)
        signs[cells] = -1
        configure(cells, -60.0, -55.0, 10.0, 20.0, 20.0, 20.0)
        baseline_input = 0.0
        inputs = []
        for channel in cue_channels[target]:
            baseline_input += 2.0 * float(odor_baseline[channel])
            inputs.append(180 + channel)
            inputs.append(203 + channel)
        baseline_ge = baseline_input * memory_input_weight * 0.020
        baseline_gi = (53.0 * (1.0 + baseline_ge) - 65.0) / 27.0
        wire(inputs, memory_e[target], memory_input_weight)
        wire(tonic_i, memory_e[target], baseline_gi / tonic_emission)
        wire(memory_e[target], memory_e[target], memory_recurrence_weight)
        wire(memory_e[target], memory_i[target], 0.015)
        total = 1.0 + baseline_ge + baseline_gi
        numerator = 65.0 + 80.0 * baseline_gi
        linear = total - 500.0 * memory_recurrence
        constant = 10.0 * numerator - 500.0 * total
        discriminant = linear * linear - 4.0 * memory_recurrence * constant
        high_rate = (-linear + np.sqrt(max(0.0, discriminant))) / (2.0 * memory_recurrence)
        memory_rates.append(min(300.0, high_rate))
    for target in range(2):
        wire(memory_i[target], memory_e[1 - target], 0.020)

    chemical_e = [[], []]
    chemical_i = [[], []]
    chemical_weight = 0.080
    memory_chemical_weight = 0.0034
    for target in range(2):
        source_baseline = 0.0
        for channel in source_channels[target]:
            source_baseline += float(odor_baseline[channel])
        source_ge = source_baseline * chemical_weight * 0.020
        memory_ge = 12.0 * memory_rates[target] * memory_chemical_weight * 0.020
        chemical_bias = (55.5 * (1.0 + source_ge + memory_ge) - 60.0) / 24.5
        for side in range(2):
            excitatory = list(range(cursor, cursor + 32))
            cursor += 32
            inhibitory = list(range(cursor, cursor + 32))
            cursor += 32
            chemical_e[target].append(excitatory)
            chemical_i[target].append(inhibitory)
            signs[inhibitory] = -1
            cells = excitatory + inhibitory
            configure(cells, -60.0, -55.0, 80.0, 20.0, 20.0, 20.0)
            inputs = []
            for channel in source_channels[target]:
                inputs.append(180 + 23 * side + channel)
            wire(inputs, cells, chemical_weight)
            wire(tonic_i, cells, chemical_bias / tonic_emission)
            wire(memory_e[target], cells, memory_chemical_weight)
            wire(memory_i[1 - target], cells, 0.030)

    turn_e = []
    turn_i = []
    comparison_weight = 0.015
    for direction in range(2):
        excitatory = list(range(cursor, cursor + 16))
        cursor += 16
        inhibitory = list(range(cursor, cursor + 16))
        cursor += 16
        turn_e.append(excitatory)
        turn_i.append(inhibitory)
        signs[inhibitory] = -1
        cells = excitatory + inhibitory
        configure(cells, -60.0, -55.0, 80.0, 20.0, 20.0, 30.0)
        wire(tonic, cells, 0.090 / tonic_emission)
        for target in range(2):
            wire(chemical_e[target][direction], cells, comparison_weight)
            wire(chemical_i[target][1 - direction], cells, comparison_weight * 55.0 / 25.0)

    approach_brake = list(range(cursor, cursor + 16))
    cursor += 16
    signs[approach_brake] = -1
    configure(approach_brake, -60.0, -45.0, 80.0, 20.0, 50.0, 60.0)
    brake_weight = 0.005
    brake_threshold_ge = 64.0 * 65.0 * 0.020 * brake_weight
    brake_bias = (45.0 * (1.0 + brake_threshold_ge) - 60.0) / 35.0
    wire(tonic_i, approach_brake, brake_bias / tonic_emission)
    for target in range(2):
        for side in range(2):
            wire(chemical_e[target][side], approach_brake, brake_weight)
    for direction in range(2):
        wire(approach_brake, turn_e[direction] + turn_i[direction], 0.010)

    arrest = list(range(cursor, cursor + 18))
    cursor += 18
    arrest_e = arrest[:9]
    arrest_i = arrest[9:]
    signs[arrest_i] = -1
    configure(arrest, -60.0, -55.0, 10.0, 20.0, 20.0, 25.0)
    wire(list(range(226, 234)), arrest, 0.050)
    for direction in range(2):
        wire(arrest_i, turn_e[direction] + turn_i[direction], 0.040)

    horizontal_e = [[], []]
    horizontal_i = [[], []]
    for phase in range(3):
        for side in range(2):
            excitatory = list(range(cursor, cursor + 8))
            cursor += 8
            inhibitory = list(range(cursor, cursor + 8))
            cursor += 8
            horizontal_e[side].append(excitatory)
            horizontal_i[side].append(inhibitory)
            signs[inhibitory] = -1
            cells = excitatory + inhibitory
            configure(cells, -60.0, -55.0, 65.0, 16.0, 40.0, 30.0)
            wire(tonic, cells, 0.30 / phase_tonic_emission)
            wire(ring[(phase + 2) % 3], cells, 0.0175)
    for side in range(2):
        for phase in range(3):
            cells = phase_e[side][phase] + phase_i[side][phase] + horizontal_e[side][phase] + horizontal_i[side][phase]
            wire(arrest_i, cells, 0.0875)
            wire(approach_brake, cells, 0.0175)
    for direction in range(2):
        for phase in range(3):
            opposite = horizontal_e[1 - direction][phase] + horizontal_i[1 - direction][phase]
            same = horizontal_e[direction][phase] + horizontal_i[direction][phase]
            wire(turn_e[direction], opposite, 0.003125)
            wire(turn_i[direction], same, 0.006875)

    pools = context['motor_pool_cells']
    motor_ge = 0.28
    motor_slope = 10.0 * 60.0 / ((1.0 + motor_ge) ** 2)
    motor_conversion = 1.0 / (0.15 * motor_slope * 0.020)
    motor_ratio = 60.0 / (80.0 * (1.0 + motor_ge) - 60.0)
    sensory_ge = 40.0 * 0.15 * 0.020
    sensory_baseline = 5.0 * (57.0 - 60.0 / (1.0 + sensory_ge))
    sensory_angle_slope = 5.0 * 60.0 * 60.0 * 0.15 * 0.020 / ((1.0 + sensory_ge) ** 2)
    angle_weight = 0.120
    velocity_weight = 0.300
    feedback_ge = 0.020 * (angle_weight + velocity_weight) * sensory_baseline
    wire(tonic, motor_cells, (motor_ge - feedback_ge) / tonic_emission)
    feedback_stiffness = 0.15 * motor_slope * 0.020 * angle_weight * 2.0 * sensory_angle_slope
    stiffness = 10.0 + feedback_stiffness
    for actuator in range(42):
        positive = pools[2 * actuator]
        negative = pools[2 * actuator + 1]
        wire([2 * actuator + 1], positive, angle_weight)
        wire([2 * actuator], negative, angle_weight)
        wire([84 + 2 * actuator + 1], positive, velocity_weight)
        wire([84 + 2 * actuator], negative, velocity_weight)

    def command(excitatory, inhibitory, positive, negative, torque, emission):
        magnitude = abs(torque) * motor_conversion / (2.0 * emission)
        if torque >= 0.0:
            wire(excitatory, positive, magnitude)
            wire(inhibitory, negative, magnitude * motor_ratio)
        else:
            wire(excitatory, negative, magnitude)
            wire(inhibitory, positive, magnitude * motor_ratio)

    body_weight = float(context['body_weight_uN'])
    horizontal = 0.48
    vertical = 0.32
    standing_height = 1.46
    phase_emission = 8.0 * 240.0
    leg_phases = [0, 1, 2, 2, 0, 1]
    load_fractions = np.array([0.09, 0.18, 0.23, 0.09, 0.18, 0.23])
    feet = context['neutral_foot_positions_body_mm']
    displacement_x = np.zeros((6, 7))
    displacement_z = np.zeros((6, 7))
    extensions = np.zeros(6)
    leg_scales = np.ones(6)
    horizontal_positions = np.zeros((3, 6))

    for leg in range(6):
        jacobian = context['foot_jacobian_mm_per_rad'][leg, :, 7 * leg:7 * leg + 7]
        xrow = jacobian[0]
        yrow = jacobian[1]
        zrow = jacobian[2]
        a = float(np.sum(xrow * xrow))
        b = float(np.sum(xrow * yrow))
        c = float(np.sum(yrow * yrow))
        d = float(np.sum(xrow * zrow))
        e = float(np.sum(zrow * zrow))
        f = float(np.sum(yrow * zrow))
        determinant = a * (c * e - f * f) - b * (b * e - d * f) + d * (b * f - c * d)
        inverse_xx = (c * e - f * f) / determinant
        inverse_xy = (d * f - b * e) / determinant
        inverse_xz = (b * f - c * d) / determinant
        inverse_yz = (b * d - a * f) / determinant
        inverse_zz = (a * c - b * b) / determinant
        dx = inverse_xx * xrow + inverse_xy * yrow + inverse_xz * zrow
        dz = inverse_xz * xrow + inverse_yz * yrow + inverse_zz * zrow
        extension = standing_height + float(feet[leg, 2])
        early_stance = 0.25 * horizontal * dx - extension * dz
        late_stance = -0.90 * horizontal * dx - extension * dz
        swing = 0.65 * horizontal * dx + (vertical - extension) * dz
        excursions = np.maximum(np.maximum(np.abs(early_stance), np.abs(late_stance)), np.abs(swing))
        scale = min(1.0, 0.55 / max(0.001, float(np.max(excursions))))
        displacement_x[leg] = dx * scale
        displacement_z[leg] = dz * scale
        extensions[leg] = extension
        leg_scales[leg] = scale
        for phase in range(3):
            coefficient = -0.90
            if phase == leg_phases[leg]:
                coefficient = 0.65
            if phase == (leg_phases[leg] + 2) % 3:
                coefficient = 0.25
            horizontal_positions[phase, leg] = coefficient * horizontal * scale

    support_loads = np.zeros((3, 6))
    centre_x = float(np.sum(load_fractions * feet[:, 0]))
    centre_y = float(np.sum(load_fractions * feet[:, 1]))
    for phase in range(3):
        active = []
        for leg in range(6):
            if leg_phases[leg] != phase:
                active.append(leg)
        base = load_fractions[active]
        foot_x = feet[active, 0] + horizontal_positions[phase, active]
        foot_y = feet[active, 1]
        s0 = float(np.sum(base))
        sx = float(np.sum(base * foot_x))
        sy = float(np.sum(base * foot_y))
        sxx = float(np.sum(base * foot_x * foot_x))
        sxy = float(np.sum(base * foot_x * foot_y))
        syy = float(np.sum(base * foot_y * foot_y))
        determinant = s0 * (sxx * syy - sxy * sxy) - sx * (sx * syy - sy * sxy) + sy * (sx * sxy - sy * sxx)
        alpha = ((sxx * syy - sxy * sxy) + (sy * sxy - sx * syy) * centre_x + (sx * sxy - sy * sxx) * centre_y) / determinant
        beta = ((sy * sxy - sx * syy) + (s0 * syy - sy * sy) * centre_x + (sx * sy - s0 * sxy) * centre_y) / determinant
        gamma = ((sx * sxy - sy * sxx) + (sx * sy - s0 * sxy) * centre_x + (s0 * sxx - sx * sx) * centre_y) / determinant
        loads = np.clip(base * (alpha + beta * foot_x + gamma * foot_y), 0.02, 0.80)
        loads = loads / np.sum(loads)
        for index in range(len(active)):
            support_loads[phase, active[index]] = loads[index]

    for leg in range(6):
        jacobian = context['foot_jacobian_mm_per_rad'][leg, :, 7 * leg:7 * leg + 7]
        zrow = jacobian[2]
        side = 0
        if leg >= 3:
            side = 1
        lift_phase = leg_phases[leg]
        for joint in range(7):
            actuator = 7 * leg + joint
            positive = pools[2 * actuator]
            negative = pools[2 * actuator + 1]
            load = -float(zrow[joint]) * body_weight * float(load_fractions[leg])
            dx = float(displacement_x[leg, joint])
            dz = float(displacement_z[leg, joint])
            baseline = load - stiffness * float(extensions[leg]) * dz
            command(tonic, tonic_i, positive, negative, baseline, 8.0 * 300.0)
            holding_torque = load - 10.0 * float(extensions[leg]) * dz
            for direction in range(2):
                motor_voltage = -47.0 + (1.0 - 2.0 * direction) * holding_torque / 3.0
                shunt_total = 16.0
                holding_ge = shunt_total * (80.0 + motor_voltage) / 80.0
                holding_gi = shunt_total * (-motor_voltage) / 80.0
                holding_pool = pools[2 * actuator + direction]
                wire(arrest_e, holding_pool, holding_ge / (9.0 * 300.0 * 0.020))
                wire(arrest_i, holding_pool, holding_gi / (9.0 * 300.0 * 0.020))
            for phase in range(3):
                vertical_command = -float(zrow[joint]) * body_weight * (float(support_loads[phase, leg]) - float(load_fractions[leg]))
                horizontal_command = -0.90 * stiffness * horizontal * dx
                if phase == lift_phase:
                    vertical_command += stiffness * vertical * dz
                    horizontal_command = 0.65 * stiffness * horizontal * dx
                if phase == (lift_phase + 2) % 3:
                    horizontal_command = 0.25 * stiffness * horizontal * dx
                command(phase_e[side][phase], phase_i[side][phase], positive, negative, vertical_command, phase_emission)
                command(horizontal_e[side][phase], horizontal_i[side][phase], positive, negative, horizontal_command, phase_emission)

    sources, destinations = np.nonzero(matrix)
    return {
        'kind': kind,
        'signs': signs,
        'parameters': parameters,
        'sources': sources.astype(np.int32),
        'destinations': destinations.astype(np.int32),
        'weights': matrix[sources, destinations]
    }
