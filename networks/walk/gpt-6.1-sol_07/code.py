def build(context):
    n = context['n']
    kind = np.full(n, 'graded')
    signs = np.ones(n, dtype=np.int8)
    parameters = {
        'rest': np.full(n, -65.0),
        'reset': np.full(n, -65.0),
        'threshold': np.full(n, -50.0),
        'tau_m': np.full(n, 20.0),
        'tau_e': np.full(n, 5.0),
        'tau_i': np.full(n, 10.0),
        'tau_a': np.full(n, 100.0),
        'adapt_jump': np.zeros(n),
        'refractory': np.full(n, 3.0),
        'input_weight': np.zeros(n),
        'graded_gain': np.zeros(n)
    }
    edges = {}

    def add(source, destination, magnitude):
        if source != destination and magnitude > 0.0:
            pair = (int(source), int(destination))
            edges[pair] = edges.get(pair, 0.0) + float(magnitude)

    def configure(cells, threshold, membrane, excitation, inhibition, gain, polarity, rest=-65.0):
        for cell in cells:
            signs[cell] = polarity
            parameters['rest'][cell] = rest
            parameters['threshold'][cell] = threshold
            parameters['tau_m'][cell] = membrane
            parameters['tau_e'][cell] = excitation
            parameters['tau_i'][cell] = inhibition
            parameters['graded_gain'][cell] = gain

    def tonic(cells, conductance, time_constant):
        magnitude = conductance / (3360.0 * time_constant)
        for target in cells:
            for source in range(84, 168):
                add(source, target, magnitude)

    kind[:234] = 'spike'
    parameters['threshold'][:234] = -45.0
    parameters['tau_m'][:234] = 5.0
    parameters['tau_e'][:234] = 1.0
    parameters['input_weight'][:234] = 8.0
    signs[226:234] = -1

    memories = [list(range(402, 414)), list(range(414, 426))]
    vetoes = [list(range(426, 430)), list(range(430, 434))]
    oscillator_i = []
    oscillator_e = []
    for phase in range(5):
        first = 434 + 24 * phase
        oscillator_i.append(list(range(first, first + 12)))
        oscillator_e.append(list(range(first + 12, first + 24)))

    odor_e = []
    odor_i = []
    for channel in range(4):
        first = 554 + 48 * channel
        odor_e.append(list(range(first, first + 24)))
        odor_i.append(list(range(first + 24, first + 48)))

    steering_e = []
    steering_i = []
    for side in range(2):
        first = 746 + 32 * side
        steering_e.append(list(range(first, first + 16)))
        steering_i.append(list(range(first + 16, first + 32)))

    delayed_e = []
    delayed_i = []
    for layer in range(6):
        layer_e = []
        layer_i = []
        for side in range(2):
            first = 810 + 20 * layer + 10 * side
            layer_e.append(list(range(first, first + 5)))
            layer_i.append(list(range(first + 5, first + 10)))
        delayed_e.append(layer_e)
        delayed_i.append(layer_i)
    brakes = list(range(930, 938))
    arrival_detector = list(range(938, 950))
    arrival_memory = list(range(950, 962))

    cue_glomeruli = [(6, 13, 17, 20), (10, 15, 21, 22)]
    for choice in range(2):
        configure(memories[choice], -47.0, 80.0, 20.0, 50.0, 25.0, 1)
        configure(vetoes[choice], -50.0, 10.0, 20.0, 50.0, 20.0, -1)
        for target in memories[choice]:
            for antenna in (180, 203):
                for glomerulus in cue_glomeruli[choice]:
                    add(antenna + glomerulus, target, 0.12)
            for source in memories[choice]:
                add(source, target, 0.018)
        for target in vetoes[choice]:
            for source in memories[choice]:
                add(source, target, 0.01)
        for source in vetoes[choice]:
            for target in memories[1 - choice]:
                add(source, target, 0.02)

    for phase in range(5):
        configure(oscillator_i[phase], -50.0, 48.0, 20.0, 28.0, 30.0, -1)
        configure(oscillator_e[phase], -50.0, 48.0, 20.0, 28.0, 30.0, 1)
        population = oscillator_i[phase] + oscillator_e[phase]
        tonic(population, 0.65, 0.020)
        for target in population:
            for source in oscillator_i[(phase + 4) % 5]:
                add(source, target, 1.2 / (12.0 * 300.0 * 0.028))
            for source in range(226, 234):
                add(source, target, 0.22)
            for source in brakes:
                add(source, target, 0.10)

    source_glomeruli = [(1, 4, 5, 8, 11, 18), (0, 2, 3, 7, 9, 19)]
    carrier = context['odor_profile_carrier']
    for choice in range(2):
        carrier_drive = 0.035 * 0.020 * 150.0 * sum(
            float(carrier[glomerulus]) for glomerulus in source_glomeruli[choice])
        memory_drive = 63.0 / 53.25 - 1.0 - carrier_drive
        for antenna in range(2):
            channel = 2 * choice + antenna
            configure(odor_e[channel], -57.0, 80.0, 20.0, 20.0, 40.0, 1, -63.0)
            configure(odor_i[channel], -57.0, 80.0, 20.0, 20.0, 40.0, -1, -63.0)
            population = odor_e[channel] + odor_i[channel]
            offset = 180 if antenna == 0 else 203
            for target in population:
                for source in memories[choice]:
                    add(source, target, memory_drive / (12.0 * 300.0 * 0.020))
                for glomerulus in source_glomeruli[choice]:
                    add(offset + glomerulus, target, 0.035)

    comparator_voltage = 56.25
    comparator_rate = 150.0
    comparator_gain = 40.0
    differential_gain = 2.0
    comparator_total = (63.0 / comparator_voltage) / (
        1.0 - 80.0 * comparator_rate * differential_gain /
        (comparator_gain * comparator_voltage * (80.0 - comparator_voltage)))
    comparator_excitation = differential_gain * comparator_total / (
        comparator_gain * comparator_voltage)
    comparator_inhibition = differential_gain * comparator_total / (
        comparator_gain * (80.0 - comparator_voltage))
    for side in range(2):
        configure(steering_e[side], -60.0, 40.0, 20.0, 20.0, 40.0, 1, -63.0)
        configure(steering_i[side], -60.0, 40.0, 20.0, 20.0, 40.0, -1, -63.0)
        population = steering_e[side] + steering_i[side]
        tonic(population, 63.0 / comparator_voltage - 1.0, 0.020)
        for target in population:
            for choice in range(2):
                for source in odor_e[2 * choice + side]:
                    add(source, target, comparator_excitation / (24.0 * 0.020))
                for source in odor_i[2 * choice + 1 - side]:
                    add(source, target, comparator_inhibition / (24.0 * 0.020))
            for source in range(226, 234):
                add(source, target, 0.14)
            for source in brakes:
                add(source, target, 0.025)

    relay_voltage = 52.5
    relay_gain = 20.0
    relay_bias = 63.0 / relay_voltage - 1.0
    for layer in range(6):
        relay_differential = 0.70 if layer < 2 else 0.50
        relay_total = (63.0 / relay_voltage) / (
            1.0 - 80.0 * 150.0 * relay_differential /
            (relay_gain * relay_voltage * (80.0 - relay_voltage)))
        relay_excitation = relay_differential * relay_total / (relay_gain * relay_voltage)
        relay_inhibition = relay_differential * relay_total / (relay_gain * (80.0 - relay_voltage))
        for side in range(2):
            configure(delayed_e[layer][side], -60.0, 80.0, 20.0, 20.0, relay_gain, 1, -63.0)
            configure(delayed_i[layer][side], -60.0, 80.0, 20.0, 20.0, relay_gain, -1, -63.0)
            population = delayed_e[layer][side] + delayed_i[layer][side]
            tonic(population, relay_bias, 0.020)
            previous_e = steering_e[side] if layer == 0 else delayed_e[layer - 1][side]
            previous_i = steering_i[1 - side] if layer == 0 else delayed_i[layer - 1][1 - side]
            for target in population:
                for source in previous_e:
                    add(source, target, relay_excitation / (float(len(previous_e)) * 0.020))
                for source in previous_i:
                    add(source, target, relay_inhibition / (float(len(previous_i)) * 0.020))
                for source in range(226, 234):
                    add(source, target, 0.14)
                for source in brakes:
                    add(source, target, 0.025)

    configure(arrival_detector, -60.0, 80.0, 20.0, 20.0, 100.0, 1, -63.0)
    for target in arrival_detector:
        for channel in range(4):
            for source in odor_e[channel]:
                add(source, target, (63.0 / 60.0 - 1.0) / (48.0 * 220.0 * 0.020))

    configure(arrival_memory, -47.0, 80.0, 20.0, 50.0, 25.0, 1)
    for target in arrival_memory:
        for source in arrival_detector:
            add(source, target, 0.04)
        for source in arrival_memory:
            add(source, target, 0.018)

    configure(brakes, -60.0, 80.0, 20.0, 28.0, 100.0, -1, -63.0)
    for target in brakes:
        for source in arrival_memory:
            add(source, target, 0.001)

    limiters = {}
    for leg in range(6):
        for slot, local_joint in enumerate((1, 4, 5, 6)):
            joint = 7 * leg + local_joint
            cells = []
            for direction in range(2):
                cell = 974 + 8 * leg + 2 * slot + direction
                cells.append(cell)
                configure([cell], -55.0, 20.0, 20.0, 20.0, 40.0, 1)
                add(2 * joint + direction, cell, 0.13)
            limiters[joint] = cells

    jacobians = context['foot_jacobian_mm_per_rad']
    feet = context['neutral_foot_positions_body_mm']
    motor_cells = context['motor_pool_cells']
    load_fractions = [0.05, 0.18, 0.27, 0.05, 0.18, 0.27]
    lift_amplitudes = [0.24, 0.30, 0.40, 0.24, 0.30, 0.40]
    stride_amplitudes = [0.30, 0.30, 0.28, 0.30, 0.30, 0.28]
    position_gain = 22.0
    velocity_gain = 0.9
    command_stiffness = position_gain + 10.0
    command_damping = velocity_gain + 0.5
    angular_frequency = 2.0 * np.pi * 2.1
    fourier_scale = 2.0 / (5.0 * 150.0)
    motor_gain = 14.0
    motor_synapse = 0.020
    torque_slope = 0.15 * motor_gain

    for leg in range(6):
        jacobian = jacobians[leg, :, 7 * leg:7 * leg + 7]
        rowx = jacobian[0]
        rowy = jacobian[1]
        rowz = jacobian[2]
        a = float(np.sum(rowx * rowx)) + 0.03
        b = float(np.sum(rowx * rowy))
        c = float(np.sum(rowx * rowz))
        d = float(np.sum(rowy * rowy)) + 0.03
        e = float(np.sum(rowy * rowz))
        f = float(np.sum(rowz * rowz)) + 0.03
        determinant = a * (d * f - e * e) - b * (b * f - c * e) + c * (b * e - c * d)
        inv00 = (d * f - e * e) / determinant
        inv01 = (c * e - b * f) / determinant
        inv02 = (b * e - c * d) / determinant
        inv11 = (a * f - c * c) / determinant
        inv12 = (b * c - a * e) / determinant
        inv22 = (a * d - b * b) / determinant
        horizontal = rowx * inv00 + rowy * inv01 + rowz * inv02
        lateral = rowx * inv01 + rowy * inv11 + rowz * inv12
        vertical = rowx * inv02 + rowy * inv12 + rowz * inv22
        tripod = 1.0 if leg in (0, 2, 4) else -1.0
        body_side = 1.0 if leg < 3 else -1.0
        vertical_offset = -1.34 - float(feet[leg, 2])
        lateral_offset = 0.12 * body_side
        weight_per_leg = context['body_weight_uN'] * load_fractions[leg]
        horizontal_amplitude = stride_amplitudes[leg]
        vertical_amplitude = lift_amplitudes[leg]

        for local_joint in range(7):
            joint = 7 * leg + local_joint
            hx = float(horizontal[local_joint])
            vz = float(vertical[local_joint])
            desired_offset = vz * vertical_offset + float(lateral[local_joint]) * lateral_offset
            static_torque = command_stiffness * desired_offset - float(rowz[local_joint]) * weight_per_leg
            cosine_torque = -command_stiffness * horizontal_amplitude * hx
            cosine_torque += command_damping * angular_frequency * vertical_amplitude * vz
            sine_torque = -command_stiffness * vertical_amplitude * vz
            sine_torque -= command_damping * angular_frequency * horizontal_amplitude * hx
            sine_torque -= float(rowz[local_joint]) * weight_per_leg
            coefficients = []
            for phase in range(5):
                angle = 4.0 * np.pi * phase / 5.0
                coefficients.append(tripod * fourier_scale * (
                    cosine_torque * np.cos(angle) + sine_torque * np.sin(angle)))
            steering_coefficient = body_side * float(rowx[local_joint]) * 0.020

            for direction_index in range(2):
                direction = 1.0 if direction_index == 0 else -1.0
                pool = 2 * joint + direction_index
                baseline_rate = 185.0 + direction * static_torque / 0.30
                voltage_magnitude = 60.0 - baseline_rate / motor_gain
                oscillator_load = 120.0 * sum(
                    abs(value) for value in coefficients if value * direction < 0.0)
                steering_load = 150.0 * 3.0 * abs(steering_coefficient)
                average_load = oscillator_load + steering_load
                denominator = 1.0 - 80.0 * average_load / (
                    voltage_magnitude * 2.0 * torque_slope * (80.0 - voltage_magnitude))
                total_conductance = (63.0 / voltage_magnitude) / max(0.30, denominator)
                excitatory_torque_gain = torque_slope * voltage_magnitude / total_conductance
                inhibitory_torque_gain = torque_slope * (80.0 - voltage_magnitude) / total_conductance
                angle_weight = position_gain / (120.0 * motor_synapse * excitatory_torque_gain)
                velocity_weight = velocity_gain / (4.0 * motor_synapse * excitatory_torque_gain)
                tonic_conductance = 63.0 / voltage_magnitude - 1.0
                tonic_conductance -= 40.0 * motor_synapse * (angle_weight + velocity_weight)
                tonic_weight = max(0.0001, tonic_conductance) / (3360.0 * motor_synapse)
                angle_source = 2 * joint + (1 if direction > 0.0 else 0)
                velocity_source = 84 + 2 * joint + (1 if direction > 0.0 else 0)

                for target in motor_cells[pool]:
                    configure([target], -60.0, 5.0, 20.0, 20.0, motor_gain, 1, -63.0)
                    for source in range(84, 168):
                        add(source, target, tonic_weight)
                    add(angle_source, target, angle_weight)
                    add(velocity_source, target, velocity_weight)
                    if joint in limiters:
                        limiter_source = limiters[joint][1 if direction > 0.0 else 0]
                        add(limiter_source, target, 0.045 / (excitatory_torque_gain * motor_synapse))

                    for phase in range(5):
                        coefficient = direction * coefficients[phase]
                        if coefficient > 0.0:
                            magnitude = coefficient / (2.0 * excitatory_torque_gain * 12.0 * motor_synapse)
                            for source in oscillator_e[phase]:
                                add(source, target, magnitude)
                        elif coefficient < 0.0:
                            magnitude = -coefficient / (2.0 * inhibitory_torque_gain * 12.0 * motor_synapse)
                            for source in oscillator_i[phase]:
                                add(source, target, magnitude)

                    for side in range(2):
                        antenna_side = 1.0 if side == 0 else -1.0
                        for pathway in range(2):
                            factor = 2.0 if pathway == 0 else -1.0
                            coefficient = direction * steering_coefficient * antenna_side * factor
                            layer = 1 if pathway == 0 else 5
                            population_e = delayed_e[layer][side]
                            population_i = delayed_i[layer][side]
                            if coefficient > 0.0:
                                magnitude = coefficient / (
                                    2.0 * excitatory_torque_gain * float(len(population_e)) * motor_synapse)
                                for source in population_e:
                                    add(source, target, magnitude)
                            elif coefficient < 0.0:
                                magnitude = -coefficient / (
                                    2.0 * inhibitory_torque_gain * float(len(population_i)) * motor_synapse)
                                for source in population_i:
                                    add(source, target, magnitude)

    sources = []
    destinations = []
    weights = []
    for pair, magnitude in edges.items():
        sources.append(pair[0])
        destinations.append(pair[1])
        weights.append(magnitude)
    return {
        'kind': kind,
        'signs': signs,
        'parameters': parameters,
        'sources': np.array(sources, dtype=np.int32),
        'destinations': np.array(destinations, dtype=np.int32),
        'weights': np.array(weights, dtype=np.float64)
    }
