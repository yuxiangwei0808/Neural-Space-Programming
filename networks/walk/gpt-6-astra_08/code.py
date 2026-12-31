def build(context):
    n = 1024
    kind = ['spike'] * n
    signs = np.ones(n, dtype=np.int8)
    parameters = {
        'rest': np.full(n, -65.0),
        'reset': np.full(n, -70.0),
        'threshold': np.full(n, -45.0),
        'tau_m': np.full(n, 20.0),
        'tau_e': np.full(n, 20.0),
        'tau_i': np.full(n, 20.0),
        'tau_a': np.full(n, 30.0),
        'adapt_jump': np.zeros(n),
        'refractory': np.full(n, 2.0),
        'input_weight': np.zeros(n),
        'graded_gain': np.zeros(n)
    }
    edges = {}

    def connect(source, destination, weight):
        if weight > 0.0 and source != destination:
            pair = (int(source), int(destination))
            edges[pair] = edges.get(pair, 0.0) + float(weight)

    def population(cells, sign, rest, threshold, gain, tm, te, ti):
        for cell in cells:
            kind[cell] = 'graded'
            signs[cell] = sign
            parameters['rest'][cell] = rest
            parameters['threshold'][cell] = threshold
            parameters['graded_gain'][cell] = gain
            parameters['tau_m'][cell] = tm
            parameters['tau_e'][cell] = te
            parameters['tau_i'][cell] = ti

    def project(source_cells, destination_cells, weight):
        for source in source_cells:
            for destination in destination_cells:
                connect(source, destination, weight)

    for cell in range(234):
        parameters['reset'][cell] = -65.0
        parameters['threshold'][cell] = -50.0
        parameters['tau_m'][cell] = 5.0
        parameters['tau_e'][cell] = 1.0
        parameters['tau_i'][cell] = 10.0
        parameters['refractory'][cell] = 5.0
        parameters['input_weight'][cell] = 4.0

    tonic = list(range(402, 418))
    oscillator = [list(range(418 + 8 * phase, 426 + 8 * phase)) for phase in range(3)]
    brake = list(range(442, 450))
    detectors = [list(range(450 + 6 * cue, 456 + 6 * cue)) for cue in range(2)]
    memory = [list(range(462 + 12 * cue, 474 + 12 * cue)) for cue in range(2)]
    memory_inhibition = [list(range(486 + 6 * cue, 492 + 6 * cue)) for cue in range(2)]
    odor = [list(range(498 + 32 * channel, 530 + 32 * channel)) for channel in range(4)]
    arrival = list(range(626, 634))
    inhibitory_tonic = list(range(634, 642))
    odor_inhibition = [list(range(642 + 32 * channel, 674 + 32 * channel)) for channel in range(4)]
    turn = [list(range(770 + 32 * side, 802 + 32 * side)) for side in range(2)]
    gait = [[list(range(834 + 48 * side + 16 * phase, 850 + 48 * side + 16 * phase)) for phase in range(3)] for side in range(2)]
    turn_filter = [list(range(930 + 8 * side, 938 + 8 * side)) for side in range(2)]
    steering_excitation = [list(range(946 + 8 * side, 954 + 8 * side)) for side in range(2)]
    steering_inhibition = [list(range(962 + 8 * side, 970 + 8 * side)) for side in range(2)]

    population(tonic, 1, -60.0, -55.0, 50.0, 10.0, 20.0, 20.0)
    project(range(168), tonic, 0.003)
    population(inhibitory_tonic, -1, -60.0, -57.0, 50.0, 10.0, 20.0, 50.0)
    project(tonic, inhibitory_tonic, 0.003)

    for phase in range(3):
        population(oscillator[phase], -1, -60.0, -55.0, 60.0, 60.0, 20.0, 40.0)
        drive = [0.2000, 0.2005, 0.1995][phase]
        project(tonic, oscillator[phase], drive / 96.0)
        project(oscillator[phase], oscillator[(phase + 1) % 3], 0.008375)

    population(brake, -1, -60.0, -55.0, 50.0, 20.0, 20.0, 20.0)
    project(range(226, 234), brake, 0.016)
    for phase in range(3):
        project(brake, oscillator[phase], 0.010)

    cue_channels = [[6, 13, 17, 20], [10, 15, 21, 22]]
    for cue in range(2):
        population(detectors[cue], 1, -65.0, -59.0, 60.0, 80.0, 20.0, 50.0)
        population(memory[cue], 1, -65.0, -55.0, 50.0, 30.0, 20.0, 50.0)
        population(memory_inhibition[cue], -1, -65.0, -55.0, 50.0, 10.0, 20.0, 50.0)
        for antenna in range(2):
            receptors = [180 + antenna * 23 + glomerulus for glomerulus in cue_channels[cue]]
            project(receptors, detectors[cue], 0.050)
        project(detectors[cue], memory[cue], 0.020)
        project(memory[cue], memory[cue], 0.0065)
        project(memory[cue], memory_inhibition[cue], 0.006)
        project(memory_inhibition[cue], memory[1 - cue], 0.004)

    source_channels = [[4, 5, 8, 11, 18], [2, 3, 7, 9, 19]]
    for source_type in range(2):
        carrier_rate = 150.0 * sum(float(context['odor_profile_carrier'][g]) for g in source_channels[source_type])
        memory_drive = 60.0 / 56.0 - 1.0 - carrier_rate * 0.020 * 0.020
        for antenna in range(2):
            channel = 2 * source_type + antenna
            population(odor[channel], 1, -60.0, -57.0, 20.0, 80.0, 20.0, 50.0)
            population(odor_inhibition[channel], -1, -60.0, -57.0, 20.0, 80.0, 20.0, 50.0)
            receptors = [180 + antenna * 23 + glomerulus for glomerulus in source_channels[source_type]]
            for targets in [odor[channel], odor_inhibition[channel]]:
                project(receptors, targets, 0.020)
                project(memory[source_type], targets, memory_drive / 72.0)
                project(memory_inhibition[1 - source_type], targets, 0.003)

    population(arrival, -1, -60.0, -57.0, 30.0, 80.0, 20.0, 50.0)
    project(inhibitory_tonic, arrival, 0.70 / 120.0)
    for channel in range(4):
        project(odor[channel], arrival, 0.005)
    for phase in range(3):
        project(arrival, oscillator[phase], 0.050)

    relay_bias = 60.0 / 57.0 - 1.0
    for side in range(2):
        population(turn[side], 1, -60.0, -57.0, 30.0, 80.0, 20.0, 20.0)
        project(tonic, turn[side], 0.045 / 96.0)
        for source_type in range(2):
            project(odor[2 * source_type + side], turn[side], 0.020)
            project(odor_inhibition[2 * source_type + 1 - side], turn[side], 0.020 * 57.0 / 23.0)

        population(turn_filter[side], 1, -60.0, -57.0, 10.0, 80.0, 20.0, 20.0)
        population(steering_excitation[side], 1, -60.0, -57.0, 10.0, 80.0, 20.0, 20.0)
        population(steering_inhibition[side], -1, -60.0, -57.0, 10.0, 80.0, 20.0, 20.0)
        project(tonic, turn_filter[side], relay_bias / 96.0)
        project(turn[side], turn_filter[side], (1.0 + relay_bias) / (10.0 * 57.0 * 32.0 * 0.020))
        for targets in [steering_excitation[side], steering_inhibition[side]]:
            project(tonic, targets, relay_bias / 96.0)
            project(turn_filter[side], targets, (1.0 + relay_bias) / (10.0 * 57.0 * 8.0 * 0.020))

        for phase in range(3):
            population(gait[side][phase], -1, -60.0, -55.0, 60.0, 60.0, 20.0, 40.0)
            drive = [0.2000, 0.2005, 0.1995][phase]
            project(tonic, gait[side][phase], drive / 96.0)
            project(oscillator[(phase + 2) % 3], gait[side][phase], 0.008375)
            project(brake, gait[side][phase], 0.010)
            project(arrival, gait[side][phase], 0.050)
            project(steering_inhibition[side], gait[side][phase], 0.0045)
            project(steering_excitation[1 - side], gait[side][phase], 0.0045 * 2.0 * 25.0 / 55.0)

    population(range(234, 402), 1, -60.0, -57.0, 10.0, 5.0, 20.0, 20.0)
    jacobian = context['foot_jacobian_mm_per_rad']
    pools = context['motor_pool_cells']
    body_weight = float(context['body_weight_uN'])
    stiffness = 24.0
    load_share = [0.070, 0.210, 0.220]

    for leg in range(6):
        block = jacobian[leg, :, 7 * leg:7 * leg + 7]
        xrow = block[0]
        yrow = block[1]
        zrow = block[2]
        a = float(np.sum(xrow * xrow))
        b = float(np.sum(xrow * yrow))
        c = float(np.sum(xrow * zrow))
        d = float(np.sum(yrow * yrow))
        e = float(np.sum(yrow * zrow))
        f = float(np.sum(zrow * zrow))
        determinant = a * (d * f - e * e) - b * (b * f - c * e) + c * (b * e - c * d)
        inverse_x = ((d * f - e * e) * xrow + (c * e - b * f) * yrow + (b * e - c * d) * zrow) / determinant
        inverse_y = ((c * e - b * f) * xrow + (a * f - c * c) * yrow + (b * c - a * e) * zrow) / determinant
        inverse_z = ((b * e - c * d) * xrow + (b * c - a * e) * yrow + (a * d - b * b) * zrow) / determinant
        tripod = 1.0 if leg in (0, 2, 4) else -1.0
        side = 1.0 if leg < 3 else -1.0
        side_index = 0 if leg < 3 else 1
        leg_load = body_weight * load_share[leg % 3]
        stride = 0.300 * (1.0 - 0.060 * side)

        for local_joint in range(7):
            joint = 7 * leg + local_joint
            gravity_torque = -leg_load * float(zrow[local_joint])
            reference = -0.120 * float(inverse_z[local_joint]) + 0.035 * side * float(inverse_y[local_joint])
            support_torque = gravity_torque + stiffness * reference
            vertical = -tripod * (stiffness * 0.180 * float(inverse_z[local_joint]) - 0.55 * gravity_torque) / 150.0
            horizontal = tripod * stiffness * stride * float(inverse_x[local_joint]) / (150.0 * np.sqrt(3.0))
            coefficients = [2.0 * vertical / 3.0, -vertical / 3.0 + horizontal, -vertical / 3.0 - horizontal]

            for direction_index in range(2):
                direction = 1.0 if direction_index == 0 else -1.0
                motor_cells = pools[2 * joint + direction_index]
                target_rate = 110.0 + direction * support_torque / 0.30
                voltage = -57.0 + target_rate / 10.0
                magnitude = sum(abs(coefficient) for coefficient in coefficients if coefficient * direction < 0.0)
                demand = 100.0 * magnitude / 0.15
                factor = 10.0 * (80.0 + voltage) * (-voltage)
                mean_inhibition = 60.0 * demand / (factor - 80.0 * demand)
                inhibitory_slope = factor / (60.0 + 80.0 * mean_inhibition)
                excitatory_slope = 10.0 * voltage * voltage / (60.0 + 80.0 * mean_inhibition)
                angle_weight = 14.0 / (0.30 * excitatory_slope * 60.0 * 0.020)
                velocity_weight = 0.45 / (0.30 * excitatory_slope * 2.0 * 0.020)
                sensory_conductance = 40.0 * 0.020 * (angle_weight + velocity_weight)
                excitation = (60.0 + 80.0 * mean_inhibition) / (-voltage) - 1.0 - mean_inhibition
                project(tonic, motor_cells, (excitation - sensory_conductance) / 96.0)

                angle_cell = 2 * joint + (1 if direction_index == 0 else 0)
                velocity_cell = 84 + 2 * joint + (1 if direction_index == 0 else 0)
                project([angle_cell], motor_cells, angle_weight)
                project([velocity_cell], motor_cells, velocity_weight)

                for phase in range(3):
                    coefficient = coefficients[phase]
                    if coefficient * direction < 0.0:
                        synaptic_weight = abs(coefficient) / (0.15 * inhibitory_slope * 16.0 * 0.020)
                        project(gait[side_index][phase], motor_cells, synaptic_weight)

                for turn_side in range(2):
                    turn_direction = 1.0 if turn_side == 0 else -1.0
                    steering = 0.010 * side * turn_direction * float(xrow[local_joint])
                    if steering * direction > 0.0:
                        steering_weight = abs(steering) / (0.30 * excitatory_slope * 8.0 * 0.020)
                        project(steering_excitation[turn_side], motor_cells, steering_weight)
                    elif steering * direction < 0.0:
                        steering_weight = abs(steering) / (0.30 * inhibitory_slope * 8.0 * 0.020)
                        project(steering_inhibition[turn_side], motor_cells, steering_weight)

    sources = []
    destinations = []
    weights = []
    for pair, weight in edges.items():
        sources.append(pair[0])
        destinations.append(pair[1])
        weights.append(weight)
    return {
        'kind': kind,
        'signs': signs,
        'parameters': parameters,
        'sources': np.array(sources, dtype=np.int32),
        'destinations': np.array(destinations, dtype=np.int32),
        'weights': np.array(weights, dtype=np.float64)
    }
