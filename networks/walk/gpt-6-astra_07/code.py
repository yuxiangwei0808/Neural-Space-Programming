def build(context):
    n = 1024
    kind = ['graded'] * n
    signs = np.ones(n, dtype=np.int8)
    parameters = {
        'rest': np.full(n, -65.0),
        'reset': np.full(n, -65.0),
        'threshold': np.full(n, -50.0),
        'tau_m': np.full(n, 20.0),
        'tau_e': np.full(n, 20.0),
        'tau_i': np.full(n, 20.0),
        'tau_a': np.full(n, 30.0),
        'adapt_jump': np.zeros(n),
        'refractory': np.full(n, 5.0),
        'input_weight': np.zeros(n),
        'graded_gain': np.zeros(n)
    }
    edges = {}

    def configure(cells, values):
        for name, value in values.items():
            parameters[name][cells] = value

    def connect(sources, destinations, weight):
        if weight > 0.0:
            for source in sources:
                for destination in destinations:
                    if source != destination:
                        pair = (int(source), int(destination))
                        edges[pair] = min(10.0, edges.get(pair, 0.0) + float(weight))

    for cell in range(168, 234):
        kind[cell] = 'spike'
    configure(list(range(168, 234)), {
        'tau_m': 5.0, 'tau_e': 1.0, 'input_weight': 10.0
    })
    configure(list(range(168)), {
        'rest': -63.0, 'threshold': -60.0,
        'tau_m': 5.0, 'tau_e': 20.0,
        'input_weight': 0.5, 'graded_gain': 10.0
    })

    tonic = list(range(402, 418))
    oscillator = [list(range(418 + 8 * phase, 426 + 8 * phase)) for phase in range(3)]
    oscillator_excitation = [list(range(930 + 8 * phase, 938 + 8 * phase)) for phase in range(3)]
    gait = [[[[list(range(442 + 48 * leg + 24 * component + 8 * phase + 4 * polarity,
                               446 + 48 * leg + 24 * component + 8 * phase + 4 * polarity))
               for polarity in range(2)] for phase in range(3)]
             for component in range(2)] for leg in range(6)]
    memory = [list(range(730, 742)), list(range(742, 754))]
    memory_inhibition = [list(range(754, 760)), list(range(760, 766))]
    odor = [[[list(range(766 + 32 * antenna + 16 * identity + 8 * polarity,
                         774 + 32 * antenna + 16 * identity + 8 * polarity))
              for polarity in range(2)] for identity in range(2)] for antenna in range(2)]
    turn_inhibition = [list(range(830, 838)), list(range(838, 846))]
    turn_excitation = [list(range(846, 854)), list(range(854, 862))]
    looming_inhibition = list(range(862, 874))
    looming_excitation = list(range(874, 886))
    approach_inhibition = [list(range(886, 894)), list(range(894, 902))]
    approach_excitation = [list(range(902, 910)), list(range(910, 918))]
    tonic_inhibition = list(range(918, 930))
    no_memory_inhibition = list(range(954, 966))

    configure(tonic, {'threshold': -55.0, 'tau_m': 5.0, 'graded_gain': 30.0})
    connect(list(range(84)), tonic, 0.01)
    signs[tonic_inhibition] = -1
    configure(tonic_inhibition, {
        'rest': -63.0, 'threshold': -60.0,
        'tau_m': 5.0, 'graded_gain': 20.0
    })
    connect(tonic, tonic_inhibition, 0.03)

    oscillator_coupling = 0.003
    phase_drive = [0.202, 0.200, 0.200]
    for phase in range(3):
        for cells, sign in [(oscillator[phase], -1), (oscillator_excitation[phase], 1)]:
            signs[cells] = sign
            configure(cells, {
                'threshold': -60.0, 'tau_m': 50.0,
                'tau_e': 20.0, 'tau_i': 50.0, 'graded_gain': 50.0
            })
            connect(tonic, cells, phase_drive[phase] / (16.0 * 300.0 * 0.02))
            connect(oscillator[(phase + 2) % 3], cells, oscillator_coupling / (8.0 * 0.05))

    for leg in range(6):
        for phase in range(3):
            for polarity in range(2):
                cells = gait[leg][0][phase][polarity]
                signs[cells] = 1 if polarity == 0 else -1
                configure(cells, {
                    'threshold': -60.0, 'tau_m': 50.0,
                    'tau_e': 20.0, 'tau_i': 50.0, 'graded_gain': 50.0
                })
                connect(tonic, cells, phase_drive[phase] / (16.0 * 300.0 * 0.02))
                connect(oscillator[(phase + 2) % 3], cells, oscillator_coupling / (8.0 * 0.05))
        for phase in range(2):
            for polarity in range(2):
                cells = gait[leg][1][phase][polarity]
                signs[cells] = 1 if polarity == 0 else -1
                configure(cells, {
                    'threshold': -60.0, 'tau_m': 10.0,
                    'tau_e': 20.0, 'tau_i': 20.0, 'graded_gain': 50.0
                })
                connect(tonic, cells, (65.0 / 57.0 - 1.0) / (16.0 * 300.0 * 0.02))
                contrast_gain = 0.0012
                if phase == 0:
                    connect(oscillator_excitation[0], cells, contrast_gain / (8.0 * 0.02))
                    connect(oscillator[1], cells, contrast_gain * 57.0 / 46.0 / (8.0 * 0.02))
                    connect(oscillator[2], cells, contrast_gain * 57.0 / 46.0 / (8.0 * 0.02))
                else:
                    connect(oscillator_excitation[1], cells, 0.5 * contrast_gain / (8.0 * 0.02))
                    connect(oscillator_excitation[2], cells, 0.5 * contrast_gain / (8.0 * 0.02))
                    connect(oscillator[0], cells, contrast_gain * 57.0 / 23.0 / (8.0 * 0.02))

    cue_glomeruli = [[6, 17, 20], [10, 15, 21]]
    for identity in range(2):
        cells = memory[identity]
        configure(cells, {
            'threshold': -50.0, 'tau_m': 40.0,
            'tau_i': 50.0, 'graded_gain': 20.0
        })
        connect(cells, cells, 0.004 / (0.02 * 11.0))
        for antenna in range(2):
            afferents = [180 + 23 * antenna + glomerulus for glomerulus in cue_glomeruli[identity]]
            connect(afferents, cells, 0.14)
        follower = memory_inhibition[identity]
        signs[follower] = -1
        configure(follower, {'tau_m': 10.0, 'graded_gain': 20.0})
        connect(cells, follower, 0.015)
        connect(follower, memory[1 - identity], 0.02)

    signs[no_memory_inhibition] = -1
    configure(no_memory_inhibition, {
        'threshold': -50.0, 'tau_m': 10.0,
        'tau_e': 20.0, 'tau_i': 20.0, 'graded_gain': 20.0
    })
    connect(tonic, no_memory_inhibition, 0.02)
    for identity in range(2):
        connect(memory_inhibition[identity], no_memory_inhibition, 0.30)

    source_glomeruli = [[4, 8, 11, 18], [2, 3, 7, 19]]
    for antenna in range(2):
        for identity in range(2):
            afferents = [180 + 23 * antenna + glomerulus for glomerulus in source_glomeruli[identity]]
            for polarity in range(2):
                cells = odor[antenna][identity][polarity]
                signs[cells] = 1 if polarity == 0 else -1
                configure(cells, {
                    'rest': -63.0, 'threshold': -60.0,
                    'tau_m': 80.0, 'tau_i': 20.0, 'graded_gain': 5.0
                })
                connect(tonic, cells, 0.25 / (16.0 * 300.0 * 0.02))
                connect(afferents, cells, 0.08)
                connect(memory_inhibition[1 - identity], cells, 0.2)

    for side in range(2):
        for cells, sign in [(turn_inhibition[side], -1), (turn_excitation[side], 1)]:
            signs[cells] = sign
            configure(cells, {
                'threshold': -58.85, 'tau_m': 80.0, 'graded_gain': 40.0
            })
            connect(tonic, cells, (65.0 / 59.0 - 1.0) / (16.0 * 300.0 * 0.02))
            for identity in range(2):
                connect(odor[side][identity][0], cells, 0.04)
                connect(odor[1 - side][identity][1], cells, 0.04 * 59.0 / 21.0)
            connect(no_memory_inhibition, cells, 0.10)
        for source_index in range(8):
            for destination_index in range(8):
                if source_index != destination_index:
                    source = turn_excitation[side][source_index]
                    connect([source], [turn_excitation[side][destination_index]], 0.0006 / (7.0 * 0.02))
                    connect([source], [turn_inhibition[side][destination_index]], 0.0006 / (7.0 * 0.02))

    for cells, sign in [(looming_inhibition, -1), (looming_excitation, 1)]:
        signs[cells] = sign
        configure(cells, {
            'rest': -63.0, 'threshold': -60.0,
            'tau_m': 20.0, 'graded_gain': 20.0
        })
        connect(list(range(226, 234)), cells, 0.01)

    for identity in range(2):
        for cells, sign in [(approach_inhibition[identity], -1), (approach_excitation[identity], 1)]:
            signs[cells] = sign
            configure(cells, {
                'rest': -63.0, 'threshold': -60.0,
                'tau_m': 80.0, 'graded_gain': 30.0
            })
            for antenna in range(2):
                connect(odor[antenna][identity][0], cells, 0.08)
            connect(tonic_inhibition, cells, 5.20 / (12.0 * 300.0 * 0.02))
            connect(no_memory_inhibition, cells, 0.10)

    for leg in range(6):
        side = 0 if leg < 3 else 1
        for component in range(2):
            clamp_voltage = 58.0 if component == 0 else 57.0
            synapse_ratio = 2.5 if component == 0 else 1.0
            clamp_ratio = (80.0 - clamp_voltage) / clamp_voltage * synapse_ratio
            phase_count = 3 if component == 0 else 2
            for phase in range(phase_count):
                for polarity in range(2):
                    cells = gait[leg][component][phase][polarity]
                    connect(looming_inhibition, cells, 1.0)
                    connect(looming_excitation, cells, clamp_ratio)
                    if component == 0:
                        connect(turn_inhibition[side], cells, 0.095)
                        connect(turn_excitation[side], cells, 0.095 * clamp_ratio)
                    for identity in range(2):
                        connect(approach_inhibition[identity], cells, 0.8)
                        connect(approach_excitation[identity], cells, 0.8 * clamp_ratio)
                        if component == 0:
                            connect(memory_inhibition[identity], cells, 0.003)
                            connect(memory[identity], cells, 0.0015 * clamp_ratio)

    configure(list(range(234, 402)), {
        'rest': -63.0, 'threshold': -60.0,
        'tau_m': 5.0, 'tau_e': 10.0,
        'tau_i': 10.0, 'graded_gain': 20.0
    })
    pools = context['motor_pool_cells']
    jacobian = context['foot_jacobian_mm_per_rad']
    feet = context['neutral_foot_positions_body_mm']
    body_weight = float(context['body_weight_uN'])
    support_load = np.zeros(6)
    support_derivative = np.zeros(6)
    center_x = -0.90
    for group in [[0, 2, 4], [3, 5, 1]]:
        first, second, third = group
        xa = float(feet[first, 0])
        ya = float(feet[first, 1])
        xb = float(feet[second, 0])
        yb = float(feet[second, 1])
        xc = float(feet[third, 0])
        yc = float(feet[third, 1])
        denominator = (yb - yc) * (xa - xc) + (xc - xb) * (ya - yc)
        fraction_a = ((yb - yc) * (center_x - xc) - (xc - xb) * yc) / denominator
        fraction_b = ((yc - ya) * (center_x - xc) - (xa - xc) * yc) / denominator
        fraction_c = 1.0 - fraction_a - fraction_b
        derivative_a = (yb - yc) / denominator
        derivative_b = (yc - ya) / denominator
        derivative_c = -derivative_a - derivative_b
        for leg, fraction, derivative in zip(group, [fraction_a, fraction_b, fraction_c], [derivative_a, derivative_b, derivative_c]):
            support_load[leg] = 0.5 * body_weight * fraction
            support_derivative[leg] = 0.5 * body_weight * derivative

    x_coefficients = [0.0, -0.26 / np.sqrt(3.0), 0.26 / np.sqrt(3.0)]
    height_coefficients = [0.5, -0.5, 0.0]
    angle_stiffness = 8.0
    velocity_damping = 0.45
    total_stiffness = 10.0 + angle_stiffness
    sensory_rate = 146.0
    sensory_slope = 10.0 * 63.0 * 0.5 * 0.02 / (1.4 * 1.4)
    angle_slope = 120.0 * sensory_slope
    velocity_slope = 4.0 * sensory_slope
    motor_voltage_magnitude = 52.0
    motor_inhibitory_drive = 28.0
    motor_gain = 20.0
    reference_conductance = 2.5
    motor_synapse_s = 0.01
    gait_excitation_ratio = motor_inhibitory_drive / motor_voltage_magnitude
    differential_gain = 0.15 * motor_gain * 2.0 * motor_inhibitory_drive * 4.0 * motor_synapse_s * 150.0
    conversion = differential_gain / reference_conductance
    angle_weight = angle_stiffness * reference_conductance / (0.15 * motor_gain * motor_voltage_magnitude * motor_synapse_s * angle_slope)
    velocity_weight = velocity_damping * reference_conductance / (0.15 * motor_gain * motor_voltage_magnitude * motor_synapse_s * velocity_slope)
    feedback_baseline = sensory_rate * motor_synapse_s * (angle_weight + velocity_weight)

    for leg in range(6):
        block = jacobian[leg, :, 7 * leg:7 * leg + 7]
        x = block[0]
        y = block[1]
        z = block[2]
        a = float(np.sum(x * x))
        b = float(np.sum(x * y))
        c = float(np.sum(x * z))
        d = float(np.sum(y * y))
        e = float(np.sum(y * z))
        f = float(np.sum(z * z))
        determinant = a * (d * f - e * e) - b * (b * f - c * e) + c * (b * e - c * d)
        inverse_x = np.array([d * f - e * e, c * e - b * f, b * e - c * d]) / determinant
        inverse_z = np.array([b * e - c * d, b * c - a * e, a * d - b * b]) / determinant
        joint_x = x * inverse_x[0] + y * inverse_x[1] + z * inverse_x[2]
        joint_z = x * inverse_z[0] + y * inverse_z[1] + z * inverse_z[2]
        tripod = 1.0 if leg in [0, 2, 4] else -1.0
        stride_balance = 0.96 if leg < 3 else 1.0
        load = float(support_load[leg])
        load_derivative = float(support_derivative[leg])
        standing_z_offset = -1.30 - float(feet[leg, 2])

        for local_joint in range(7):
            joint = 7 * leg + local_joint
            positive_pool = list(pools[2 * joint])
            negative_pool = list(pools[2 * joint + 1])
            joint_pools = [positive_pool, negative_pool]
            horizontal_torque = total_stiffness * float(joint_x[local_joint]) + 2.0 * load_derivative * float(z[local_joint])
            vertical_torque = total_stiffness * 0.14 * float(joint_z[local_joint]) + load * float(z[local_joint])
            coefficients = [
                [tripod * stride_balance * horizontal_torque * value for value in x_coefficients],
                [tripod * vertical_torque * value for value in height_coefficients]
            ]
            connect([2 * joint + 1], positive_pool, angle_weight)
            connect([2 * joint], negative_pool, angle_weight)
            connect([85 + 2 * joint], positive_pool, velocity_weight)
            connect([84 + 2 * joint], negative_pool, velocity_weight)

            mean_excitation = [0.0, 0.0]
            mean_inhibition = [0.0, 0.0]
            for component in range(2):
                mean_rate = 100.0 if component == 0 else 150.0
                for phase in range(3):
                    coefficient = coefficients[component][phase]
                    magnitude = abs(coefficient) / conversion
                    excited_direction = 0 if coefficient >= 0.0 else 1
                    inhibited_direction = 1 - excited_direction
                    connect(gait[leg][component][phase][0], joint_pools[excited_direction], gait_excitation_ratio * magnitude)
                    connect(gait[leg][component][phase][1], joint_pools[inhibited_direction], magnitude)
                    mean_excitation[excited_direction] += 4.0 * motor_synapse_s * mean_rate * gait_excitation_ratio * magnitude
                    mean_inhibition[inhibited_direction] += 4.0 * motor_synapse_s * mean_rate * magnitude

            desired_offset = standing_z_offset * float(joint_z[local_joint])
            posture_torque = total_stiffness * desired_offset - load * float(z[local_joint])
            for direction in range(2):
                motor_direction = 1.0 if direction == 0 else -1.0
                desired_rate = float(np.clip(160.0 + motor_direction * posture_torque / 0.30, 60.0, 270.0))
                voltage = -60.0 + desired_rate / motor_gain
                total_inhibition = (-voltage * reference_conductance - 63.0) / 80.0
                total_excitation = reference_conductance - 1.0 - total_inhibition
                tonic_excitation = max(0.000001, total_excitation - feedback_baseline - mean_excitation[direction])
                tonic_inhibitory = max(0.000001, total_inhibition - mean_inhibition[direction])
                connect(tonic, joint_pools[direction], tonic_excitation / (16.0 * 300.0 * motor_synapse_s))
                connect(tonic_inhibition, joint_pools[direction], tonic_inhibitory / (12.0 * 300.0 * motor_synapse_s))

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
