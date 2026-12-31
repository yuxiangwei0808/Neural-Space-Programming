def build(context):
    n = 1024
    kind = np.full(n, 'graded')
    signs = np.ones(n, dtype=np.int8)
    p = {
        'rest': np.full(n, -60.0),
        'reset': np.full(n, -70.0),
        'threshold': np.full(n, -50.0),
        'tau_m': np.full(n, 20.0),
        'tau_e': np.full(n, 20.0),
        'tau_i': np.full(n, 20.0),
        'tau_a': np.full(n, 30.0),
        'adapt_jump': np.zeros(n),
        'refractory': np.full(n, 3.0),
        'input_weight': np.zeros(n),
        'graded_gain': np.zeros(n)
    }
    edges = {}

    def add(source, destination, value):
        source = int(source)
        destination = int(destination)
        if value > 0.0 and source != destination:
            pair = (source, destination)
            edges[pair] = edges.get(pair, 0.0) + float(value)

    def configure(cells, rest, threshold, gain, tm, te, ti):
        cells = np.asarray(cells, dtype=np.int32)
        p['rest'][cells] = rest
        p['threshold'][cells] = threshold
        p['graded_gain'][cells] = gain
        p['tau_m'][cells] = tm
        p['tau_e'][cells] = te
        p['tau_i'][cells] = ti

    sensory = np.arange(234)
    kind[sensory] = 'spike'
    configure(sensory, -65.0, -45.0, 0.0, 5.0, 1.0, 2.0)
    p['reset'][sensory] = -75.0
    p['input_weight'][sensory] = 10.0
    joint_input_weight = 0.4 * 65.0 / (63.0 - 2.0 * 0.16)
    odor_input_weight = 1.04
    joint_sensory = np.arange(168)
    kind[joint_sensory] = 'graded'
    configure(joint_sensory, -63.0, -60.0, 20.0, 5.0, 10.0, 2.0)
    p['input_weight'][joint_sensory] = joint_input_weight
    odor_sensory = np.arange(180, 226)
    kind[odor_sensory] = 'graded'
    configure(odor_sensory, -63.0, -60.0, 10.0, 80.0, 20.0, 2.0)
    p['input_weight'][odor_sensory] = odor_input_weight
    signs[226:234] = -1

    tonic_e = list(range(402, 410))
    tonic_i = list(range(410, 418))
    configure(tonic_e + tonic_i, -60.0, -57.0, 100.0, 5.0, 20.0, 5.0)
    signs[np.asarray(tonic_i)] = -1
    for destination in tonic_e + tonic_i:
        for source in range(84):
            add(source, destination, 0.003)

    startup = [list(range(954, 958)), list(range(958, 962))]
    for stage in range(2):
        configure(startup[stage], -60.0, -57.0, 100.0, 40.0, 20.0, 20.0)
        drivers = tonic_e if stage == 0 else startup[stage - 1]
        for destination in startup[stage]:
            for source in drivers:
                add(source, destination, 0.22 / (300.0 * 0.020 * float(len(drivers))))

    ring_i = [list(range(418 + 8*j, 426 + 8*j)) for j in range(3)]
    phase_e = [list(range(866 + 8*j, 874 + 8*j)) for j in range(3)]
    delay_e = [list(range(890 + 8*j, 898 + 8*j)) for j in range(3)]
    delay_i = [list(range(914 + 8*j, 922 + 8*j)) for j in range(3)]
    ring_tm = [55.0, 60.0, 60.0]
    ring_threshold = [-50.5, -50.0, -50.0]
    ring_drive = [0.41, 0.40, 0.40]
    for phase in range(3):
        signs[np.asarray(ring_i[phase])] = -1
        signs[np.asarray(delay_i[phase])] = -1
        configure(ring_i[phase] + phase_e[phase], -60.0, ring_threshold[phase], 100.0, ring_tm[phase], 20.0, 50.0)
        configure(delay_e[phase], -60.0, -57.0, 100.0, 20.0, 10.0, 20.0)
        configure(delay_i[phase], -60.0, -57.0, 100.0, 5.0, 5.0, 20.0)
        for destination in ring_i[phase] + phase_e[phase]:
            for source in startup[1]:
                add(source, destination, ring_drive[phase] / (300.0 * 0.020 * 4.0))
            for source in delay_i[(phase + 2) % 3]:
                add(source, destination, 0.15 / 8.0)
            for source in range(226, 234):
                add(source, destination, 0.04)
        for destination in delay_e[phase]:
            for source in phase_e[phase]:
                add(source, destination, 0.06 / 8.0)
        for destination in delay_i[phase]:
            for source in delay_e[phase]:
                add(source, destination, 0.12 / 8.0)

    cue = [list(range(442, 446)), list(range(446, 450))]
    memory = [list(range(450, 462)), list(range(462, 474))]
    memory_i = [list(range(938, 946)), list(range(946, 954))]
    cue_glomeruli = [[6, 13, 17, 20], [10, 15, 21, 22]]
    for identity in range(2):
        configure(cue[identity], -65.0, -50.0, 100.0, 80.0, 20.0, 20.0)
        configure(memory[identity], -65.0, -50.0, 100.0, 80.0, 20.0, 20.0)
        configure(memory_i[identity], -60.0, -57.0, 100.0, 10.0, 10.0, 20.0)
        signs[np.asarray(memory_i[identity])] = -1
        for destination in cue[identity]:
            for antenna_base in [180, 203]:
                for glomerulus in cue_glomeruli[identity]:
                    add(antenna_base + glomerulus, destination, 0.020)
        for destination in memory[identity]:
            for source in cue[identity]:
                add(source, destination, 0.10 / 4.0)
            for source in memory[identity]:
                if source != destination:
                    add(source, destination, 0.11 / 11.0)
            for source in memory_i[1 - identity]:
                add(source, destination, 0.10 / 8.0)
        for destination in memory_i[identity]:
            for source in memory[identity]:
                add(source, destination, 0.04 / 12.0)

    odor = [list(range(474 + 64*j, 538 + 64*j)) for j in range(4)]
    odor_e = [population[:32] for population in odor]
    odor_i = [population[32:] for population in odor]
    source_glomeruli = [[4, 8, 11, 18], [2, 3, 7, 19]]
    odor_weight = 0.005
    for identity in range(2):
        indices = np.asarray(source_glomeruli[identity], dtype=np.int32)
        carrier_rates = 150.0 * context['odor_profile_carrier'][indices]
        receptor_rates = np.clip(10.0 * (60.0 - 63.0 / (1.0 + carrier_rates * 0.020 * odor_input_weight)), 0.0, 300.0)
        receptor_mean = float(np.mean(receptor_rates))
        memory_conductance = 63.0 / 54.0 - 1.0 - 4.0 * receptor_mean * 0.020 * odor_weight
        for antenna in range(2):
            index = 2*identity + antenna
            configure(odor[index], -63.0, -57.0, 25.0, 80.0, 20.0, 20.0)
            signs[np.asarray(odor_i[index])] = -1
            for destination in odor[index]:
                for source in memory[identity]:
                    add(source, destination, memory_conductance / (300.0 * 0.020 * 12.0))
                for glomerulus in source_glomeruli[identity]:
                    add(180 + 23*antenna + glomerulus, destination, odor_weight)

    steering_e = [list(range(730 + 16*j, 738 + 16*j)) for j in range(6)]
    steering_i = [list(range(738 + 16*j, 746 + 16*j)) for j in range(6)]
    steering_excitation = 0.060
    steering_inhibition = steering_excitation * 55.5 / 24.5
    steering_tonic = 60.0 / 55.5 - 1.0
    for phase in range(3):
        for antenna in range(2):
            index = 2*phase + antenna
            population = steering_e[index] + steering_i[index]
            configure(population, -60.0, -57.0, 100.0, 30.0, 20.0, 20.0)
            signs[np.asarray(steering_i[index])] = -1
            for destination in population:
                for source in tonic_e:
                    add(source, destination, steering_tonic / (300.0 * 0.020 * 8.0))
                for identity in range(2):
                    for source in odor_e[2*identity + antenna]:
                        add(source, destination, steering_excitation / 32.0)
                    for source in odor_i[2*identity + 1 - antenna]:
                        add(source, destination, steering_inhibition / 32.0)
                for other_phase in range(3):
                    if other_phase != phase:
                        for source in ring_i[other_phase]:
                            add(source, destination, 0.35 / 8.0)

    odor_stop = [list(range(826, 830)), list(range(830, 834))]
    for identity in range(2):
        configure(odor_stop[identity], -65.0, -48.8, 100.0, 80.0, 20.0, 50.0)
        signs[np.asarray(odor_stop[identity])] = -1
        for destination in odor_stop[identity]:
            for source in memory[identity]:
                add(source, destination, 0.040 / (300.0 * 0.020 * 12.0))
            for antenna in range(2):
                for glomerulus in source_glomeruli[identity]:
                    add(180 + 23*antenna + glomerulus, destination, 0.010)
        for phase in range(3):
            for destination in ring_i[phase] + phase_e[phase]:
                for source in odor_stop[identity]:
                    add(source, destination, 0.70 / 8.0)

    lift_e = [list(range(834, 842)), list(range(842, 850))]
    lift_i = [list(range(850, 858)), list(range(858, 866))]
    for group in range(2):
        configure(lift_e[group] + lift_i[group], -60.0, -50.0, 100.0, 5.0, 5.0, 5.0)
        signs[np.asarray(lift_i[group])] = -1
        for destination in lift_e[group] + lift_i[group]:
            for source in phase_e[group]:
                add(source, destination, 0.32 / 8.0)
            for phase in range(3):
                if phase != group:
                    for source in ring_i[phase]:
                        add(source, destination, 0.40 / 8.0)

    motor = np.arange(234, 402)
    configure(motor, -60.0, -57.0, 10.0, 5.0, 20.0, 20.0)
    motor_voltage = -40.0
    total_conductance = 4.0
    baseline_i = ((-motor_voltage) * total_conductance - 60.0) / 80.0
    excitation_torque_gain = 0.15 * 10.0 * (-motor_voltage) / total_conductance
    inhibition_torque_gain = 0.15 * 10.0 * (80.0 + motor_voltage) / total_conductance
    excitation_rate_gain = excitation_torque_gain * 0.020
    inhibition_rate_gain = inhibition_torque_gain * 0.020
    feedback_stiffness = 20.0
    feedback_damping = 0.80
    command_stiffness = 10.0 + feedback_stiffness
    sensory_conductance = 40.0 * joint_input_weight * 0.010
    sensory_mean_rate = 20.0 * (60.0 - 63.0 / (1.0 + sensory_conductance))
    sensory_rate_slope = 20.0 * 63.0 * joint_input_weight * 0.010 / ((1.0 + sensory_conductance) * (1.0 + sensory_conductance))
    angle_slope = 60.0 * sensory_rate_slope
    velocity_slope = 2.0 * sensory_rate_slope
    angle_weight = feedback_stiffness / (2.0 * angle_slope * excitation_rate_gain)
    velocity_weight = feedback_damping / (2.0 * velocity_slope * excitation_rate_gain)
    feedback_baseline_e = sensory_mean_rate * 0.020 * (angle_weight + velocity_weight)

    def modulation(motor_pools, excitatory, inhibitory, coefficient, mean_rate, expected_e, expected_i):
        direction = 0 if coefficient >= 0.0 else 1
        excitation_weight = abs(coefficient) / (2.0 * excitation_rate_gain)
        inhibition_weight = abs(coefficient) / (2.0 * inhibition_rate_gain)
        expected_e[direction] += mean_rate * 0.020 * excitation_weight
        expected_i[1 - direction] += mean_rate * 0.020 * inhibition_weight
        for destination in motor_pools[direction]:
            for source in excitatory:
                add(source, destination, excitation_weight / float(len(excitatory)))
        for destination in motor_pools[1 - direction]:
            for source in inhibitory:
                add(source, destination, inhibition_weight / float(len(inhibitory)))

    pools = context['motor_pool_cells']
    jacobian = context['foot_jacobian_mm_per_rad']
    foot_positions = context['neutral_foot_positions_body_mm']
    body_weight = float(context['body_weight_uN'])
    stride_amplitude = 0.40
    lift_amplitude = 0.38
    stance_height = 1.15
    steering_scale = 0.00065
    turning_scale = 0.00018
    horizontal_phase = [[0.0, -1.0, 1.0], [1.0, 0.0, -1.0]]
    force_share = [0.170, 0.415, 0.415]
    mean_ring_rate = 110.0
    mean_lift_rate = 90.0

    for leg in range(6):
        joint_start = 7 * leg
        jmat = jacobian[leg, :, joint_start:joint_start + 7]
        xx = float(np.sum(jmat[0] * jmat[0])) + 0.025
        xy = float(np.sum(jmat[0] * jmat[1]))
        xz = float(np.sum(jmat[0] * jmat[2]))
        yy = float(np.sum(jmat[1] * jmat[1])) + 0.025
        yz = float(np.sum(jmat[1] * jmat[2]))
        zz = float(np.sum(jmat[2] * jmat[2])) + 0.025
        determinant = xx * (yy*zz - yz*yz) - xy * (xy*zz - yz*xz) + xz * (xy*yz - yy*xz)
        inv_xx = (yy*zz - yz*yz) / determinant
        inv_xy = (xz*yz - xy*zz) / determinant
        inv_xz = (xy*yz - xz*yy) / determinant
        inv_yy = (xx*zz - xz*xz) / determinant
        inv_yz = (xy*xz - xx*yz) / determinant
        inv_zz = (xx*yy - xy*xy) / determinant
        inverse_x = jmat[0] * inv_xx + jmat[1] * inv_xy + jmat[2] * inv_xz
        inverse_y = jmat[0] * inv_xy + jmat[1] * inv_yy + jmat[2] * inv_yz
        inverse_z = jmat[0] * inv_xz + jmat[1] * inv_yz + jmat[2] * inv_zz
        group = 0 if leg in [0, 2, 4] else 1
        side_sign = 1.0 if leg < 3 else -1.0
        vertical_bias = -stance_height - float(foot_positions[leg, 2])
        nominal_force = body_weight * force_share[leg % 3] / 2.0
        leg_stride = stride_amplitude * (1.0 + 0.025 * side_sign)

        for local_joint in range(7):
            actuator = joint_start + local_joint
            motor_pools = [pools[2*actuator], pools[2*actuator + 1]]
            px = float(inverse_x[local_joint])
            py = float(inverse_y[local_joint])
            pz = float(inverse_z[local_joint])
            vertical_jacobian = float(jmat[2, local_joint])
            load_torque = -vertical_jacobian * nominal_force
            base_torque = command_stiffness * pz * vertical_bias + load_torque
            mean_torque = base_torque
            expected_e = [0.0, 0.0]
            expected_i = [0.0, 0.0]

            for phase in range(3):
                coefficient = command_stiffness * px * leg_stride * horizontal_phase[group][phase] / 300.0
                modulation(motor_pools, phase_e[phase], ring_i[phase], coefficient, mean_ring_rate, expected_e, expected_i)
                mean_torque += coefficient * mean_ring_rate

            lift_coefficient = (command_stiffness * pz * lift_amplitude - load_torque) / 300.0
            modulation(motor_pools, lift_e[group], lift_i[group], lift_coefficient, mean_lift_rate, expected_e, expected_i)
            mean_torque += lift_coefficient * mean_lift_rate
            support_coefficient = load_torque / 300.0
            modulation(motor_pools, lift_e[1 - group], lift_i[1 - group], support_coefficient, mean_lift_rate, expected_e, expected_i)
            mean_torque += support_coefficient * mean_lift_rate

            steering_projection = py * steering_scale - px * side_sign * turning_scale
            for phase in range(3):
                for antenna in range(2):
                    antenna_sign = 1.0 if antenna == 0 else -1.0
                    coefficient = command_stiffness * steering_projection * horizontal_phase[group][phase] * antenna_sign
                    index = 2*phase + antenna
                    modulation(motor_pools, steering_e[index], steering_i[index], coefficient, 50.0, expected_e, expected_i)

            for direction in range(2):
                direction_sign = 1.0 if direction == 0 else -1.0
                desired_voltage = motor_voltage + direction_sign * mean_torque / 3.0
                desired_e = (60.0 + 80.0 * baseline_i) / (-desired_voltage) - 1.0 - baseline_i
                tonic_excitation = desired_e - feedback_baseline_e - expected_e[direction]
                tonic_inhibition = baseline_i - expected_i[direction]
                angle_source = 2*actuator + (1 if direction == 0 else 0)
                velocity_source = 84 + 2*actuator + (1 if direction == 0 else 0)
                for destination in motor_pools[direction]:
                    add(angle_source, destination, angle_weight)
                    add(velocity_source, destination, velocity_weight)
                    for source in tonic_e:
                        add(source, destination, max(0.05, tonic_excitation) / (300.0 * 0.020 * 8.0))
                    for source in tonic_i:
                        add(source, destination, max(0.05, tonic_inhibition) / (300.0 * 0.020 * 8.0))

    sources = []
    destinations = []
    weights = []
    for pair, value in edges.items():
        sources.append(pair[0])
        destinations.append(pair[1])
        weights.append(value)
    return {
        'kind': kind,
        'signs': signs,
        'parameters': p,
        'sources': np.asarray(sources, dtype=np.int32),
        'destinations': np.asarray(destinations, dtype=np.int32),
        'weights': np.asarray(weights, dtype=np.float64)
    }
