def build(context):
    n = 1024
    kind = np.full(n, 'graded')
    signs = np.ones(n, dtype=np.int8)
    parameters = {
        'rest': np.full(n, -65.0),
        'reset': np.full(n, -65.0),
        'threshold': np.full(n, -55.0),
        'tau_m': np.full(n, 80.0),
        'tau_e': np.full(n, 20.0),
        'tau_i': np.full(n, 50.0),
        'tau_a': np.full(n, 30.0),
        'adapt_jump': np.zeros(n),
        'refractory': np.full(n, 2.0),
        'input_weight': np.zeros(n),
        'graded_gain': np.zeros(n)
    }
    sources = []
    destinations = []
    weights = []

    def connect(source, destination, weight):
        if weight > 0.0 and source != destination:
            sources.append(int(source))
            destinations.append(int(destination))
            weights.append(float(weight))

    kind[:234] = 'spike'
    parameters['threshold'][:234] = -50.0
    parameters['tau_m'][:234] = 5.0
    parameters['tau_e'][:234] = 1.0
    parameters['tau_i'][:234] = 2.0
    parameters['refractory'][:234] = 4.0
    parameters['input_weight'][:234] = 8.0

    motor_cells = np.arange(234, 402)
    parameters['rest'][motor_cells] = -60.0
    parameters['threshold'][motor_cells] = -57.0
    parameters['tau_m'][motor_cells] = 10.0
    parameters['tau_e'][motor_cells] = 20.0
    parameters['tau_i'][motor_cells] = 20.0
    parameters['graded_gain'][motor_cells] = 20.0

    tonic_e = list(range(402, 418))
    tonic_i = list(range(418, 434))
    ring = [list(range(434 + 16 * h, 450 + 16 * h)) for h in range(3)]
    memory = [list(range(482, 506)), list(range(506, 530))]
    odor_filter = [list(range(530 + 112 * h, 594 + 112 * h)) for h in range(4)]
    odor_steer = [list(range(594 + 112 * h, 626 + 112 * h)) for h in range(4)]
    odor_evidence = [list(range(626 + 112 * h, 642 + 112 * h)) for h in range(4)]
    looming = list(range(978, 994))
    arrival_trigger = list(range(994, 1008))
    arrival_latch = list(range(1008, 1016))
    arrival_brake = list(range(1016, 1024))

    # Proprioceptive background activity supplies sustained tonic drive.
    for population in (tonic_e, tonic_i):
        parameters['rest'][population] = -60.0
        parameters['threshold'][population] = -57.0
        parameters['tau_m'][population] = 5.0
        parameters['graded_gain'][population] = 100.0
    signs[tonic_i] = -1
    for destination in tonic_e:
        for source in range(84):
            connect(source, destination, 0.004)
    for source in tonic_e:
        for destination in tonic_i:
            connect(source, destination, 0.6 / (16.0 * 300.0 * 0.020))

    # Three recurrent inhibitory populations generate the gait rhythm.
    for h in range(3):
        signs[ring[h]] = -1
        parameters['threshold'][ring[h]] = -55.1 + 0.1 * h
        parameters['graded_gain'][ring[h]] = 50.0
        for destination in ring[h]:
            for source in tonic_e:
                connect(source, destination, 0.5 / (16.0 * 300.0 * 0.020))
        for source in ring[h]:
            for destination in ring[(h + 1) % 3]:
                connect(source, destination, 0.08 / 16.0)

    # Cue-specific recurrent excitation maintains identity across the delay.
    cue_features = ((6, 13, 17, 20), (10, 15, 21, 22))
    for identity in range(2):
        population = memory[identity]
        parameters['graded_gain'][population] = 30.0
        for destination in population:
            for antenna in range(2):
                for feature in cue_features[identity]:
                    connect(180 + 23 * antenna + feature, destination, 0.06)
            for source in population:
                if source != destination:
                    connect(source, destination, 0.4 / 23.0)

    # Receptors are filtered separately before their signals are combined.
    source_features = ((4, 8, 11, 18), (2, 3, 7, 19))
    for identity in range(2):
        for antenna in range(2):
            channel = 2 * identity + antenna
            population = odor_filter[channel]
            parameters['rest'][population] = -60.0
            parameters['threshold'][population] = -57.0
            parameters['tau_m'][population] = 80.0
            parameters['graded_gain'][population] = 20.0
            for feature_index in range(4):
                receptor = 180 + 23 * antenna + source_features[identity][feature_index]
                for replica in range(16):
                    destination = population[16 * feature_index + replica]
                    connect(receptor, destination, 0.25)
                    for source in tonic_e:
                        connect(source, destination, 0.1 / (16.0 * 300.0 * 0.020))
            for readout in (odor_steer[channel], odor_evidence[channel]):
                parameters['threshold'][readout] = -46.0
                parameters['graded_gain'][readout] = 100.0
                for destination in readout:
                    for source in tonic_i:
                        connect(source, destination, 8.0 / (16.0 * 300.0 * 0.050))
                    for source in memory[identity]:
                        connect(source, destination, 6.05 / (24.0 * 300.0 * 0.020))
                    for source in population:
                        connect(source, destination, 0.005 / (64.0 * 0.020))

    signs[looming] = -1
    parameters['tau_m'][looming] = 20.0
    parameters['graded_gain'][looming] = 30.0
    for destination in looming:
        for source in range(226, 234):
            connect(source, destination, 0.02)

    # Arrival requires elevated evidence for the remembered source.
    # The lower evidence threshold widens capture around the source peak.
    parameters['threshold'][arrival_trigger] = -45.0
    parameters['tau_m'][arrival_trigger] = 20.0
    parameters['graded_gain'][arrival_trigger] = 10.0
    arrival_weight = (65.0 / 45.0 - 1.0) / (32.0 * 125.0 * 0.020)
    for destination in arrival_trigger:
        for population in odor_evidence:
            for source in population:
                connect(source, destination, arrival_weight)

    parameters['graded_gain'][arrival_latch] = 30.0
    for destination in arrival_latch:
        for source in arrival_trigger:
            connect(source, destination, 0.08)
        for source in arrival_latch:
            if source != destination:
                connect(source, destination, 0.4 / 7.0)

    signs[arrival_brake] = -1
    parameters['rest'][arrival_brake] = -60.0
    parameters['threshold'][arrival_brake] = -57.0
    parameters['tau_m'][arrival_brake] = 5.0
    parameters['graded_gain'][arrival_brake] = 100.0
    for destination in arrival_brake:
        for source in arrival_latch:
            connect(source, destination, 0.6 / (8.0 * 300.0 * 0.020))

    # Both brakes inhibit movement while preserving posture and cue memory.
    for population in (looming, arrival_brake):
        for source in population:
            for phase in ring:
                for destination in phase:
                    connect(source, destination, 0.2 / len(population))
            for readout in odor_steer:
                for destination in readout:
                    connect(source, destination, 2.0 / (len(population) * 300.0 * 0.050))

    jacobian = np.asarray(context['foot_jacobian_mm_per_rad'])
    foot_positions = np.asarray(context['neutral_foot_positions_body_mm'])
    pool_cells = np.asarray(context['motor_pool_cells'])
    body_weight = float(context['body_weight_uN'])

    proportional_gain = 24.0
    derivative_gain = 0.35
    effective_stiffness = 10.0 + proportional_gain
    forward_excursion = 0.30
    vertical_excursion = 0.15
    standing_depth = 1.30
    stance_x_offset = -0.30
    lateral_regularization = 0.50
    phase_amplitude = 125.0
    phase_mean = 125.0
    motor_voltage = -51.0
    motor_gain = 20.0
    motor_synapse_seconds = 0.020
    tonic_inhibition = 4.0
    steering_force_gain = 0.060

    load_center_x = -0.90
    load_center_y = 0.0
    stance_load = np.zeros(6)
    load_slope = np.zeros(6)
    for tripod in ((0, 4, 2), (3, 1, 5)):
        first, second, third = tripod
        x1 = float(foot_positions[first, 0]) + stance_x_offset
        x2 = float(foot_positions[second, 0]) + stance_x_offset
        x3 = float(foot_positions[third, 0]) + stance_x_offset
        y1 = float(foot_positions[first, 1])
        y2 = float(foot_positions[second, 1])
        y3 = float(foot_positions[third, 1])
        area = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
        first_load = ((y2 - y3) * (load_center_x - x3) + (x3 - x2) * (load_center_y - y3)) / area
        second_load = ((y3 - y1) * (load_center_x - x3) + (x1 - x3) * (load_center_y - y3)) / area
        stance_load[first] = first_load
        stance_load[second] = second_load
        stance_load[third] = 1.0 - first_load - second_load
        load_slope[first] = -(y2 - y3) / area
        load_slope[second] = -(y3 - y1) / area
        load_slope[third] = -load_slope[first] - load_slope[second]

    for leg in range(6):
        block = jacobian[leg, :, 7 * leg:7 * leg + 7]
        jx = block[0]
        jy = block[1]
        jz = block[2]
        xx = float(np.sum(jx * jx))
        xy = float(np.sum(jx * jy))
        xz = float(np.sum(jx * jz))
        yy = float(np.sum(jy * jy)) + lateral_regularization
        yz = float(np.sum(jy * jz))
        zz = float(np.sum(jz * jz))
        determinant = xx * (yy * zz - yz * yz) - xy * (xy * zz - yz * xz) + xz * (xy * yz - yy * xz)
        inverse_x = ((yy * zz - yz * yz) * jx + (xz * yz - xy * zz) * jy + (xy * yz - xz * yy) * jz) / determinant
        inverse_z = ((xy * yz - xz * yy) * jx + (xy * xz - xx * yz) * jy + (xx * yy - xy * xy) * jz) / determinant
        extension = standing_depth + float(foot_positions[leg, 2])
        tripod_sign = 1.0 if leg in (0, 2, 4) else -1.0
        side_sign = 1.0 if leg < 3 else -1.0
        mean_load = 0.5 * body_weight * float(stance_load[leg])
        moving_load = 0.5 * body_weight * forward_excursion * float(load_slope[leg])

        for local_joint in range(7):
            joint = 7 * leg + local_joint
            x_coefficient = effective_stiffness * forward_excursion * float(inverse_x[local_joint]) - float(jz[local_joint]) * moving_load
            z_coefficient = effective_stiffness * vertical_excursion * float(inverse_z[local_joint]) + mean_load * float(jz[local_joint])
            phase_coefficients = np.array([
                tripod_sign * 2.0 * z_coefficient / (3.0 * phase_amplitude),
                tripod_sign * (-z_coefficient / (3.0 * phase_amplitude) - x_coefficient / (np.sqrt(3.0) * phase_amplitude)),
                tripod_sign * (-z_coefficient / (3.0 * phase_amplitude) + x_coefficient / (np.sqrt(3.0) * phase_amplitude))
            ])
            coefficient_mass = 0.5 * float(np.sum(np.abs(phase_coefficients)))
            inhibition_fraction = phase_mean * coefficient_mass / (0.15 * motor_gain * (80.0 + motor_voltage))
            reference_total = (60.0 + 80.0 * tonic_inhibition) / (-motor_voltage - 80.0 * inhibition_fraction)
            mean_inhibition = tonic_inhibition + reference_total * inhibition_fraction

            angle_weight = proportional_gain * reference_total / (0.15 * motor_gain * (-motor_voltage) * motor_synapse_seconds * 120.0)
            velocity_weight = derivative_gain * reference_total / (0.15 * motor_gain * (-motor_voltage) * motor_synapse_seconds * 4.0)
            mean_feedback_excitation = motor_synapse_seconds * 40.0 * (angle_weight + velocity_weight)
            support_torque = -float(jz[local_joint]) * mean_load - effective_stiffness * extension * float(inverse_z[local_joint]) + effective_stiffness * stance_x_offset * float(inverse_x[local_joint])

            for direction in range(2):
                torque_sign = 1.0 if direction == 0 else -1.0
                desired_voltage = motor_voltage + torque_sign * support_torque / (2.0 * 0.15 * motor_gain)
                required_excitation = (-60.0 - 80.0 * mean_inhibition) / desired_voltage - 1.0 - mean_inhibition
                tonic_excitation = required_excitation - mean_feedback_excitation
                cells = pool_cells[2 * joint + direction]
                for destination in cells:
                    for source in tonic_e:
                        connect(source, destination, tonic_excitation / (16.0 * 300.0 * motor_synapse_seconds))
                    for source in tonic_i:
                        connect(source, destination, tonic_inhibition / (16.0 * 300.0 * motor_synapse_seconds))
                    connect(2 * joint + 1 - direction, destination, angle_weight)
                    connect(84 + 2 * joint + 1 - direction, destination, velocity_weight)

            for h in range(3):
                coefficient = float(phase_coefficients[h])
                inhibited_direction = 1 if coefficient > 0.0 else 0
                phase_weight = abs(coefficient) * reference_total / (0.15 * motor_gain * (80.0 + motor_voltage) * motor_synapse_seconds * 16.0)
                for source in ring[h]:
                    for destination in pool_cells[2 * joint + inhibited_direction]:
                        connect(source, destination, phase_weight)

            turn_coefficient = steering_force_gain * side_sign * float(jx[local_joint])
            for identity in range(2):
                for antenna in range(2):
                    coefficient = turn_coefficient * (1.0 if antenna == 0 else -1.0)
                    excited_direction = 0 if coefficient > 0.0 else 1
                    steering_weight = abs(coefficient) * reference_total / (0.15 * motor_gain * (-motor_voltage) * motor_synapse_seconds * 32.0)
                    for source in odor_steer[2 * identity + antenna]:
                        for destination in pool_cells[2 * joint + excited_direction]:
                            connect(source, destination, steering_weight)

    return {
        'kind': kind,
        'signs': signs,
        'parameters': parameters,
        'sources': np.array(sources, dtype=np.int32),
        'destinations': np.array(destinations, dtype=np.int32),
        'weights': np.array(weights, dtype=np.float64)
    }
