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
        'tau_a': np.full(n, 100.0),
        'adapt_jump': np.zeros(n),
        'refractory': np.full(n, 2.0),
        'input_weight': np.zeros(n),
        'graded_gain': np.zeros(n)
    }
    edges = {}

    def configure(cells, sign, rest, threshold, tm, te, ti, gain):
        for cell in cells:
            signs[cell] = sign
            parameters['rest'][cell] = rest
            parameters['threshold'][cell] = threshold
            parameters['tau_m'][cell] = tm
            parameters['tau_e'][cell] = te
            parameters['tau_i'][cell] = ti
            parameters['graded_gain'][cell] = gain

    def edge(source, destination, weight):
        source = int(source)
        destination = int(destination)
        if source != destination and weight > 0.0:
            pair = (source, destination)
            edges[pair] = edges.get(pair, 0.0) + float(weight)

    def project(sources, destinations, total_weight):
        weight = total_weight / len(sources)
        for source in sources:
            for destination in destinations:
                edge(source, destination, weight)

    for cell in range(234):
        kind[cell] = 'spike'
        parameters['tau_m'][cell] = 5.0
        parameters['tau_e'][cell] = 1.0
        parameters['tau_i'][cell] = 2.0
        parameters['refractory'][cell] = 5.0
        parameters['input_weight'][cell] = 10.0
        if cell < 168:
            signs[cell] = -1

    motor_cells = context['motor_pool_cells']
    configure(range(234, 402), 1, -63.0, -60.0, 20.0, 20.0, 20.0, 5.0)

    tonic = list(range(402, 416))
    configure(tonic, 1, -63.0, -60.0, 10.0, 20.0, 20.0, 20.0)
    for source in tonic:
        for destination in tonic:
            edge(source, destination, 0.1 / 13.0)
    for source in range(180, 226):
        for destination in tonic:
            edge(source, destination, 0.03)

    def tonic_drive(destinations, conductance):
        project(tonic, destinations, conductance / 6.0)

    source_glomeruli = [[4, 8, 11, 18], [2, 3, 7, 19]]
    for identity in range(2):
        for antenna in range(2):
            for glomerulus in source_glomeruli[identity]:
                cell = 180 + 23 * antenna + glomerulus
                kind[cell] = 'graded'
                configure([cell], 1, -63.0, -60.0, 80.0, 20.0, 20.0, 25.0)
                parameters['input_weight'][cell] = 0.2
                tonic_drive([cell], 0.08)

    clock_e = []
    clock_i = []
    for phase in range(3):
        start = 416 + 32 * phase
        excitatory = list(range(start, start + 16))
        inhibitory = list(range(start + 16, start + 32))
        clock_e.append(excitatory)
        clock_i.append(inhibitory)
        configure(excitatory, 1, -63.0, -60.0, 80.0, 20.0, 50.0, 10.0)
        configure(inhibitory, -1, -63.0, -60.0, 80.0, 20.0, 50.0, 10.0)
        tonic_drive(excitatory + inhibitory, 1.0 + 0.008 * (phase - 1))
    for phase in range(3):
        successor = (phase + 1) % 3
        project(clock_i[phase], clock_e[successor] + clock_i[successor], 0.8)

    lift_e = []
    lift_i = []
    for phase in range(2):
        start = 512 + 24 * phase
        excitatory = list(range(start, start + 12))
        inhibitory = list(range(start + 12, start + 24))
        lift_e.append(excitatory)
        lift_i.append(inhibitory)
        configure(excitatory, 1, -65.0, -55.0, 5.0, 5.0, 5.0, 15.0)
        configure(inhibitory, -1, -65.0, -55.0, 5.0, 5.0, 5.0, 15.0)
        project(clock_e[phase], excitatory + inhibitory, 0.6)
        project(clock_i[1 - phase], excitatory + inhibitory, 1.32)

    memory = []
    memory_i = []
    cue_detector = []
    cue_glomeruli = [[6, 13, 17, 20], [10, 15, 21, 22]]
    for identity in range(2):
        active = list(range(584 + 32 * identity, 616 + 32 * identity))
        inhibitory = list(range(648 + 16 * identity, 664 + 16 * identity))
        detector = list(range(680 + 16 * identity, 696 + 16 * identity))
        memory.append(active)
        memory_i.append(inhibitory)
        cue_detector.append(detector)
        configure(active, 1, -63.0, -60.0, 40.0, 20.0, 50.0, 20.0)
        configure(inhibitory, -1, -63.0, -60.0, 20.0, 20.0, 50.0, 20.0)
        configure(detector, 1, -65.0, -55.0, 80.0, 20.0, 20.0, 10.0)
        for source in active:
            for destination in active:
                edge(source, destination, 0.15 / 31.0)
        project(active, inhibitory, 0.15)
        project(detector, active, 0.18)
        for antenna in range(2):
            for glomerulus in cue_glomeruli[identity]:
                source = 180 + 23 * antenna + glomerulus
                for destination in detector:
                    edge(source, destination, 0.09)
    project(memory_i[0], memory[1], 0.3)
    project(memory_i[1], memory[0], 0.3)

    tonic_i = list(range(920, 936))
    configure(tonic_i, -1, -63.0, -60.0, 10.0, 20.0, 20.0, 20.0)
    tonic_drive(tonic_i, 1.0)

    goal = []
    goal_latch = []
    for identity in range(2):
        inhibitory = list(range(560 + 12 * identity, 572 + 12 * identity))
        active = list(range(904 + 8 * identity, 912 + 8 * identity))
        goal.append(inhibitory)
        goal_latch.append(active)
        configure(inhibitory, -1, -63.0, -60.0, 80.0, 20.0, 50.0, 100.0)
        configure(active, 1, -63.0, -60.0, 80.0, 20.0, 50.0, 100.0)
        project(tonic_i, active + inhibitory, 1.3 / 15.0)
        for antenna in range(2):
            for glomerulus in source_glomeruli[identity]:
                source = 180 + 23 * antenna + glomerulus
                for destination in active + inhibitory:
                    edge(source, destination, 0.0205)
        for source in active:
            for destination in active:
                edge(source, destination, 0.12 / 7.0)
        project(active, inhibitory, 0.12)
        project(memory_i[1 - identity], active + inhibitory, 0.4)
        for phase in range(3):
            project(inhibitory, clock_e[phase] + clock_i[phase], 1.2)
        for phase in range(2):
            project(inhibitory, lift_e[phase] + lift_i[phase], 0.5)

    odor = []
    filtered_e = []
    filtered_i = []
    steering_e = []
    steering_i = []
    for channel in range(4):
        start = 712 + 16 * channel
        cells = list(range(start, start + 16))
        odor.append(cells)
        configure(cells, 1, -63.0, -60.0, 20.0, 20.0, 20.0, 25.0)
        tonic_drive(cells, 0.0813)
        identity = channel // 2
        antenna = channel % 2
        for glomerulus in source_glomeruli[identity]:
            source = 180 + 23 * antenna + glomerulus
            for destination in cells:
                edge(source, destination, 0.004)

        start = 776 + 32 * channel
        excitatory = list(range(start, start + 16))
        inhibitory = list(range(start + 16, start + 32))
        filtered_e.append(excitatory)
        filtered_i.append(inhibitory)
        configure(excitatory, 1, -63.0, -60.0, 40.0, 20.0, 20.0, 25.0)
        configure(inhibitory, -1, -63.0, -60.0, 40.0, 20.0, 20.0, 25.0)
        tonic_drive(excitatory + inhibitory, 0.02555)
        project(odor[channel], excitatory + inhibitory, 0.055)

        start = 936 + 16 * channel
        excitatory = list(range(start, start + 8))
        inhibitory = list(range(start + 8, start + 16))
        steering_e.append(excitatory)
        steering_i.append(inhibitory)
        configure(excitatory, 1, -63.0, -60.0, 80.0, 20.0, 20.0, 100.0)
        configure(inhibitory, -1, -63.0, -60.0, 80.0, 20.0, 20.0, 100.0)

    for channel in range(4):
        identity = channel // 2
        antenna = channel % 2
        opposite = 2 * identity + 1 - antenna
        other_same = 2 * (1 - identity) + antenna
        other_opposite = 2 * (1 - identity) + 1 - antenna
        destinations = steering_e[channel] + steering_i[channel]
        project(filtered_e[channel], destinations, 0.4)
        project(filtered_e[other_opposite], destinations, 0.4)
        project(filtered_i[opposite], destinations, 1.2)
        project(filtered_i[other_same], destinations, 1.2)
        project(memory_i[1 - identity], destinations, 0.8)
        for identity_goal in range(2):
            project(goal[identity_goal], destinations, 0.8)

    looming = list(range(1000, 1024))
    configure(looming, -1, -65.0, -55.0, 20.0, 20.0, 50.0, 10.0)
    for source in range(226, 234):
        for destination in looming:
            edge(source, destination, 0.04)
    for phase in range(3):
        project(looming, clock_e[phase] + clock_i[phase], 0.7)
    for phase in range(2):
        project(looming, lift_e[phase] + lift_i[phase], 0.3)
    for channel in range(4):
        project(looming, steering_e[channel] + steering_i[channel], 0.8)

    expected_e = np.zeros(84)
    expected_i = np.zeros(84)
    mean_torque = np.zeros(42)
    standing_torque = np.zeros(42)
    for joint in range(42):
        for direction in range(2):
            pool = 2 * joint + direction
            angle_source = 2 * joint + direction
            velocity_source = 84 + 2 * joint + direction
            for destination in motor_cells[pool]:
                edge(angle_source, destination, 0.55)
                edge(velocity_source, destination, 0.14)
            expected_i[pool] += 0.552

    def motor_signal(joint, excitatory, inhibitory, coefficient, mean_rate):
        if abs(coefficient) > 0.000000001:
            direction = 0 if coefficient > 0.0 else 1
            excited_pool = 2 * joint + direction
            inhibited_pool = 2 * joint + 1 - direction
            strength = abs(coefficient) / 0.4
            project(excitatory, motor_cells[excited_pool], strength)
            project(inhibitory, motor_cells[inhibited_pool], strength)
            expected_e[excited_pool] += 0.02 * strength * mean_rate
            expected_i[inhibited_pool] += 0.02 * strength * mean_rate
            mean_torque[joint] += coefficient * mean_rate

    jacobian = context['foot_jacobian_mm_per_rad']
    foot_positions = context['neutral_foot_positions_body_mm']
    weight = float(context['body_weight_uN'])
    loads = [0.13, 0.16, 0.21, 0.13, 0.16, 0.21]
    tripods = [0, 1, 0, 1, 0, 1]
    lift_heights = [0.48, 0.60, 0.70, 0.48, 0.60, 0.70]
    stiffness = 23.0
    damping = 0.68
    angular_frequency = 22.0
    horizontal_scale = 0.30 / 220.0
    root_three = float(np.sqrt(3.0))
    lead = damping * angular_frequency * horizontal_scale
    horizontal_coefficients = [
        -stiffness * horizontal_scale / root_three + lead,
        -stiffness * horizontal_scale / root_three - lead,
        2.0 * stiffness * horizontal_scale / root_three
    ]

    for leg in range(6):
        first = 7 * leg
        jx = jacobian[leg, 0, first:first + 7]
        jy = jacobian[leg, 1, first:first + 7]
        jz = jacobian[leg, 2, first:first + 7]
        a = float(np.sum(jx * jx))
        b = float(np.sum(jy * jy))
        c = float(np.sum(jz * jz))
        d = float(np.sum(jx * jy))
        e = float(np.sum(jx * jz))
        f = float(np.sum(jy * jz))
        c00 = b * c - f * f
        c01 = e * f - d * c
        c02 = d * f - e * b
        c12 = d * e - a * f
        c22 = a * b - d * d
        determinant = a * c00 + d * c01 + e * c02
        inverse_x = (jx * c00 + jy * c01 + jz * c02) / determinant
        inverse_z = (jx * c02 + jy * c12 + jz * c22) / determinant
        tripod = tripods[leg]
        polarity = 1.0 if tripod == 0 else -1.0
        support_force = 1.65 * weight * loads[leg]
        lift_scale = lift_heights[leg] / 230.0
        for local in range(7):
            joint = first + local
            standing_torque[joint] = -float(jz[local]) * support_force
            xgain = polarity * float(inverse_x[local])
            for phase in range(3):
                coefficient = horizontal_coefficients[phase] * xgain
                motor_signal(joint, clock_e[phase], clock_i[phase], coefficient, 75.0)
            lift_coefficient = stiffness * lift_scale * float(inverse_z[local]) + float(jz[local]) * support_force / 230.0
            motor_signal(joint, lift_e[tripod], lift_i[tripod], lift_coefficient, 45.0)
            turn_coefficient = 0.0060 * (float(jx[local]) * float(foot_positions[leg, 1]) - float(jy[local]) * float(foot_positions[leg, 0]))
            for channel in range(4):
                direction = 1.0 if channel % 2 == 0 else -1.0
                motor_signal(joint, steering_e[channel], steering_i[channel], direction * turn_coefficient, 0.0)

    for joint in range(42):
        desired_mean = standing_torque[joint] + mean_torque[joint]
        for direction in range(2):
            pool = 2 * joint + direction
            polarity = 1.0 if direction == 0 else -1.0
            reference_rate = float(np.clip(100.0 + polarity * desired_mean / 0.3, 25.0, 175.0))
            reference_voltage = -60.0 + reference_rate / 5.0
            inhibition = float(expected_i[pool])
            excitation = (-63.0 - 80.0 * inhibition) / reference_voltage - 1.0 - inhibition
            tonic_conductance = max(0.0, excitation - float(expected_e[pool]))
            tonic_drive(motor_cells[pool], tonic_conductance)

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
