def build(context):
    n = 1024
    kind = np.full(n, 'spike', dtype='<U6')
    signs = np.ones(n, dtype=np.int8)
    p = {
        'rest': np.full(n, -65.0),
        'reset': np.full(n, -65.0),
        'threshold': np.full(n, -50.0),
        'tau_m': np.full(n, 10.0),
        'tau_e': np.full(n, 20.0),
        'tau_i': np.full(n, 50.0),
        'tau_a': np.full(n, 30.0),
        'adapt_jump': np.zeros(n),
        'refractory': np.full(n, 5.0),
        'input_weight': np.zeros(n),
        'graded_gain': np.full(n, 10.0)
    }
    sources = []
    destinations = []
    weights = []

    def edge(a, b, w):
        if w > 0.0 and a != b:
            sources.append(int(a))
            destinations.append(int(b))
            weights.append(float(w))

    def project(a, b, w):
        for i in a:
            for j in b:
                edge(i, j, w)

    def graded(ids, threshold, gain, membrane, inhibition):
        for i in ids:
            kind[i] = 'graded'
            p['threshold'][i] = threshold
            p['graded_gain'][i] = gain
            p['tau_m'][i] = membrane
            p['tau_i'][i] = inhibition

    for i in range(234):
        p['tau_m'][i] = 5.0
        p['tau_e'][i] = 1.0
        p['input_weight'][i] = 4.0

    tonic = list(range(402, 418))
    graded(tonic, -60.0, 20.0, 5.0, 20.0)
    project(list(range(84)), tonic, 0.03)
    project(tonic, tonic, 0.005)

    oscillatory = []
    rhythm = []
    for phase in range(3):
        first = 418 + 16 * phase
        inhibitory = list(range(first, first + 8))
        excitatory = list(range(first + 8, first + 16))
        rhythm.append(inhibitory)
        oscillatory.append(excitatory)
        graded(inhibitory + excitatory, -50.0, 50.0, 10.0, 50.0)
        for i in inhibitory:
            signs[i] = -1
        bias = 0.5 * (1.0 + 0.01 * (1 - phase))
        project(tonic, inhibitory + excitatory, bias / 96.0)
    for phase in range(3):
        following = (phase + 1) % 3
        project(rhythm[phase], rhythm[following] + oscillatory[following], 0.015)

    eyes = list(range(226, 234))
    loom_excitation = list(range(1018, 1021))
    loom_inhibition = list(range(1021, 1024))
    graded(loom_excitation + loom_inhibition, -55.0, 40.0, 40.0, 20.0)
    for i in loom_inhibition:
        signs[i] = -1
    project(eyes, loom_excitation + loom_inhibition, 0.04)
    for group in oscillatory:
        project(loom_inhibition, group, 0.40)

    memory = []
    memory_inhibition = []
    cue_glomeruli = [[6, 13, 17, 20], [10, 15, 21, 22]]
    for choice in range(2):
        detector = list(range(466 + 8 * choice, 474 + 8 * choice))
        latch = list(range(482 + 8 * choice, 490 + 8 * choice))
        suppressor = list(range(498 + 4 * choice, 502 + 4 * choice))
        memory.append(latch)
        memory_inhibition.append(suppressor)
        graded(detector, -52.0, 30.0, 80.0, 20.0)
        graded(latch, -50.0, 30.0, 20.0, 50.0)
        graded(suppressor, -55.0, 30.0, 10.0, 50.0)
        for i in suppressor:
            signs[i] = -1
        for antenna in range(2):
            receptors = [180 + 23 * antenna + g for g in cue_glomeruli[choice]]
            project(receptors, detector, 0.10)
        project(detector, latch, 0.04)
        project(latch, latch, 0.022)
        project(latch, suppressor, 0.01)
    for choice in range(2):
        project(memory_inhibition[choice], memory[1 - choice], 0.10)

    odor_excitation = []
    source_glomeruli = [[4, 8, 11, 18], [2, 3, 7, 19]]
    odor_scale = 58.0 / 65.0
    for channel in range(4):
        first = 506 + 16 * channel
        positive = list(range(first, first + 8))
        odor_excitation.append(positive)
        graded(positive, -55.0, 40.0, 80.0 * odor_scale, 20.0)
        for i in positive:
            p['rest'][i] = -58.0
        antenna = channel % 2
        identity = channel // 2
        receptors = [180 + 23 * antenna + g for g in source_glomeruli[identity]]
        carrier_sum = sum([150.0 * float(context['odor_profile_carrier'][g]) for g in source_glomeruli[identity]])
        carrier_conductance = carrier_sum * 0.025 * 0.020
        odor_tonic = odor_scale * (1.0 + 0.22 - carrier_conductance) - 1.0
        project(tonic, positive, odor_tonic / 96.0)
        project(receptors, positive, 0.050 * odor_scale)

    smooth_excitation = []
    smooth_inhibition = []
    for channel in range(4):
        first = 602 + 16 * channel
        positive = list(range(first, first + 8))
        negative = list(range(first + 8, first + 16))
        smooth_excitation.append(positive)
        smooth_inhibition.append(negative)
        graded(positive + negative, -60.0, 10.0, 80.0, 20.0)
        for i in negative:
            signs[i] = -1
        project(tonic, positive + negative, 0.10 / 96.0)
        project(odor_excitation[channel], positive + negative, 0.006)

    steering = []
    for channel in range(4):
        comparator = list(range(570 + 8 * channel, 578 + 8 * channel))
        steering.append(comparator)
        graded(comparator, -55.0, 100.0, 80.0, 20.0)
        for i in comparator:
            p['rest'][i] = -58.0
        opposite = channel + 1 if channel % 2 == 0 else channel - 1
        project(smooth_excitation[channel], comparator, 0.040)
        project(smooth_inhibition[opposite], comparator, 0.088)
        project(memory[channel // 2], comparator, 0.200 / 48.0)
        project(loom_inhibition, comparator, 0.10)

    for side_index in range(2):
        first = 514 + 16 * side_index
        turn_inhibition = list(range(first, first + 8))
        graded(turn_inhibition, -60.0, 20.0, 40.0, 20.0)
        for i in turn_inhibition:
            signs[i] = -1
        project(tonic, turn_inhibition, (1.0 / 12.0) / 96.0)
        project(steering[side_index], turn_inhibition, 0.005)
        project(steering[2 + side_index], turn_inhibition, 0.005)
        for phase in range(3):
            targets = oscillatory[phase][4 * side_index:4 * side_index + 4]
            project(turn_inhibition, targets, 0.0016)

    brake_bias = list(range(546, 554)) + list(range(562, 570))
    graded(brake_bias, -60.0, 20.0, 5.0, 20.0)
    for i in brake_bias:
        signs[i] = -1
    project(tonic, brake_bias, 0.80 / 96.0)
    for group in steering:
        project(brake_bias, group, 0.28 / 96.0)

    for choice in range(2):
        brake = list(range(666 + 8 * choice, 674 + 8 * choice))
        graded(brake, -50.0, 40.0, 80.0, 50.0)
        for i in brake:
            signs[i] = -1
        project(memory[choice], brake, 1.59 / 48.0)
        project(brake_bias, brake, 4.20 / 240.0)
        project(odor_excitation[2 * choice], brake, 0.020)
        project(odor_excitation[2 * choice + 1], brake, 0.020)
        for group in oscillatory:
            project(brake, group, 0.15)
        for group in steering:
            project(brake, group, 0.10)

    motors = context['motor_pool_cells']
    graded(list(range(234, 402)), -55.0, 10.0, 80.0, 20.0)
    for i in range(234, 402):
        p['rest'][i] = -60.0
    jacobian = context['foot_jacobian_mm_per_rad']
    load = float(context['body_weight_uN']) / 6.0
    stiffness = 30.16
    angle_weight = 0.14
    velocity_weight = 0.10
    feedback_conductance = 40.0 * 0.020 * (angle_weight + velocity_weight)
    vertical_shape = [1.0, -1.0, 0.0]
    horizontal_shape = [-1.0 / np.sqrt(3.0), -1.0 / np.sqrt(3.0), 2.0 / np.sqrt(3.0)]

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
        inverse_x = ((d * f - e * e) * x + (c * e - b * f) * y + (b * e - c * d) * z) / determinant
        inverse_z = ((b * e - c * d) * x + (b * c - a * e) * y + (a * d - b * b) * z) / determinant
        tripod = 1.0 if leg in [0, 2, 4] else -1.0
        side = 1.0 if leg < 3 else -1.0
        side_index = 0 if leg < 3 else 1
        stride_scale = 1.0 + 0.06 * side

        for local in range(7):
            joint = 7 * leg + local
            baseline_torque = stiffness * (-0.20) * float(inverse_z[local]) - load * float(z[local])
            hold_torque = -2.0 * float(inverse_z[local]) - load * float(z[local])
            coefficients = []
            for phase in range(3):
                vertical = (stiffness * 0.46 * float(inverse_z[local]) + load * float(z[local])) * vertical_shape[phase]
                horizontal = stiffness * 0.36 * stride_scale * float(inverse_x[local]) * horizontal_shape[phase]
                coefficients.append(tripod * (vertical + horizontal))
            for direction in range(2):
                direction_sign = 1.0 if direction == 0 else -1.0
                pool = [int(motors[2 * joint + direction, 0]), int(motors[2 * joint + direction, 1])]
                angle_sensor = 2 * joint + (1 if direction == 0 else 0)
                velocity_sensor = 84 + 2 * joint + (1 if direction == 0 else 0)
                project([angle_sensor], pool, angle_weight)
                project([velocity_sensor], pool, velocity_weight)
                phase_mean = 0.0
                for phase in range(3):
                    directed = direction_sign * coefficients[phase]
                    if directed > 0.0:
                        phase_mean += directed / 180.0
                        drive = oscillatory[phase][4 * side_index:4 * side_index + 4]
                        project(drive, pool, directed / (60.0 * 24.0))
                tonic_conductance = 0.625 - feedback_conductance - phase_mean + direction_sign * baseline_torque / 120.0
                project(tonic, pool, (max(0.005, tonic_conductance) + 0.109375) / 96.0)
                project(brake_bias, pool, 1.85 / (96.0 * 3.2))
                for channel in range(4):
                    turn_sign = 1.0 if channel % 2 == 0 else -1.0
                    steering_coefficient = (0.040 / 3.0) * float(x[local]) * side * turn_sign * direction_sign
                    if steering_coefficient > 0.0:
                        project(steering[channel], pool, steering_coefficient / (60.0 * 8.0 * 0.020))
                hold_voltage = -40.0 + direction_sign * hold_torque / 3.0
                hold_voltage = float(np.clip(hold_voltage, -51.0, -29.0))
                project(loom_inhibition, pool, 6.0 / 18.0)
                project(loom_excitation, pool, (6.0 / 18.0) * (80.0 + hold_voltage) / (-hold_voltage))

    for joint in range(42):
        for direction in range(2):
            first = 682 + 8 * joint + 4 * direction
            corrective = [first, first + 1]
            restraining = [first + 2, first + 3]
            graded(corrective + restraining, -45.0, 20.0, 40.0, 20.0)
            for i in restraining:
                signs[i] = -1
            project([2 * joint + direction], corrective + restraining, 0.25)
            same_pool = [int(motors[2 * joint + direction, 0]), int(motors[2 * joint + direction, 1])]
            opposite_pool = [int(motors[2 * joint + 1 - direction, 0]), int(motors[2 * joint + 1 - direction, 1])]
            project(corrective, opposite_pool, 0.08)
            project(restraining, same_pool, 0.08)

    for index in range(len(weights)):
        if 234 <= destinations[index] < 402:
            weights[index] = 3.2 * weights[index]

    return {
        'kind': kind,
        'signs': signs,
        'parameters': p,
        'sources': np.array(sources, dtype=np.int32),
        'destinations': np.array(destinations, dtype=np.int32),
        'weights': np.array(weights, dtype=np.float64)
    }
