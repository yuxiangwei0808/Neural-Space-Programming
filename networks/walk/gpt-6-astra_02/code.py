def build(context):
    n = int(context['n'])
    kind = np.full(n, 'graded')
    signs = np.ones(n, dtype=np.int8)
    defaults = {'rest': -65.0, 'reset': -70.0, 'threshold': -50.0,
                'tau_m': 20.0, 'tau_e': 20.0, 'tau_i': 20.0,
                'tau_a': 100.0, 'adapt_jump': 0.0, 'refractory': 3.0,
                'input_weight': 0.0, 'graded_gain': 30.0}
    parameters = {name: np.full(n, value) for name, value in defaults.items()}
    sources = []
    destinations = []
    weights = []

    def configure(cells, settings, sign=1):
        signs[cells] = sign
        for name, value in settings.items():
            parameters[name][cells] = value

    def connect(first, second, magnitude):
        magnitude = float(magnitude)
        if magnitude > 0.0:
            for source in first:
                for destination in second:
                    if source != destination:
                        sources.append(source)
                        destinations.append(destination)
                        weights.append(magnitude)

    configure(list(range(168)), {'rest': -63.0, 'threshold': -60.0,
                                'tau_m': 5.0, 'tau_e': 20.0,
                                'input_weight': 0.25, 'graded_gain': 10.0})
    kind[168:180] = 'spike'
    configure(list(range(168, 180)), {'tau_m': 5.0, 'tau_e': 1.0,
                                     'input_weight': 5.0, 'graded_gain': 0.0})
    configure(list(range(180, 226)), {'rest': -63.0, 'threshold': -60.0,
                                      'tau_m': 80.0, 'tau_e': 20.0,
                                      'input_weight': 0.8, 'graded_gain': 10.0})
    kind[226:234] = 'spike'
    configure(list(range(226, 234)), {'tau_m': 5.0, 'tau_e': 1.0,
                                     'input_weight': 5.0, 'graded_gain': 0.0})
    motor_gain = 10.0
    motor_synapse_s = 0.010
    motor_voltage = -40.0
    reference_total = 3.0
    configure(list(range(234, 402)), {'threshold': -60.0, 'tau_m': 5.0,
                                     'tau_e': 10.0, 'tau_i': 10.0,
                                     'graded_gain': motor_gain})

    tonic = list(range(402, 418))
    tonic_inhibition = list(range(418, 434))
    oscillator = [list(range(434 + 16 * p, 450 + 16 * p)) for p in range(3)]
    phase = [list(range(482 + 24 * p, 506 + 24 * p)) for p in range(3)]
    stop = list(range(554, 570))
    cue = [list(range(570 + 16 * p, 586 + 16 * p)) for p in range(2)]
    memory = [list(range(602 + 32 * p, 634 + 32 * p)) for p in range(2)]
    memory_inhibition = [list(range(666 + 16 * p, 682 + 16 * p)) for p in range(2)]
    odor = [[list(range(698 + 24 * (2 * p + side),
                             722 + 24 * (2 * p + side)))
             for side in range(2)] for p in range(2)]
    steering = [[list(range(794 + 48 * (2 * p + side),
                                 842 + 48 * (2 * p + side)))
                 for side in range(2)] for p in range(2)]
    approach_relay = list(range(986, 1002))
    approach_brake = list(range(1002, 1018))

    # Rapid startup followed by self-sustaining tonic recurrent activity.
    configure(tonic, {'rest': -60.0, 'threshold': -57.0,
                      'tau_m': 5.0, 'graded_gain': 100.0})
    connect(list(range(84)), tonic, 0.001)
    connect(list(range(168, 180)), tonic, 0.015)
    connect(list(range(180, 226)), tonic, 0.004)
    connect(tonic, tonic, 0.020)
    configure(tonic_inhibition, {'rest': -60.0, 'threshold': -57.0,
                                 'tau_m': 5.0, 'graded_gain': 100.0}, -1)
    connect(tonic, tonic_inhibition, 1.2 / (16.0 * 300.0 * 0.020))

    # A delayed inhibitory ring supplies the gait rhythm without adaptation.
    for p in range(3):
        configure(oscillator[p], {'tau_m': 80.0, 'tau_i': 50.0,
                                  'graded_gain': 60.0}, -1)
        excitation = 0.65 * (1.0 + 0.030 * math.cos(2.0 * math.pi * p / 3.0))
        connect(tonic, oscillator[p], excitation / (16.0 * 300.0 * 0.020))
        connect(oscillator[(p + 2) % 3], oscillator[p],
                2.16 / (16.0 * 300.0 * 0.050))
        configure(phase[p], {'threshold': -55.0, 'tau_m': 8.0,
                             'tau_i': 20.0, 'graded_gain': 20.0})
        signs[phase[p][12:]] = -1
        connect(tonic, phase[p], 0.60 / (16.0 * 300.0 * 0.020))
        connect(oscillator[p], phase[p], 1.20 / (16.0 * 300.0 * 0.020))

    configure(stop, {'tau_m': 10.0, 'graded_gain': 50.0}, -1)
    connect(list(range(226, 234)), stop, 0.025)
    for population in phase:
        connect(stop, population, 2.40 / (16.0 * 300.0 * 0.020))

    # Competing recurrent assemblies retain the cue independently of gait.
    cue_glomeruli = [[6, 13, 17, 20], [10, 15, 21, 22]]
    for p in range(2):
        configure(cue[p], {'tau_m': 80.0, 'graded_gain': 50.0})
        receptors = [180 + g for g in cue_glomeruli[p]]
        receptors = receptors + [203 + g for g in cue_glomeruli[p]]
        connect(receptors, cue[p], 0.025)
        configure(memory[p], {'tau_m': 20.0, 'graded_gain': 50.0})
        connect(cue[p], memory[p], 0.90 / (16.0 * 300.0 * 0.020))
        connect(memory[p], memory[p], 0.81 / (31.0 * 300.0 * 0.020))
        configure(memory_inhibition[p], {'tau_m': 5.0, 'graded_gain': 50.0}, -1)
        connect(memory[p], memory_inhibition[p], 0.672 / (32.0 * 300.0 * 0.020))
        connect(memory_inhibition[p], memory[1 - p],
                1.68 / (16.0 * 300.0 * 0.020))

    source_glomeruli = [[4, 8, 11, 18], [2, 3, 7, 19]]
    for p in range(2):
        for side in range(2):
            population = odor[p][side]
            configure(population, {'tau_m': 80.0, 'graded_gain': 30.0}, -1)
            base = 180 if side == 0 else 203
            connect([base + g for g in source_glomeruli[p]], population, 0.017)
            connect(memory[p], population, 0.38 / (32.0 * 300.0 * 0.020))
            connect(memory_inhibition[1 - p], population,
                    0.72 / (16.0 * 300.0 * 0.020))

    for p in range(2):
        for side in range(2):
            population = steering[p][side]
            configure(population, {'tau_m': 5.0, 'tau_i': 20.0,
                                    'graded_gain': 30.0})
            signs[population[24:]] = -1
            connect(tonic, population, 0.75 / (16.0 * 300.0 * 0.020))
            connect(oscillator[p + 1], population,
                    1.20 / (16.0 * 300.0 * 0.020))
            for identity in range(2):
                connect(odor[identity][side], population,
                        0.002 / (24.0 * 0.020))
            connect(stop, population, 2.40 / (16.0 * 300.0 * 0.020))

    configure(approach_relay, {'tau_m': 40.0, 'graded_gain': 60.0}, -1)
    configure(approach_brake, {'tau_m': 20.0, 'graded_gain': 60.0}, -1)
    connect(tonic, approach_relay, 0.985 / (16.0 * 300.0 * 0.020))
    connect(tonic, approach_brake, 0.65 / (16.0 * 300.0 * 0.020))
    for identity in range(2):
        for side in range(2):
            connect(odor[identity][side], approach_relay,
                    0.002 / (24.0 * 0.020))
    connect(approach_relay, approach_brake, 0.006 / (16.0 * 0.020))
    for population in phase:
        connect(approach_brake, population, 2.40 / (16.0 * 300.0 * 0.020))
    for pair in steering:
        for population in pair:
            connect(approach_brake, population, 2.40 / (16.0 * 300.0 * 0.020))

    jacobian = context['foot_jacobian_mm_per_rad']
    foot_positions = context['neutral_foot_positions_body_mm']
    body_weight = float(context['body_weight_uN'])
    load_fraction = [0.073, 0.207, 0.220, 0.073, 0.207, 0.220]
    position_gain = 16.0
    velocity_gain = 0.65
    stiffness = 10.0 + position_gain
    viscosity = 0.5 + velocity_gain
    omega = 2.0 * math.pi * 2.5
    amplitude = 150.0
    sine = [0.0, -1.0 / (math.sqrt(3.0) * amplitude),
             1.0 / (math.sqrt(3.0) * amplitude)]
    cosine = [2.0 / (3.0 * amplitude), -1.0 / (3.0 * amplitude),
              -1.0 / (3.0 * amplitude)]

    sensory_ge = 40.0 * 0.25 * 0.020
    sensory_mean = 10.0 * (-63.0 / (1.0 + sensory_ge) + 60.0)
    sensory_slope = 10.0 * 63.0 * 0.25 * 0.020 / ((1.0 + sensory_ge) * (1.0 + sensory_ge))
    excitation_torque_slope = 0.15 * motor_gain * abs(motor_voltage) / reference_total
    angle_weight = position_gain / (excitation_torque_slope * motor_synapse_s * 120.0 * sensory_slope)
    velocity_weight = velocity_gain / (excitation_torque_slope * motor_synapse_s * 4.0 * sensory_slope)
    feedback_ge = sensory_mean * motor_synapse_s * (angle_weight + velocity_weight)

    for leg in range(6):
        block = jacobian[leg, :, 7 * leg:7 * leg + 7]
        x = block[0]
        y = block[1]
        z = block[2]
        regularization = 0.25
        a = float(np.sum(x * x)) + regularization
        b = float(np.sum(x * y))
        c = float(np.sum(x * z))
        d = float(np.sum(y * y)) + regularization
        e = float(np.sum(y * z))
        f = float(np.sum(z * z)) + regularization
        determinant = a * (d * f - e * e) - b * (b * f - c * e) + c * (b * e - c * d)
        qx = ((d * f - e * e) * x + (c * e - b * f) * y
              + (b * e - c * d) * z) / determinant
        qy = ((c * e - b * f) * x + (a * f - c * c) * y
              + (b * c - a * e) * z) / determinant
        qz = ((b * e - c * d) * x + (b * c - a * e) * y
              + (a * d - b * b) * z) / determinant
        tripod = 1.0 if leg in (0, 2, 4) else -1.0
        extension = -1.50 - float(foot_positions[leg, 2])
        outward = 0.18 if leg < 3 else -0.18
        load = 1.05 * body_weight * load_fraction[leg]

        for local in range(7):
            joint = 7 * leg + local
            support = (-load * float(z[local])
                       + stiffness * extension * float(qz[local])
                       + stiffness * outward * float(qy[local]))
            horizontal = tripod * stiffness * 0.28 * float(qx[local])
            vertical = tripod * stiffness * 0.18 * float(qz[local])
            horizontal_velocity = tripod * viscosity * omega * 0.28 * float(qx[local])
            vertical_velocity = tripod * viscosity * omega * 0.18 * float(qz[local])
            load_transfer = tripod * load * float(z[local])
            lateral = (tripod * stiffness * 0.80 * float(qy[local])
                       / (math.sqrt(3.0) * amplitude))
            channels = []
            for p in range(3):
                coefficient = ((horizontal - vertical_velocity) * sine[p]
                               + (vertical + horizontal_velocity + load_transfer) * cosine[p])
                channels.append((phase[p], coefficient, 150.0))
            channels.append((steering[0][0], lateral, 150.0))
            channels.append((steering[0][1], -lateral, 150.0))
            channels.append((steering[1][0], -lateral, 150.0))
            channels.append((steering[1][1], lateral, 150.0))

            phase_total = sum(abs(coefficient) * reference_total * mean_rate
                              / (12.0 * motor_gain)
                              for population, coefficient, mean_rate in channels)
            tonic_total = reference_total - 1.0 - phase_total - feedback_ge
            for direction in range(2):
                motor = list(range(234 + 4 * joint + 2 * direction,
                                   236 + 4 * joint + 2 * direction))
                polarity = 1.0 if direction == 0 else -1.0
                voltage = motor_voltage + polarity * support / (0.30 * motor_gain)
                mean_phase_inhibition = sum(
                    max(0.0, -polarity * coefficient) * reference_total * mean_rate
                    / (12.0 * motor_gain)
                    for population, coefficient, mean_rate in channels)
                tonic_gi = ((-voltage * reference_total - 65.0) / 80.0
                            - mean_phase_inhibition)
                tonic_ge = tonic_total - tonic_gi
                connect(tonic, motor,
                        max(0.0, tonic_ge) / (16.0 * 300.0 * motor_synapse_s))
                connect(tonic_inhibition, motor,
                        max(0.0, tonic_gi) / (16.0 * 300.0 * motor_synapse_s))
                sensor_direction = 1 - direction
                connect([2 * joint + sensor_direction], motor, angle_weight)
                connect([84 + 2 * joint + sensor_direction], motor, velocity_weight)

                for population, coefficient, mean_rate in channels:
                    signed_coefficient = polarity * coefficient
                    half = len(population) // 2
                    magnitude = (abs(coefficient) * reference_total
                                 / (12.0 * motor_gain * half * motor_synapse_s))
                    if signed_coefficient > 0.0:
                        connect(population[:half], motor, magnitude)
                    elif signed_coefficient < 0.0:
                        connect(population[half:], motor, magnitude)

    return {'kind': kind, 'signs': signs, 'parameters': parameters,
            'sources': np.asarray(sources, dtype=np.int32),
            'destinations': np.asarray(destinations, dtype=np.int32),
            'weights': np.asarray(weights, dtype=np.float64)}
