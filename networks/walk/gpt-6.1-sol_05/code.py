def build(context):
    n = int(context['n'])
    kind = np.full(n, 'graded')
    signs = np.ones(n, dtype=np.int8)
    parameters = {
        'rest': np.full(n, -65.0),
        'reset': np.full(n, -70.0),
        'threshold': np.full(n, -50.0),
        'tau_m': np.full(n, 20.0),
        'tau_e': np.full(n, 20.0),
        'tau_i': np.full(n, 20.0),
        'tau_a': np.full(n, 30.0),
        'adapt_jump': np.zeros(n),
        'refractory': np.full(n, 5.0),
        'input_weight': np.zeros(n),
        'graded_gain': np.full(n, 20.0)
    }
    sources = []
    destinations = []
    weights = []

    def tune(cells, values, polarity=1, mode='graded'):
        for cell in cells:
            kind[cell] = mode
            signs[cell] = polarity
        for name, value in values.items():
            parameters[name][cells] = value

    def edge(source, destination, magnitude):
        if source != destination and magnitude > 0.0:
            sources.append(int(source))
            destinations.append(int(destination))
            weights.append(float(min(10.0, magnitude)))

    def drive(origin, targets, total_weight):
        magnitude = total_weight / len(origin)
        for source in origin:
            for destination in targets:
                edge(source, destination, magnitude)

    tune(list(range(234)), {
        'rest': -65.0, 'reset': -75.0, 'threshold': -50.0,
        'tau_m': 5.0, 'tau_e': 1.0, 'refractory': 5.0,
        'input_weight': 10.0, 'graded_gain': 0.0
    }, mode='spike')
    tune(list(range(234, 402)), {
        'rest': -65.0, 'reset': -70.0, 'threshold': -60.0,
        'tau_m': 5.0, 'tau_e': 20.0, 'tau_i': 20.0,
        'refractory': 1.0, 'graded_gain': 10.0
    })

    tonic_e = list(range(402, 410))
    tonic_i = list(range(410, 418))
    ring = [list(range(418 + 8 * phase, 426 + 8 * phase)) for phase in range(3)]
    premotor = [[list(range(442 + 12 * side + 4 * phase, 446 + 12 * side + 4 * phase)) + list(range(938 + 12 * (3 * side + phase), 950 + 12 * (3 * side + phase))) for phase in range(3)] for side in range(2)]
    oscill_e = [list(range(466 + 8 * phase, 474 + 8 * phase)) for phase in range(2)]
    oscill_i = [list(range(482 + 8 * phase, 490 + 8 * phase)) for phase in range(2)]
    lifts = [list(range(498 + 8 * phase, 506 + 8 * phase)) for phase in range(2)]
    looming = list(range(514, 522))
    proximity = list(range(522, 530))
    cue_filters = [list(range(530 + 8 * identity, 538 + 8 * identity)) for identity in range(2)]
    memory = [list(range(546 + 16 * identity, 562 + 16 * identity)) for identity in range(2)]
    memory_i = [list(range(578 + 8 * identity, 586 + 8 * identity)) for identity in range(2)]
    odor_filters = [list(range(594 + 16 * group, 610 + 16 * group)) for group in range(4)]
    concentration_filters = [list(range(658, 666)), list(range(1010, 1018))]
    arrival = list(range(666, 682))
    odor_e = [list(range(682 + 64 * group, 714 + 64 * group)) for group in range(4)]
    odor_i = [list(range(714 + 64 * group, 746 + 64 * group)) for group in range(4)]

    tonic_values = {
        'rest': -60.0, 'reset': -65.0, 'threshold': -57.0,
        'tau_m': 5.0, 'graded_gain': 100.0
    }
    tune(tonic_e, tonic_values)
    tune(tonic_i, tonic_values, polarity=-1)
    drive(list(range(168)), tonic_e, 1.68)
    drive(tonic_e, tonic_e, 0.8)
    drive(tonic_e, tonic_i, 0.24)

    ring_drive = [0.505, 0.500, 0.495]
    for phase in range(3):
        tune(ring[phase], {
            'rest': -60.0, 'reset': -65.0, 'threshold': -57.0,
            'tau_m': 80.0, 'tau_e': 20.0,
            'tau_i': 50.0, 'graded_gain': 30.0
        }, polarity=-1)
        drive(tonic_e, ring[phase], ring_drive[phase] / 6.0)
        drive(ring[(phase + 2) % 3], ring[phase], 0.1)

    phase_values = {
        'rest': -65.0, 'reset': -70.0, 'threshold': -57.0,
        'tau_m': 10.0, 'tau_e': 20.0, 'tau_i': 20.0,
        'graded_gain': 20.0
    }
    for side in range(2):
        for phase in range(3):
            tune(premotor[side][phase], phase_values)
            drive(tonic_e, premotor[side][phase], 0.2 / 6.0)
            drive(ring[phase], premotor[side][phase], 0.05)

    for phase in range(2):
        tune(oscill_e[phase], phase_values)
        tune(oscill_i[phase], phase_values, polarity=-1)
        drive(tonic_e, oscill_e[phase] + oscill_i[phase], 0.2 / 6.0)
        drive(ring[phase + 1], oscill_e[phase] + oscill_i[phase], 0.05)
        tune(lifts[phase], {
            'rest': -60.0, 'reset': -65.0, 'threshold': -57.0,
            'tau_m': 5.0, 'tau_e': 20.0, 'tau_i': 20.0,
            'graded_gain': 100.0
        })
        drive(tonic_e, lifts[phase], 0.04 / 6.0)
        drive(oscill_e[phase], lifts[phase], 0.15)
        drive(oscill_i[1 - phase], lifts[phase], 0.15 * 57.0 / 23.0)

    cue_glomeruli = [[6, 13, 17, 20], [10, 15, 21, 22]]
    for identity in range(2):
        tune(cue_filters[identity], {
            'rest': -65.0, 'reset': -70.0, 'threshold': -53.0,
            'tau_m': 80.0, 'tau_e': 20.0, 'graded_gain': 20.0
        })
        cue_inputs = []
        for antenna in range(2):
            for glomerulus in cue_glomeruli[identity]:
                cue_inputs.append(180 + 23 * antenna + glomerulus)
        drive(cue_inputs, cue_filters[identity], 0.72)
        tune(memory[identity], {
            'rest': -65.0, 'reset': -70.0, 'threshold': -50.0,
            'tau_m': 20.0, 'tau_e': 20.0, 'tau_i': 20.0,
            'graded_gain': 20.0
        })
        tune(memory_i[identity], tonic_values, polarity=-1)
        drive(cue_filters[identity], memory[identity], 0.4)
        drive(memory[identity], memory[identity], 0.62)
        drive(memory[identity], memory_i[identity], 0.12)
        drive(memory_i[identity], memory[1 - identity], 1.6)

    source_glomeruli = [[4, 8, 11, 18], [2, 3, 7, 19]]
    for identity in range(2):
        for antenna in range(2):
            group = 2 * identity + antenna
            tune(odor_filters[group], {
                'rest': -63.0, 'reset': -70.0, 'threshold': -60.0,
                'tau_m': 80.0, 'tau_e': 20.0, 'tau_i': 20.0,
                'graded_gain': 25.0
            })
            drive(tonic_e, odor_filters[group], 0.0365 / 6.0)
            for channel in range(4):
                glomerulus = source_glomeruli[identity][channel]
                receptor = 180 + 23 * antenna + glomerulus
                channel_cells = odor_filters[group][4 * channel:4 * channel + 4]
                drive([receptor], channel_cells, 0.2)
            odor_values = {
                'rest': -70.0, 'reset': -70.0, 'threshold': -57.0,
                'tau_m': 80.0, 'tau_e': 20.0, 'tau_i': 20.0,
                'graded_gain': 8.3
            }
            tune(odor_e[group], odor_values)
            tune(odor_i[group], odor_values, polarity=-1)
            odor_targets = odor_e[group] + odor_i[group]
            drive(odor_filters[group], odor_targets, 0.13)
            drive(tonic_i, odor_targets, 0.05 / 6.0)
            drive(memory[identity], odor_targets, 0.438 / 6.0)
            drive(memory_i[1 - identity], odor_targets, 0.25)

    for side in range(2):
        for phase in range(3):
            for identity in range(2):
                same = 2 * identity + side
                opposite = 2 * identity + 1 - side
                drive(odor_e[opposite], premotor[side][phase], 0.072)
                drive(odor_i[same], premotor[side][phase], 0.1512)

    tune(looming, {
        'rest': -65.0, 'reset': -70.0, 'threshold': -55.0,
        'tau_m': 20.0, 'tau_e': 20.0, 'graded_gain': 20.0
    }, polarity=-1)
    drive(list(range(226, 234)), looming, 0.24)

    tune(proximity, {
        'rest': -65.0, 'reset': -70.0, 'threshold': -55.0,
        'tau_m': 20.0, 'tau_e': 20.0, 'graded_gain': 20.0
    }, polarity=-1)
    for identity in range(2):
        tune(concentration_filters[identity], {
            'rest': -65.0, 'reset': -70.0, 'threshold': -51.0,
            'tau_m': 80.0, 'tau_e': 20.0, 'tau_i': 20.0,
            'graded_gain': 20.0
        })
        concentration_inputs = []
        for antenna in range(2):
            for glomerulus in source_glomeruli[identity]:
                concentration_inputs.append(180 + 23 * antenna + glomerulus)
        drive(concentration_inputs, concentration_filters[identity], 0.84)
        drive(memory_i[1 - identity], concentration_filters[identity], 0.3)
        drive(concentration_filters[identity], arrival, 0.8)

    tune(arrival, {
        'rest': -65.0, 'reset': -70.0, 'threshold': -50.0,
        'tau_m': 40.0, 'tau_e': 20.0, 'tau_i': 20.0,
        'graded_gain': 20.0
    })
    drive(arrival, arrival, 0.20)
    drive(arrival, proximity, 0.2)

    for phase in range(2):
        drive(looming, lifts[phase], 0.15)
        drive(proximity, lifts[phase], 0.7)
    for side in range(2):
        for phase in range(3):
            drive(looming, premotor[side][phase], 0.12)
            drive(proximity, premotor[side][phase], 0.6)

    jacobian = context['foot_jacobian_mm_per_rad']
    body_weight = float(context['body_weight_uN'])
    tripod = [0, 1, 0, 1, 0, 1]
    stiffness = 22.0
    for leg in range(6):
        block = jacobian[leg, :, 7 * leg:7 * leg + 7]
        row_x = block[0]
        row_y = block[1]
        row_z = block[2]
        gram_xx = float(np.sum(row_x * row_x))
        gram_xy = float(np.sum(row_x * row_y))
        gram_xz = float(np.sum(row_x * row_z))
        gram_yy = float(np.sum(row_y * row_y)) + 0.35
        gram_yz = float(np.sum(row_y * row_z))
        gram_zz = float(np.sum(row_z * row_z))
        determinant = gram_xx * (gram_yy * gram_zz - gram_yz * gram_yz) - gram_xy * (gram_xy * gram_zz - gram_xz * gram_yz) + gram_xz * (gram_xy * gram_yz - gram_xz * gram_yy)
        inverse_xx = (gram_yy * gram_zz - gram_yz * gram_yz) / determinant
        inverse_xy = (gram_xz * gram_yz - gram_xy * gram_zz) / determinant
        inverse_xz = (gram_xy * gram_yz - gram_xz * gram_yy) / determinant
        inverse_yz = (gram_xy * gram_xz - gram_xx * gram_yz) / determinant
        inverse_zz = (gram_xx * gram_yy - gram_xy * gram_xy) / determinant
        map_x = row_x * inverse_xx + row_y * inverse_xy + row_z * inverse_xz
        map_z = row_x * inverse_xz + row_y * inverse_yz + row_z * inverse_zz
        x_amplitude = min(0.50, 0.65 / max(0.1, float(np.max(np.abs(map_x)))))
        lift_amplitude = min(0.95, 0.95 / max(0.1, float(np.max(np.abs(map_z)))))
        phase = tripod[leg]
        side = 0 if leg < 3 else 1
        horizontal_sign = 1.0 if phase == 0 else -1.0
        for local_joint in range(7):
            actuator = 7 * leg + local_joint
            support_bias = -float(row_z[local_joint]) * body_weight / 6.0 - stiffness * float(map_z[local_joint]) * 0.34
            support_bias = max(-12.0, min(12.0, support_bias))
            horizontal_coefficient = horizontal_sign * stiffness * float(map_x[local_joint]) * x_amplitude / 57.0
            vertical_coefficient = stiffness * float(map_z[local_joint]) * lift_amplitude / 300.0
            commands = [
                (premotor[side][0], horizontal_coefficient),
                (premotor[side][1], -0.5 * horizontal_coefficient),
                (premotor[side][2], -0.5 * horizontal_coefficient),
                (lifts[phase], vertical_coefficient)
            ]
            for direction in range(2):
                direction_sign = 1.0 if direction == 0 else -1.0
                motor_cells = [234 + 4 * actuator + 2 * direction, 235 + 4 * actuator + 2 * direction]
                desired_rate = 150.0 + direction_sign * support_bias / 0.3
                voltage_magnitude = 60.0 - desired_rate / 10.0
                excitation_gain = 10.0 * voltage_magnitude * voltage_magnitude / 89.0
                tonic_conductance = 89.0 / voltage_magnitude - 1.3 - 0.8 * (0.14 + 0.30)
                for term, command in enumerate(commands):
                    population, coefficient = command
                    if coefficient * direction_sign > 0.0:
                        command_weight = abs(coefficient) / (0.15 * excitation_gain * 0.02)
                        drive(population, motor_cells, command_weight)
                        if term < 3:
                            tonic_conductance -= 0.02 * command_weight * 18.0
                drive(tonic_e, motor_cells, max(0.005, tonic_conductance) / 6.0)
                drive(tonic_i, motor_cells, 0.3 / 6.0)
                receptor_direction = 1 if direction == 0 else 0
                drive([2 * actuator + receptor_direction], motor_cells, 0.14)
                drive([84 + 2 * actuator + receptor_direction], motor_cells, 0.30)

    return {
        'kind': kind,
        'signs': signs,
        'parameters': parameters,
        'sources': np.array(sources, dtype=np.int32),
        'destinations': np.array(destinations, dtype=np.int32),
        'weights': np.array(weights, dtype=np.float64)
    }
