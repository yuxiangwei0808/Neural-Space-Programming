def build(context):
    n = 1024
    kind = np.full(n, 'graded')
    signs = np.ones(n, dtype=np.int8)
    parameters = {
        'rest': np.full(n, -60.0),
        'reset': np.full(n, -65.0),
        'threshold': np.full(n, -57.0),
        'tau_m': np.full(n, 40.0),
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

    def tune(cells, values):
        for name, value in values.items():
            parameters[name][cells] = value

    def wire(origin, target, magnitude):
        if magnitude > 0.000000001:
            for source in origin:
                for destination in target:
                    if source != destination:
                        sources.append(int(source))
                        destinations.append(int(destination))
                        weights.append(float(magnitude))

    sensory = list(range(234))
    kind[sensory] = 'spike'
    tune(sensory, {
        'rest': -65.0, 'reset': -70.0, 'threshold': -60.0,
        'tau_m': 5.0, 'tau_e': 1.0, 'tau_i': 5.0,
        'input_weight': 1.2, 'refractory': 2.0
    })
    signs[list(range(84))] = -1
    motors = list(range(234, 402))
    tune(motors, {
        'tau_m': 5.0, 'tau_e': 20.0, 'tau_i': 20.0,
        'graded_gain': 20.0
    })

    tonic = list(range(402, 410))
    rhythm = [list(range(410 + 16 * phase, 426 + 16 * phase)) for phase in range(3)]
    stop = list(range(458, 474))
    cue = [list(range(474, 482)), list(range(482, 490))]
    memory = [list(range(490, 514)), list(range(514, 538))]
    veto = [list(range(538, 546)), list(range(546, 554))]
    odour = [list(range(554 + 16 * channel, 570 + 16 * channel)) for channel in range(4)]
    steering = [list(range(618, 634)), list(range(634, 650))]
    proximity = list(range(650, 666))
    brake = list(range(666, 682))
    idle = list(range(682, 698))
    delayed = [[list(range(698 + 16 * (3 * channel + stage), 714 + 16 * (3 * channel + stage))) for stage in range(3)] for channel in range(4)]
    turning = [[list(range(890 + 16 * (2 * side + phase), 906 + 16 * (2 * side + phase))) for phase in range(2)] for side in range(2)]
    baseline_inhibition = list(range(954, 970))
    arrival_memory = list(range(970, 986))

    tune(tonic, {'tau_m': 5.0, 'graded_gain': 30.0})
    wire(list(range(84, 168)), tonic, 0.030)
    signs[baseline_inhibition] = -1
    tune(baseline_inhibition, {'tau_m': 5.0, 'graded_gain': 30.0})
    wire(tonic, baseline_inhibition, 0.010)

    for phase in range(3):
        signs[rhythm[phase]] = -1
        tune(rhythm[phase], {
            'threshold': -55.0, 'tau_m': 60.0,
            'tau_e': 20.0, 'tau_i': 50.0,
            'graded_gain': 100.0
        })
        wire(tonic, rhythm[phase], (0.450 + 0.001 * phase) / 48.0)
        wire(rhythm[phase], rhythm[(phase + 1) % 3], 0.0125)

    signs[stop] = -1
    tune(stop, {
        'threshold': -50.0, 'tau_m': 20.0,
        'tau_e': 20.0, 'graded_gain': 30.0
    })
    wire(list(range(226, 234)), stop, 0.025)
    for phase in range(3):
        wire(stop, rhythm[phase], 0.045)
    for side in range(2):
        wire(stop, steering[side], 0.040)

    cue_glomeruli = [[6, 17, 20], [10, 15, 21]]
    for identity in range(2):
        tune(cue[identity], {
            'threshold': -46.0, 'tau_m': 80.0,
            'tau_e': 20.0, 'graded_gain': 30.0
        })
        inputs = [180 + g for g in cue_glomeruli[identity]] + [203 + g for g in cue_glomeruli[identity]]
        wire(inputs, cue[identity], 0.180)
        tune(memory[identity], {
            'threshold': -48.0, 'tau_m': 80.0,
            'tau_e': 20.0, 'tau_i': 50.0, 'graded_gain': 30.0
        })
        wire(cue[identity], memory[identity], 0.015)
        wire(memory[identity], memory[identity], 0.011)
        signs[veto[identity]] = -1
        tune(veto[identity], {
            'tau_m': 20.0, 'tau_e': 20.0, 'graded_gain': 30.0
        })
        wire(memory[identity], veto[identity], 0.006)
        wire(veto[identity], memory[1 - identity], 0.030)

    signs[idle] = -1
    tune(idle, {
        'threshold': -53.0, 'tau_m': 20.0,
        'tau_e': 20.0, 'tau_i': 50.0, 'graded_gain': 30.0
    })
    wire(tonic, idle, 0.010)
    for identity in range(2):
        wire(veto[identity], idle, 0.020)
    for side in range(2):
        wire(idle, steering[side], 0.080)
    wire(idle, proximity, 0.020)
    wire(idle, arrival_memory, 0.020)

    source_glomeruli = [[4, 8, 11, 18], [2, 3, 7, 19]]
    relay_bias = 3.0 / 57.0
    relay_coefficient = (1.0 + relay_bias) / 5700.0
    feedback_fraction = 0.55
    odour_bias = 220.0 / 57.0 - 3.0
    for identity in range(2):
        for side in range(2):
            channel = 2 * identity + side
            tune(odour[channel], {
                'tau_m': 80.0, 'tau_e': 20.0,
                'tau_i': 20.0, 'graded_gain': 100.0
            })
            signs[odour[channel][8:16]] = -1
            inputs = [180 + 23 * side + g for g in source_glomeruli[identity]]
            wire(tonic, odour[channel], odour_bias / 48.0)
            wire(baseline_inhibition, odour[channel], 2.0 / 96.0)
            wire(inputs, odour[channel], 0.060)
            wire(veto[1 - identity], odour[channel], 0.040)
            for stage in range(3):
                cells = delayed[channel][stage]
                signs[cells[8:16]] = -1
                tune(cells, {
                    'tau_m': 80.0, 'tau_e': 20.0,
                    'tau_i': 20.0, 'graded_gain': 100.0
                })
                parent = odour[channel] if stage == 0 else delayed[channel][stage - 1]
                wire(tonic, cells, relay_bias / 48.0)
                wire(parent[0:8], cells, relay_coefficient * (1.0 - feedback_fraction) / 0.160)
                for destination in cells:
                    contributors = 7.0 if destination in cells[0:8] else 8.0
                    wire(cells[0:8], [destination], relay_coefficient * feedback_fraction / (0.020 * contributors))
                wire(veto[1 - identity], cells, 0.040)

    balance = 57.0 / 23.0
    for side in range(2):
        tune(steering[side], {
            'threshold': -57.0, 'tau_m': 80.0,
            'tau_e': 20.0, 'tau_i': 20.0,
            'graded_gain': 80.0
        })
        wire(tonic, steering[side], relay_bias / 48.0)
        for identity in range(2):
            own = 2 * identity + side
            other = 2 * identity + 1 - side
            wire(delayed[own][0][0:8], steering[side], 0.120)
            wire(delayed[other][0][8:16], steering[side], 0.120 * balance)
            wire(delayed[other][2][0:8], steering[side], 0.090)
            wire(delayed[own][2][8:16], steering[side], 0.090 * balance)
        for phase in range(2):
            cells = turning[side][phase]
            signs[cells] = -1
            tune(cells, {
                'threshold': -54.0, 'tau_m': 10.0,
                'tau_e': 20.0, 'tau_i': 50.0,
                'graded_gain': 20.0
            })
            wire(steering[side], cells, 0.020)
            wire(rhythm[phase], cells, 0.016)

    proximity_bias = odour_bias - 0.0192 * 24.6
    for identity in range(2):
        cells = proximity[8 * identity:8 * identity + 8]
        tune(cells, {
            'threshold': -57.0, 'tau_m': 40.0,
            'tau_e': 20.0, 'tau_i': 20.0,
            'graded_gain': 100.0
        })
        inputs = [180 + g for g in source_glomeruli[identity]] + [203 + g for g in source_glomeruli[identity]]
        wire(inputs, cells, 0.120)
        wire(tonic, cells, proximity_bias / 48.0)
        wire(baseline_inhibition, cells, 2.0 / 96.0)
        wire(veto[1 - identity], cells, 0.040)

    tune(arrival_memory, {
        'threshold': -48.0, 'tau_m': 20.0,
        'tau_e': 20.0, 'tau_i': 50.0,
        'graded_gain': 30.0
    })
    wire(proximity, arrival_memory, 0.080)
    wire(arrival_memory, arrival_memory, 0.011)
    signs[brake] = -1
    tune(brake, {
        'threshold': -55.0, 'tau_m': 40.0,
        'tau_e': 20.0, 'graded_gain': 30.0
    })
    wire(arrival_memory, brake, 0.020)
    for phase in range(3):
        wire(brake, rhythm[phase], 0.020)
    for side in range(2):
        wire(brake, steering[side], 0.040)

    jacobian = context['foot_jacobian_mm_per_rad']
    pools = context['motor_pool_cells']
    support_force = 1.80
    baseline_rate = 140.0
    angle_weight = 0.300
    velocity_weight = 0.150
    angle_conductance = angle_weight * 0.020 * 40.0
    velocity_conductance = velocity_weight * 0.020 * 40.0

    for leg in range(6):
        block = jacobian[leg, :, 7 * leg:7 * leg + 7]
        jx = block[0]
        jy = block[1]
        jz = block[2]
        yy = max(float(np.sum(jy * jy)), 0.000001)
        xy = float(np.sum(jx * jy))
        yz = float(np.sum(jy * jz))
        projected_x = jx - (xy / yy) * jy
        projected_z = jz - (yz / yy) * jy
        xx = float(np.sum(projected_x * projected_x))
        zz = float(np.sum(projected_z * projected_z))
        xz = float(np.sum(projected_x * projected_z))
        determinant = max(xx * zz - xz * xz, 0.000001)
        inverse_x = (zz * projected_x - xz * projected_z) / determinant
        inverse_z = (xx * projected_z - xz * projected_x) / determinant
        tripod = 1.0 if leg in [0, 2, 4] else -1.0
        lateral = 1.0 if leg < 3 else -1.0

        for local in range(7):
            joint = 7 * leg + local
            positive = list(pools[2 * joint])
            negative = list(pools[2 * joint + 1])
            support = -support_force * float(jz[local])
            positive_rate = baseline_rate + support / 0.30
            negative_rate = baseline_rate - support / 0.30
            positive_voltage = -57.0 + positive_rate / 20.0
            negative_voltage = -57.0 + negative_rate / 20.0
            positive_ge = (60.0 + 80.0 * angle_conductance) / (-positive_voltage) - 1.0 - angle_conductance
            negative_ge = (60.0 + 80.0 * angle_conductance) / (-negative_voltage) - 1.0 - angle_conductance
            wire(tonic, positive, (positive_ge - velocity_conductance) / 48.0)
            wire(tonic, negative, (negative_ge - velocity_conductance) / 48.0)
            wire([2 * joint], positive, angle_weight)
            wire([2 * joint + 1], negative, angle_weight)
            wire([84 + 2 * joint], negative, velocity_weight)
            wire([85 + 2 * joint], positive, velocity_weight)

            horizontal = 50.0 * 0.36 * float(inverse_x[local])
            vertical = 50.0 * 0.14 * float(inverse_z[local]) + support_force * float(jz[local])
            coefficients = [
                tripod * (-1.154700538 * horizontal - 0.666666667 * vertical),
                tripod * (1.154700538 * horizontal - 0.666666667 * vertical),
                tripod * 1.333333333 * vertical
            ]
            for phase in range(3):
                coefficient = coefficients[phase]
                if coefficient > 0.0:
                    target = negative
                    initial_rate = negative_rate
                    conductance = negative_ge
                else:
                    target = positive
                    initial_rate = positive_rate
                    conductance = positive_ge
                final_rate = max(1.0, initial_rate - abs(coefficient) / 0.15)
                final_voltage = -57.0 + final_rate / 20.0
                required_inhibition = (-60.0 - final_voltage * (1.0 + conductance)) / (80.0 + final_voltage)
                magnitude = max(0.0, required_inhibition - angle_conductance) / 96.0
                wire(rhythm[phase], target, magnitude)

            horizontal_phases = [-1.154700538, 1.154700538]
            for side in range(2):
                direction = 1.0 if side == 0 else -1.0
                for phase in range(2):
                    coefficient = -direction * lateral * 0.300 * tripod * horizontal_phases[phase] * horizontal
                    if coefficient > 0.0:
                        target = positive
                        initial_rate = positive_rate
                        conductance = positive_ge
                    else:
                        target = negative
                        initial_rate = negative_rate
                        conductance = negative_ge
                    final_rate = max(1.0, initial_rate - abs(coefficient) / 0.15)
                    final_voltage = -57.0 + final_rate / 20.0
                    required_inhibition = (-60.0 - final_voltage * (1.0 + conductance)) / (80.0 + final_voltage)
                    magnitude = max(0.0, required_inhibition - angle_conductance) / 96.0
                    wire(turning[side][phase], target, magnitude)

    return {
        'kind': kind,
        'signs': signs,
        'parameters': parameters,
        'sources': np.array(sources, dtype=np.int32),
        'destinations': np.array(destinations, dtype=np.int32),
        'weights': np.array(weights, dtype=np.float64)
    }
