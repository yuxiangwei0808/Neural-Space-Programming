def build(context):
    n = int(context['n'])
    kind = np.full(n, 'graded')
    signs = np.ones(n, dtype=np.int8)
    parameters = {
        'rest': np.full(n, -60.0),
        'reset': np.full(n, -65.0),
        'threshold': np.full(n, -50.0),
        'tau_m': np.full(n, 20.0),
        'tau_e': np.full(n, 10.0),
        'tau_i': np.full(n, 20.0),
        'tau_a': np.full(n, 100.0),
        'adapt_jump': np.zeros(n),
        'refractory': np.full(n, 5.0),
        'input_weight': np.zeros(n),
        'graded_gain': np.full(n, 20.0)
    }
    edges = {}

    def configure(cells, values):
        for name, value in values.items():
            parameters[name][cells] = value

    def add(source, destination, weight):
        if source != destination and weight > 0.0:
            if destination >= 234 and destination < 402:
                weight = weight * 1.1575
            pair = (int(source), int(destination))
            edges[pair] = edges.get(pair, 0.0) + float(weight)

    def link(sources, destinations, total):
        weight = total / len(sources)
        for source in sources:
            for destination in destinations:
                add(source, destination, weight)

    def recurrent(cells, total):
        weight = total / (len(cells) - 1)
        for source in cells:
            for destination in cells:
                add(source, destination, weight)

    sensory = list(range(234))
    motors = list(range(234, 402))
    kind[sensory] = 'spike'
    configure(sensory, {
        'rest': -65.0, 'reset': -70.0, 'threshold': -45.0,
        'tau_m': 5.0, 'tau_e': 1.0, 'tau_i': 2.0,
        'input_weight': 10.0, 'graded_gain': 0.0
    })
    configure(motors, {
        'rest': -55.0, 'threshold': -52.0,
        'tau_m': 20.0, 'tau_e': 20.0, 'tau_i': 20.0,
        'graded_gain': 10.0
    })
    signs[list(range(168, 180))] = -1

    bias_e = list(range(402, 418))
    bias_i = list(range(418, 434))
    signs[bias_i] = -1
    configure(bias_e + bias_i, {
        'threshold': -55.0, 'tau_m': 10.0,
        'tau_e': 20.0, 'graded_gain': 20.0
    })
    recurrent(bias_e, 0.32)
    link(bias_e, bias_i, 0.32)
    for leg in range(6):
        for sensor in [14 * leg, 14 * leg + 1]:
            for destination in bias_e + bias_i:
                add(sensor, destination, 0.02)

    source_glomeruli = [[4, 8, 11, 18], [2, 3, 7, 19]]
    source_sensors = []
    for antenna in range(2):
        for identity in range(2):
            for glomerulus in source_glomeruli[identity]:
                source_sensors.append(180 + 23 * antenna + glomerulus)
    kind[source_sensors] = 'graded'
    configure(source_sensors, {
        'rest': -55.0, 'threshold': -52.0,
        'tau_m': 80.0, 'tau_e': 20.0, 'tau_i': 20.0,
        'input_weight': 0.10, 'graded_gain': 10.0
    })
    link(bias_e, source_sensors, 0.020)

    clock = []
    for phase in range(4):
        start = 434 + 32 * phase
        exc = list(range(start, start + 16))
        inh = list(range(start + 16, start + 32))
        signs[inh] = -1
        configure(exc + inh, {
            'threshold': -50.0, 'tau_m': 80.0,
            'tau_e': 20.0, 'tau_i': 20.0,
            'graded_gain': 20.0
        })
        link(bias_e, exc + inh, 1.0 / 18.0)
        clock.append((exc, inh))
    own = 0.070
    rotation = 0.055
    balance = 9.0 / 7.0
    for phase in range(4):
        exc = clock[phase][0]
        inh = clock[phase][1]
        cells = exc + inh
        recurrent(exc, own)
        link(exc, inh, own)
        link(clock[(phase + 3) % 4][0], cells, rotation)
        link(clock[(phase + 2) % 4][1], cells, own * balance)
        link(clock[(phase + 1) % 4][1], cells, rotation * balance)

    side_phase = []
    for side in range(2):
        groups = []
        for slot in range(2):
            phase = 1 + 2 * slot
            start = 562 + 32 * side + 16 * slot
            exc = list(range(start, start + 8))
            inh = list(range(start + 8, start + 16))
            cells = exc + inh
            signs[inh] = -1
            configure(cells, {
                'threshold': -50.0, 'tau_m': 60.0,
                'tau_e': 20.0, 'tau_i': 20.0,
                'graded_gain': 20.0
            })
            link(bias_e, cells, 1.0 / 18.0)
            link(clock[phase][0], cells, own)
            link(clock[(phase + 3) % 4][0], cells, rotation)
            link(clock[(phase + 2) % 4][1], cells, own * balance)
            link(clock[(phase + 1) % 4][1], cells, rotation * balance)
            groups.append((exc, inh))
        side_phase.append(groups)

    swing = []
    for tripod in range(2):
        start = 626 + 16 * tripod
        exc = list(range(start, start + 8))
        inh = list(range(start + 8, start + 16))
        cells = exc + inh
        signs[inh] = -1
        configure(cells, {
            'threshold': -50.0, 'tau_m': 10.0,
            'tau_e': 20.0, 'tau_i': 20.0,
            'graded_gain': 70.0
        })
        phase = 2 * tripod
        link(bias_e, cells, 1.0 / 60.0)
        link(clock[phase][0], cells, 0.050)
        link(clock[(phase + 3) % 4][0], cells, 0.015)
        link(clock[(phase + 2) % 4][1], cells, 0.050 * 5.0 / 3.0)
        link(clock[(phase + 1) % 4][1], cells, 0.025)
        swing.append((exc, inh))

    looming = list(range(658, 674))
    signs[looming] = -1
    configure(looming, {
        'threshold': -55.0, 'tau_m': 20.0,
        'tau_e': 20.0, 'tau_i': 20.0,
        'graded_gain': 40.0
    })
    for sensor in range(226, 234):
        for destination in looming:
            add(sensor, destination, 0.02)

    cue = [list(range(674, 690)), list(range(690, 706))]
    cue_glomeruli = [[6, 13, 17, 20], [10, 15, 21, 22]]
    for choice in range(2):
        configure(cue[choice], {
            'threshold': -47.0, 'tau_m': 80.0,
            'tau_e': 20.0, 'graded_gain': 20.0
        })
        for antenna in range(2):
            for glomerulus in cue_glomeruli[choice]:
                sensor = 180 + 23 * antenna + glomerulus
                for destination in cue[choice]:
                    add(sensor, destination, 0.10)

    memory = [list(range(706, 738)), list(range(738, 770))]
    memory_i = [list(range(770, 786)), list(range(786, 802))]
    gates = [list(range(802, 818)), list(range(818, 834))]
    for choice in range(2):
        configure(memory[choice], {
            'threshold': -50.0, 'tau_m': 50.0,
            'tau_e': 20.0, 'tau_i': 20.0,
            'graded_gain': 20.0
        })
        signs[memory_i[choice]] = -1
        configure(memory_i[choice], {
            'threshold': -50.0, 'tau_m': 20.0,
            'tau_e': 10.0, 'tau_i': 20.0,
            'graded_gain': 30.0
        })
        recurrent(memory[choice], 0.20)
        link(cue[choice], memory[choice], 0.35)
        link(memory[choice], memory_i[choice], 0.30)
        link(memory_i[choice], memory[1 - choice], 0.50)
        signs[gates[choice]] = -1
        configure(gates[choice], {
            'threshold': -50.0, 'tau_m': 20.0,
            'tau_e': 20.0, 'tau_i': 20.0,
            'graded_gain': 30.0
        })
        link(bias_e, gates[choice], 0.15)
        link(memory_i[choice], gates[choice], 0.50)

    relay_low = 10.0 * (52.0 - 55.0 / (1.12 + 0.002 * 6.75))
    relay_high = 10.0 * (52.0 - 55.0 / (1.12 + 0.002 * 27.0))
    relay_ratio = relay_high / relay_low
    low_balance = 80.0 * 1.147 / 55.0 - 1.0
    high_balance = 80.0 * 1.228 / 55.0 - 1.0
    odor_inhibition = (relay_ratio * 0.147 - 0.228) / (high_balance - relay_ratio * low_balance)
    odor_weight = (0.147 + odor_inhibition * low_balance) / (0.08 * relay_low)

    odor = []
    for feature in range(4):
        start = 834 + 32 * feature
        exc = list(range(start, start + 16))
        inh = list(range(start + 16, start + 32))
        signs[inh] = -1
        configure(exc + inh, {
            'rest': -55.0, 'threshold': -52.0,
            'tau_m': 80.0, 'tau_e': 20.0, 'tau_i': 20.0,
            'graded_gain': 40.0
        })
        antenna = feature % 2
        identity = feature // 2
        link(bias_i, exc + inh, odor_inhibition / 6.0)
        link(gates[identity], exc + inh, 0.50)
        for glomerulus in source_glomeruli[identity]:
            sensor = 180 + 23 * antenna + glomerulus
            for destination in exc + inh:
                add(sensor, destination, odor_weight)
        odor.append((exc, inh))

    steering = []
    steering_trace = [list(range(1014, 1019)), list(range(1019, 1024))]
    for side in range(2):
        start = 962 + 16 * side
        exc = list(range(start, start + 8))
        inh = list(range(start + 8, start + 16))
        cells = exc + inh
        signs[inh] = -1
        configure(cells, {
            'rest': -55.0, 'threshold': -49.3,
            'tau_m': 80.0, 'tau_e': 20.0, 'tau_i': 20.0,
            'graded_gain': 60.0
        })
        link(bias_e, cells, 1.0 / 54.0)
        for identity in range(2):
            link(odor[2 * identity + side][0], cells, 0.10)
            link(odor[2 * identity + 1 - side][1], cells, 0.10 * 49.5 / 30.5)
        trace = steering_trace[side]
        configure(trace, {
            'rest': -55.0, 'threshold': -52.0,
            'tau_m': 80.0, 'tau_e': 20.0, 'tau_i': 20.0,
            'graded_gain': 20.0
        })
        link(bias_e, trace, 1.0 / 104.0)
        recurrent(trace, 0.040)
        link(exc, trace, 0.012)
        for slot in range(2):
            destinations = side_phase[side][slot][0] + side_phase[side][slot][1]
            link(inh, destinations, 0.195)
            link(trace, destinations, 0.060)
        steering.append((exc, inh))

    brake = list(range(994, 1010))
    signs[brake] = -1
    configure(brake, {
        'threshold': -42.0, 'tau_m': 80.0,
        'tau_e': 20.0, 'tau_i': 20.0,
        'graded_gain': 100.0
    })
    for feature in range(4):
        link(odor[feature][0], brake, 0.040)

    for side in range(2):
        for slot in range(2):
            destinations = side_phase[side][slot][0] + side_phase[side][slot][1]
            link(looming, destinations, 0.60)
            link(brake, destinations, 0.35)
    for tripod in range(2):
        destinations = swing[tripod][0] + swing[tripod][1]
        link(looming, destinations, 0.90)
        link(brake, destinations, 0.60)

    steering_lock = list(range(1010, 1014))
    signs[steering_lock] = -1
    configure(steering_lock, {
        'threshold': -50.0, 'tau_m': 40.0,
        'tau_e': 20.0, 'tau_i': 20.0,
        'graded_gain': 40.0
    })
    link(bias_e, steering_lock, 0.15)
    for choice in range(2):
        link(memory_i[choice], steering_lock, 0.50)
    for side in range(2):
        link(steering_lock, steering[side][0] + steering[side][1], 0.25)
        link(steering_lock, steering_trace[side], 0.25)

    link(bias_i, motors, 0.0937)
    link(bias_e, motors, 1.0 / 30.0)
    motor_gain = 1.14

    def torque_signal(exc, inh, coefficient, positive, negative):
        if abs(coefficient) > 0.000000000001:
            weight = abs(coefficient) / motor_gain
            if coefficient > 0.0:
                link(exc, positive, weight)
                link(inh, negative, 1.10 * weight)
            else:
                link(exc, negative, weight)
                link(inh, positive, 1.10 * weight)

    leg_tripod = [0, 1, 0, 1, 0, 1]
    foot_positions = context['neutral_foot_positions_body_mm']
    jacobian = context['foot_jacobian_mm_per_rad']
    body_weight = float(context['body_weight_uN'])
    load_shares = [0.085, 0.205, 0.210, 0.085, 0.205, 0.210]
    stiffness = 30.5
    for leg in range(6):
        block = jacobian[leg, :, 7 * leg:7 * leg + 7]
        jx = block[0]
        jy = block[1]
        jz = block[2]
        a = float(np.sum(jx * jx))
        b = float(np.sum(jx * jy))
        c = float(np.sum(jx * jz))
        d = float(np.sum(jy * jy))
        e = float(np.sum(jy * jz))
        f = float(np.sum(jz * jz))
        cofactor_xx = d * f - e * e
        cofactor_xy = c * e - b * f
        cofactor_xz = b * e - c * d
        cofactor_yz = b * c - a * e
        cofactor_zz = a * d - b * b
        determinant = a * cofactor_xx + b * cofactor_xy + c * cofactor_xz
        px = (cofactor_xx * jx + cofactor_xy * jy + cofactor_xz * jz) / determinant
        pz = (cofactor_xz * jx + cofactor_yz * jy + cofactor_zz * jz) / determinant
        side = 0 if leg < 3 else 1
        tripod = leg_tripod[leg]
        direction = 1.0 if tripod == 0 else -1.0
        load = body_weight * load_shares[leg]
        stance_z = -1.28 - float(foot_positions[leg, 2])
        for local in range(7):
            actuator = 7 * leg + local
            positive = [234 + 4 * actuator, 235 + 4 * actuator]
            negative = [236 + 4 * actuator, 237 + 4 * actuator]
            for destination in positive:
                add(2 * actuator + 1, destination, 0.30)
                add(85 + 2 * actuator, destination, 0.40)
            for destination in negative:
                add(2 * actuator, destination, 0.30)
                add(84 + 2 * actuator, destination, 0.40)
            pose = stance_z * float(pz[local])
            constant_torque = stiffness * pose - load * float(jz[local])
            torque_signal(bias_e, bias_i, constant_torque / 300.0, positive, negative)
            horizontal = direction * stiffness * float(px[local]) * 0.23 / 240.0
            torque_signal(side_phase[side][0][0], side_phase[side][0][1], horizontal, positive, negative)
            torque_signal(side_phase[side][1][0], side_phase[side][1][1], -horizontal, positive, negative)
            vertical = (stiffness * float(pz[local]) * 0.27 + load * float(jz[local])) / 300.0
            torque_signal(swing[tripod][0], swing[tripod][1], vertical, positive, negative)
            transferred_load = -load * float(jz[local]) / 300.0
            torque_signal(swing[1 - tripod][0], swing[1 - tripod][1], transferred_load, positive, negative)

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
        'parameters': parameters,
        'sources': np.array(sources, dtype=np.int32),
        'destinations': np.array(destinations, dtype=np.int32),
        'weights': np.array(weights, dtype=np.float64)
    }
