def build(context):
    n = int(context['n'])
    kind = ['spike'] * n
    signs = np.ones(n, dtype=np.int8)
    defaults = {'rest': -65.0, 'reset': -68.0, 'threshold': -50.0, 'tau_m': 10.0, 'tau_e': 5.0, 'tau_i': 20.0, 'tau_a': 30.0, 'adapt_jump': 0.0, 'refractory': 3.0, 'input_weight': 0.0, 'graded_gain': 0.0}
    parameters = {name: np.full(n, value, dtype=np.float64) for name, value in defaults.items()}
    edges = {}
    cursor = [402]

    def edge(source, destination, weight):
        source = int(source)
        destination = int(destination)
        if source != destination and weight > 0.0:
            pair = (source, destination)
            edges[pair] = edges.get(pair, 0.0) + float(weight)

    def connect(source, destination, total):
        for d in destination:
            count = len(source) - (1 if d in source else 0)
            if count > 0:
                for s in source:
                    edge(s, d, total / count)

    def group(count, sign=1, tm=20.0, te=20.0, ti=20.0, gain=40.0, threshold=-55.0, rest=-65.0):
        cells = list(range(cursor[0], cursor[0] + count))
        cursor[0] += count
        for cell in cells:
            kind[cell] = 'graded'
        signs[cells] = sign
        parameters['rest'][cells] = rest
        parameters['threshold'][cells] = threshold
        parameters['tau_m'][cells] = tm
        parameters['tau_e'][cells] = te
        parameters['tau_i'][cells] = ti
        parameters['graded_gain'][cells] = gain
        return cells

    for cell in range(234):
        parameters['reset'][cell] = -65.0
        parameters['tau_m'][cell] = 5.0
        parameters['tau_e'][cell] = 1.0
        parameters['input_weight'][cell] = 4.0

    for cell in range(168):
        kind[cell] = 'graded'
        parameters['threshold'][cell] = -60.0 if cell < 84 else -58.0
        parameters['tau_m'][cell] = 5.0
        parameters['tau_e'][cell] = 20.0
        parameters['input_weight'][cell] = 0.20
        parameters['graded_gain'][cell] = 6.0

    for cell in range(234, 402):
        kind[cell] = 'graded'
        parameters['rest'][cell] = -60.0
        parameters['threshold'][cell] = -57.0
        parameters['tau_m'][cell] = 5.0
        parameters['tau_e'][cell] = 5.0
        parameters['tau_i'][cell] = 5.0
        parameters['graded_gain'][cell] = 8.0

    tonic = group(32, tm=5.0)
    for source in range(168):
        for destination in tonic:
            edge(source, destination, 0.006)
    connect(tonic, tonic, 0.050)

    def bias(cells, conductance):
        for destination in cells:
            seconds = float(parameters['tau_e'][destination]) / 1000.0
            connect(tonic, [destination], conductance / (300.0 * seconds))

    oscillator = [group(24, sign=-1, tm=50.0, ti=35.0, gain=100.0) for phase in range(3)]
    for phase in range(3):
        bias(oscillator[phase], [0.401, 0.400, 0.399][phase])
        connect(oscillator[phase], oscillator[(phase + 1) % 3], 0.060 * 50.0 / 35.0)

    vertical = [group(16, tm=10.0) for phase in range(3)]
    horizontal = [[group(16, tm=10.0) for phase in range(3)] for side in range(2)]
    gait_cells = []
    for phase in range(3):
        bias(vertical[phase], 0.500)
        connect(oscillator[phase], vertical[phase], 0.160)
        gait_cells += vertical[phase]
        for side in range(2):
            bias(horizontal[side][phase], 0.500)
            connect(oscillator[phase], horizontal[side][phase], 0.160)
            gait_cells += horizontal[side][phase]

    cue = [group(16, tm=80.0) for choice in range(2)]
    cue_glomeruli = [[6, 13, 17, 20], [10, 15, 21, 22]]
    for choice in range(2):
        for antenna in [180, 203]:
            for glomerulus in cue_glomeruli[choice]:
                for destination in cue[choice]:
                    edge(antenna + glomerulus, destination, 0.100)

    memory = [group(32, tm=80.0, ti=50.0, threshold=-52.0) for choice in range(2)]
    memory_e = [cells[:24] for cells in memory]
    memory_i = [cells[24:] for cells in memory]
    for choice in range(2):
        signs[memory_i[choice]] = -1
        connect(memory_e[choice], memory[choice], 0.150)
        connect(cue[choice], memory[choice], 0.100)
        connect(memory_i[choice], memory[1 - choice], 0.100)

    odor = [[group(32, tm=80.0, ti=50.0, gain=20.0) for side in range(2)] for choice in range(2)]
    source_glomeruli = [[4, 8, 11, 18], [2, 3, 7, 19]]
    odor_e = [[cells[:24] for cells in sides] for sides in odor]
    odor_i = [[cells[24:] for cells in sides] for sides in odor]
    for choice in range(2):
        for side in range(2):
            cells = odor[choice][side]
            signs[odor_i[choice][side]] = -1
            connect(memory_e[choice], cells, 0.220 / (300.0 * 0.020))
            connect(memory_i[1 - choice], cells, 0.450 / (300.0 * 0.050))
            antenna = [180, 203][side]
            for glomerulus in source_glomeruli[choice]:
                for destination in cells:
                    edge(antenna + glomerulus, destination, 0.150)

    steering = [group(24, sign=-1, tm=80.0, gain=70.0, threshold=-57.0, rest=-60.0) for side in range(2)]
    for side in range(2):
        bias(steering[side], 0.035)
        for choice in range(2):
            connect(odor_e[choice][side], steering[side], 0.100)
            connect(odor_i[choice][1 - side], steering[side], 0.100 * 57.0 / 23.0)
        for phase in range(3):
            connect(steering[side], horizontal[side][phase], 0.300)

    arrival = group(24, sign=-1, tm=80.0, gain=100.0, threshold=-57.0, rest=-60.0)
    selected_odor_cells = []
    for choice in range(2):
        for side in range(2):
            selected_odor_cells += odor_e[choice][side]
    connect(selected_odor_cells, arrival, 0.0245)
    connect(arrival, gait_cells, 0.900)

    arrest = group(24, sign=-1, tm=10.0)
    arrest_drive = group(24, sign=1, tm=10.0)
    for source in range(226, 234):
        for destination in arrest + arrest_drive:
            edge(source, destination, 0.025)
    connect(arrest, gait_cells, 0.900)

    pools = context['motor_pool_cells']
    motor_seconds = 0.005
    motor_gain = 8.0
    motor_rate = 175.0
    motor_voltage = -57.0 + motor_rate / motor_gain
    motor_ge = -60.0 / motor_voltage - 1.0
    motor_slope = motor_gain * 60.0 / ((1.0 + motor_ge) * (1.0 + motor_ge))
    reflex_stiffness = 30.0
    reflex_damping = 1.20
    total_stiffness = 10.0 + reflex_stiffness
    sensory_conductance = 40.0 * 0.020 * 0.20
    sensory_voltage = -65.0 / (1.0 + sensory_conductance)
    angle_rate = 6.0 * (sensory_voltage + 60.0)
    velocity_rate = 6.0 * (sensory_voltage + 58.0)
    sensory_sensitivity = 6.0 * 65.0 * 0.020 * 0.20 / ((1.0 + sensory_conductance) * (1.0 + sensory_conductance))
    angle_weight = reflex_stiffness / (0.15 * motor_slope * motor_seconds * 120.0 * sensory_sensitivity)
    velocity_weight = reflex_damping / (0.15 * motor_slope * motor_seconds * 4.0 * sensory_sensitivity)
    reflex_ge = motor_seconds * (angle_rate * angle_weight + velocity_rate * velocity_weight)
    rate_to_torque = 0.15 * motor_slope * motor_seconds
    horizontal_basis = [0.0, -1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)]
    vertical_basis = [2.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0]
    support_shares = [0.067, 0.207, 0.226, 0.067, 0.207, 0.226]
    gait_normalization = 180.0
    gait_mean = 150.0
    horizontal_amplitude = 0.300
    vertical_amplitude = 0.220
    arrest_conductance = 4.0

    for leg in range(6):
        start = 7 * leg
        jacobian = context['foot_jacobian_mm_per_rad'][leg, :, start:start + 7]
        x = jacobian[0]
        y = jacobian[1]
        z = jacobian[2]
        a = float(np.sum(x * x)) + 0.100
        b = float(np.sum(x * y))
        c = float(np.sum(x * z))
        d = float(np.sum(y * y)) + 0.600
        e = float(np.sum(y * z))
        f = float(np.sum(z * z)) + 0.100
        determinant = a * (d * f - e * e) - b * (b * f - c * e) + c * (b * e - c * d)
        inverse_x = (x * (d * f - e * e) + y * (c * e - b * f) + z * (b * e - c * d)) / determinant
        inverse_z = (x * (b * e - c * d) + y * (b * c - a * e) + z * (a * d - b * b)) / determinant
        center_offset = -1.300 - float(context['neutral_foot_positions_body_mm'][leg, 2])
        center = inverse_z * center_offset
        envelope = float(np.max(np.abs(center) + horizontal_amplitude * np.abs(inverse_x) + vertical_amplitude * np.abs(inverse_z)))
        scale = min(1.0, 0.750 / max(envelope, 0.0001))
        inverse_x = inverse_x * scale
        inverse_z = inverse_z * scale
        center = center * scale
        tripod = 1.0 if leg in [0, 2, 4] else -1.0
        side = 0 if leg < 3 else 1
        foot_force = float(context['body_weight_uN']) * support_shares[leg]

        for local in range(7):
            joint = start + local
            positive = list(pools[2 * joint])
            negative = list(pools[2 * joint + 1])
            horizontal_torque = total_stiffness * horizontal_amplitude * float(inverse_x[local])
            vertical_torque = total_stiffness * vertical_amplitude * float(inverse_z[local]) + float(z[local]) * foot_force
            horizontal_coefficients = [horizontal_torque * tripod * value / gait_normalization for value in horizontal_basis]
            vertical_coefficients = [vertical_torque * tripod * value / gait_normalization for value in vertical_basis]
            common_gait_ge = gait_mean * (sum(abs(value) for value in horizontal_coefficients) + sum(abs(value) for value in vertical_coefficients)) / (2.0 * 0.15 * motor_slope)
            center_torque = total_stiffness * float(center[local]) - float(z[local]) * foot_force
            holding_torque = 10.0 * float(center[local]) - float(z[local]) * foot_force

            for direction, cells in [(1.0, positive), (-1.0, negative)]:
                desired_rate = motor_rate + direction * center_torque / 0.300
                desired_rate = min(260.0, max(30.0, desired_rate))
                desired_voltage = -57.0 + desired_rate / motor_gain
                desired_ge = -60.0 / desired_voltage - 1.0
                tonic_ge = max(0.020, desired_ge - reflex_ge - common_gait_ge)
                bias(cells, tonic_ge)
                holding_rate = motor_rate + direction * holding_torque / 0.300
                holding_rate = min(260.0, max(30.0, holding_rate))
                holding_voltage = -57.0 + holding_rate / motor_gain
                holding_excitation = arrest_conductance * (-80.0 / holding_voltage - 1.0)
                connect(arrest, cells, arrest_conductance / (300.0 * motor_seconds))
                connect(arrest_drive, cells, holding_excitation / (300.0 * motor_seconds))

            for destination in positive:
                edge(2 * joint + 1, destination, angle_weight)
                edge(85 + 2 * joint, destination, velocity_weight)
            for destination in negative:
                edge(2 * joint, destination, angle_weight)
                edge(84 + 2 * joint, destination, velocity_weight)

            for phase in range(3):
                coefficient = horizontal_coefficients[phase]
                if coefficient != 0.0:
                    destination = positive if coefficient > 0.0 else negative
                    connect(horizontal[side][phase], destination, abs(coefficient) / rate_to_torque)
                coefficient = vertical_coefficients[phase]
                if coefficient != 0.0:
                    destination = positive if coefficient > 0.0 else negative
                    connect(vertical[phase], destination, abs(coefficient) / rate_to_torque)

    sources = []
    destinations = []
    weights = []
    for pair, weight in edges.items():
        sources.append(pair[0])
        destinations.append(pair[1])
        weights.append(weight)
    return {'kind': kind, 'signs': signs, 'parameters': parameters, 'sources': np.array(sources, dtype=np.int32), 'destinations': np.array(destinations, dtype=np.int32), 'weights': np.array(weights, dtype=np.float64)}
