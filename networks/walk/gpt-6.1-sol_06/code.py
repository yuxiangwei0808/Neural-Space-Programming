def build(context):
    n = 1024
    kind = np.full(n, 'graded')
    signs = np.ones(n, dtype=np.int8)
    p = {
        'rest': np.full(n, -65.0),
        'reset': np.full(n, -65.0),
        'threshold': np.full(n, -50.0),
        'tau_m': np.full(n, 20.0),
        'tau_e': np.full(n, 20.0),
        'tau_i': np.full(n, 20.0),
        'tau_a': np.full(n, 30.0),
        'adapt_jump': np.zeros(n),
        'refractory': np.full(n, 2.0),
        'input_weight': np.zeros(n),
        'graded_gain': np.zeros(n)
    }
    edges = {}

    def configure(ids, sign=1, threshold=-55.0, gain=20.0, tm=20.0, te=20.0, ti=20.0, rest=-65.0):
        kind[ids] = 'graded'
        signs[ids] = sign
        p['rest'][ids] = rest
        p['threshold'][ids] = threshold
        p['graded_gain'][ids] = gain
        p['tau_m'][ids] = tm
        p['tau_e'][ids] = te
        p['tau_i'][ids] = ti

    def link(source_cells, destination_cells, weight):
        if weight > 0.0:
            for source in source_cells:
                for destination in destination_cells:
                    if source != destination:
                        pair = (int(source), int(destination))
                        edges[pair] = min(10.0, edges.get(pair, 0.0) + float(weight))

    sensory = list(range(234))
    kind[sensory] = 'spike'
    p['threshold'][sensory] = -50.0
    p['tau_m'][sensory] = 5.0
    p['tau_e'][sensory] = 1.0
    p['tau_i'][sensory] = 2.0
    p['refractory'][sensory] = 5.0
    p['input_weight'][sensory] = 10.0

    motors = list(range(234, 402))
    configure(motors, threshold=-60.0, gain=20.0, tm=5.0, rest=-63.0)
    feedback = list(range(402, 570))
    configure(feedback, sign=-1, threshold=-60.0, gain=8.0, tm=20.0)
    p['tau_m'][486:570] = 10.0
    for sensor in range(168):
        link([sensor], [402 + sensor], 0.4)

    tonic = list(range(570, 578))
    inhibitory_tonic = list(range(922, 930))
    configure(tonic, threshold=-60.0, gain=50.0, tm=20.0)
    configure(inhibitory_tonic, sign=-1, threshold=-60.0, gain=50.0, tm=20.0)
    link(list(range(84)), tonic, 0.004)
    link(list(range(84)), inhibitory_tonic, 0.004)

    rhythm = [list(range(578, 586)), list(range(586, 594))]
    reciprocal = [list(range(594, 602)), list(range(602, 610))]
    delayed = [list(range(610, 618)), list(range(618, 626))]
    swing = [list(range(626, 634)), list(range(634, 642))]
    delay_chain = [
        [list(range(970, 978)), list(range(978, 986))],
        [list(range(986, 994)), list(range(994, 1002))]
    ]
    for phase in range(2):
        rhythm_threshold = -51.0 if phase == 0 else -50.0
        configure(rhythm[phase], threshold=rhythm_threshold, gain=30.0, tm=20.0)
        configure(reciprocal[phase], sign=-1, threshold=-55.0, gain=30.0, tm=5.0, te=1.0)
        configure(delayed[phase], sign=-1, threshold=-55.0, gain=30.0, tm=80.0)
        configure(swing[phase], threshold=-55.0, gain=30.0, tm=5.0)
        for stage in range(2):
            configure(delay_chain[phase][stage], threshold=-55.0, gain=30.0, tm=80.0)
        link(tonic, rhythm[phase], 0.5 / 48.0)
        link(rhythm[phase], rhythm[phase], 0.025)
        link(rhythm[phase], reciprocal[phase], 0.5)
        link(reciprocal[phase], rhythm[1 - phase], 0.04)
        link(rhythm[phase], delay_chain[phase][0], 0.015)
        link(delay_chain[phase][0], delay_chain[phase][1], 0.015)
        link(delay_chain[phase][1], delayed[phase], 0.015)
        link(delayed[phase], rhythm[phase], 0.15)
        link(rhythm[phase], swing[phase], 0.6 / 48.0)

    looming = list(range(642, 650))
    configure(looming, sign=-1, threshold=-58.0, gain=40.0, tm=20.0)
    link(list(range(226, 234)), looming, 0.04)
    for phase in range(2):
        link(looming, swing[phase], 0.08)

    cue_detectors = [list(range(650, 658)), list(range(658, 666))]
    cue_glomeruli = [[6, 13, 17, 20], [10, 15, 21, 22]]
    for cue in range(2):
        configure(cue_detectors[cue], threshold=-50.0, gain=30.0, tm=80.0)
        for antenna in range(2):
            receptors = [180 + 23 * antenna + glomerulus for glomerulus in cue_glomeruli[cue]]
            link(receptors, cue_detectors[cue], 0.12)

    memory = [list(range(666, 682)), list(range(682, 698))]
    memory_inhibition = [list(range(698, 706)), list(range(706, 714))]
    for cue in range(2):
        configure(memory[cue], threshold=-50.0, gain=30.0, tm=20.0, ti=50.0)
        configure(memory_inhibition[cue], sign=-1, threshold=-55.0, gain=30.0, tm=20.0, ti=50.0)
        link(cue_detectors[cue], memory[cue], 0.015)
        link(memory[cue], memory[cue], 0.025)
        link(memory[cue], memory_inhibition[cue], 0.02)
        link(memory_inhibition[cue], memory[1 - cue], 0.06)

    odor_excitation = []
    odor_inhibition = []
    source_glomeruli = [[4, 8, 11, 18], [2, 3, 7, 19]]
    for channel in range(4):
        excitation_cells = list(range(714 + 32 * channel, 730 + 32 * channel))
        inhibition_cells = list(range(730 + 32 * channel, 746 + 32 * channel))
        odor_excitation.append(excitation_cells)
        odor_inhibition.append(inhibition_cells)
        configure(excitation_cells, threshold=-60.0, gain=10.0, tm=80.0)
        configure(inhibition_cells, sign=-1, threshold=-60.0, gain=10.0, tm=80.0)
        source_type = channel // 2
        antenna = channel % 2
        receptors = [180 + 23 * antenna + glomerulus for glomerulus in source_glomeruli[source_type]]
        link(receptors, excitation_cells, 0.15)
        link(receptors, inhibition_cells, 0.15)
        link(tonic, excitation_cells, 0.25 / 48.0)
        link(tonic, inhibition_cells, 0.25 / 48.0)

    source_presence = list(range(930, 946))
    carrier_brake = list(range(946, 954))
    approach_brake = list(range(954, 970))
    configure(source_presence, sign=-1, threshold=-53.0, gain=80.0, tm=80.0)
    configure(carrier_brake, sign=-1, threshold=-55.0, gain=50.0, tm=20.0)
    configure(approach_brake, sign=-1, threshold=-46.5, gain=60.0, tm=80.0)
    exclusive_glomeruli = [4, 8, 11, 18, 2, 3, 7, 19]
    for antenna in range(2):
        receptors = [180 + 23 * antenna + glomerulus for glomerulus in exclusive_glomeruli]
        link(receptors, source_presence, 0.1)
        link(receptors, approach_brake, 0.1)
    link(tonic, carrier_brake, 0.6 / 48.0)
    link(source_presence, carrier_brake, 0.075)
    for phase in range(2):
        link(approach_brake, swing[phase], 0.075)

    steering = [list(range(842 + 8 * channel, 850 + 8 * channel)) for channel in range(4)]
    for source_type in range(2):
        for direction in range(2):
            cells = steering[2 * source_type + direction]
            configure(cells, sign=-1, threshold=-55.0, gain=80.0, tm=80.0)
            near_channel = 2 * source_type + direction
            far_channel = 2 * source_type + 1 - direction
            link(odor_excitation[near_channel], cells, 0.02)
            link(odor_inhibition[far_channel], cells, 0.02 * 52.5 / 27.5)
            link(memory[source_type], cells, (65.0 / 52.5 - 1.0) / 96.0)
            link(memory_inhibition[1 - source_type], cells, 0.025)
            link(carrier_brake, cells, 0.05)

    horizontal = [list(range(874 + 8 * leg, 882 + 8 * leg)) for leg in range(6)]
    tripod = [0, 1, 0, 1, 0, 1]
    for leg in range(6):
        configure(horizontal[leg], threshold=-55.0, gain=25.0, tm=25.0)
        link(swing[tripod[leg]], horizontal[leg], 0.016)
        link(looming, horizontal[leg], 0.08)
        link(approach_brake, horizontal[leg], 0.075)
        direction = 0 if leg < 3 else 1
        link(steering[direction], horizontal[leg], 0.01)
        link(steering[2 + direction], horizontal[leg], 0.01)

    relay_rate = 8.0 * (-65.0 / (1.0 + 0.4 * 0.02 * 40.0) + 60.0)
    position_weight = 0.30
    velocity_weight = 0.42
    constant_inhibition = 2.0
    motor_inhibition = constant_inhibition + relay_rate * 0.02 * (position_weight + velocity_weight)
    link(inhibitory_tonic, motors, constant_inhibition / 48.0)
    baseline_excitation = np.zeros((42, 2))
    baseline_rate = np.zeros((42, 2))
    horizontal_vectors = np.zeros((6, 7))
    vertical_vectors = np.zeros((6, 7))
    jacobian = context['foot_jacobian_mm_per_rad']
    weight_per_leg = float(context['body_weight_uN']) / 6.0
    stiffness = 32.0
    for leg in range(6):
        rows = jacobian[leg, :, 7 * leg:7 * leg + 7]
        x = rows[0]
        y = rows[1]
        z = rows[2]
        a = float(np.sum(x * x))
        b = float(np.sum(x * y))
        c = float(np.sum(x * z))
        d = float(np.sum(y * y))
        e = float(np.sum(y * z))
        f = float(np.sum(z * z))
        determinant = a * (d * f - e * e) - b * (b * f - c * e) + c * (b * e - c * d)
        horizontal_vectors[leg] = (x * (d * f - e * e) + y * (c * e - b * f) + z * (b * e - c * d)) / determinant
        vertical_vectors[leg] = (x * (b * e - c * d) + y * (b * c - a * e) + z * (a * d - b * b)) / determinant
        for local_joint in range(7):
            actuator = 7 * leg + local_joint
            downward_angle = -0.25 * vertical_vectors[leg, local_joint]
            holding_torque = stiffness * downward_angle - weight_per_leg * z[local_joint]
            holding_torque = float(np.clip(holding_torque, -12.0, 12.0))
            for direction in range(2):
                polarity = 1.0 if direction == 0 else -1.0
                rate = 110.0 + polarity * holding_torque / 0.30
                voltage = -60.0 + rate / 20.0
                excitation = (63.0 + 80.0 * motor_inhibition) / (-voltage) - 1.0 - motor_inhibition
                baseline_excitation[actuator, direction] = excitation
                baseline_rate[actuator, direction] = rate
                cells = [234 + 4 * actuator + 2 * direction, 235 + 4 * actuator + 2 * direction]
                link(tonic, cells, excitation / 48.0)
                link([402 + 2 * actuator + direction], cells, position_weight)
                link([486 + 2 * actuator + direction], cells, velocity_weight)

    def command(source_cells, actuator, torque):
        if abs(torque) > 0.000001:
            direction = 0 if torque > 0.0 else 1
            rate = baseline_rate[actuator, direction]
            high_rate = min(295.0, rate + abs(torque) / 0.15)
            high_voltage = -60.0 + high_rate / 20.0
            high_excitation = (63.0 + 80.0 * motor_inhibition) / (-high_voltage) - 1.0 - motor_inhibition
            increment = high_excitation - baseline_excitation[actuator, direction]
            synapse = increment / (len(source_cells) * 300.0 * 0.02)
            cells = [234 + 4 * actuator + 2 * direction, 235 + 4 * actuator + 2 * direction]
            link(source_cells, cells, synapse)

    for leg in range(6):
        for local_joint in range(7):
            actuator = 7 * leg + local_joint
            horizontal_torque = stiffness * 0.75 * horizontal_vectors[leg, local_joint]
            vertical_torque = stiffness * 0.52 * vertical_vectors[leg, local_joint]
            command(horizontal[leg], actuator, horizontal_torque)
            command(swing[tripod[leg]], actuator, vertical_torque)

    sources = []
    destinations = []
    weights = []
    for pair, weight in edges.items():
        sources.append(pair[0])
        destinations.append(pair[1])
        weights.append(weight)
    return {
        'kind': kind,
        'signs': signs,
        'parameters': p,
        'sources': np.array(sources, dtype=np.int32),
        'destinations': np.array(destinations, dtype=np.int32),
        'weights': np.array(weights, dtype=np.float64)
    }
