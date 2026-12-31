def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    occupied = np.zeros(n, dtype=np.bool_)
    interneurons = [int(i) for i in context['idx_interneurons']]
    tau = np.full(n, 100.0)
    leak = np.full(n, -65.0)
    threshold = np.full(n, -20.0)
    slope = np.full(n, 0.8)
    gain = np.zeros(n)
    bias = np.zeros(n)
    sources = []
    destinations = []
    weights = []

    def take(polarity, count):
        cells = []
        for preference in [polarity, 0]:
            for cell in interneurons:
                if len(cells) < count and not occupied[cell] and fixed[cell] == preference:
                    occupied[cell] = True
                    signs[cell] = polarity
                    cells.append(cell)
        return cells

    def configure(cells, membrane, resting, firing, steepness, offset=0.0, sensitivity=0.0):
        for cell in cells:
            tau[cell] = membrane
            leak[cell] = resting
            threshold[cell] = firing
            slope[cell] = steepness
            bias[cell] = offset
            gain[cell] = sensitivity

    def edge(source, destination, weight):
        if source != destination and weight > 0.0:
            sources.append(int(source))
            destinations.append(int(destination))
            weights.append(float(weight))

    def project(population, targets, total):
        for source in population:
            for destination in targets:
                edge(source, destination, total / len(population))

    def cycle(cells, weight):
        for position, cell in enumerate(cells):
            edge(cell, cells[(position + 1) % len(cells)], weight)

    salt = [int(i) for i in context['idx_salt']]
    anterior = [int(i) for i in context['idx_ant_touch']]
    posterior = [int(i) for i in context['idx_post_touch']]
    cues = [int(i) for i in context['idx_cue']]
    forward = [int(i) for i in context['idx_motor_fwd']]
    backward = [int(i) for i in context['idx_motor_bwd']]
    dorsal = [int(i) for i in context['idx_motor_dorsal']]
    ventral = [int(i) for i in context['idx_motor_ventral']]

    configure(salt, 250.0, -60.0, -54.0, 0.08, 0.0, 60.0)
    configure(anterior + posterior + cues, 30.0, -65.0, -35.0, 0.5, 0.0, 60.0)
    for cell in anterior + posterior + cues:
        if fixed[cell] == 0:
            signs[cell] = 1
    if fixed[salt[0]] == 0:
        signs[salt[0]] = -1
    if fixed[salt[1]] == 0:
        signs[salt[1]] = 1

    configure(forward, 100.0, -35.0, -43.0, 0.2, -15.0)
    configure(backward, 70.0, -65.0, -40.0, 0.25)
    configure(dorsal, 250.0, -65.0, -40.0, 0.8)
    configure(ventral, 100.0, -75.0, -15.0, 0.8)

    rings = []
    for number in range(8):
        cells = take(1, 8)
        rings.append(cells)
        if number in [0, 3, 4, 6, 7]:
            configure(cells, 80.0, -35.0, -40.0, 0.8, -15.0)
            cycle(cells, 0.8)
        else:
            configure(cells, 80.0, -65.0, -40.0, 0.8)
            cycle(cells, 1.15)
        project(cells, forward, 0.065)

    project([cues[0]], rings[1], 1.4)
    project([cues[1]], rings[2], 1.4)

    mode = take(-1, 4)
    configure(mode, 50.0, -65.0, -40.0, 0.8)
    for ring_number, relay in zip([1, 2, 5, 7], mode):
        project(rings[ring_number], [relay], 1.5)

    gates = take(1, 3)
    anterior_inhibitor = take(-1, 1)[0]
    configure(gates + [anterior_inhibitor], 35.0, -65.0, -32.0, 0.8)
    project(rings[3], [gates[0], anterior_inhibitor], 0.65)
    project(anterior, [gates[0], anterior_inhibitor], 0.65)
    project(rings[4], [gates[1]], 0.65)
    project(posterior, [gates[1]], 0.65)
    project(rings[6], [gates[2]], 0.65)
    project(anterior, [gates[2]], 0.65)
    project([gates[0]], backward, 3.5)
    project([anterior_inhibitor], forward, 4.0)
    project([gates[1]], forward, 1.2)

    first_event = take(1, 4)
    armed = take(1, 4)
    configure(first_event + armed, 60.0, -65.0, -40.0, 0.8)
    cycle(first_event, 1.15)
    cycle(armed, 1.15)
    project([gates[2]], first_event, 1.4)

    touch_inhibitor = take(-1, 1)[0]
    configure([touch_inhibitor], 30.0, -65.0, -40.0, 0.8)
    project(anterior, [touch_inhibitor], 1.3)
    arm_setter = take(1, 1)[0]
    configure([arm_setter], 30.0, -65.0, -35.0, 0.8)
    project(first_event, [arm_setter], 1.3)
    edge(touch_inhibitor, arm_setter, 1.8)
    project([arm_setter], armed, 1.4)

    burst_trigger = take(1, 1)[0]
    configure([burst_trigger], 30.0, -65.0, -32.0, 0.8)
    project(armed, [burst_trigger], 0.65)
    edge(gates[2], burst_trigger, 0.65)
    project([burst_trigger], rings[5], 1.4)

    reset_relay = take(-1, 1)[0]
    configure([reset_relay], 30.0, -65.0, -40.0, 0.8)
    project(posterior, [reset_relay], 1.3)
    project([reset_relay], rings[5], 1.7)

    delay = take(1, 12)
    configure(delay, 250.0, -65.0, -32.0, 0.8)
    project(rings[5], [delay[0]], 1.5)
    for position in range(len(delay) - 1):
        edge(delay[position], delay[position + 1], 1.5)
    delayed_inhibitor = take(-1, 1)[0]
    configure([delayed_inhibitor], 40.0, -65.0, -40.0, 0.8)
    edge(delay[len(delay) - 1], delayed_inhibitor, 1.5)

    falling_detector = take(-1, 1)[0]
    configure([falling_detector], 70.0, -65.0, -34.0, 0.8)
    edge(salt[1], falling_detector, 1.5)
    burst_turn = take(1, 1)[0]
    configure([burst_turn], 50.0, -65.0, -35.0, 0.8)
    project(rings[5], [burst_turn], 1.5)
    edge(delayed_inhibitor, burst_turn, 2.0)
    edge(falling_detector, burst_turn, 1.1)
    project([burst_turn], dorsal, 1.5)

    rising_complement = take(-1, 1)[0]
    configure([rising_complement], 80.0, -35.0, -49.6, 0.8, 15.0)
    edge(salt[0], rising_complement, 1.5)
    low_turn = take(1, 1)[0]
    configure([low_turn], 50.0, -65.0, -35.0, 0.8)
    project(rings[2], [low_turn], 1.5)
    project(rings[5], [low_turn], 1.5)
    edge(rising_complement, low_turn, 1.0)
    project([low_turn], dorsal, 1.8)

    uncued_drive = take(1, 1)[0]
    configure([uncued_drive], 80.0, -35.0, -40.0, 0.8, 15.0)
    edge(mode[0], uncued_drive, 2.0)
    edge(mode[1], uncued_drive, 2.0)
    project([uncued_drive], forward, 0.42)

    salt_weight = 2.0
    recovery_inhibition = 0.30
    peak_a = 1.0 / (1.0 + np.exp(-0.48))
    peak_r = 1.0 - peak_a
    peak_release = 0.24 / 0.9
    peak_voltage = -40.0 + np.log(peak_release / (1.0 - peak_release)) / 0.8
    tonic_excitation = (-65.0 - 80.0 * (salt_weight * peak_a + recovery_inhibition)) / peak_voltage
    tonic_excitation = tonic_excitation - 1.0 - salt_weight * (peak_a + peak_r) - recovery_inhibition

    def target_inhibition(concentration):
        a = 1.0 / (1.0 + np.exp(-0.08 * (-6.0 + 12.0 * concentration)))
        r = 1.0 - a
        nose_radius_squared = -50.0 * np.log(concentration)
        body_radius = np.sqrt(nose_radius_squared - 0.04888888888888889)
        head_angle = 1.0 / (7.2 * body_radius)
        release = head_angle / 0.9
        voltage = -40.0 + np.log(release / (1.0 - release)) / 0.8
        conductance = 1.0 + tonic_excitation + salt_weight * (a + r) + recovery_inhibition
        numerator = -65.0 - 80.0 * (salt_weight * a + recovery_inhibition)
        return (numerator - voltage * conductance) / (80.0 + voltage)

    high_inhibition = target_inhibition(0.82)
    low_inhibition = target_inhibition(0.15)
    for cell in dorsal:
        edge(salt[0], cell, salt_weight)
        edge(salt[1], cell, salt_weight)
        edge(mode[0], cell, high_inhibition)
        edge(mode[1], cell, low_inhibition)
        edge(mode[2], cell, low_inhibition - high_inhibition)
        edge(mode[3], cell, recovery_inhibition)
    project(rings[0], dorsal, tonic_excitation)

    labels = ['F1', 'F2', 'F3', 'F4', 'F4', 'F5', 'F5', 'F6']
    groups = []
    for label, cells in zip(labels, rings):
        groups.append({'family': label, 'cells': cells})

    gain = np.where(np.asarray(context['input_mask'], dtype=np.bool_), gain, 0.0)
    parameters = {
        'tau_m': tau,
        'e_leak': leak,
        'theta': threshold,
        'beta': slope,
        'input_gain': gain,
        'bias': bias
    }
    return {
        'parameters': parameters,
        'signs': signs,
        'chem_sources': np.array(sources, dtype=np.int32),
        'chem_destinations': np.array(destinations, dtype=np.int32),
        'chem_weights': np.array(weights, dtype=np.float64),
        'gap_u': np.array([], dtype=np.int32),
        'gap_v': np.array([], dtype=np.int32),
        'gap_weights': np.array([], dtype=np.float64),
        'groups': groups
    }
