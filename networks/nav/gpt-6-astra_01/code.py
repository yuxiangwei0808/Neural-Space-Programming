def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    tau = np.full(n, 80.0)
    leak = np.full(n, -60.0)
    theta = np.full(n, -34.0)
    beta = np.full(n, 0.8)
    gain = np.zeros(n)
    bias = np.zeros(n)
    sources = []
    destinations = []
    weights = []

    interface = ['idx_salt', 'idx_ant_touch', 'idx_post_touch',
                 'idx_proprio_dorsal', 'idx_proprio_ventral',
                 'idx_cue', 'idx_cue_b', 'idx_motor_fwd',
                 'idx_motor_bwd', 'idx_motor_dorsal', 'idx_motor_ventral']
    reserved = []
    for key in interface:
        for value in context[key]:
            reserved.append(int(value))
    reserved = set(reserved)
    pools = [[], [], []]
    for j in range(n):
        if j not in reserved:
            if fixed[j] == 1:
                pools[0].append(j)
            elif fixed[j] == -1:
                pools[1].append(j)
            else:
                pools[2].append(j)
    cursors = [0, 0, 0]

    def cell(polarity=1, duration=60.0, resting=-60.0,
             threshold=-34.0, slope=0.8, offset=0.0):
        p = 0 if polarity == 1 else 1
        if cursors[p] >= len(pools[p]):
            p = 2
        j = pools[p][cursors[p]]
        cursors[p] = cursors[p] + 1
        signs[j] = polarity
        tau[j] = duration
        leak[j] = resting
        theta[j] = threshold
        beta[j] = slope
        bias[j] = offset
        return [j]

    def connect(origin, target, strength):
        if len(origin) > 0:
            unit = float(strength) / len(origin)
            for dest in target:
                for src in origin:
                    if src != dest:
                        sources.append(int(src))
                        destinations.append(int(dest))
                        weights.append(unit)

    def follow(signal, polarity=1, duration=40.0):
        result = cell(polarity, duration)
        connect(signal, result, 1.2)
        return result

    def either(signals):
        result = cell()
        for signal in signals:
            connect(signal, result, 1.2)
        return result

    def both(first, second):
        result = cell()
        connect(first, result, 0.55)
        connect(second, result, 0.55)
        return result

    def blocked(signal, inhibitor):
        result = cell()
        connect(signal, result, 1.2)
        connect(inhibitor, result, 1.6)
        return result

    def negate(signal):
        inhibitor = follow(signal, -1)
        result = cell(1, 50.0, -35.0, -34.0, 0.8, 10.0)
        connect(inhibitor, result, 1.5)
        return result

    def memory(setting, resetting):
        first = cell(1, 100.0)
        second = cell(1, 100.0)
        result = first + second
        connect(first, second, 1.4)
        connect(second, first, 1.4)
        connect(setting, result, 1.6)
        connect(resetting, result, 3.0)
        return result

    def positive_sensor(j):
        if signs[j] == 1:
            return [j]
        inverse = cell(-1, 30.0, -35.0, -34.0, 0.8, 10.0)
        connect([j], inverse, 1.5)
        result = cell(1, 30.0, -35.0, -34.0, 0.8, 10.0)
        connect(inverse, result, 1.5)
        return result

    forward = [int(j) for j in context['idx_motor_fwd']]
    backward = [int(j) for j in context['idx_motor_bwd']]
    dorsal = [int(j) for j in context['idx_motor_dorsal']]
    ventral = [int(j) for j in context['idx_motor_ventral']]
    locomotor = set(forward + backward)
    for j in forward:
        tau[j] = 40.0
        leak[j] = -45.0
        theta[j] = -40.0
        beta[j] = 0.4
        bias[j] = 5.0 + np.log(0.72 / 0.28) / 0.4
    for j in backward:
        tau[j] = 40.0
        leak[j] = -50.0
        theta[j] = -40.0
        beta[j] = 0.4
        bias[j] = 10.0 + np.log(0.08 / 0.92) / 0.4
    for j in dorsal + ventral:
        if j not in locomotor:
            tau[j] = 40.0
            leak[j] = -55.0
            theta[j] = -40.0
            beta[j] = 0.5
            bias[j] = 0.0

    for key in ['idx_ant_touch', 'idx_post_touch', 'idx_cue', 'idx_cue_b']:
        for value in context[key]:
            j = int(value)
            tau[j] = 20.0
            leak[j] = -65.0
            theta[j] = -40.0
            beta[j] = 0.7
            bias[j] = 0.0
            gain[j] = 60.0
    salt = [int(j) for j in context['idx_salt']]
    for j in salt:
        tau[j] = 120.0
        leak[j] = -60.0
        theta[j] = -54.0
        beta[j] = 0.3
        bias[j] = 0.0
        gain[j] = 60.0

    cue_high = positive_sensor(int(context['idx_cue'][0]))
    cue_low = positive_sensor(int(context['idx_cue'][1]))
    cue_keep = positive_sensor(int(context['idx_cue_b'][0]))
    cue_swap = positive_sensor(int(context['idx_cue_b'][1]))
    remembered_high = memory(cue_high, [])
    remembered_low = memory(cue_low, [])
    keep_reset = follow(cue_keep, -1)
    remembered_swap = memory(cue_swap, keep_reset)
    swap_inhibitor = follow(remembered_swap, -1)
    cued = either([remembered_high, remembered_low])
    uncued = negate(cued)

    anterior_inputs = []
    posterior_inputs = []
    for value in context['idx_ant_touch']:
        anterior_inputs = anterior_inputs + positive_sensor(int(value))
    for value in context['idx_post_touch']:
        posterior_inputs = posterior_inputs + positive_sensor(int(value))
    anterior = follow(anterior_inputs)
    posterior = follow(posterior_inputs)

    anterior_keep = blocked(anterior, swap_inhibitor)
    posterior_keep = blocked(posterior, swap_inhibitor)
    anterior_swap = both(anterior, remembered_swap)
    posterior_swap = both(posterior, remembered_swap)
    reverse = either([anterior_keep, posterior_swap])
    accelerate = either([posterior_keep, anterior_swap])
    reverse_inhibitor = follow(reverse, -1)
    acceleration_inhibitor = follow(accelerate, -1)
    connect(reverse_inhibitor, forward, 2.0)
    connect(reverse, backward, 1.5)
    connect(accelerate, forward, 0.8)
    connect(acceleration_inhibitor, backward, 1.0)

    # Delayed anterior activity overlaps subsequent taps in a burst.
    delayed_anterior = anterior
    for stage in range(9):
        delayed = cell(1, 250.0, -60.0, -40.0, 0.8, 0.0)
        connect(delayed_anterior, delayed, 1.6)
        delayed_anterior = delayed
    burst_coincidence = both(anterior, delayed_anterior)
    posterior_reset = follow(posterior, -1)
    burst_memory = memory(burst_coincidence, posterior_reset)
    low_goal = either([remembered_low, burst_memory])
    low_goal_inhibitor = follow(low_goal, -1)

    def salt_compare(j, fraction, above):
        critical_release = 1.0 / (1.0 + np.exp(-0.3 * (60.0 * fraction - 6.0)))
        members = []
        if signs[j] == 1:
            recurrence = 0.4
            sensor_weight = 1.0 / critical_release
            threshold = -60.0 / 2.2
            resting = -60.0
            offset = 0.0
            increasing = True
        else:
            recurrence = 0.198
            sensor_weight = 0.3 / critical_release
            threshold = -49.0 / (1.3 + recurrence * 0.5)
            resting = -35.0
            offset = 10.0
            increasing = False
        for k in range(3):
            members = members + cell(1, 80.0, resting, threshold, 0.8, offset)
        connect([j], members, sensor_weight)
        for dest in members:
            for src in members:
                if src != dest:
                    connect([src], [dest], recurrence / 2.0)
        if bool(above) == increasing:
            return members
        return negate(members)

    high_boundary = salt_compare(salt[1], 0.039, False)
    high_return = salt_compare(salt[0], 0.156, False)
    low_boundary = salt_compare(salt[0], 0.039, False)
    low_return = salt_compare(salt[1], 0.156, False)
    high_return_inhibitor = follow(high_return, -1)
    low_return_inhibitor = follow(low_return, -1)
    above_high_goal = memory(high_boundary, high_return_inhibitor)
    below_low_goal = memory(low_boundary, low_return_inhibitor)
    below_low_inhibitor = follow(below_low_goal, -1)

    high_outward_request = both(remembered_high, above_high_goal)
    high_outward = blocked(high_outward_request, low_goal_inhibitor)
    high_outward_inhibitor = follow(high_outward, -1)
    low_outward = blocked(low_goal, below_low_inhibitor)
    low_inward = both(low_goal, below_low_goal)
    upward_available = cell(1, 60.0, -35.0, -34.0, 0.8, 10.0)
    connect(low_goal_inhibitor, upward_available, 1.5)
    connect(high_outward_inhibitor, upward_available, 1.5)
    normal_upward = both(upward_available, cued)

    bad_upward = salt_compare(salt[1], 0.120, True)
    bad_low_outward = salt_compare(salt[0], 0.120, True)
    bad_high_outward = salt_compare(salt[0], 0.180, True)
    bad_low_inward = salt_compare(salt[1], 0.180, True)
    steering_upward = both(bad_upward, normal_upward)
    steering_low_outward = both(bad_low_outward, low_outward)
    steering_high_outward = both(bad_high_outward, high_outward)
    steering_low_inward = both(bad_low_inward, low_inward)

    # A burst can change the target while concentration is already high.
    # The ordinary low-target detector then exceeds threshold from tonic
    # concentration alone. A recurrent departure phase selects the larger
    # outward threshold until the low boundary has first been reached.
    # Posterior touch clears both the departure phase and burst valence.
    burst_departure = memory(burst_coincidence, below_low_inhibitor)
    connect(posterior_reset, burst_departure, 3.0)
    departure_inhibitor = follow(burst_departure, -1)
    connect(departure_inhibitor, steering_low_outward, 1.6)
    steering_departure = both(bad_high_outward, burst_departure)

    # Balanced conductances preserve the uncued ASE resting equilibrium
    # while reducing gain under rectified sensory noise in the assay.
    uncued_inhibitor = follow(uncued, -1)
    connect(uncued, salt, 0.75)
    connect(uncued_inhibitor, salt, 2.25)
    connect(uncued, forward, 0.35)
    connect(uncued_inhibitor, backward, 0.25)

    # All calibration below is closed-form steady-state algebra.
    assay_fraction = 0.280
    assay_critical = 1.0 / (1.0 + np.exp(-0.3 * (15.0 * assay_fraction - 6.0)))
    assay_signal = [salt[1]]
    if signs[salt[1]] == -1:
        assay_inverse = cell(-1, 250.0, -35.0, -45.0, 0.18, 10.0)
        connect(assay_signal, assay_inverse, 1.0)
        assay_voltage = (-25.0 - 80.0 * assay_critical) / (1.0 + assay_critical)
        assay_critical = 1.0 / (1.0 + np.exp(-0.18 * (assay_voltage + 45.0)))
        assay_positive = cell(1, 250.0, -35.0, -45.0, 0.18, 10.0)
        connect(assay_inverse, assay_positive, 1.0)
        assay_voltage = (-25.0 - 80.0 * assay_critical) / (1.0 + assay_critical)
        assay_critical = 1.0 / (1.0 + np.exp(-0.18 * (assay_voltage + 45.0)))
        assay_signal = assay_positive

    for stage in range(2):
        assay_filtered = cell(1, 250.0, -60.0, -40.0, 0.18, 0.0)
        connect(assay_signal, assay_filtered, 1.0)
        assay_voltage = -60.0 / (1.0 + assay_critical)
        assay_critical = 1.0 / (1.0 + np.exp(-0.18 * (assay_voltage + 40.0)))
        assay_signal = assay_filtered

    assay_downhill = []
    for member in range(3):
        assay_downhill = assay_downhill + cell(1, 80.0, -60.0, -60.0 / 2.2, 0.8, 0.0)
    connect(assay_signal, assay_downhill, 1.0 / assay_critical)
    for dest in assay_downhill:
        for src in assay_downhill:
            if src != dest:
                connect([src], [dest], 0.2)
    assay_steering = both(assay_downhill, uncued)

    turn_request = either([steering_upward, steering_low_outward,
                           steering_high_outward, steering_low_inward,
                           assay_steering, steering_departure])
    turn_first = cell(1, 250.0)
    turn_second = cell(1, 250.0)
    turn = turn_first + turn_second
    connect(turn_first, turn_second, 0.65)
    connect(turn_second, turn_first, 0.65)
    connect(turn_request, turn, 1.2)
    connect(reverse_inhibitor, turn, 2.0)
    turn_inhibitor = follow(turn, -1)
    connect(turn, dorsal, 1.6)
    connect(turn_inhibitor, ventral, 1.6)

    mask = np.asarray(context['input_mask'], dtype=np.bool_)
    gain = np.where(mask, gain, 0.0)
    return {
        'parameters': {
            'tau_m': tau,
            'e_leak': leak,
            'theta': theta,
            'beta': beta,
            'input_gain': gain,
            'bias': bias
        },
        'signs': signs,
        'chem_sources': np.asarray(sources, dtype=np.int32),
        'chem_destinations': np.asarray(destinations, dtype=np.int32),
        'chem_weights': np.asarray(weights, dtype=np.float64),
        'gap_u': np.zeros(0, dtype=np.int32),
        'gap_v': np.zeros(0, dtype=np.int32),
        'gap_weights': np.zeros(0, dtype=np.float64)
    }
