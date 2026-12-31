def build(context):
    n = context['n']
    fixed = np.asarray(context['fixed_signs'])
    interneurons = list(context['idx_interneurons'])
    positive_fixed = [int(i) for i in interneurons if fixed[i] == 1]
    negative_fixed = [int(i) for i in interneurons if fixed[i] == -1]
    flexible = [int(i) for i in interneurons if fixed[i] == 0]
    reserve = max(0, 82 - len(negative_fixed))
    negative_pool = negative_fixed + flexible[:reserve]
    positive_pool = positive_fixed + flexible[reserve:]
    used_positive = []
    used_negative = []
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    tau = np.full(n, 100.0)
    leak = np.full(n, -65.0)
    theta = np.full(n, -35.0)
    beta = np.full(n, 0.8)
    gain = np.zeros(n)
    bias = np.zeros(n)
    sources = []
    destinations = []
    weights = []
    gap_u = []
    gap_v = []
    gap_weights = []

    def make(sign=1, time=20.0, rest=-65.0, threshold=-35.0, steepness=0.8, offset=0.0):
        if sign == 1:
            cell = positive_pool[len(used_positive)]
            used_positive.append(cell)
        else:
            cell = negative_pool[len(used_negative)]
            used_negative.append(cell)
        signs[cell] = sign
        tau[cell] = time
        leak[cell] = rest
        theta[cell] = threshold
        beta[cell] = steepness
        bias[cell] = offset
        return cell

    def link(source, destination, weight):
        if source != destination and weight > 0.0:
            sources.append(int(source))
            destinations.append(int(destination))
            weights.append(float(weight))

    def chain(source, length, time=20.0, first=2.0, lastsign=1):
        cells = []
        previous = source
        for j in range(length):
            sign = lastsign if j == length - 1 else 1
            cell = make(sign, time)
            link(previous, cell, first if j == 0 else 2.0)
            cells.append(cell)
            previous = cell
        return cells

    def memory(source, length):
        cells = [make(1, 100.0) for j in range(length)]
        for j in range(length):
            link(cells[(j + length - 1) % length], cells[j], 2.0)
            link(source, cells[j], 2.0)
        return cells

    for cell in list(context['idx_ant_touch']) + list(context['idx_post_touch']):
        tau[cell] = 20.0
        leak[cell] = -65.0
        theta[cell] = -40.0
        beta[cell] = 0.8
        gain[cell] = 60.0
    for cell in context['idx_cue']:
        tau[cell] = 20.0
        leak[cell] = -65.0
        theta[cell] = -35.0
        beta[cell] = 0.8
        gain[cell] = 60.0

    salt_positive = []
    salt_negative = []
    for cell in context['idx_salt']:
        tau[cell] = 20.0
        leak[cell] = -65.0
        theta[cell] = -65.0 + 66.0 / 21.0
        beta[cell] = 0.05
        gain[cell] = 60.0
        copy = make(-int(signs[cell]), 20.0, -65.0, -65.0 + 60.0 / 21.0, 0.055)
        gap_u.append(int(cell))
        gap_v.append(copy)
        gap_weights.append(10.0)
        if signs[cell] == 1:
            salt_positive.append(int(cell))
            salt_negative.append(copy)
        else:
            salt_positive.append(copy)
            salt_negative.append(int(cell))

    count = 18
    extent = 17.5
    scale = 10.0
    epsilon = 0.0125
    salt_coefficient = 11.0 / 70.0
    sensory_weight = scale * epsilon / (40.0 * salt_coefficient)
    recurrent_total = (1.0 + sensory_weight - epsilon) / (40.0 / extent - 1.0)
    recurrent_weight = recurrent_total / count
    positive_exc = []
    positive_inh = []
    negative_exc = []
    negative_inh = []
    positive_state = []
    negative_state = []
    for j in range(count):
        threshold_offset = -extent + (j + 0.5) * 2.0 * extent / count
        pe = [make(1, 250.0, -40.0, -40.0 + threshold_offset) for k in range(2)]
        pi = [make(-1, 250.0, -40.0, -40.0 + threshold_offset) for k in range(2)]
        me = [make(1, 250.0, -40.0, -40.0 - threshold_offset) for k in range(2)]
        mi = [make(-1, 250.0, -40.0, -40.0 - threshold_offset) for k in range(2)]
        positive_exc.append(pe)
        positive_inh.append(pi)
        negative_exc.append(me)
        negative_inh.append(mi)
        positive_state = positive_state + pe + pi
        negative_state = negative_state + me + mi

    high_readout = make(1, 250.0, -40.0, -37.0)
    low_readout = make(1, 250.0, -40.0, -43.0)
    peak_readout = make(1, 250.0, -40.0, -35.1)
    positive_state = positive_state + [high_readout, low_readout, peak_readout]

    for cell in positive_state:
        link(salt_positive[0], cell, sensory_weight)
        link(salt_negative[1], cell, sensory_weight)
        for j in range(count):
            pair = positive_exc[j]
            for source in pair:
                link(source, cell, recurrent_weight if cell in pair else recurrent_weight / 2.0)
            for source in negative_inh[j]:
                link(source, cell, recurrent_weight / 2.0)
    for cell in negative_state:
        link(salt_positive[1], cell, sensory_weight)
        link(salt_negative[0], cell, sensory_weight)
        for j in range(count):
            pair = negative_exc[j]
            for source in pair:
                link(source, cell, recurrent_weight if cell in pair else recurrent_weight / 2.0)
            for source in positive_inh[j]:
                link(source, cell, recurrent_weight / 2.0)

    slope_up = make(1, 250.0, -40.0, -40.0)
    slope_down = make(1, 250.0, -40.0, -40.0)
    slope_weight = 1.0
    compensation = slope_weight * salt_coefficient * extent / scale
    link(salt_positive[0], slope_up, slope_weight)
    link(salt_negative[1], slope_up, slope_weight)
    link(salt_positive[1], slope_down, slope_weight)
    link(salt_negative[0], slope_down, slope_weight)
    for j in range(count):
        for source in negative_exc[j]:
            link(source, slope_up, compensation / (2.0 * count))
        for source in positive_inh[j]:
            link(source, slope_up, compensation / (2.0 * count))
        for source in positive_exc[j]:
            link(source, slope_down, compensation / (2.0 * count))
        for source in negative_inh[j]:
            link(source, slope_down, compensation / (2.0 * count))

    anterior = chain(int(context['idx_ant_touch'][0]), 8, 20.0, 2.0 / 3.0)
    for source in list(context['idx_ant_touch'])[1:]:
        link(source, anterior[0], 2.0 / 3.0)
    posterior = chain(int(context['idx_post_touch'][0]), 8, 20.0, 1.0)
    for source in list(context['idx_post_touch'])[1:]:
        link(source, posterior[0], 1.0)
    anterior_negative = make(-1)
    posterior_negative = make(-1)
    link(anterior[-1], anterior_negative, 2.0)
    link(posterior[-1], posterior_negative, 2.0)

    high_memory = memory(int(context['idx_cue'][0]), 2)
    low_memory = memory(int(context['idx_cue'][1]), 8)
    first_tap = memory(anterior[-1], 8)
    gap_gate = make(1, 30.0)
    link(first_tap[-1], gap_gate, 1.5)
    link(anterior_negative, gap_gate, 4.0)
    separated_tap = memory(gap_gate, 2)
    burst_gate = make(1, 30.0)
    link(separated_tap[-1], burst_gate, 0.65)
    link(anterior[-1], burst_gate, 0.65)
    burst_memory = memory(burst_gate, 8)
    for cell in first_tap + separated_tap + burst_memory:
        link(posterior_negative, cell, 4.0)

    low_or = make()
    link(low_memory[-1], low_or, 1.5)
    link(burst_memory[-1], low_or, 1.5)
    low_route = chain(low_or, 8)
    low_negative = make(-1)
    high_negative = make(-1)
    link(low_route[-1], low_negative, 2.0)
    link(high_memory[-1], high_negative, 2.0)

    high_threshold = chain(high_readout, 8, 20.0, 12.0 / 7.0)
    low_threshold = make()
    peak_threshold = make()
    link(low_readout, low_threshold, 12.0 / 7.0)
    link(peak_readout, peak_threshold, 12.0 / 7.0)

    high_bound = make()
    low_bound = make()
    peak_bound = make()
    link(high_threshold[-1], high_bound, 0.65)
    link(high_memory[-1], high_bound, 0.65)
    link(low_negative, high_bound, 3.0)
    link(low_threshold, low_bound, 0.65)
    link(low_route[-1], low_bound, 0.65)
    link(peak_threshold, peak_bound, 1.5)
    link(high_negative, peak_bound, 3.0)
    link(low_negative, peak_bound, 3.0)
    above = make()
    above_negative = make(-1)
    for source in [high_bound, low_bound, peak_bound]:
        link(source, above, 1.5)
        link(source, above_negative, 1.5)
    below_negative = make(-1, 30.0, -35.0, -50.0)
    link(above_negative, below_negative, 1.5)

    wrong_up = make(1, 250.0)
    wrong_down = make(1, 250.0)
    link(slope_down, wrong_up, 1.75)
    link(above_negative, wrong_up, 3.0)
    link(slope_up, wrong_down, 1.75)
    link(below_negative, wrong_down, 3.0)
    turning = [make(1, 50.0), make(1, 50.0)]
    link(turning[0], turning[1], 2.0)
    link(turning[1], turning[0], 2.0)
    for cell in turning:
        link(wrong_up, cell, 2.0)
        link(wrong_down, cell, 2.0)
    turn_timer = chain(turning[0], 8, 250.0, 2.0, -1)
    for cell in turning:
        link(turn_timer[-1], cell, 4.0)

    for cell in context['idx_motor_fwd']:
        tau[cell] = 40.0
        leak[cell] = -40.0
        theta[cell] = -40.0
        beta[cell] = 0.4
        bias[cell] = float(np.log(0.7 / 0.3) / 0.4)
        link(anterior_negative, cell, 4.0)
        link(posterior[-1], cell, 2.0)
    for cell in context['idx_motor_bwd']:
        tau[cell] = 40.0
        leak[cell] = -65.0
        theta[cell] = -40.0
        beta[cell] = 0.4
        bias[cell] = 0.0
        link(anterior[-1], cell, 3.0)
    for cell in context['idx_motor_dorsal']:
        tau[cell] = 20.0
        leak[cell] = -65.0
        theta[cell] = -40.0
        beta[cell] = 0.4
        bias[cell] = 0.0
        link(turning[0], cell, 3.0)
    for cell in context['idx_motor_ventral']:
        tau[cell] = 20.0
        leak[cell] = -65.0
        theta[cell] = -40.0
        beta[cell] = 0.4
        bias[cell] = 0.0

    groups = [
        {'family': 'F1', 'cells': turn_timer},
        {'family': 'F2', 'cells': high_threshold},
        {'family': 'F3', 'cells': low_memory},
        {'family': 'F3', 'cells': low_route},
        {'family': 'F4', 'cells': anterior},
        {'family': 'F4', 'cells': posterior},
        {'family': 'F5', 'cells': first_tap},
        {'family': 'F5', 'cells': burst_memory}
    ]
    parameters = {
        'tau_m': tau,
        'e_leak': leak,
        'theta': theta,
        'beta': beta,
        'input_gain': gain,
        'bias': bias
    }
    return {
        'parameters': parameters,
        'signs': signs,
        'chem_sources': np.asarray(sources, dtype=np.int32),
        'chem_destinations': np.asarray(destinations, dtype=np.int32),
        'chem_weights': np.asarray(weights, dtype=np.float64),
        'gap_u': np.asarray(gap_u, dtype=np.int32),
        'gap_v': np.asarray(gap_v, dtype=np.int32),
        'gap_weights': np.asarray(gap_weights, dtype=np.float64),
        'groups': groups
    }
