def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'])
    inter = [int(i) for i in context['idx_interneurons']]
    inhibitory = [i for i in inter if fixed[i] < 0]
    for i in inter:
        if fixed[i] == 0 and len(inhibitory) < 36:
            inhibitory.append(i)
    inhibitory_set = set(inhibitory)
    excitatory = [i for i in inter if i not in inhibitory_set]
    signs = np.ones(n, dtype=np.int8)
    for i in range(n):
        if fixed[i] != 0:
            signs[i] = int(fixed[i])
    for i in inhibitory:
        signs[i] = -1
    tau = np.full(n, 60.0)
    leak = np.full(n, -60.0)
    theta = np.full(n, -40.0)
    beta = np.full(n, 0.8)
    gain = np.zeros(n)
    bias = np.zeros(n)
    sources = []
    destinations = []
    weights = []
    cursor = [0, 0]
    groups = []

    def make(count, negative=False, time=60.0):
        result = []
        for j in range(count):
            if negative:
                cell = inhibitory[cursor[1]]
                cursor[1] = cursor[1] + 1
            else:
                cell = excitatory[cursor[0]]
                cursor[0] = cursor[0] + 1
            tau[cell] = time
            result.append(cell)
        return result

    def link(origin, target, conductance):
        weight = conductance / len(origin)
        for a in origin:
            for b in target:
                if a != b:
                    sources.append(int(a))
                    destinations.append(int(b))
                    weights.append(float(weight))

    def latch(cells):
        weight = 0.85 / (len(cells) - 1)
        for a in cells:
            for b in cells:
                if a != b:
                    sources.append(int(a))
                    destinations.append(int(b))
                    weights.append(float(weight))

    def memory(count=8, time=100.0):
        cells = make(count, False, time)
        latch(cells)
        return cells

    def conjunction(a, b, count=4, time=40.0):
        cells = make(count, False, time)
        link(a, cells, 0.34)
        link(b, cells, 0.34)
        return cells

    def copy_signal(origin, count=4, negative=False, time=30.0):
        cells = make(count, negative, time)
        link(origin, cells, 0.85)
        return cells

    cue_left = [int(context['idx_cue'][0])]
    cue_right = [int(context['idx_cue'][1])]
    anterior = [int(i) for i in context['idx_ant_touch']]
    posterior = [int(i) for i in context['idx_post_touch']]
    salt_left = [int(context['idx_salt'][0])]
    salt_right = [int(context['idx_salt'][1])]
    forward = [int(i) for i in context['idx_motor_fwd']]
    backward = [int(i) for i in context['idx_motor_bwd']]
    dorsal = [int(i) for i in context['idx_motor_dorsal']]
    ventral = [int(i) for i in context['idx_motor_ventral']]

    for i in cue_left + cue_right + anterior + posterior:
        tau[i] = 20.0
        gain[i] = 60.0
        leak[i] = -60.0
        theta[i] = -40.0
        beta[i] = 0.8
    for i in salt_left + salt_right:
        tau[i] = 40.0
        gain[i] = 60.0
        leak[i] = -60.0
        theta[i] = -49.0
        beta[i] = 0.6
    for i in forward:
        tau[i] = 80.0
        leak[i] = -35.0
        theta[i] = -40.0
        beta[i] = 0.12
    for i in backward:
        tau[i] = 80.0
        leak[i] = -65.0
        theta[i] = -40.0
        beta[i] = 0.3
    for i in dorsal + ventral:
        tau[i] = 60.0
        leak[i] = -60.0
        theta[i] = -40.0
        beta[i] = 0.4
        gain[i] = 0.0

    first_left = memory(8, 60.0)
    first_right = memory(8, 60.0)
    navigation_left = memory(8, 60.0)
    navigation_right = memory(8, 60.0)
    seen = memory(8, 250.0)
    ready = memory(8, 120.0)
    matched = memory(8, 120.0)
    mismatched = memory(8, 120.0)
    stopped = memory(8, 100.0)
    groups.append({'family': 'B1', 'cells': matched})
    groups.append({'family': 'B1', 'cells': mismatched})
    groups.append({'family': 'B2', 'cells': first_left})
    groups.append({'family': 'B2', 'cells': first_right})

    link(cue_left, seen, 0.85)
    link(cue_right, seen, 0.85)
    locked = copy_signal(seen, 4, True, 20.0)
    cue_present = make(4, True, 20.0)
    link(cue_left, cue_present, 0.85)
    link(cue_right, cue_present, 0.85)
    first_left_gate = copy_signal(cue_left, 3, False, 20.0)
    first_right_gate = copy_signal(cue_right, 3, False, 20.0)
    link(locked, first_left_gate, 3.0)
    link(locked, first_right_gate, 3.0)
    link(first_left_gate, first_left, 0.95)
    link(first_right_gate, first_right, 0.95)
    link(first_left_gate, navigation_left, 0.95)
    link(first_right_gate, navigation_right, 0.95)

    interval_gate = copy_signal(seen, 3, False, 60.0)
    link(cue_present, interval_gate, 3.0)
    link(interval_gate, ready, 0.85)
    second_left = conjunction(ready, cue_left, 3, 30.0)
    second_right = conjunction(ready, cue_right, 3, 30.0)
    same_left = conjunction(navigation_left, second_left, 3, 40.0)
    same_right = conjunction(navigation_right, second_right, 3, 40.0)
    different_left = conjunction(navigation_right, second_left, 3, 40.0)
    different_right = conjunction(navigation_left, second_right, 3, 40.0)
    link(same_left, matched, 0.85)
    link(same_right, matched, 0.85)
    link(different_left, mismatched, 0.85)
    link(different_right, mismatched, 0.85)

    no_word = make(4, False, 60.0)
    for i in no_word:
        leak[i] = -35.0
    link(locked, no_word, 3.0)
    left_context = make(4, False, 40.0)
    link(first_left, left_context, 0.85)
    link(no_word, left_context, 0.85)
    right_context = copy_signal(first_right, 4, False, 40.0)

    reverse_anterior = conjunction(anterior, left_context, 4, 30.0)
    reverse_posterior = conjunction(posterior, right_context, 4, 30.0)
    accelerate_anterior = conjunction(anterior, right_context, 4, 30.0)
    accelerate_posterior = conjunction(posterior, left_context, 4, 30.0)
    reversal = make(8, False, 40.0)
    acceleration = make(8, False, 40.0)
    link(reverse_anterior, reversal, 0.85)
    link(reverse_posterior, reversal, 0.85)
    link(accelerate_anterior, acceleration, 0.85)
    link(accelerate_posterior, acceleration, 0.85)
    groups.append({'family': 'B4', 'cells': reversal})
    groups.append({'family': 'B4', 'cells': acceleration})

    pinch_anterior = copy_signal(anterior, 8, False, 30.0)
    pinch_posterior = copy_signal(posterior, 8, False, 30.0)
    groups.append({'family': 'B3', 'cells': pinch_anterior})
    groups.append({'family': 'B3', 'cells': pinch_posterior})
    pinch = conjunction(pinch_anterior, pinch_posterior, 4, 40.0)
    link(pinch, stopped, 0.95)
    bilateral_cue = conjunction(cue_left, cue_right, 4, 30.0)
    reset_stop = copy_signal(bilateral_cue, 4, True, 30.0)
    link(reset_stop, stopped, 5.0)

    reverse_inhibition = copy_signal(reversal, 4, True, 30.0)
    link(reverse_inhibition, forward, 4.0)
    link(reversal, backward, 2.0)
    link(acceleration, forward, 0.9)

    attractive_context = make(4, False, 40.0)
    link(matched, attractive_context, 0.85)
    link(no_word, attractive_context, 0.85)
    worsening_attraction = make(4, False, 60.0)
    link(attractive_context, worsening_attraction, 0.46)
    link(salt_right, worsening_attraction, 0.34)
    worsening_avoidance = conjunction(mismatched, salt_left, 4, 60.0)
    valid_context = make(4, False, 40.0)
    link(matched, valid_context, 0.85)
    link(mismatched, valid_context, 0.85)
    link(no_word, valid_context, 0.85)
    valid_inhibition = copy_signal(valid_context, 4, True, 30.0)
    unassigned_turn = make(4, False, 60.0)
    for i in unassigned_turn:
        leak[i] = -35.0
    link(valid_inhibition, unassigned_turn, 4.0)

    improving_attraction = make(4, True, 30.0)
    improving_avoidance = make(4, True, 30.0)
    for i in improving_attraction:
        theta[i] = -34.0
        beta[i] = 0.8
    for i in improving_avoidance:
        theta[i] = -37.0
        beta[i] = 0.8
    link(attractive_context, improving_attraction, 0.20)
    link(salt_left, improving_attraction, 0.40)
    link(mismatched, improving_avoidance, 0.20)
    link(salt_right, improving_avoidance, 0.40)

    arrest_inhibition = copy_signal(stopped, len(inhibitory) - cursor[1], True, 30.0)
    link(arrest_inhibition, forward, 5.0)
    link(arrest_inhibition, backward, 5.0)

    steering = memory(len(excitatory) - cursor[0], 80.0)
    link(worsening_attraction, steering, 0.85)
    link(worsening_avoidance, steering, 0.85)
    link(unassigned_turn, steering, 0.85)
    link(improving_attraction, steering, 12.0)
    link(improving_avoidance, steering, 6.0)
    link(steering, dorsal, 1.2)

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
        'gap_weights': np.zeros(0, dtype=np.float64),
        'groups': groups
    }
