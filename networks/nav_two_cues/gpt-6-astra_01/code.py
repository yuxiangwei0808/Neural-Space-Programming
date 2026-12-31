def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'])
    mask = np.asarray(context['input_mask'], dtype=np.bool_)
    signs = np.where(fixed == -1, -1, 1).astype(np.int8)
    parameters = {
        'tau_m': np.full(n, 80.0, dtype=np.float64),
        'e_leak': np.full(n, -65.0, dtype=np.float64),
        'theta': np.full(n, -35.0, dtype=np.float64),
        'beta': np.full(n, 0.8, dtype=np.float64),
        'input_gain': np.zeros(n, dtype=np.float64),
        'bias': np.zeros(n, dtype=np.float64)
    }
    interneurons = [int(i) for i in context['idx_interneurons']]
    used = []
    sources = []
    destinations = []
    weights = []
    gap_u = []
    gap_v = []
    gap_weights = []

    def population(count, sign, leak=-65.0, threshold=-35.0, slope=0.8, tau=50.0):
        eligible = [i for i in interneurons if i not in used and fixed[i] == sign]
        eligible = eligible + [i for i in interneurons if i not in used and fixed[i] != 1 and fixed[i] != -1]
        chosen = eligible[:count]
        for i in chosen:
            used.append(i)
            signs[i] = sign
            parameters['e_leak'][i] = leak
            parameters['theta'][i] = threshold
            parameters['beta'][i] = slope
            parameters['tau_m'][i] = tau
        for position, a in enumerate(chosen):
            for b in chosen[position + 1:]:
                gap_u.append(a)
                gap_v.append(b)
                gap_weights.append(0.02)
        return chosen

    def connect(source, destination, strength):
        for b in destination:
            denominator = len(source) - int(b in source)
            if denominator > 0:
                for a in source:
                    if a != b:
                        sources.append(int(a))
                        destinations.append(int(b))
                        weights.append(float(strength) / denominator)

    salt = [int(i) for i in context['idx_salt']]
    anterior = [int(i) for i in context['idx_ant_touch']]
    posterior = [int(i) for i in context['idx_post_touch']]
    cue = [int(i) for i in context['idx_cue']]
    forward = [int(i) for i in context['idx_motor_fwd']]
    backward = [int(i) for i in context['idx_motor_bwd']]
    dorsal = [int(i) for i in context['idx_motor_dorsal']]
    ventral = [int(i) for i in context['idx_motor_ventral']]

    for i in anterior + posterior + cue:
        parameters['tau_m'][i] = 20.0
        parameters['e_leak'][i] = -65.0
        parameters['theta'][i] = -35.0
        parameters['beta'][i] = 0.8
        if mask[i]:
            parameters['input_gain'][i] = 60.0
    for i in salt:
        parameters['tau_m'][i] = 30.0
        parameters['e_leak'][i] = -65.0
        parameters['theta'][i] = -55.0
        parameters['beta'][i] = 0.3
        if mask[i]:
            parameters['input_gain'][i] = 60.0
    for i in forward:
        parameters['tau_m'][i] = 80.0
        parameters['e_leak'][i] = -35.0
        parameters['theta'][i] = -35.0
        parameters['beta'][i] = 0.3
    for i in backward:
        parameters['tau_m'][i] = 80.0
        parameters['e_leak'][i] = -65.0
        parameters['theta'][i] = -35.0
        parameters['beta'][i] = 0.8
    for i in dorsal:
        parameters['tau_m'][i] = 60.0
        parameters['e_leak'][i] = -35.0
        parameters['theta'][i] = -40.0
        parameters['beta'][i] = 0.8
    for i in ventral:
        parameters['tau_m'][i] = 60.0
        parameters['e_leak'][i] = -65.0
        parameters['theta'][i] = -35.0
        parameters['beta'][i] = 0.8

    def first_letter_memory():
        left = population(8, 1, tau=100.0)
        right = population(8, 1, tau=100.0)
        left_inhibition = population(4, -1, tau=40.0)
        right_inhibition = population(4, -1, tau=40.0)
        connect([cue[0]], left, 1.4)
        connect([cue[1]], right, 1.4)
        connect(left, left, 1.6)
        connect(right, right, 1.6)
        connect(left, left_inhibition, 1.4)
        connect(right, right_inhibition, 1.4)
        connect(left_inhibition, right, 2.5)
        connect(right_inhibition, left, 2.5)
        return left, right, left_inhibition, right_inhibition

    # Navigation keeps its own first-letter state.
    nav_left, nav_right, nav_left_inhibition, nav_right_inhibition = first_letter_memory()
    nav_memory_group = nav_left + nav_right + nav_left_inhibition + nav_right_inhibition

    detect_lr = population(8, 1)
    detect_rl = population(8, 1)
    mismatch = population(16, 1, tau=100.0)
    mismatch_inhibition = population(8, -1, tau=40.0)
    connect(nav_left, detect_lr, 0.55)
    connect([cue[1]], detect_lr, 0.55)
    connect(nav_right, detect_rl, 0.55)
    connect([cue[0]], detect_rl, 0.55)
    connect(detect_lr, mismatch, 1.4)
    connect(detect_rl, mismatch, 1.4)
    connect(mismatch, mismatch, 1.6)
    connect(mismatch, mismatch_inhibition, 1.4)
    comparison_group = detect_lr + detect_rl + mismatch + mismatch_inhibition

    # An independent first-letter memory controls the touch interpretation.
    touch_left, touch_right, touch_left_inhibition, touch_right_inhibition = first_letter_memory()
    touch_memory_group = touch_left + touch_right + touch_left_inhibition + touch_right_inhibition

    reverse_anterior = population(8, 1)
    reverse_posterior = population(8, 1)
    accelerate_anterior = population(8, 1)
    accelerate_posterior = population(8, 1)
    connect(anterior, reverse_anterior, 1.4)
    connect(touch_right_inhibition, reverse_anterior, 2.5)
    connect(posterior, reverse_posterior, 0.55)
    connect(touch_right, reverse_posterior, 0.55)
    connect(anterior, accelerate_anterior, 0.55)
    connect(touch_right, accelerate_anterior, 0.55)
    connect(posterior, accelerate_posterior, 1.4)
    connect(touch_right_inhibition, accelerate_posterior, 2.5)
    touch_decoding_group = reverse_anterior + reverse_posterior + accelerate_anterior + accelerate_posterior

    # Coincident touch sets a persistent arrest state.
    pinch = population(8, 1)
    arrest = population(16, 1, tau=100.0)
    arrest_inhibition = population(8, -1, tau=40.0)
    connect(anterior, pinch, 0.55)
    connect(posterior, pinch, 0.55)
    connect(pinch, arrest, 1.4)
    connect(arrest, arrest, 1.6)
    connect(arrest, arrest_inhibition, 1.4)
    connect(arrest_inhibition, forward, 3.0)
    connect(arrest_inhibition, backward, 3.0)
    arrest_group = pinch + arrest + arrest_inhibition

    # Coincident cues clear arrest; either cue alone remains subthreshold.
    bilateral_cue = population(8, 1)
    reset_inhibition = population(8, -1, tau=40.0)
    connect([cue[0]], bilateral_cue, 0.55)
    connect([cue[1]], bilateral_cue, 0.55)
    connect(bilateral_cue, reset_inhibition, 1.4)
    connect(reset_inhibition, arrest, 2.5)
    release_group = bilateral_cue + reset_inhibition

    # Transient touch pathways converge on the common locomotor outputs.
    reverse_excitation = population(12, 1, tau=40.0)
    reverse_inhibition = population(12, -1, tau=40.0)
    connect(reverse_anterior, reverse_excitation, 1.4)
    connect(reverse_posterior, reverse_excitation, 1.4)
    connect(reverse_anterior, reverse_inhibition, 1.4)
    connect(reverse_posterior, reverse_inhibition, 1.4)
    connect(reverse_excitation, backward, 1.5)
    connect(reverse_inhibition, forward, 1.2)
    reversal_group = reverse_excitation + reverse_inhibition

    acceleration = population(24, 1, tau=40.0)
    connect(accelerate_anterior, acceleration, 1.4)
    connect(accelerate_posterior, acceleration, 1.4)
    connect(acceleration, forward, 0.30)

    # Favorable salt changes suppress a default dorsal search turn.
    match_inhibition = population(8, -1, leak=-35.0, threshold=-45.0, tau=40.0)
    favorable_up = population(10, -1, tau=60.0)
    favorable_down = population(10, -1, tau=60.0)
    connect(mismatch_inhibition, match_inhibition, 1.2)
    connect([salt[0]], favorable_up, 1.12)
    connect([salt[1]], favorable_down, 1.12)
    connect(mismatch_inhibition, favorable_up, 2.4)
    connect(match_inhibition, favorable_down, 2.4)
    connect(favorable_up, dorsal, 0.60)
    connect(favorable_down, dorsal, 0.60)

    groups = [
        {'family': 'B1', 'cells': nav_memory_group},
        {'family': 'B1', 'cells': comparison_group},
        {'family': 'B2', 'cells': touch_memory_group},
        {'family': 'B2', 'cells': touch_decoding_group},
        {'family': 'B3', 'cells': arrest_group},
        {'family': 'B3', 'cells': release_group},
        {'family': 'B4', 'cells': reversal_group},
        {'family': 'B4', 'cells': acceleration}
    ]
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
