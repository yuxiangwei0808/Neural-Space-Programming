def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'])
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    p = {
        'tau_m': np.full(n, 50.0),
        'e_leak': np.full(n, -65.0),
        'theta': np.full(n, -35.0),
        'beta': np.full(n, 0.8),
        'input_gain': np.zeros(n),
        'bias': np.zeros(n)
    }
    sources = []
    destinations = []
    weights = []
    gapu = []
    gapv = []
    gapw = []
    reserved = []
    for key in ['idx_motor_fwd', 'idx_motor_bwd', 'idx_motor_dorsal', 'idx_motor_ventral']:
        for cell in context[key]:
            reserved.append(int(cell))
    for cell in np.flatnonzero(context['input_mask']):
        reserved.append(int(cell))
    available = [i for i in range(n) if i not in reserved]
    used = []

    def configure(cell, leak=-70.0, threshold=-35.0, slope=0.8, tau=20.0, gain=0.0, bias=0.0):
        p['e_leak'][cell] = leak
        p['theta'][cell] = threshold
        p['beta'][cell] = slope
        p['tau_m'][cell] = tau
        p['input_gain'][cell] = gain
        p['bias'][cell] = bias

    def allocate(sign=1, leak=-70.0, threshold=-35.0, slope=0.8, tau=20.0):
        candidates = [i for i in available if i not in used and fixed[i] == sign]
        if len(candidates) == 0:
            candidates = [i for i in available if i not in used and fixed[i] == 0]
        cell = candidates[0]
        used.append(cell)
        signs[cell] = sign
        configure(cell, leak, threshold, slope, tau)
        return cell

    def connect(source, destination, weight):
        if source != destination and weight > 0.0:
            sources.append(int(source))
            destinations.append(int(destination))
            weights.append(float(weight))

    def gap(a, b, weight):
        if a != b:
            gapu.append(int(a))
            gapv.append(int(b))
            gapw.append(float(weight))

    def gate(inputs, sign=1, inhibition=None, conjunction=False):
        cell = allocate(sign)
        strength = 0.65 if conjunction else 1.8
        for source in inputs:
            connect(source, cell, strength)
        if inhibition is not None:
            connect(inhibition, cell, 5.0)
        return cell

    def latch(inputs, reset=None):
        cells = [allocate(1, -65.0, -40.0, 0.8, 60.0) for j in range(2)]
        connect(cells[0], cells[1], 1.5)
        connect(cells[1], cells[0], 1.5)
        for destination in cells:
            for source in inputs:
                connect(source, destination, 1.8)
            if reset is not None:
                connect(reset, destination, 8.0)
        return cells[0]

    def digital_input(index):
        cell = int(index)
        configure(cell, -65.0, -40.0, 0.8, 20.0, 60.0)
        if fixed[cell] == 0:
            signs[cell] = 1
        if signs[cell] == 1:
            return cell
        copy = allocate(1, -65.0, -55.0, 0.8, 20.0)
        gap(cell, copy, 5.0)
        return copy

    tonic_e = allocate(1, -35.0, -65.0, 0.8, 20.0)
    tonic_i = allocate(-1, -35.0, -65.0, 0.8, 20.0)
    p['bias'][tonic_e] = 15.0
    p['bias'][tonic_i] = 15.0

    # Matched excitatory and inhibitory copies of each graded salt signal.
    salt_e = []
    salt_i = []
    for index in context['idx_salt']:
        cell = int(index)
        if fixed[cell] == 0:
            signs[cell] = 1
        configure(cell, -45.8, -40.0, 0.1, 20.0, 58.0)
        copy = allocate(-int(signs[cell]), -40.0, -40.0, 0.12, 20.0)
        connect(tonic_e, cell, 1.5)
        connect(tonic_i, cell, 1.5)
        gap(cell, copy, 5.0)
        if signs[cell] == 1:
            salt_e.append(cell)
            salt_i.append(copy)
        else:
            salt_e.append(copy)
            salt_i.append(cell)

    anterior_inputs = [digital_input(i) for i in context['idx_ant_touch']]
    posterior_inputs = [digital_input(i) for i in context['idx_post_touch']]
    cue_high = digital_input(context['idx_cue'][0])
    cue_low = digital_input(context['idx_cue'][1])
    cue_keep = digital_input(context['idx_cue_b'][0])
    cue_swap = digital_input(context['idx_cue_b'][1])

    anterior = gate(anterior_inputs)
    posterior = gate(posterior_inputs)
    posterior_i = gate(posterior_inputs, -1)
    high_reset = gate([cue_high], -1)
    keep_reset = gate([cue_keep], -1)
    cue_present = latch([cue_high, cue_low])
    original_low = latch([cue_low], high_reset)
    swapped = latch([cue_swap], keep_reset)
    swapped_i = gate([swapped], -1)

    reverse_keep = gate([anterior], inhibition=swapped_i)
    reverse_swap = gate([posterior, swapped], conjunction=True)
    accelerate_keep = gate([posterior], inhibition=swapped_i)
    accelerate_swap = gate([anterior, swapped], conjunction=True)
    reverse_e = gate([reverse_keep, reverse_swap])
    reverse_i = gate([reverse_keep, reverse_swap], -1)
    accelerate_e = gate([accelerate_keep, accelerate_swap])
    accelerate_i = gate([accelerate_keep, accelerate_swap], -1)

    # A delayed tap coinciding with a new tap sets the persistent stress bit.
    delayed = anterior
    for stage in range(9):
        relay = allocate(1, -65.0, -40.0, 0.8, 250.0)
        connect(delayed, relay, 1.5)
        delayed = relay
    burst = gate([anterior, delayed], conjunction=True)
    stress = latch([burst], posterior_i)
    low_target = gate([original_low, stress])
    low_target_i = gate([original_low, stress], -1)

    # Complementary preprocessing removes the salt signals' common conductance.
    translated = []
    for polarity in range(2):
        pair = []
        for sign in [1, -1]:
            cell = allocate(sign, -40.0, -40.0, 0.1, 20.0)
            connect(salt_e[polarity], cell, 2.0)
            connect(salt_i[1 - polarity], cell, 2.0)
            pair.append(cell)
        translated.append(pair)

    # Recurrent concentration observer. Opposed, offset sigmoid populations
    # provide nearly linear feedback without a slow intrinsic membrane.
    offset = 13.169578969248166
    replicas = 6
    populations = []
    for polarity in range(2):
        signed = []
        for sign in [1, -1]:
            thresholds = []
            for threshold in [-40.0 - offset, -40.0 + offset]:
                cells = [allocate(sign, -40.0, threshold, 0.1, 235.0) for j in range(replicas)]
                thresholds.append(cells)
            signed.append(thresholds)
        populations.append(signed)
    injection = 0.03125
    residual = 0.0125
    feedback = (1.0 + injection - residual) / (80.0 * 0.1 / 6.0 - 1.0)
    for polarity in range(2):
        for signed in populations[polarity]:
            for cells in signed:
                for destination in cells:
                    for threshold_group in populations[polarity][0]:
                        emitters = [source for source in threshold_group if source != destination]
                        for source in emitters:
                            connect(source, destination, feedback / (2.0 * len(emitters)))
                    for threshold_group in populations[1 - polarity][1]:
                        emitters = [source for source in threshold_group if source != destination]
                        for source in emitters:
                            connect(source, destination, feedback / (2.0 * len(emitters)))
                    connect(translated[polarity][0], destination, injection)
                    connect(translated[1 - polarity][1], destination, injection)

    def population_connection(polarity, sign_index, destination, strength):
        for cells in populations[polarity][sign_index]:
            for source in cells:
                connect(source, destination, strength / (2.0 * replicas))

    def concentration_comparator(level):
        rate = 0.5 * (
            1.0 / (1.0 + np.exp(-0.1 * (level + offset)))
            + 1.0 / (1.0 + np.exp(-0.1 * (level - offset)))
        )
        threshold = -40.0 + (240.0 / 7.0) * (2.0 * rate - 1.0)
        cell = allocate(1, -40.0, float(threshold), 0.8, 40.0)
        population_connection(0, 0, cell, 6.0)
        population_connection(1, 1, cell, 6.0)
        for stage in range(2):
            relay = allocate(1, -60.0, -40.0, 0.8, 30.0)
            connect(cell, relay, 1.0)
            cell = relay
        return cell

    above_high = concentration_comparator(4.5)
    above_low = concentration_comparator(-4.5)
    high_down = gate([above_high, cue_present], inhibition=low_target_i, conjunction=True)
    low_down = gate([above_low, low_target], conjunction=True)
    seek_down = gate([high_down, low_down])
    seek_down_i = gate([high_down, low_down], -1)
    seek_up_i = allocate(-1, -35.0, -45.0, 0.8, 20.0)
    connect(seek_down_i, seek_up_i, 4.0)

    # Subtract estimated tonic concentration to recover signed temporal slope.
    bad_up = allocate(1, -40.0, -39.3, 0.8, 40.0)
    connect(salt_e[1], bad_up, 12.0)
    connect(salt_i[0], bad_up, 12.0)
    population_connection(0, 0, bad_up, 2.7)
    population_connection(1, 1, bad_up, 2.7)
    connect(seek_down_i, bad_up, 20.0)

    bad_down = allocate(1, -40.0, -39.3, 0.8, 40.0)
    connect(salt_e[0], bad_down, 12.0)
    connect(salt_i[1], bad_down, 12.0)
    population_connection(1, 0, bad_down, 2.7)
    population_connection(0, 1, bad_down, 2.7)
    connect(seek_up_i, bad_down, 20.0)

    for index in context['idx_motor_fwd']:
        cell = int(index)
        configure(cell, -40.0, -45.0, 0.2, 60.0)
        connect(reverse_i, cell, 5.0)
        connect(accelerate_e, cell, 4.0)
    for index in context['idx_motor_bwd']:
        cell = int(index)
        configure(cell, -55.0, -40.0, 0.2, 60.0)
        connect(reverse_e, cell, 4.0)
        connect(accelerate_i, cell, 5.0)
    for index in context['idx_motor_dorsal']:
        cell = int(index)
        configure(cell, -65.0, -40.0, 0.25, 60.0)
        connect(bad_up, cell, 1.6)
        connect(bad_down, cell, 1.6)
    for index in context['idx_motor_ventral']:
        configure(int(index), -65.0, -35.0, 0.8, 60.0)

    p['input_gain'] = np.where(np.asarray(context['input_mask'], dtype=np.bool_), p['input_gain'], 0.0)
    return {
        'parameters': p,
        'signs': signs,
        'chem_sources': np.asarray(sources, dtype=np.int32),
        'chem_destinations': np.asarray(destinations, dtype=np.int32),
        'chem_weights': np.asarray(weights, dtype=np.float64),
        'gap_u': np.asarray(gapu, dtype=np.int32),
        'gap_v': np.asarray(gapv, dtype=np.int32),
        'gap_weights': np.asarray(gapw, dtype=np.float64)
    }
