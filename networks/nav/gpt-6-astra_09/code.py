def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    parameters = {
        'tau_m': np.full(n, 100.0),
        'e_leak': np.full(n, -65.0),
        'theta': np.full(n, -35.0),
        'beta': np.full(n, 0.8),
        'input_gain': np.zeros(n),
        'bias': np.zeros(n)
    }
    sources = []
    destinations = []
    weights = []
    forward = [int(i) for i in context['idx_motor_fwd']]
    backward = [int(i) for i in context['idx_motor_bwd']]
    dorsal = [int(i) for i in context['idx_motor_dorsal']]
    ventral = [int(i) for i in context['idx_motor_ventral']]
    motors = sorted(set(forward + backward + dorsal + ventral))
    reserved = set(motors) | set(int(i) for i in np.flatnonzero(context['input_mask']))
    used = np.zeros(n, dtype=np.bool_)
    for i in reserved:
        used[i] = True
    pools = {}
    for sign in (1, -1):
        pools[sign] = [i for i in range(n) if i not in reserved and fixed[i] == sign] + [i for i in range(n) if i not in reserved and fixed[i] == 0]

    def wire(source, destination, weight):
        if weight > 0.0 and source != destination:
            sources.append(int(source))
            destinations.append(int(destination))
            weights.append(float(weight))

    def unit(sign=1, leak=-60.0, threshold=-35.0, slope=0.8, bias=0.0, tau=40.0):
        for i in pools[sign]:
            if not used[i]:
                used[i] = True
                signs[i] = sign
                parameters['e_leak'][i] = leak
                parameters['theta'][i] = threshold
                parameters['beta'][i] = slope
                parameters['bias'][i] = bias
                parameters['tau_m'][i] = tau
                return i

    def follower(source, sign=1, tau=30.0):
        destination = unit(sign=sign, tau=tau)
        wire(source, destination, 1.5)
        return destination

    def excitatory(source):
        if signs[source] == 1:
            return source
        blocker = unit(sign=-1, leak=-35.0, threshold=-40.0, bias=15.0, tau=30.0)
        reader = unit(sign=1, leak=-35.0, threshold=-40.0, bias=15.0, tau=30.0)
        wire(source, blocker, 1.0)
        wire(blocker, reader, 1.0)
        return reader

    def memory(drivers, reset=None):
        first = unit(tau=70.0)
        second = unit(tau=70.0)
        wire(first, second, 1.5)
        wire(second, first, 1.5)
        for driver in drivers:
            wire(driver, first, 1.5)
            wire(driver, second, 1.5)
        if reset is not None:
            wire(reset, first, 3.0)
            wire(reset, second, 3.0)
        return (first, second)

    def conjunction(first, second):
        gate = unit(threshold=-30.0, tau=30.0)
        wire(first, gate, 0.65)
        wire(second, gate, 0.65)
        return gate

    def exclusion(first, inhibitor):
        gate = unit(tau=30.0)
        wire(first, gate, 1.5)
        wire(inhibitor, gate, 3.0)
        return gate

    salt = [int(i) for i in context['idx_salt']]
    anterior = [int(i) for i in context['idx_ant_touch']]
    posterior = [int(i) for i in context['idx_post_touch']]
    cue = [int(i) for i in context['idx_cue']]
    cue_b = [int(i) for i in context['idx_cue_b']]
    for i in anterior + posterior + cue + cue_b:
        parameters['e_leak'][i] = -65.0
        parameters['theta'][i] = -40.0
        parameters['beta'][i] = 0.8
        parameters['tau_m'][i] = 30.0
        parameters['bias'][i] = 0.0
        parameters['input_gain'][i] = 60.0
    for i in salt:
        parameters['theta'][i] = -55.0
        parameters['beta'][i] = 0.8
        parameters['tau_m'][i] = 160.0
        parameters['input_gain'][i] = 60.0
    parameters['e_leak'][salt[0]] = -65.0
    parameters['bias'][salt[0]] = -2.0
    parameters['e_leak'][salt[1]] = -55.0
    parameters['bias'][salt[1]] = 0.0

    high_cue = excitatory(cue[0])
    low_cue = excitatory(cue[1])
    keep_cue = excitatory(cue_b[0])
    swap_cue = excitatory(cue_b[1])
    high_reset = follower(high_cue, sign=-1)
    keep_reset = follower(keep_cue, sign=-1)
    seen = memory([high_cue, low_cue])
    low = memory([low_cue], reset=high_reset)
    swap = memory([swap_cue], reset=keep_reset)
    seen_inhibitor = follower(seen[0], sign=-1)
    swap_inhibitor = follower(swap[0], sign=-1)

    ant = unit(tau=30.0)
    post = unit(tau=30.0)
    for i in anterior:
        wire(excitatory(i), ant, 2.4 / float(len(anterior)))
    for i in posterior:
        wire(excitatory(i), post, 2.4 / float(len(posterior)))
    ant_inhibitor = follower(ant, sign=-1, tau=20.0)
    post_inhibitor = follower(post, sign=-1, tau=20.0)

    ant_keep = exclusion(ant, swap_inhibitor)
    post_keep = exclusion(post, swap_inhibitor)
    ant_swap = conjunction(ant, swap[0])
    post_swap = conjunction(post, swap[0])
    reverse = unit(tau=30.0)
    accelerate = unit(tau=30.0)
    wire(ant_keep, reverse, 1.5)
    wire(post_swap, reverse, 1.5)
    wire(post_keep, accelerate, 1.5)
    wire(ant_swap, accelerate, 1.5)
    reverse_inhibitor = follower(reverse, sign=-1, tau=20.0)
    accelerate_inhibitor = follower(accelerate, sign=-1, tau=20.0)

    # Alternating pulse and interpulse latches distinguish a burst from one touch.
    count_one = memory([ant], reset=post_inhibitor)
    first_off = exclusion(count_one[0], ant_inhibitor)
    armed_two = memory([first_off], reset=post_inhibitor)
    second_on = conjunction(armed_two[0], ant)
    count_two = memory([second_on], reset=post_inhibitor)
    second_off = exclusion(count_two[0], ant_inhibitor)
    armed_three = memory([second_off], reset=post_inhibitor)
    third_on = conjunction(armed_three[0], ant)
    burst = memory([third_on], reset=post_inhibitor)
    low_mode = unit()
    wire(low[0], low_mode, 1.5)
    wire(burst[0], low_mode, 1.5)
    low_inhibitor = follower(low_mode, sign=-1)

    seen_shift = 12.0 * 0.18
    low_shift = 12.0 * 0.64
    wire(seen[0], salt[0], seen_shift / 55.0)
    wire(low_mode, salt[0], low_shift / 55.0)
    wire(seen_inhibitor, salt[1], seen_shift / 25.0)
    wire(low_inhibitor, salt[1], low_shift / 25.0)

    # The remembered presence of cue A switches off the uncued controller.
    uncued_exc = unit(leak=-35.0, threshold=-40.0, bias=15.0, tau=30.0)
    uncued_inh = unit(sign=-1, leak=-35.0, threshold=-40.0, bias=15.0, tau=30.0)
    wire(seen_inhibitor, uncued_exc, 3.0)
    wire(seen_inhibitor, uncued_inh, 3.0)

    # In uncued episodes, balanced conductances keep both salt cells in an
    # analog operating range. At c=0.5 and dC=0 both equilibrate at -55 mV,
    # with total conductance 40. Cue memory removes these conductances.
    wire(uncued_exc, salt[0], 12.2625)
    wire(uncued_inh, salt[0], 26.7375)
    wire(uncued_exc, salt[1], 12.1125)
    wire(uncued_inh, salt[1], 26.8875)

    deficits = []
    salt_readers = []
    for i in salt:
        reader = excitatory(i)
        salt_readers.append(reader)
        comparator = unit(sign=-1, threshold=-40.0, tau=40.0)
        wire(reader, comparator, 1.0)
        deficit = unit(leak=-35.0, threshold=-40.0, bias=15.0, tau=40.0)
        wire(comparator, deficit, 1.0)
        wire(uncued_inh, deficit, 3.0)
        deficits.append(deficit)
    turn = unit(tau=40.0)
    for deficit in deficits:
        wire(deficit, turn, 2.5)
    turn_inhibitor = follower(turn, sign=-1, tau=30.0)

    # Matched analog relays provide opposite Dale signs without loading
    # either salt cell. Their local release gain is one at input release 0.5.
    analog_up = unit(sign=1, leak=-60.0, threshold=-60.0 / 1.05, slope=0.735, tau=60.0)
    analog_down = unit(sign=-1, leak=-60.0, threshold=-60.0 / 1.05, slope=0.735, tau=60.0)
    wire(salt_readers[0], analog_up, 0.1)
    wire(salt_readers[1], analog_down, 0.1)

    # Subtract the two rectified derivative channels before deciding to turn.
    # Reciprocal excitation supplies additional temporal averaging through
    # the actual recurrent dynamics, with all membrane constants <=250 ms.
    progress_first = unit(leak=-43.048, threshold=-40.0, slope=0.8, tau=250.0)
    progress_second = unit(leak=-43.048, threshold=-40.0, slope=0.8, tau=250.0)
    wire(progress_first, progress_second, 0.12)
    wire(progress_second, progress_first, 0.12)
    for destination in (progress_first, progress_second):
        wire(analog_up, destination, 0.3)
        wire(analog_down, destination, 0.3)
    progress_inhibitor = unit(sign=-1, threshold=-40.0, tau=40.0)
    wire(progress_first, progress_inhibitor, 1.0)
    search_turn = unit(leak=-35.0, threshold=-40.0, bias=15.0, tau=40.0)
    wire(progress_inhibitor, search_turn, 1.0)
    wire(seen_inhibitor, search_turn, 3.0)
    wire(search_turn, turn, 2.5)

    # Allocate motor release using the actual overlap of the four groups.
    f = np.zeros(n)
    h = np.zeros(n)
    for i in forward:
        f[i] = f[i] + 1.0 / float(len(forward))
    for i in backward:
        f[i] = f[i] - 1.0 / float(len(backward))
    for i in dorsal:
        h[i] = h[i] + 1.0 / float(len(dorsal))
    for i in ventral:
        h[i] = h[i] - 1.0 / float(len(ventral))
    ff = float(np.sum(f * f))
    hh = float(np.sum(h * h))
    fh = float(np.sum(f * h))
    determinant = ff * hh - fh * fh
    for i in motors:
        if determinant > 0.000000000001:
            speed_coefficient = (hh * f[i] - fh * h[i]) / determinant
            head_coefficient = (ff * h[i] - fh * f[i]) / determinant
        else:
            speed_coefficient = f[i] / max(ff, 0.000000000001)
            head_coefficient = h[i] / max(hh, 0.000000000001)
        resting_release = 0.5 + 0.60 * speed_coefficient
        turn_change = (0.42 / 0.9) * head_coefficient
        resting_release = float(np.clip(resting_release, 0.035, 0.965))
        turning_release = float(np.clip(resting_release + turn_change, 0.015, 0.985))
        standard_release = float(np.clip(0.5 + 0.84 * speed_coefficient, 0.015, 0.985))
        resting_voltage = -40.0 + float(np.log(resting_release / (1.0 - resting_release))) / 0.25
        turning_voltage = -40.0 + float(np.log(turning_release / (1.0 - turning_release))) / 0.25
        standard_voltage = -40.0 + float(np.log(standard_release / (1.0 - standard_release))) / 0.25
        leak = float(np.clip(resting_voltage, -75.0, -35.0))
        parameters['e_leak'][i] = leak
        parameters['bias'][i] = resting_voltage - leak
        parameters['theta'][i] = -40.0
        parameters['beta'][i] = 0.25
        parameters['tau_m'][i] = 60.0
        if turning_voltage > resting_voltage:
            wire(turn, i, (turning_voltage - resting_voltage) / (-turning_voltage))
        elif turning_voltage < resting_voltage:
            wire(turn_inhibitor, i, (resting_voltage - turning_voltage) / (80.0 + turning_voltage))
        if standard_voltage > resting_voltage:
            wire(uncued_exc, i, (standard_voltage - resting_voltage) / (-standard_voltage))
        elif standard_voltage < resting_voltage:
            wire(uncued_inh, i, (resting_voltage - standard_voltage) / (80.0 + standard_voltage))
        if f[i] > 0.000000000001:
            wire(reverse_inhibitor, i, 2.0)
            wire(accelerate, i, 0.85)
        elif f[i] < -0.000000000001:
            wire(reverse, i, 2.0)
            wire(accelerate_inhibitor, i, 0.85)

    return {
        'parameters': parameters,
        'signs': signs,
        'chem_sources': np.asarray(sources, dtype=np.int32),
        'chem_destinations': np.asarray(destinations, dtype=np.int32),
        'chem_weights': np.asarray(weights, dtype=np.float64),
        'gap_u': np.zeros(0, dtype=np.int32),
        'gap_v': np.zeros(0, dtype=np.int32),
        'gap_weights': np.zeros(0, dtype=np.float64)
    }
