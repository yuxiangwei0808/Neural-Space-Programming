def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed < 0, -1, 1).astype(np.int8)
    inter = [int(i) for i in context['idx_interneurons']]
    inhibitory_candidates = [i for i in inter if fixed[i] == -1] + [i for i in inter if fixed[i] == 0]
    inhibitory_pool = inhibitory_candidates[:24]
    for i in inhibitory_pool:
        signs[i] = -1
    excitatory_pool = [i for i in inter if signs[i] == 1]
    pools = [excitatory_pool, inhibitory_pool]
    cursors = [0, 0]
    tau_m = np.full(n, 100.0)
    e_leak = np.full(n, -65.0)
    theta = np.full(n, -40.0)
    beta = np.full(n, 0.8)
    input_gain = np.zeros(n)
    bias = np.zeros(n)
    chem_sources = []
    chem_destinations = []
    chem_weights = []
    groups = []

    def take(count, inhibitory=False):
        kind = int(inhibitory)
        start = cursors[kind]
        result = pools[kind][start:start + count]
        cursors[kind] = start + count
        return result

    def configure(ids, time=100.0, leak=-65.0, threshold=-40.0, slope=0.8, drive=0.0):
        for i in ids:
            tau_m[i] = time
            e_leak[i] = leak
            theta[i] = threshold
            beta[i] = slope
            bias[i] = drive

    def wire(sources, destinations, weight):
        for source in sources:
            for destination in destinations:
                if source != destination and weight > 0.0:
                    chem_sources.append(int(source))
                    chem_destinations.append(int(destination))
                    chem_weights.append(float(weight))

    def ring(count, time=120.0):
        result = take(count)
        configure(result, time=time)
        for j in range(count):
            wire([result[j - 1]], [result[j]], 3.0)
        return result

    def chain(count, inhibitory_end=False, weight=3.0, time=200.0):
        if inhibitory_end:
            result = take(count - 1) + take(1, True)
        else:
            result = take(count)
        configure(result, time=time)
        for j in range(1, count):
            wire([result[j - 1]], [result[j]], weight)
        return result

    high_memory = ring(8)
    low_memory = ring(8)
    rising = chain(8, inhibitory_end=True, weight=1.25, time=20.0)
    falling = chain(8, inhibitory_end=True, weight=1.25, time=20.0)
    anterior = chain(8)
    posterior = chain(8)
    burst_memory = ring(8)
    reset = chain(8, inhibitory_end=True)
    configure([rising[0], falling[0]], time=160.0)
    groups.append({'family': 'F2', 'cells': high_memory})
    groups.append({'family': 'F3', 'cells': low_memory})
    groups.append({'family': 'F1', 'cells': rising})
    groups.append({'family': 'F6', 'cells': falling})
    groups.append({'family': 'F4', 'cells': anterior})
    groups.append({'family': 'F4', 'cells': posterior})
    groups.append({'family': 'F5', 'cells': burst_memory})
    groups.append({'family': 'F5', 'cells': reset})

    salt = [int(i) for i in context['idx_salt']]
    ant_inputs = [int(i) for i in context['idx_ant_touch']]
    post_inputs = [int(i) for i in context['idx_post_touch']]
    cues = [int(i) for i in context['idx_cue']]
    configure(salt, time=100.0, slope=0.05)
    configure(ant_inputs + post_inputs + cues, time=20.0, slope=0.4)
    for i in salt + ant_inputs + post_inputs + cues:
        input_gain[i] = 60.0
    wire([cues[0]], high_memory, 3.0)
    wire([cues[1]], low_memory, 3.0)
    wire(ant_inputs, [anterior[0]], 1.1)
    wire(post_inputs, [posterior[0]], 1.65)
    wire(post_inputs, [reset[0]], 1.65)

    tonic = take(1)
    configure(tonic, time=20.0, leak=-35.0, threshold=-65.0, drive=15.0)
    low_mode = take(1)
    low_inhibitory = take(1, True)
    high_mode = take(1)
    high_inhibitory = take(1, True)
    no_cue = take(1)
    no_cue_inhibitory = take(1, True)
    configure(low_mode + low_inhibitory + high_mode + high_inhibitory + no_cue + no_cue_inhibitory, time=20.0)
    wire([low_memory[-1]], low_mode, 3.0)
    wire([burst_memory[-1]], low_mode, 3.0)
    wire(low_mode, low_inhibitory, 3.0)
    wire([high_memory[-1]], high_mode, 3.0)
    wire(low_inhibitory, high_mode, 8.0)
    wire(high_mode, high_inhibitory, 3.0)
    wire(tonic, no_cue, 3.0)
    wire(high_inhibitory + low_inhibitory, no_cue, 8.0)
    wire(no_cue, no_cue_inhibitory, 3.0)

    mirror_a = take(6, True)
    mirror_b = take(6, True)
    configure(mirror_a + mirror_b, time=200.0, slope=0.05)
    wire([salt[0]], mirror_a, 2.0)
    wire([salt[1]], mirror_b, 2.0)
    standard_mirror = take(1, True)
    configure(standard_mirror, time=100.0, slope=0.1)
    wire([salt[1]], standard_mirror, 2.0)
    wire(high_inhibitory + low_inhibitory, standard_mirror, 50.0)

    raw_threshold = 1.0 / (1.0 + np.exp(0.75))
    sensory_weight = 0.625 / raw_threshold
    reference = 0.4
    reference_voltage = -65.0 / (1.0 + 2.0 * reference)
    reference_release = 1.0 / (1.0 + np.exp(-0.1 * (reference_voltage + 40.0)))
    reference_derivative = 0.1 * reference_release * (1.0 - reference_release) * 130.0 / ((1.0 + 2.0 * reference) * (1.0 + 2.0 * reference))
    standard_weight = sensory_weight / reference_derivative
    standard_tone = 0.625 - sensory_weight * (reference + 0.04) + standard_weight * reference_release
    baseline_salt = 1.0 / (1.0 + np.exp(0.95))
    suppressed_voltage = (-65.0 - 80.0 * 50.0) / (1.0 + 2.0 * baseline_salt + 50.0)
    suppressed_release = 1.0 / (1.0 + np.exp(-0.1 * (suppressed_voltage + 40.0)))
    compensation = standard_weight * suppressed_release
    wire([salt[0]], [rising[0]], sensory_weight)
    wire([salt[1]], [falling[0]], sensory_weight)
    wire(standard_mirror, [rising[0]], standard_weight)
    wire(no_cue, [rising[0]], standard_tone)
    wire(high_mode + low_mode, [rising[0]], compensation)

    above = take(1)
    below = take(1)
    configure(above + below, time=100.0)

    def mirror_level(concentration):
        raw = 1.0 / (1.0 + np.exp(-0.05 * (-25.0 + 12.0 * concentration)))
        voltage = -65.0 / (1.0 + 2.0 * raw)
        return 1.0 / (1.0 + np.exp(-0.05 * (voltage + 40.0)))

    comparator_weight = 30.0
    comparator_voltage = -40.0 + np.log(0.2844 / (1.0 - 0.2844)) / 0.8
    comparator_factor = (80.0 + comparator_voltage) / (-comparator_voltage)
    comparator_base = 65.0 / (-comparator_voltage) - 1.0
    above_default = mirror_level(0.025)
    above_high = mirror_level(0.185)
    above_low = mirror_level(0.785)
    below_default = mirror_level(0.945)
    below_high = mirror_level(0.785)
    below_low = mirror_level(0.185)
    wire(mirror_b, above, comparator_weight / 6.0)
    wire(mirror_a, below, comparator_weight / 6.0)
    wire(tonic, above, comparator_base + comparator_factor * comparator_weight * above_default)
    wire(tonic, below, comparator_base + comparator_factor * comparator_weight * below_default)
    wire(high_mode, above, comparator_factor * comparator_weight * (above_high - above_default))
    wire(low_mode, above, comparator_factor * comparator_weight * (above_low - above_default))
    wire(high_inhibitory, below, comparator_weight * (below_default - below_high))
    wire(low_inhibitory, below, comparator_weight * (below_default - below_low))

    down_state = ring(2, time=80.0)
    up_state = ring(2, time=80.0)
    down_inhibitory = take(1, True)
    up_inhibitory = take(1, True)
    configure(down_inhibitory + up_inhibitory, time=20.0)
    wire(above, down_state, 10.0)
    wire(below, up_state, 10.0)
    wire([down_state[-1]], down_inhibitory, 3.0)
    wire([up_state[-1]], up_inhibitory, 3.0)
    wire(down_inhibitory, up_state, 3.0)
    wire(up_inhibitory, down_state, 3.0)
    wire(no_cue, up_state, 3.0)
    wire(no_cue_inhibitory, down_state, 20.0)
    wire(down_inhibitory, [rising[0]], 4.0)
    wire(up_inhibitory, [falling[0]], 4.0)

    touch_on = take(1)
    touch_on_inhibitory = take(1, True)
    touch_off = take(1)
    configure(touch_on + touch_on_inhibitory + touch_off, time=20.0)
    wire(ant_inputs, touch_on + touch_on_inhibitory, 1.1)
    wire(tonic, touch_off, 3.0)
    wire(touch_on_inhibitory, touch_off, 8.0)

    def latch(signal):
        result = ring(2, time=200.0)
        wire(signal, result, 3.0)
        return result

    def gate(first, second):
        result = take(1)
        configure(result, time=20.0)
        wire(first, result, 0.4)
        wire(second, result, 0.4)
        return result

    first_on = latch(touch_on)
    first_off_gate = gate([first_on[-1]], touch_off)
    first_off = latch(first_off_gate)
    second_on_gate = gate([first_off[-1]], touch_on)
    second_on = latch(second_on_gate)
    second_off_gate = gate([second_on[-1]], touch_off)
    second_off = latch(second_off_gate)
    third_on_gate = gate([second_off[-1]], touch_on)
    wire(third_on_gate, burst_memory, 3.0)
    wire([reset[-1]], burst_memory, 5.0)
    wire([reset[-1]], first_on + first_off + second_on + second_off, 5.0)

    anterior_motor_inhibitory = take(1, True)
    posterior_motor_inhibitory = take(1, True)
    configure(anterior_motor_inhibitory + posterior_motor_inhibitory, time=20.0)
    wire([anterior[-1]], anterior_motor_inhibitory, 3.0)
    wire([posterior[-1]], posterior_motor_inhibitory, 3.0)

    motor_fwd = [int(i) for i in context['idx_motor_fwd']]
    motor_bwd = [int(i) for i in context['idx_motor_bwd']]
    motor_dorsal = [int(i) for i in context['idx_motor_dorsal']]
    motor_ventral = [int(i) for i in context['idx_motor_ventral']]
    configure(motor_fwd + motor_bwd, time=50.0, slope=0.2)
    forward_voltage = -40.0 + np.log(0.76 / 0.24) / 0.2
    backward_voltage = -40.0 + np.log(0.10 / 0.90) / 0.2
    forward_tone = 65.0 / (-forward_voltage) - 1.0
    backward_tone = 65.0 / (-backward_voltage) - 1.0
    wire(tonic, motor_fwd, forward_tone)
    wire(tonic, motor_bwd, backward_tone)
    wire([anterior[-1]], motor_bwd, 3.0)
    wire(anterior_motor_inhibitory, motor_fwd, 6.0)
    wire([posterior[-1]], motor_fwd, 3.0)
    wire(posterior_motor_inhibitory, motor_bwd, 1.0)
    configure(motor_dorsal + motor_ventral, time=30.0, slope=0.3)
    wire(tonic, motor_dorsal, 2.0)
    wire([rising[-1], falling[-1]], motor_dorsal, 8.0)

    return {
        'parameters': {
            'tau_m': tau_m,
            'e_leak': e_leak,
            'theta': theta,
            'beta': beta,
            'input_gain': input_gain,
            'bias': bias
        },
        'signs': signs,
        'chem_sources': np.array(chem_sources, dtype=np.int32),
        'chem_destinations': np.array(chem_destinations, dtype=np.int32),
        'chem_weights': np.array(chem_weights, dtype=np.float64),
        'gap_u': np.zeros(0, dtype=np.int32),
        'gap_v': np.zeros(0, dtype=np.int32),
        'gap_weights': np.zeros(0, dtype=np.float64),
        'groups': groups
    }
