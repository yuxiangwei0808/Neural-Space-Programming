def add_neuron(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": tau, "bias": bias})
    return idx


def add_syn(synapses, src, dst, weight):
    synapses.append([src, dst, weight])


def add_inp(inputs, port, dst, weight):
    inputs.append([port, dst, weight])


def build_side(neurons, synapses, inputs, x_vec, sum_x_i, no_odor_i, mem, unalloc_i, val_app, val_av):
    d_le_2 = []
    d_le_4 = []
    d_le_6 = []
    for s in range(4):
        and_s = []
        for i in range(36):
            and_id = add_neuron(neurons, "E", 0.1, -6.0)
            and_s.append(and_id)
            add_syn(synapses, x_vec[i], and_id, 4.0)
            add_syn(synapses, mem[s][i], and_id, 4.0)
        d2 = add_neuron(neurons, "E", 0.1, -7.7)
        d4 = add_neuron(neurons, "E", 0.1, -3.3)
        d6 = add_neuron(neurons, "E", 0.1, 1.1)
        d_le_2.append(d2)
        d_le_4.append(d4)
        d_le_6.append(d6)
        for d_id in [d2, d4, d6]:
            for and_id in and_s:
                add_syn(synapses, and_id, d_id, 4.4)
            for sx in sum_x_i:
                add_syn(synapses, sx, d_id, -11.0)
            add_syn(synapses, unalloc_i[s], d_id, -12.0)
            add_syn(synapses, no_odor_i, d_id, -12.0)

    close_mode_i = add_neuron(neurons, "I", 0.1, -1.5)
    too_many_6_i = add_neuron(neurons, "I", 0.1, -6.0)
    for s in range(4):
        add_syn(synapses, d_le_2[s], close_mode_i, 4.0)
        add_syn(synapses, d_le_6[s], too_many_6_i, 4.0)

    close_pos = add_neuron(neurons, "E", 0.1, -1.5)
    close_neg = add_neuron(neurons, "E", 0.1, -1.5)
    far_pos = add_neuron(neurons, "E", 0.1, -6.0)
    far_neg = add_neuron(neurons, "E", 0.1, -6.0)

    add_inp(inputs, 74, far_pos, 4.0)
    add_inp(inputs, 74, far_neg, 4.0)
    add_syn(synapses, close_mode_i, far_pos, -12.0)
    add_syn(synapses, too_many_6_i, far_pos, -12.0)
    add_syn(synapses, close_mode_i, far_neg, -12.0)
    add_syn(synapses, too_many_6_i, far_neg, -12.0)

    for s in range(4):
        c_app = add_neuron(neurons, "E", 0.1, -6.0)
        c_app_i = add_neuron(neurons, "I", 0.1, -6.0)
        c_av = add_neuron(neurons, "E", 0.1, -6.0)
        c_av_i = add_neuron(neurons, "I", 0.1, -6.0)
        f_app = add_neuron(neurons, "E", 0.1, -6.0)
        f_av = add_neuron(neurons, "E", 0.1, -6.0)

        add_syn(synapses, d_le_2[s], c_app, 4.0)
        add_syn(synapses, val_app[s], c_app, 4.0)
        add_syn(synapses, c_app, close_pos, 3.5)

        add_syn(synapses, d_le_2[s], c_app_i, 4.0)
        add_syn(synapses, val_app[s], c_app_i, 4.0)
        add_syn(synapses, c_app_i, close_neg, -3.5)

        add_syn(synapses, d_le_2[s], c_av, 4.0)
        add_syn(synapses, val_av[s], c_av, 4.0)
        add_syn(synapses, c_av, close_neg, 3.5)

        add_syn(synapses, d_le_2[s], c_av_i, 4.0)
        add_syn(synapses, val_av[s], c_av_i, 4.0)
        add_syn(synapses, c_av_i, close_pos, -3.5)

        add_syn(synapses, d_le_4[s], f_app, 4.0)
        add_syn(synapses, val_app[s], f_app, 4.0)
        add_syn(synapses, f_app, far_pos, 4.0)

        add_syn(synapses, d_le_4[s], f_av, 4.0)
        add_syn(synapses, val_av[s], f_av, 4.0)
        add_syn(synapses, f_av, far_neg, 4.0)

    return (d_le_2, close_pos, close_neg, far_pos, far_neg)


def build():
    neurons = []
    synapses = []
    inputs = []

    x_l = []
    x_r = []
    for i in range(36):
        nl = add_neuron(neurons, "E", 0.1, -1.5)
        nr = add_neuron(neurons, "E", 0.1, -1.5)
        x_l.append(nl)
        x_r.append(nr)
        add_inp(inputs, i, nl, 4.0)
        add_inp(inputs, 36 + i, nr, 4.0)

    sum_xl_i = []
    sum_xr_i = []
    for k in range(3):
        sl = add_neuron(neurons, "I", 0.1, 0.0)
        sr = add_neuron(neurons, "I", 0.1, 0.0)
        sum_xl_i.append(sl)
        sum_xr_i.append(sr)
        for i in range(36):
            add_syn(synapses, x_l[i], sl, 1.0 / 15.0)
            add_syn(synapses, x_r[i], sr, 1.0 / 15.0)

    no_odor_l_i = add_neuron(neurons, "I", 0.1, 1.5)
    no_odor_r_i = add_neuron(neurons, "I", 0.1, 1.5)
    hold_gate = add_neuron(neurons, "I", 0.4, 0.0)
    odor_ramp = add_neuron(neurons, "E", 0.5, 0.0)
    for i in range(36):
        add_inp(inputs, i, no_odor_l_i, -4.0)
        add_inp(inputs, 36 + i, no_odor_r_i, -4.0)
        add_inp(inputs, i, hold_gate, 2.0)
        add_inp(inputs, i, odor_ramp, 2.0)
    add_inp(inputs, 72, hold_gate, 4.0)
    add_inp(inputs, 73, hold_gate, 4.0)

    buf_reset = add_neuron(neurons, "I", 0.1, 3.3)
    add_syn(synapses, hold_gate, buf_reset, -11.0)

    cond_enable = add_neuron(neurons, "E", 0.1, -5.0)
    add_syn(synapses, odor_ramp, cond_enable, 10.0)
    add_syn(synapses, no_odor_l_i, cond_enable, -12.0)
    add_inp(inputs, 72, cond_enable, -12.0)
    add_inp(inputs, 73, cond_enable, -12.0)

    buf = []
    for i in range(36):
        b = add_neuron(neurons, "E", 0.1, -2.0)
        buf.append(b)
        add_syn(synapses, b, b, 4.5)
        add_syn(synapses, x_l[i], b, 5.0)
        add_syn(synapses, buf_reset, b, -6.0)

    mem = []
    alloc = []
    alloc_i = []
    unalloc_i = []
    val_app = []
    val_av = []
    wr_app_i = []
    wr_av_i = []
    next_free = []
    target = []
    target_i = []

    for s in range(4):
        mem_s = []
        for i in range(36):
            mem_s.append(add_neuron(neurons, "E", 0.1, -7.5))
        mem.append(mem_s)
        alloc.append(add_neuron(neurons, "E", 0.1, -4.5))
        alloc_i.append(add_neuron(neurons, "I", 0.1, -0.5))
        unalloc_i.append(add_neuron(neurons, "I", 0.1, 2.0))
        val_app.append(add_neuron(neurons, "E", 0.1, -4.5))
        val_av.append(add_neuron(neurons, "E", 0.1, -4.5))
        wr_app_i.append(add_neuron(neurons, "I", 0.1, -4.5))
        wr_av_i.append(add_neuron(neurons, "I", 0.1, -4.5))
        nf_bias = 1.5 if s == 0 else -1.5
        next_free.append(add_neuron(neurons, "E", 0.1, nf_bias))
        target.append(add_neuron(neurons, "E", 0.1, -4.5))
        target_i.append(add_neuron(neurons, "I", 0.1, -0.5))

    any_match_i = add_neuron(neurons, "I", 0.1, -1.5)

    for s in range(4):
        for i in range(36):
            m = mem[s][i]
            add_syn(synapses, m, m, 10.5)
            add_syn(synapses, target[s], m, 3.0)
            add_syn(synapses, buf[i], m, 3.0)
            add_inp(inputs, 72, m, 3.0)
            add_inp(inputs, 73, m, 3.0)

        add_syn(synapses, alloc[s], alloc[s], 7.5)
        add_syn(synapses, target[s], alloc[s], 3.0)
        add_inp(inputs, 72, alloc[s], 3.0)
        add_inp(inputs, 73, alloc[s], 3.0)

        add_syn(synapses, alloc[s], alloc_i[s], 2.0)
        add_syn(synapses, alloc_i[s], unalloc_i[s], -4.0)

        add_syn(synapses, target[s], wr_app_i[s], 3.0)
        add_inp(inputs, 72, wr_app_i[s], 3.0)

        add_syn(synapses, target[s], wr_av_i[s], 3.0)
        add_inp(inputs, 73, wr_av_i[s], 3.0)

        add_syn(synapses, val_app[s], val_app[s], 6.5)
        add_syn(synapses, target[s], val_app[s], 3.0)
        add_syn(synapses, wr_av_i[s], val_app[s], -12.0)
        add_inp(inputs, 72, val_app[s], 3.0)

        add_syn(synapses, val_av[s], val_av[s], 6.5)
        add_syn(synapses, target[s], val_av[s], 3.0)
        add_syn(synapses, wr_app_i[s], val_av[s], -12.0)
        add_inp(inputs, 73, val_av[s], 3.0)

        if s > 0:
            add_syn(synapses, alloc[s - 1], next_free[s], 3.0)
        add_syn(synapses, alloc_i[s], next_free[s], -4.0)
        add_syn(synapses, any_match_i, next_free[s], -4.0)

        add_syn(synapses, target[s], target[s], 7.0)
        add_syn(synapses, cond_enable, target[s], 3.0)
        add_syn(synapses, next_free[s], target[s], 3.0)
        add_syn(synapses, buf_reset, target[s], -8.0)
        for s2 in range(4):
            if s2 != s:
                add_syn(synapses, target_i[s2], target[s], -6.0)
        add_syn(synapses, target[s], target_i[s], 2.0)

    d_le_2_l, close_pos_l, close_neg_l, far_pos_l, far_neg_l = build_side(
        neurons, synapses, inputs, x_l, sum_xl_i, no_odor_l_i, mem, unalloc_i, val_app, val_av
    )
    d_le_2_r, close_pos_r, close_neg_r, far_pos_r, far_neg_r = build_side(
        neurons, synapses, inputs, x_r, sum_xr_i, no_odor_r_i, mem, unalloc_i, val_app, val_av
    )

    for s in range(4):
        add_syn(synapses, d_le_2_l[s], any_match_i, 4.0)
        add_syn(synapses, d_le_2_l[s], target[s], 3.0)

    out_l = add_neuron(neurons, "E", 0.1, -6.0)
    out_r = add_neuron(neurons, "E", 0.1, -6.0)

    add_syn(synapses, close_pos_l, out_l, 4.0)
    add_syn(synapses, far_pos_l, out_l, 4.0)
    add_syn(synapses, close_neg_r, out_l, 4.0)
    add_syn(synapses, far_neg_r, out_l, 4.0)

    add_syn(synapses, close_pos_r, out_r, 4.0)
    add_syn(synapses, far_pos_r, out_r, 4.0)
    add_syn(synapses, close_neg_l, out_r, 4.0)
    add_syn(synapses, far_neg_l, out_r, 4.0)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [out_l, out_r],
    }