def add_neuron(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": tau, "bias": bias})
    return idx


def add_syn(synapses, src, dst, weight):
    synapses.append([src, dst, weight])


def add_inp(inputs, port, dst, weight):
    inputs.append([port, dst, weight])


def build():
    neurons = []
    synapses = []
    inputs = []

    n_rec = 36
    n_slots = 4
    n_levels = 5

    const_i = add_neuron(neurons, "I", 0.1, 4.0)
    odor_on_e = add_neuron(neurons, "E", 0.1, -4.0)
    odor_on_i = add_neuron(neurons, "I", 0.1, -4.0)

    for i in range(n_rec):
        add_inp(inputs, i, odor_on_e, 2.0)
        add_inp(inputs, i, odor_on_i, 2.0)

    left_e = []
    left_i = []
    right_i = []
    for i in range(n_rec):
        le = add_neuron(neurons, "E", 0.1, -4.0)
        li = add_neuron(neurons, "I", 0.1, -4.0)
        ri = add_neuron(neurons, "I", 0.1, -4.0)
        add_inp(inputs, i, le, 10.0)
        add_inp(inputs, i, li, 10.0)
        add_inp(inputs, 36 + i, ri, 10.0)
        left_e.append(le)
        left_i.append(li)
        right_i.append(ri)

    temp = []
    for i in range(n_rec):
        ti = add_neuron(neurons, "E", 0.1, -2.5)
        add_syn(synapses, ti, ti, 5.0)
        add_syn(synapses, left_e[i], ti, 12.0)
        add_syn(synapses, odor_on_i, ti, -6.0)
        temp.append(ti)

    mem = []
    and_l = []
    and_r = []
    for s in range(n_slots):
        mem_row = []
        al_row = []
        ar_row = []
        for i in range(n_rec):
            m = add_neuron(neurons, "E", 0.1, -6.0)
            al = add_neuron(neurons, "E", 0.1, -6.0)
            ar = add_neuron(neurons, "E", 0.1, -6.0)
            add_syn(synapses, m, m, 10.0)
            add_syn(synapses, temp[i], m, 5.0)
            add_inp(inputs, i, al, 10.0)
            add_syn(synapses, m, al, 10.0)
            add_syn(synapses, const_i, al, -8.0)
            add_inp(inputs, 36 + i, ar, 10.0)
            add_syn(synapses, m, ar, 10.0)
            add_syn(synapses, const_i, ar, -8.0)
            mem_row.append(m)
            al_row.append(al)
            ar_row.append(ar)
        mem.append(mem_row)
        and_l.append(al_row)
        and_r.append(ar_row)

    slot_match = []
    for s in range(n_slots):
        sm = add_neuron(neurons, "E", 0.1, -7.5)
        for i in range(n_rec):
            add_syn(synapses, and_l[s][i], sm, 1.5)
        slot_match.append(sm)

    any_match_i = add_neuron(neurons, "I", 0.1, -1.5)
    for s in range(n_slots):
        add_syn(synapses, slot_match[s], any_match_i, 4.0)

    occ_e = []
    occ_i = []
    next_free = []
    sel = []
    write_s = []
    write_app = []
    write_av = []
    reset_app = []
    reset_av = []
    val_app = []
    val_av = []

    for s in range(n_slots):
        oe = add_neuron(neurons, "E", 0.1, -2.0)
        oi = add_neuron(neurons, "I", 0.1, -2.0)
        b_nf = -2.0 if s == 0 else -6.0
        nf = add_neuron(neurons, "E", 0.1, b_nf)
        sl = add_neuron(neurons, "E", 0.1, -2.5)
        ws = add_neuron(neurons, "E", 0.1, -3.0)
        wa = add_neuron(neurons, "E", 0.1, -3.0)
        wv = add_neuron(neurons, "E", 0.1, -3.0)
        ra = add_neuron(neurons, "I", 0.1, -3.0)
        rv = add_neuron(neurons, "I", 0.1, -3.0)
        va = add_neuron(neurons, "E", 0.1, -2.0)
        vv = add_neuron(neurons, "E", 0.1, -2.0)

        occ_e.append(oe)
        occ_i.append(oi)
        next_free.append(nf)
        sel.append(sl)
        write_s.append(ws)
        write_app.append(wa)
        write_av.append(wv)
        reset_app.append(ra)
        reset_av.append(rv)
        val_app.append(va)
        val_av.append(vv)

    for s in range(n_slots):
        add_syn(synapses, occ_e[s], occ_e[s], 4.0)
        add_syn(synapses, write_s[s], occ_e[s], 8.0)
        add_syn(synapses, occ_e[s], occ_i[s], 6.0)

        add_syn(synapses, odor_on_e, next_free[s], 4.0)
        if s > 0:
            add_syn(synapses, occ_e[s - 1], next_free[s], 4.0)
        add_syn(synapses, occ_i[s], next_free[s], -4.0)
        add_syn(synapses, any_match_i, next_free[s], -4.0)

        add_syn(synapses, sel[s], sel[s], 5.0)
        add_syn(synapses, slot_match[s], sel[s], 12.0)
        add_syn(synapses, next_free[s], sel[s], 12.0)
        add_syn(synapses, odor_on_i, sel[s], -6.0)

        add_syn(synapses, sel[s], write_s[s], 6.0)
        add_syn(synapses, const_i, write_s[s], -6.0)
        add_inp(inputs, 72, write_s[s], 6.0)
        add_inp(inputs, 73, write_s[s], 6.0)

        for i in range(n_rec):
            add_syn(synapses, write_s[s], mem[s][i], 5.0)

        add_syn(synapses, sel[s], write_app[s], 6.0)
        add_syn(synapses, const_i, write_app[s], -6.0)
        add_inp(inputs, 72, write_app[s], 6.0)

        add_syn(synapses, sel[s], write_av[s], 6.0)
        add_syn(synapses, const_i, write_av[s], -6.0)
        add_inp(inputs, 73, write_av[s], 6.0)

        add_syn(synapses, sel[s], reset_app[s], 6.0)
        add_syn(synapses, const_i, reset_app[s], -6.0)
        add_inp(inputs, 73, reset_app[s], 6.0)

        add_syn(synapses, sel[s], reset_av[s], 6.0)
        add_syn(synapses, const_i, reset_av[s], -6.0)
        add_inp(inputs, 72, reset_av[s], 6.0)

        add_syn(synapses, val_app[s], val_app[s], 4.0)
        add_syn(synapses, write_app[s], val_app[s], 8.0)
        add_syn(synapses, reset_app[s], val_app[s], -8.0)

        add_syn(synapses, val_av[s], val_av[s], 4.0)
        add_syn(synapses, write_av[s], val_av[s], 8.0)
        add_syn(synapses, reset_av[s], val_av[s], -8.0)

    hit_biases = [-4.5, -1.5, -0.5, -1.5, -4.5]
    hit_const_w = [-12.0, -12.0, -10.0, -6.0, 0.0]

    hit_l = []
    hit_r = []
    for s in range(n_slots):
        hl_row = []
        hr_row = []
        for d in range(n_levels):
            hl = add_neuron(neurons, "E", 0.1, hit_biases[d])
            hr = add_neuron(neurons, "E", 0.1, hit_biases[d])
            for i in range(n_rec):
                add_syn(synapses, and_l[s][i], hl, 6.0)
                add_syn(synapses, left_i[i], hl, -3.0)
                add_syn(synapses, and_r[s][i], hr, 6.0)
                add_syn(synapses, right_i[i], hr, -3.0)
            if hit_const_w[d] != 0.0:
                add_syn(synapses, const_i, hl, hit_const_w[d])
                add_syn(synapses, const_i, hr, hit_const_w[d])
            hl_row.append(hl)
            hr_row.append(hr)
        hit_l.append(hl_row)
        hit_r.append(hr_row)

    any_hit_l = []
    any_hit_r = []
    for d in range(n_levels - 1):
        ahl = add_neuron(neurons, "I", 0.1, -1.5)
        ahr = add_neuron(neurons, "I", 0.1, -1.5)
        for s in range(n_slots):
            add_syn(synapses, hit_l[s][d], ahl, 4.0)
            add_syn(synapses, hit_r[s][d], ahr, 4.0)
        any_hit_l.append(ahl)
        any_hit_r.append(ahr)

    side_app_l = add_neuron(neurons, "E", 0.1, -1.5)
    side_av_l = add_neuron(neurons, "I", 0.1, -1.5)
    side_app_r = add_neuron(neurons, "E", 0.1, -1.5)
    side_av_r = add_neuron(neurons, "I", 0.1, -1.5)

    for s in range(n_slots):
        for d in range(n_levels):
            wal = add_neuron(neurons, "E", 0.1, -6.0)
            wvl = add_neuron(neurons, "E", 0.1, -6.0)
            war = add_neuron(neurons, "E", 0.1, -6.0)
            wvr = add_neuron(neurons, "E", 0.1, -6.0)

            add_syn(synapses, hit_l[s][d], wal, 4.0)
            add_syn(synapses, val_app[s], wal, 4.0)

            add_syn(synapses, hit_l[s][d], wvl, 4.0)
            add_syn(synapses, val_av[s], wvl, 4.0)

            add_syn(synapses, hit_r[s][d], war, 4.0)
            add_syn(synapses, val_app[s], war, 4.0)

            add_syn(synapses, hit_r[s][d], wvr, 4.0)
            add_syn(synapses, val_av[s], wvr, 4.0)

            if d > 0:
                add_syn(synapses, any_hit_l[d - 1], wal, -6.0)
                add_syn(synapses, any_hit_l[d - 1], wvl, -6.0)
                add_syn(synapses, any_hit_r[d - 1], war, -6.0)
                add_syn(synapses, any_hit_r[d - 1], wvr, -6.0)

            if d >= 3:
                add_inp(inputs, 74, wal, 4.0)
                add_syn(synapses, const_i, wal, -4.0)
                add_inp(inputs, 74, wvl, 4.0)
                add_syn(synapses, const_i, wvl, -4.0)
                add_inp(inputs, 74, war, 4.0)
                add_syn(synapses, const_i, war, -4.0)
                add_inp(inputs, 74, wvr, 4.0)
                add_syn(synapses, const_i, wvr, -4.0)

            add_syn(synapses, wal, side_app_l, 4.0)
            add_syn(synapses, wvl, side_av_l, 4.0)
            add_syn(synapses, war, side_app_r, 4.0)
            add_syn(synapses, wvr, side_av_r, 4.0)

    out_l = add_neuron(neurons, "E", 0.1, 0.5)
    out_r = add_neuron(neurons, "E", 0.1, 0.5)

    add_syn(synapses, side_app_l, out_l, 0.6)
    add_syn(synapses, side_av_l, out_l, -0.6)
    add_syn(synapses, side_app_r, out_r, 0.6)
    add_syn(synapses, side_av_r, out_r, -0.6)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [out_l, out_r],
    }
