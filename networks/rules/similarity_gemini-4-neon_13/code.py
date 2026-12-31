def add_neuron(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": tau, "bias": bias})
    return idx


def add_syn(synapses, src, dst, w):
    synapses.append([src, dst, w])


def add_in(inputs, port, dst, w):
    inputs.append([port, dst, w])


def build():
    neurons = []
    synapses = []
    inputs = []
    n_rec = 36
    n_slots = 4

    x_l = []
    x_r = []
    both = []
    for i in range(n_rec):
        nl = add_neuron(neurons, "E", 0.1, -3.0)
        add_in(inputs, i, nl, 8.0)
        x_l.append(nl)

        nr = add_neuron(neurons, "E", 0.1, -3.0)
        add_in(inputs, 36 + i, nr, 8.0)
        x_r.append(nr)

        nb = add_neuron(neurons, "E", 0.1, -6.8)
        add_in(inputs, i, nb, 5.0)
        add_in(inputs, 36 + i, nb, 5.0)
        both.append(nb)

    sum_l1 = add_neuron(neurons, "I", 0.1, 0.0)
    sum_l2 = add_neuron(neurons, "I", 0.1, 0.0)
    sum_r1 = add_neuron(neurons, "I", 0.1, 0.0)
    sum_r2 = add_neuron(neurons, "I", 0.1, 0.0)
    w_sum = 1.0 / 12.0
    for i in range(n_rec):
        add_syn(synapses, x_l[i], sum_l1, w_sum)
        add_syn(synapses, x_l[i], sum_l2, w_sum)
        add_syn(synapses, x_r[i], sum_r1, w_sum)
        add_syn(synapses, x_r[i], sum_r2, w_sum)

    blank_l_i = add_neuron(neurons, "I", 0.1, 1.0)
    add_syn(synapses, sum_l1, blank_l_i, -12.0)
    add_syn(synapses, sum_l2, blank_l_i, -12.0)
    blank_r_i = add_neuron(neurons, "I", 0.1, 1.0)
    add_syn(synapses, sum_r1, blank_r_i, -12.0)
    add_syn(synapses, sum_r2, blank_r_i, -12.0)

    cond_e = add_neuron(neurons, "E", 0.1, -4.5)
    cond_i = add_neuron(neurons, "I", 0.1, -4.5)
    for i in range(n_rec):
        add_syn(synapses, both[i], cond_e, 3.0)
        add_syn(synapses, both[i], cond_i, 3.0)
    add_syn(synapses, sum_l1, cond_e, -12.0)
    add_syn(synapses, sum_r1, cond_e, -12.0)
    add_syn(synapses, sum_l1, cond_i, -12.0)
    add_syn(synapses, sum_r1, cond_i, -12.0)

    timer_blank = add_neuron(neurons, "E", 0.38, 2.0)
    add_syn(synapses, cond_i, timer_blank, -12.0)
    add_in(inputs, 72, timer_blank, -12.0)
    add_in(inputs, 73, timer_blank, -12.0)

    clear_buf = add_neuron(neurons, "I", 0.1, -7.6)
    add_syn(synapses, timer_blank, clear_buf, 10.0)
    add_syn(synapses, cond_i, clear_buf, -12.0)
    add_in(inputs, 72, clear_buf, -12.0)
    add_in(inputs, 73, clear_buf, -12.0)

    buf = []
    for i in range(n_rec):
        nbuf = add_neuron(neurons, "E", 0.1, -3.0)
        add_syn(synapses, nbuf, nbuf, 6.0)
        add_syn(synapses, both[i], nbuf, 2.5)
        add_syn(synapses, cond_e, nbuf, 2.5)
        add_syn(synapses, clear_buf, nbuf, -6.0)
        buf.append(nbuf)

    buf_ready = add_neuron(neurons, "E", 0.18, -5.2)
    for i in range(n_rec):
        add_syn(synapses, buf[i], buf_ready, 1.0)
    add_syn(synapses, clear_buf, buf_ready, -10.0)

    pat = []
    occ_e = []
    occ_i = []
    unocc_i = []
    vpos = []
    clr_pos = []
    sel = []
    sel_i = []

    for j in range(n_slots):
        row = []
        for i in range(n_rec):
            row.append(add_neuron(neurons, "E", 0.1, -6.0))
        pat.append(row)
        occ_e.append(add_neuron(neurons, "E", 0.1, -3.0))
        occ_i.append(add_neuron(neurons, "I", 0.1, -1.0))
        unocc_i.append(add_neuron(neurons, "I", 0.1, 2.0))
        vpos.append(add_neuron(neurons, "E", 0.1, -3.0))
        clr_pos.append(add_neuron(neurons, "I", 0.1, -6.0))
        sel.append(add_neuron(neurons, "E", 0.1, -3.0))
        sel_i.append(add_neuron(neurons, "I", 0.1, -1.0))

    for j in range(n_slots):
        for i in range(n_rec):
            pji = pat[j][i]
            add_syn(synapses, pji, pji, 10.0)
            add_syn(synapses, sel[j], pji, 2.5)
            add_syn(synapses, buf[i], pji, 2.5)
            add_in(inputs, 72, pji, 2.5)
            add_in(inputs, 73, pji, 2.5)

        add_syn(synapses, occ_e[j], occ_e[j], 6.0)
        add_syn(synapses, sel[j], occ_e[j], 2.2)
        add_in(inputs, 72, occ_e[j], 2.2)
        add_in(inputs, 73, occ_e[j], 2.2)

        add_syn(synapses, occ_e[j], occ_i[j], 3.0)
        add_syn(synapses, occ_i[j], unocc_i[j], -4.0)

        add_syn(synapses, sel[j], clr_pos[j], 4.0)
        add_in(inputs, 73, clr_pos[j], 4.0)

        add_syn(synapses, vpos[j], vpos[j], 6.0)
        add_syn(synapses, sel[j], vpos[j], 2.2)
        add_syn(synapses, clr_pos[j], vpos[j], -12.0)
        add_in(inputs, 72, vpos[j], 2.2)

    and_l = []
    and_r = []
    for j in range(n_slots):
        row_l = []
        row_r = []
        for i in range(n_rec):
            al = add_neuron(neurons, "E", 0.1, -7.5)
            add_syn(synapses, x_l[i], al, 6.0)
            add_syn(synapses, pat[j][i], al, 6.0)
            row_l.append(al)

            ar = add_neuron(neurons, "E", 0.1, -7.5)
            add_syn(synapses, x_r[i], ar, 6.0)
            add_syn(synapses, pat[j][i], ar, 6.0)
            row_r.append(ar)
        and_l.append(row_l)
        and_r.append(row_r)

    match_e = []
    match_i = []
    for j in range(n_slots):
        me = add_neuron(neurons, "E", 0.1, -7.8)
        mi = add_neuron(neurons, "I", 0.1, -7.8)
        for i in range(n_rec):
            add_syn(synapses, and_l[j][i], me, 1.2)
            add_syn(synapses, and_l[j][i], mi, 1.2)
        add_syn(synapses, occ_e[j], me, 2.5)
        add_syn(synapses, occ_e[j], mi, 2.5)
        match_e.append(me)
        match_i.append(mi)

    alloc_w = [2.0, 2.0, 2.0, 1.8]
    alloc_b = [-2.8, -4.8, -6.8, -7.6]
    alloc_ok = []
    match_ok = []
    for j in range(n_slots):
        ao = add_neuron(neurons, "E", 0.1, alloc_b[j])
        add_syn(synapses, buf_ready, ao, alloc_w[j])
        add_syn(synapses, cond_e, ao, alloc_w[j])
        for p in range(j):
            add_syn(synapses, occ_e[p], ao, alloc_w[j])
        add_syn(synapses, occ_i[j], ao, -10.0)
        for k in range(n_slots):
            add_syn(synapses, match_i[k], ao, -10.0)
        alloc_ok.append(ao)

        mo = add_neuron(neurons, "E", 0.1, -5.2)
        add_syn(synapses, match_e[j], mo, 2.2)
        add_syn(synapses, cond_e, mo, 2.2)
        add_syn(synapses, buf_ready, mo, 2.2)
        match_ok.append(mo)

    for j in range(n_slots):
        add_syn(synapses, sel[j], sel[j], 6.0)
        add_syn(synapses, alloc_ok[j], sel[j], 4.5)
        add_syn(synapses, match_ok[j], sel[j], 4.5)
        add_syn(synapses, clear_buf, sel[j], -12.0)
        for k in range(n_slots):
            if k != j:
                add_syn(synapses, sel_i[k], sel[j], -12.0)
        add_syn(synapses, sel[j], sel_i[j], 3.0)

    valid_list = []
    win_a_list = []
    win_b_list = []
    for s in range(2):
        if s == 0:
            and_s = and_l
            s_i1 = sum_l1
            s_i2 = sum_l2
            b_i = blank_l_i
        else:
            and_s = and_r
            s_i1 = sum_r1
            s_i2 = sum_r2
            b_i = blank_r_i

        le2 = []
        le4 = []
        le6 = []
        for j in range(n_slots):
            n2 = add_neuron(neurons, "E", 0.1, -6.8)
            n4 = add_neuron(neurons, "E", 0.1, -2.8)
            n6 = add_neuron(neurons, "E", 0.1, 2.0)
            for le_n in [n2, n4, n6]:
                for i in range(n_rec):
                    add_syn(synapses, and_s[j][i], le_n, 4.0)
                add_syn(synapses, s_i1, le_n, -12.0)
                add_syn(synapses, s_i2, le_n, -12.0)
                add_syn(synapses, unocc_i[j], le_n, -12.0)
            add_syn(synapses, b_i, n6, -12.0)
            le2.append(n2)
            le4.append(n4)
            le6.append(n6)

        c2_ge2 = add_neuron(neurons, "I", 0.1, -4.5)
        c6_ge2 = add_neuron(neurons, "I", 0.1, -4.5)
        c2_ge1 = add_neuron(neurons, "I", 0.1, -1.5)
        for j in range(n_slots):
            add_syn(synapses, le2[j], c2_ge2, 3.0)
            add_syn(synapses, le6[j], c6_ge2, 3.0)
            add_syn(synapses, le2[j], c2_ge1, 3.0)

        pos2 = []
        pos4 = []
        for j in range(n_slots):
            p2 = add_neuron(neurons, "E", 0.1, -3.5)
            add_syn(synapses, le2[j], p2, 2.5)
            add_syn(synapses, vpos[j], p2, 2.5)
            pos2.append(p2)

            p4 = add_neuron(neurons, "E", 0.1, -3.5)
            add_syn(synapses, le4[j], p4, 2.5)
            add_syn(synapses, vpos[j], p4, 2.5)
            pos4.append(p4)

        cond_a = add_neuron(neurons, "E", 0.1, -1.2)
        for j in range(n_slots):
            add_syn(synapses, le2[j], cond_a, 2.5)
        add_syn(synapses, c2_ge2, cond_a, -12.0)

        cond_b = add_neuron(neurons, "E", 0.1, -3.5)
        add_in(inputs, 74, cond_b, 2.5)
        for j in range(n_slots):
            add_syn(synapses, le4[j], cond_b, 2.5)
        add_syn(synapses, c6_ge2, cond_b, -12.0)
        add_syn(synapses, c2_ge1, cond_b, -12.0)

        any_p2 = add_neuron(neurons, "E", 0.1, -1.5)
        any_p4 = add_neuron(neurons, "E", 0.1, -1.5)
        for j in range(n_slots):
            add_syn(synapses, pos2[j], any_p2, 3.0)
            add_syn(synapses, pos4[j], any_p4, 3.0)

        val_s = add_neuron(neurons, "E", 0.1, -1.5)
        add_syn(synapses, cond_a, val_s, 3.0)
        add_syn(synapses, cond_b, val_s, 3.0)

        win_a = add_neuron(neurons, "E", 0.1, -3.5)
        add_syn(synapses, cond_a, win_a, 2.5)
        add_syn(synapses, any_p2, win_a, 2.5)

        win_b = add_neuron(neurons, "E", 0.1, -3.5)
        add_syn(synapses, cond_b, win_b, 2.5)
        add_syn(synapses, any_p4, win_b, 2.5)

        valid_list.append(val_s)
        win_a_list.append(win_a)
        win_b_list.append(win_b)

    out_l = add_neuron(neurons, "E", 0.1, -6.0)
    add_syn(synapses, valid_list[0], out_l, 2.5)
    add_syn(synapses, valid_list[1], out_l, 2.5)
    add_syn(synapses, win_a_list[0], out_l, 2.5)
    add_syn(synapses, win_b_list[0], out_l, 2.5)

    out_r = add_neuron(neurons, "E", 0.1, -6.0)
    add_syn(synapses, valid_list[0], out_r, 2.5)
    add_syn(synapses, valid_list[1], out_r, 2.5)
    add_syn(synapses, win_a_list[1], out_r, 2.5)
    add_syn(synapses, win_b_list[1], out_r, 2.5)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [out_l, out_r],
    }