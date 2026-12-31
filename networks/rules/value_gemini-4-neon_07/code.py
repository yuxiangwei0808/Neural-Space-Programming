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

    left_rec = []
    right_rec = []
    for i in range(n_rec):
        nl = add_neuron(neurons, "E", 0.1, -2.0)
        add_inp(inputs, i, nl, 6.0)
        left_rec.append(nl)
        nr = add_neuron(neurons, "E", 0.1, -2.0)
        add_inp(inputs, 36 + i, nr, 6.0)
        right_rec.append(nr)

    cnt_l = []
    cnt_r = []
    for j in range(4):
        cl = add_neuron(neurons, "I", 0.1, 0.0)
        cr = add_neuron(neurons, "I", 0.1, 0.0)
        for i in range(n_rec):
            add_syn(synapses, left_rec[i], cl, 0.0625)
            add_syn(synapses, right_rec[i], cr, 0.0625)
        cnt_l.append(cl)
        cnt_r.append(cr)

    recent_i = add_neuron(neurons, "I", 0.5, 0.0)
    for i in range(n_rec):
        add_inp(inputs, i, recent_i, 3.0)
    add_inp(inputs, 72, recent_i, 3.0)
    add_inp(inputs, 73, recent_i, 3.0)

    clear_b_i = add_neuron(neurons, "I", 0.1, 4.2)
    add_syn(synapses, recent_i, clear_b_i, -12.0)

    outcome_i = add_neuron(neurons, "I", 0.1, -1.0)
    add_inp(inputs, 72, outcome_i, 6.0)
    add_inp(inputs, 73, outcome_i, 6.0)

    buf = []
    for i in range(n_rec):
        bi = add_neuron(neurons, "E", 0.1, -3.0)
        add_syn(synapses, bi, bi, 6.0)
        add_syn(synapses, left_rec[i], bi, 6.0)
        add_syn(synapses, clear_b_i, bi, -12.0)
        buf.append(bi)

    mem = []
    for s in range(n_slots):
        row = []
        for i in range(n_rec):
            mi = add_neuron(neurons, "E", 0.1, -5.0)
            add_syn(synapses, mi, mi, 8.0)
            add_syn(synapses, buf[i], mi, 4.0)
            row.append(mi)
        mem.append(row)

    occ_pre = []
    occ = []
    occ_i = []
    match = []
    first_empty = []
    sel = []
    write_new = []
    vpos = []
    vneg = []
    reset_pos_i = []
    reset_neg_i = []

    for s in range(n_slots):
        occ_pre.append(add_neuron(neurons, "E", 0.1, -3.0))
        occ.append(add_neuron(neurons, "E", 0.1, -2.5))
        occ_i.append(add_neuron(neurons, "I", 0.1, -2.0))
        match.append(add_neuron(neurons, "E", 0.1, -3.0))
        if s == 0:
            first_empty.append(add_neuron(neurons, "E", 0.1, 2.0))
        else:
            first_empty.append(add_neuron(neurons, "E", 0.1, -2.0))
        sel.append(add_neuron(neurons, "E", 0.1, -1.5))
        write_new.append(add_neuron(neurons, "E", 0.1, -6.0))
        vpos.append(add_neuron(neurons, "E", 0.1, -4.5))
        vneg.append(add_neuron(neurons, "E", 0.1, -4.5))
        reset_pos_i.append(add_neuron(neurons, "I", 0.1, -6.0))
        reset_neg_i.append(add_neuron(neurons, "I", 0.1, -6.0))

    any_match_i = add_neuron(neurons, "I", 0.1, -1.5)

    for s in range(n_slots):
        add_syn(synapses, occ_pre[s], occ_pre[s], 8.0)
        add_syn(synapses, write_new[s], occ_pre[s], 6.0)

        add_syn(synapses, occ[s], occ[s], 8.0)
        add_syn(synapses, occ_pre[s], occ[s], 4.0)
        add_syn(synapses, outcome_i, occ[s], -5.0)

        add_syn(synapses, occ[s], occ_i[s], 5.0)

        add_syn(synapses, match[s], match[s], 6.0)
        add_syn(synapses, clear_b_i, match[s], -12.0)
        add_syn(synapses, match[s], any_match_i, 4.0)

        if s > 0:
            add_syn(synapses, occ[s - 1], first_empty[s], 4.0)
        add_syn(synapses, occ_i[s], first_empty[s], -6.0)
        add_syn(synapses, any_match_i, first_empty[s], -6.0)

        add_syn(synapses, match[s], sel[s], 3.5)
        add_syn(synapses, first_empty[s], sel[s], 3.5)

        add_syn(synapses, first_empty[s], write_new[s], 4.0)
        add_inp(inputs, 72, write_new[s], 5.0)
        add_inp(inputs, 73, write_new[s], 5.0)
        for i in range(n_rec):
            add_syn(synapses, write_new[s], mem[s][i], 4.0)

        add_syn(synapses, sel[s], reset_pos_i[s], 4.0)
        add_inp(inputs, 73, reset_pos_i[s], 5.0)
        add_syn(synapses, sel[s], reset_neg_i[s], 4.0)
        add_inp(inputs, 72, reset_neg_i[s], 5.0)

        add_syn(synapses, vpos[s], vpos[s], 6.0)
        add_syn(synapses, sel[s], vpos[s], 3.5)
        add_inp(inputs, 72, vpos[s], 3.5)
        add_syn(synapses, reset_pos_i[s], vpos[s], -12.0)

        add_syn(synapses, vneg[s], vneg[s], 6.0)
        add_syn(synapses, sel[s], vneg[s], 3.5)
        add_inp(inputs, 73, vneg[s], 3.5)
        add_syn(synapses, reset_neg_i[s], vneg[s], -12.0)

    d_biases = [-6.5, -2.5, 1.5, 5.5]
    side_pos = []
    side_neg = []

    for side in range(2):
        if side == 0:
            rec = left_rec
            cnt = cnt_l
        else:
            rec = right_rec
            cnt = cnt_r

        ov = []
        for s in range(n_slots):
            row = []
            for i in range(n_rec):
                ai = add_neuron(neurons, "E", 0.1, -1.0)
                add_syn(synapses, rec[i], ai, 1.0)
                add_syn(synapses, mem[s][i], ai, 1.0)
                row.append(ai)
            ov.append(row)

        dist_n = []
        for s in range(n_slots):
            drow = []
            for k in range(4):
                dn = add_neuron(neurons, "E", 0.1, d_biases[k])
                for i in range(n_rec):
                    add_syn(synapses, ov[s][i], dn, 4.0)
                for j in range(4):
                    add_syn(synapses, cnt[j], dn, -8.0)
                drow.append(dn)
            dist_n.append(drow)
            if side == 0:
                add_syn(synapses, drow[0], match[s], 6.0)

        pe = []
        ne = []
        pi = []
        ni = []
        for s in range(n_slots):
            pe_row = []
            ne_row = []
            for k in range(4):
                p_e = add_neuron(neurons, "E", 0.1, -6.0)
                add_syn(synapses, dist_n[s][k], p_e, 4.0)
                add_syn(synapses, vpos[s], p_e, 4.0)
                pe_row.append(p_e)

                n_e = add_neuron(neurons, "E", 0.1, -6.0)
                add_syn(synapses, dist_n[s][k], n_e, 4.0)
                add_syn(synapses, vneg[s], n_e, 4.0)
                ne_row.append(n_e)
            pe.append(pe_row)
            ne.append(ne_row)

            pi_row = []
            ni_row = []
            for k in (0, 2, 3):
                p_i = add_neuron(neurons, "I", 0.1, -6.0)
                add_syn(synapses, dist_n[s][k], p_i, 4.0)
                add_syn(synapses, vpos[s], p_i, 4.0)
                pi_row.append(p_i)

                n_i = add_neuron(neurons, "I", 0.1, -6.0)
                add_syn(synapses, dist_n[s][k], n_i, 4.0)
                add_syn(synapses, vneg[s], n_i, 4.0)
                ni_row.append(n_i)
            pi.append(pi_row)
            ni.append(ni_row)

        close_pos = add_neuron(neurons, "E", 0.1, -1.5)
        close_neg = add_neuron(neurons, "E", 0.1, -1.5)
        agree_pos_6 = add_neuron(neurons, "E", 0.1, -7.8)
        agree_pos_8 = add_neuron(neurons, "E", 0.1, -7.8)
        agree_neg_6 = add_neuron(neurons, "E", 0.1, -7.8)
        agree_neg_8 = add_neuron(neurons, "E", 0.1, -7.8)

        add_inp(inputs, 74, agree_pos_6, 3.65)
        add_inp(inputs, 74, agree_pos_8, 3.65)
        add_inp(inputs, 74, agree_neg_6, 3.65)
        add_inp(inputs, 74, agree_neg_8, 3.65)

        for s in range(n_slots):
            add_syn(synapses, pe[s][0], close_pos, 3.0)
            add_syn(synapses, ni[s][0], close_pos, -10.0)

            add_syn(synapses, ne[s][0], close_neg, 3.0)
            add_syn(synapses, pi[s][0], close_neg, -10.0)

            add_syn(synapses, pe[s][1], agree_pos_6, 1.8)
            add_syn(synapses, pe[s][2], agree_pos_6, 1.8)
            add_syn(synapses, ni[s][1], agree_pos_6, -12.0)

            add_syn(synapses, pe[s][1], agree_pos_8, 1.8)
            add_syn(synapses, pe[s][3], agree_pos_8, 1.8)
            add_syn(synapses, ni[s][2], agree_pos_8, -12.0)

            add_syn(synapses, ne[s][1], agree_neg_6, 1.8)
            add_syn(synapses, ne[s][2], agree_neg_6, 1.8)
            add_syn(synapses, pi[s][1], agree_neg_6, -12.0)

            add_syn(synapses, ne[s][1], agree_neg_8, 1.8)
            add_syn(synapses, ne[s][3], agree_neg_8, 1.8)
            add_syn(synapses, pi[s][2], agree_neg_8, -12.0)

        sp = add_neuron(neurons, "E", 0.1, -1.5)
        add_syn(synapses, close_pos, sp, 3.0)
        add_syn(synapses, agree_pos_6, sp, 3.0)
        add_syn(synapses, agree_pos_8, sp, 3.0)

        sn = add_neuron(neurons, "E", 0.1, -1.5)
        add_syn(synapses, close_neg, sn, 3.0)
        add_syn(synapses, agree_neg_6, sn, 3.0)
        add_syn(synapses, agree_neg_8, sn, 3.0)

        side_pos.append(sp)
        side_neg.append(sn)

    out_l = add_neuron(neurons, "E", 0.1, -5.0)
    add_syn(synapses, side_pos[0], out_l, 3.5)
    add_syn(synapses, side_neg[1], out_l, 3.5)

    out_r = add_neuron(neurons, "E", 0.1, -5.0)
    add_syn(synapses, side_pos[1], out_r, 3.5)
    add_syn(synapses, side_neg[0], out_r, 3.5)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [out_l, out_r],
    }