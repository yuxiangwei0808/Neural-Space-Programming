def make_neuron(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": tau, "bias": bias})
    return idx


def add_syn(synapses, src, dst, w):
    synapses.append([src, dst, w])


def add_inp(inputs, port, dst, w):
    inputs.append([port, dst, w])


def build():
    neurons = []
    synapses = []
    inputs = []

    bias_i1 = make_neuron(neurons, "I", 0.1, 8.0)
    bias_i2 = make_neuron(neurons, "I", 0.1, 8.0)

    x_l = []
    x_r = []
    for j in range(36):
        nl = make_neuron(neurons, "E", 0.1, -4.0)
        nr = make_neuron(neurons, "E", 0.1, -4.0)
        x_l.append(nl)
        x_r.append(nr)
        add_inp(inputs, j, nl, 12.0)
        add_inp(inputs, 36 + j, nr, 12.0)

    odor_on_l = make_neuron(neurons, "E", 0.1, -2.0)
    odor_on_r = make_neuron(neurons, "E", 0.1, -2.0)
    for j in range(36):
        add_inp(inputs, j, odor_on_l, 4.0)
        add_inp(inputs, 36 + j, odor_on_r, 4.0)

    odor_ramp = make_neuron(neurons, "E", 0.5, -1.0)
    for j in range(36):
        add_inp(inputs, j, odor_ramp, 4.0)

    odor_long = make_neuron(neurons, "E", 0.1, -4.5)
    add_syn(synapses, odor_ramp, odor_long, 10.0)
    add_syn(synapses, odor_on_l, odor_long, 6.0)
    add_syn(synapses, bias_i1, odor_long, -6.0)
    add_inp(inputs, 72, odor_long, -12.0)
    add_inp(inputs, 73, odor_long, -12.0)

    recent_event = make_neuron(neurons, "I", 0.5, -1.0)
    reset_buf = make_neuron(neurons, "I", 0.1, 3.3)
    add_syn(synapses, recent_event, reset_buf, -10.0)
    for p in range(74):
        add_inp(inputs, p, recent_event, 4.0)
        add_inp(inputs, p, reset_buf, -10.0)

    buf = []
    for j in range(36):
        bj = make_neuron(neurons, "E", 0.1, -3.0)
        buf.append(bj)
        add_syn(synapses, bj, bj, 5.5)
        add_syn(synapses, x_l[j], bj, 2.25)
        add_syn(synapses, x_r[j], bj, 2.25)
        add_syn(synapses, reset_buf, bj, -12.0)

    occ = []
    occ_i = []
    v_pos = []
    v_neg = []
    rst_vpos = []
    rst_vneg = []
    sel = []
    next_free = []
    for s in range(4):
        occ.append(make_neuron(neurons, "E", 0.1, -2.8))
        occ_i.append(make_neuron(neurons, "I", 0.1, -1.5))
        v_pos.append(make_neuron(neurons, "E", 0.1, -2.8))
        v_neg.append(make_neuron(neurons, "E", 0.1, -2.8))
        rst_vpos.append(make_neuron(neurons, "I", 0.1, -4.0))
        rst_vneg.append(make_neuron(neurons, "I", 0.1, -4.0))
        sel.append(make_neuron(neurons, "E", 0.1, -3.0))
        nf_bias = -2.5 if s == 0 else -7.5
        next_free.append(make_neuron(neurons, "E", 0.1, nf_bias))

    any_match_i = make_neuron(neurons, "I", 0.1, -1.0)

    mem = []
    and_l = []
    and_r = []
    for s in range(4):
        ms = []
        al = []
        ar = []
        for j in range(36):
            mj = make_neuron(neurons, "E", 0.1, -4.8)
            ms.append(mj)
            add_syn(synapses, mj, mj, 9.0)
            add_syn(synapses, sel[s], mj, 2.0)
            add_syn(synapses, buf[j], mj, 2.0)
            add_inp(inputs, 72, mj, 2.0)
            add_inp(inputs, 73, mj, 2.0)

            lj = make_neuron(neurons, "E", 0.1, -5.5)
            al.append(lj)
            add_syn(synapses, mj, lj, 4.5)
            add_inp(inputs, j, lj, 4.0)

            rj = make_neuron(neurons, "E", 0.1, -5.5)
            ar.append(rj)
            add_syn(synapses, mj, rj, 4.5)
            add_inp(inputs, 36 + j, rj, 4.0)
        mem.append(ms)
        and_l.append(al)
        and_r.append(ar)

    t_cfg = [
        (-1.5, 0.0, 0.0),
        (-6.5, 0.0, 0.0),
        (-3.5, -8.0, 0.0),
        (-4.5, -12.0, 0.0),
        (-3.5, -12.0, -6.0),
        (-2.5, -12.0, -12.0),
    ]
    therm_l = []
    therm_r = []
    for s in range(4):
        tl_row = []
        tr_row = []
        for t in range(6):
            tb, tw1, tw2 = t_cfg[t]
            tl = make_neuron(neurons, "E", 0.1, tb)
            tr = make_neuron(neurons, "E", 0.1, tb)
            tl_row.append(tl)
            tr_row.append(tr)
            if tw1 < 0.0:
                add_syn(synapses, bias_i1, tl, tw1)
                add_syn(synapses, bias_i1, tr, tw1)
            if tw2 < 0.0:
                add_syn(synapses, bias_i2, tl, tw2)
                add_syn(synapses, bias_i2, tr, tw2)
            for j in range(36):
                add_syn(synapses, and_l[s][j], tl, 5.0)
                add_syn(synapses, and_r[s][j], tr, 5.0)
        therm_l.append(tl_row)
        therm_r.append(tr_row)

    for s in range(4):
        add_syn(synapses, therm_l[s][5], any_match_i, 4.0)

        add_syn(synapses, occ[s], occ[s], 5.0)
        add_syn(synapses, sel[s], occ[s], 2.0)
        add_inp(inputs, 72, occ[s], 2.0)
        add_inp(inputs, 73, occ[s], 2.0)

        add_syn(synapses, occ[s], occ_i[s], 4.0)

        add_syn(synapses, sel[s], rst_vpos[s], 3.0)
        add_inp(inputs, 73, rst_vpos[s], 3.0)

        add_syn(synapses, sel[s], rst_vneg[s], 3.0)
        add_inp(inputs, 72, rst_vneg[s], 3.0)

        add_syn(synapses, v_pos[s], v_pos[s], 5.0)
        add_syn(synapses, sel[s], v_pos[s], 2.0)
        add_syn(synapses, rst_vpos[s], v_pos[s], -12.0)
        add_inp(inputs, 72, v_pos[s], 2.0)

        add_syn(synapses, v_neg[s], v_neg[s], 5.0)
        add_syn(synapses, sel[s], v_neg[s], 2.0)
        add_syn(synapses, rst_vneg[s], v_neg[s], -12.0)
        add_inp(inputs, 73, v_neg[s], 2.0)

        add_syn(synapses, odor_long, next_free[s], 5.0)
        if s > 0:
            add_syn(synapses, occ[s - 1], next_free[s], 5.0)
        add_syn(synapses, occ_i[s], next_free[s], -12.0)
        add_syn(synapses, any_match_i, next_free[s], -12.0)
        add_inp(inputs, 72, next_free[s], -12.0)
        add_inp(inputs, 73, next_free[s], -12.0)

        add_syn(synapses, sel[s], sel[s], 5.5)
        add_syn(synapses, reset_buf, sel[s], -12.0)
        add_syn(synapses, next_free[s], sel[s], 5.5)
        add_syn(synapses, therm_l[s][5], sel[s], 5.5)

    g_l = []
    g_r = []
    for t in range(6):
        gl = make_neuron(neurons, "I", 0.1, -1.0)
        gr = make_neuron(neurons, "I", 0.1, -1.0)
        g_l.append(gl)
        g_r.append(gr)
        for s in range(4):
            add_syn(synapses, therm_l[s][t], gl, 6.0)
            add_syn(synapses, therm_r[s][t], gr, 6.0)

    w_l = []
    w_r = []
    for s in range(4):
        wl = make_neuron(neurons, "E", 0.1, -2.0)
        wr = make_neuron(neurons, "E", 0.1, -2.0)
        w_l.append(wl)
        w_r.append(wr)
        add_syn(synapses, odor_on_l, wl, 4.0)
        add_syn(synapses, odor_on_r, wr, 4.0)
        for t in range(6):
            add_syn(synapses, therm_l[s][t], wl, 4.0)
            add_syn(synapses, g_l[t], wl, -4.0)
            add_syn(synapses, therm_r[s][t], wr, 4.0)
            add_syn(synapses, g_r[t], wr, -4.0)

    too_far_l = make_neuron(neurons, "I", 0.1, 7.5)
    too_far_r = make_neuron(neurons, "I", 0.1, 7.5)
    for j in range(36):
        add_syn(synapses, x_l[j], too_far_l, 3.0)
        add_syn(synapses, x_r[j], too_far_r, 3.0)
    for t in range(6):
        add_syn(synapses, g_l[t], too_far_l, -6.0)
        add_syn(synapses, g_r[t], too_far_r, -6.0)
    add_inp(inputs, 74, too_far_l, -12.0)
    add_inp(inputs, 74, too_far_r, -12.0)

    pos_l = []
    pos_li = []
    neg_l = []
    neg_li = []
    pos_r = []
    pos_ri = []
    neg_r = []
    neg_ri = []
    for s in range(4):
        pl = make_neuron(neurons, "E", 0.1, -5.5)
        pli = make_neuron(neurons, "I", 0.1, -5.5)
        nl = make_neuron(neurons, "E", 0.1, -5.5)
        nli = make_neuron(neurons, "I", 0.1, -5.5)
        pr = make_neuron(neurons, "E", 0.1, -5.5)
        pri = make_neuron(neurons, "I", 0.1, -5.5)
        nr = make_neuron(neurons, "E", 0.1, -5.5)
        nri = make_neuron(neurons, "I", 0.1, -5.5)

        pos_l.append(pl)
        pos_li.append(pli)
        neg_l.append(nl)
        neg_li.append(nli)
        pos_r.append(pr)
        pos_ri.append(pri)
        neg_r.append(nr)
        neg_ri.append(nri)

        add_syn(synapses, w_l[s], pl, 4.0)
        add_syn(synapses, v_pos[s], pl, 4.0)
        add_syn(synapses, w_l[s], pli, 4.0)
        add_syn(synapses, v_pos[s], pli, 4.0)

        add_syn(synapses, w_l[s], nl, 4.0)
        add_syn(synapses, v_neg[s], nl, 4.0)
        add_syn(synapses, w_l[s], nli, 4.0)
        add_syn(synapses, v_neg[s], nli, 4.0)

        add_syn(synapses, w_r[s], pr, 4.0)
        add_syn(synapses, v_pos[s], pr, 4.0)
        add_syn(synapses, w_r[s], pri, 4.0)
        add_syn(synapses, v_pos[s], pri, 4.0)

        add_syn(synapses, w_r[s], nr, 4.0)
        add_syn(synapses, v_neg[s], nr, 4.0)
        add_syn(synapses, w_r[s], nri, 4.0)
        add_syn(synapses, v_neg[s], nri, 4.0)

    pure_pos_l = make_neuron(neurons, "E", 0.1, -1.0)
    pure_neg_l = make_neuron(neurons, "E", 0.1, -1.0)
    pure_pos_r = make_neuron(neurons, "E", 0.1, -1.0)
    pure_neg_r = make_neuron(neurons, "E", 0.1, -1.0)
    for s in range(4):
        add_syn(synapses, pos_l[s], pure_pos_l, 4.0)
        add_syn(synapses, neg_li[s], pure_pos_l, -10.0)
        add_syn(synapses, neg_l[s], pure_neg_l, 4.0)
        add_syn(synapses, pos_li[s], pure_neg_l, -10.0)
        add_syn(synapses, pos_r[s], pure_pos_r, 4.0)
        add_syn(synapses, neg_ri[s], pure_pos_r, -10.0)
        add_syn(synapses, neg_r[s], pure_neg_r, 4.0)
        add_syn(synapses, pos_ri[s], pure_neg_r, -10.0)

    out_l = make_neuron(neurons, "E", 0.1, -1.0)
    out_r = make_neuron(neurons, "E", 0.1, -1.0)
    add_syn(synapses, pure_pos_l, out_l, 4.0)
    add_syn(synapses, pure_neg_r, out_l, 4.0)
    add_syn(synapses, too_far_l, out_l, -12.0)
    add_syn(synapses, too_far_r, out_l, -12.0)

    add_syn(synapses, pure_pos_r, out_r, 4.0)
    add_syn(synapses, pure_neg_l, out_r, 4.0)
    add_syn(synapses, too_far_l, out_r, -12.0)
    add_syn(synapses, too_far_r, out_r, -12.0)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [out_l, out_r],
    }
