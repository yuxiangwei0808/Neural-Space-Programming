def add_neuron(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": float(tau), "bias": float(bias)})
    return idx


def add_syn(synapses, src, dst, weight):
    synapses.append([src, dst, float(weight)])


def add_in(inputs, port, dst, weight):
    inputs.append([port, dst, float(weight)])


def build_side(neurons, synapses, inputs, s_bin, mem, not_occ_i, v_pos, v_neg, const_i, port_ctx):
    tau_fast = 0.1
    num_rec = 36
    num_slots = 4
    inv_scale = 1.0 / 14.0

    sum_i = []
    for k in range(4):
        si = add_neuron(neurons, "I", tau_fast, 0.0)
        for i in range(num_rec):
            add_syn(synapses, s_bin[i], si, inv_scale)
        sum_i.append(si)

    cs = []
    for m in range(num_slots):
        row = []
        for i in range(num_rec):
            cn = add_neuron(neurons, "E", tau_fast, -4.5)
            add_syn(synapses, mem[m][i], cn, 3.0)
            add_syn(synapses, s_bin[i], cn, 3.0)
            row.append(cn)
        cs.append(row)

    a2 = []
    a4 = []
    a6 = []
    a8 = []
    for m in range(num_slots):
        n2 = add_neuron(neurons, "E", tau_fast, -5.5)
        add_syn(synapses, const_i, n2, -5.0)
        n4 = add_neuron(neurons, "E", tau_fast, -4.5)
        n6 = add_neuron(neurons, "E", tau_fast, 1.5)
        n8 = add_neuron(neurons, "E", tau_fast, 7.5)
        dists = [n2, n4, n6, n8]
        for dst in dists:
            for i in range(num_rec):
                add_syn(synapses, cs[m][i], dst, 6.0)
            for k in range(4):
                add_syn(synapses, sum_i[k], dst, -10.5)
            add_syn(synapses, not_occ_i[m], dst, -12.0)
        a2.append(n2)
        a4.append(n4)
        a6.append(n6)
        a8.append(n8)

    a2_pos = []
    a2_neg = []
    a6_pos = []
    a6_neg = []
    a8_pos = []
    a8_neg = []
    for m in range(num_slots):
        p2 = add_neuron(neurons, "E", tau_fast, -4.5)
        add_syn(synapses, a2[m], p2, 3.0)
        add_syn(synapses, v_pos[m], p2, 3.0)
        a2_pos.append(p2)

        g2 = add_neuron(neurons, "E", tau_fast, -4.5)
        add_syn(synapses, a2[m], g2, 3.0)
        add_syn(synapses, v_neg[m], g2, 3.0)
        a2_neg.append(g2)

        p6 = add_neuron(neurons, "E", tau_fast, -4.5)
        add_syn(synapses, a6[m], p6, 3.0)
        add_syn(synapses, v_pos[m], p6, 3.0)
        a6_pos.append(p6)

        g6 = add_neuron(neurons, "E", tau_fast, -4.5)
        add_syn(synapses, a6[m], g6, 3.0)
        add_syn(synapses, v_neg[m], g6, 3.0)
        a6_neg.append(g6)

        p8 = add_neuron(neurons, "E", tau_fast, -4.5)
        add_syn(synapses, a8[m], p8, 3.0)
        add_syn(synapses, v_pos[m], p8, 3.0)
        a8_pos.append(p8)

        g8 = add_neuron(neurons, "E", tau_fast, -4.5)
        add_syn(synapses, a8[m], g8, 3.0)
        add_syn(synapses, v_neg[m], g8, 3.0)
        a8_neg.append(g8)

    any_close_i = add_neuron(neurons, "I", tau_fast, -1.5)
    any4_e = add_neuron(neurons, "E", tau_fast, -1.5)
    cnt6_e = add_neuron(neurons, "E", tau_fast, -4.5)
    cnt6_i = add_neuron(neurons, "I", tau_fast, -4.5)
    cnt8_e = add_neuron(neurons, "E", tau_fast, -4.5)

    app2_e = add_neuron(neurons, "E", tau_fast, -1.5)
    app2_i = add_neuron(neurons, "I", tau_fast, -1.5)
    av2_e = add_neuron(neurons, "E", tau_fast, -1.5)
    av2_i = add_neuron(neurons, "I", tau_fast, -1.5)

    app6_e = add_neuron(neurons, "E", tau_fast, -1.5)
    app6_i = add_neuron(neurons, "I", tau_fast, -1.5)
    av6_e = add_neuron(neurons, "E", tau_fast, -1.5)
    av6_i = add_neuron(neurons, "I", tau_fast, -1.5)

    app8_e = add_neuron(neurons, "E", tau_fast, -1.5)
    app8_i = add_neuron(neurons, "I", tau_fast, -1.5)
    av8_e = add_neuron(neurons, "E", tau_fast, -1.5)
    av8_i = add_neuron(neurons, "I", tau_fast, -1.5)

    for m in range(num_slots):
        add_syn(synapses, a2[m], any_close_i, 3.0)
        add_syn(synapses, a4[m], any4_e, 3.0)
        add_syn(synapses, a6[m], cnt6_e, 3.0)
        add_syn(synapses, a6[m], cnt6_i, 3.0)
        add_syn(synapses, a8[m], cnt8_e, 3.0)

        add_syn(synapses, a2_pos[m], app2_e, 3.0)
        add_syn(synapses, a2_pos[m], app2_i, 3.0)
        add_syn(synapses, a2_neg[m], av2_e, 3.0)
        add_syn(synapses, a2_neg[m], av2_i, 3.0)

        add_syn(synapses, a6_pos[m], app6_e, 3.0)
        add_syn(synapses, a6_pos[m], app6_i, 3.0)
        add_syn(synapses, a6_neg[m], av6_e, 3.0)
        add_syn(synapses, a6_neg[m], av6_i, 3.0)

        add_syn(synapses, a8_pos[m], app8_e, 3.0)
        add_syn(synapses, a8_pos[m], app8_i, 3.0)
        add_syn(synapses, a8_neg[m], av8_e, 3.0)
        add_syn(synapses, a8_neg[m], av8_i, 3.0)

    close_app = add_neuron(neurons, "E", tau_fast, -1.5)
    add_syn(synapses, app2_e, close_app, 3.0)
    add_syn(synapses, av2_i, close_app, -5.0)

    close_av = add_neuron(neurons, "E", tau_fast, -1.5)
    add_syn(synapses, av2_e, close_av, 3.0)
    add_syn(synapses, app2_i, close_av, -5.0)

    far6_app = add_neuron(neurons, "E", tau_fast, -6.5)
    add_in(inputs, port_ctx, far6_app, 3.0)
    add_syn(synapses, any4_e, far6_app, 3.0)
    add_syn(synapses, cnt6_e, far6_app, 3.0)
    add_syn(synapses, app6_e, far6_app, 3.0)
    add_syn(synapses, any_close_i, far6_app, -5.0)
    add_syn(synapses, av6_i, far6_app, -5.0)
    add_syn(synapses, const_i, far6_app, -4.0)

    far6_av = add_neuron(neurons, "E", tau_fast, -6.5)
    add_in(inputs, port_ctx, far6_av, 3.0)
    add_syn(synapses, any4_e, far6_av, 3.0)
    add_syn(synapses, cnt6_e, far6_av, 3.0)
    add_syn(synapses, av6_e, far6_av, 3.0)
    add_syn(synapses, any_close_i, far6_av, -5.0)
    add_syn(synapses, app6_i, far6_av, -5.0)
    add_syn(synapses, const_i, far6_av, -4.0)

    far8_app = add_neuron(neurons, "E", tau_fast, -6.5)
    add_in(inputs, port_ctx, far8_app, 3.0)
    add_syn(synapses, any4_e, far8_app, 3.0)
    add_syn(synapses, cnt8_e, far8_app, 3.0)
    add_syn(synapses, app8_e, far8_app, 3.0)
    add_syn(synapses, any_close_i, far8_app, -5.0)
    add_syn(synapses, cnt6_i, far8_app, -5.0)
    add_syn(synapses, av8_i, far8_app, -5.0)
    add_syn(synapses, const_i, far8_app, -4.0)

    far8_av = add_neuron(neurons, "E", tau_fast, -6.5)
    add_in(inputs, port_ctx, far8_av, 3.0)
    add_syn(synapses, any4_e, far8_av, 3.0)
    add_syn(synapses, cnt8_e, far8_av, 3.0)
    add_syn(synapses, av8_e, far8_av, 3.0)
    add_syn(synapses, any_close_i, far8_av, -5.0)
    add_syn(synapses, cnt6_i, far8_av, -5.0)
    add_syn(synapses, app8_i, far8_av, -5.0)
    add_syn(synapses, const_i, far8_av, -4.0)

    return [close_app, far6_app, far8_app, close_av, far6_av, far8_av]


def build():
    neurons = []
    synapses = []
    inputs = []

    tau_fast = 0.1
    num_rec = 36
    num_slots = 4
    port_pos = 72
    port_neg = 73
    port_ctx = 74

    const_i = add_neuron(neurons, "I", tau_fast, 2.0)

    odor_on_i = add_neuron(neurons, "I", tau_fast, -2.0)
    for i in range(num_rec):
        add_in(inputs, i, odor_on_i, 2.5)

    l_bin = []
    r_bin = []
    for i in range(num_rec):
        ln = add_neuron(neurons, "E", tau_fast, -3.0)
        add_in(inputs, i, ln, 8.0)
        l_bin.append(ln)

        rn = add_neuron(neurons, "E", tau_fast, -3.0)
        add_in(inputs, num_rec + i, rn, 8.0)
        r_bin.append(rn)

    buf = []
    for i in range(num_rec):
        bn = add_neuron(neurons, "E", tau_fast, -2.5)
        add_syn(synapses, bn, bn, 6.0)
        add_syn(synapses, l_bin[i], bn, 12.0)
        add_syn(synapses, odor_on_i, bn, -5.0)
        buf.append(bn)

    mem = []
    for m in range(num_slots):
        row = []
        for i in range(num_rec):
            mn = add_neuron(neurons, "E", tau_fast, -7.5)
            add_syn(synapses, mn, mn, 12.0)
            add_syn(synapses, buf[i], mn, 3.0)
            add_in(inputs, port_pos, mn, 3.0)
            add_in(inputs, port_neg, mn, 3.0)
            row.append(mn)
        mem.append(row)

    cb = []
    for m in range(num_slots):
        row = []
        for i in range(num_rec):
            cn = add_neuron(neurons, "E", tau_fast, -4.5)
            add_syn(synapses, mem[m][i], cn, 3.0)
            add_syn(synapses, buf[i], cn, 3.0)
            row.append(cn)
        cb.append(row)

    occ = []
    occ_i = []
    not_occ_i = []
    for m in range(num_slots):
        on = add_neuron(neurons, "E", tau_fast, -4.0)
        add_syn(synapses, on, on, 8.0)
        for i in range(num_rec):
            add_syn(synapses, mem[m][i], on, 1.0)
        add_in(inputs, port_pos, on, -3.5)
        add_in(inputs, port_neg, on, -3.5)
        occ.append(on)

        oi = add_neuron(neurons, "I", tau_fast, -1.5)
        add_syn(synapses, on, oi, 4.0)
        occ_i.append(oi)

        noi = add_neuron(neurons, "I", tau_fast, 2.5)
        add_syn(synapses, oi, noi, -5.0)
        not_occ_i.append(noi)

    match = []
    for m in range(num_slots):
        mn = add_neuron(neurons, "E", tau_fast, -7.0)
        for i in range(num_rec):
            add_syn(synapses, cb[m][i], mn, 1.5)
        add_syn(synapses, occ[m], mn, 4.5)
        add_syn(synapses, const_i, mn, -4.5)
        match.append(mn)

    any_match_i = add_neuron(neurons, "I", tau_fast, -1.5)
    for m in range(num_slots):
        add_syn(synapses, match[m], any_match_i, 4.0)

    next_free = []
    for m in range(num_slots):
        nf = add_neuron(neurons, "E", tau_fast, 1.5 - 3.0 * float(m))
        for j in range(m):
            add_syn(synapses, occ[j], nf, 3.0)
        add_syn(synapses, occ_i[m], nf, -5.0)
        add_syn(synapses, any_match_i, nf, -5.0)
        next_free.append(nf)

    target = []
    for m in range(num_slots):
        tn = add_neuron(neurons, "E", tau_fast, -1.5)
        add_syn(synapses, match[m], tn, 4.0)
        add_syn(synapses, next_free[m], tn, 4.0)
        target.append(tn)
        for i in range(num_rec):
            add_syn(synapses, tn, mem[m][i], 3.0)

    v_pos = []
    v_neg = []
    for m in range(num_slots):
        sp = add_neuron(neurons, "E", tau_fast, -4.5)
        add_syn(synapses, target[m], sp, 3.0)
        add_in(inputs, port_pos, sp, 3.0)

        sn = add_neuron(neurons, "E", tau_fast, -4.5)
        add_syn(synapses, target[m], sn, 3.0)
        add_in(inputs, port_neg, sn, 3.0)

        rp = add_neuron(neurons, "I", tau_fast, -4.5)
        add_syn(synapses, target[m], rp, 3.0)
        add_in(inputs, port_neg, rp, 3.0)

        rn = add_neuron(neurons, "I", tau_fast, -4.5)
        add_syn(synapses, target[m], rn, 3.0)
        add_in(inputs, port_pos, rn, 3.0)

        vp = add_neuron(neurons, "E", tau_fast, -2.5)
        add_syn(synapses, vp, vp, 6.0)
        add_syn(synapses, sp, vp, 10.0)
        add_syn(synapses, rp, vp, -10.0)
        v_pos.append(vp)

        vn = add_neuron(neurons, "E", tau_fast, -2.5)
        add_syn(synapses, vn, vn, 6.0)
        add_syn(synapses, sn, vn, 10.0)
        add_syn(synapses, rn, vn, -10.0)
        v_neg.append(vn)

    left_res = build_side(
        neurons, synapses, inputs, l_bin, mem, not_occ_i, v_pos, v_neg, const_i, port_ctx
    )
    right_res = build_side(
        neurons, synapses, inputs, r_bin, mem, not_occ_i, v_pos, v_neg, const_i, port_ctx
    )

    out_l = add_neuron(neurons, "E", tau_fast, -4.5)
    out_r = add_neuron(neurons, "E", tau_fast, -4.5)
    for k in range(3):
        add_syn(synapses, left_res[k], out_l, 3.0)
        add_syn(synapses, right_res[3 + k], out_l, 3.0)
        add_syn(synapses, right_res[k], out_r, 3.0)
        add_syn(synapses, left_res[3 + k], out_r, 3.0)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [out_l, out_r],
    }