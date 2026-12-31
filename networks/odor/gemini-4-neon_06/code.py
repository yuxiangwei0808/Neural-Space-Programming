def add_n(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": tau, "bias": bias})
    return idx


def add_s(synapses, src, dst, weight):
    synapses.append([src, dst, weight])


def add_i(inputs, port, dst, weight):
    inputs.append([port, dst, weight])


def build():
    neurons = []
    synapses = []
    inputs = []
    n_rec = 36
    n_slots = 4

    q_l = []
    q_r = []
    for i in range(n_rec):
        nl = add_n(neurons, "E", 0.1, -1.6)
        add_i(inputs, i, nl, 4.0)
        q_l.append(nl)
        nr = add_n(neurons, "E", 0.1, -1.6)
        add_i(inputs, 36 + i, nr, 4.0)
        q_r.append(nr)

    odor_on_i = add_n(neurons, "I", 0.1, -1.6)
    for i in range(n_rec):
        add_i(inputs, i, odor_on_i, 4.0)

    ctx_e = add_n(neurons, "E", 0.1, -1.0)
    add_i(inputs, 74, ctx_e, 4.0)

    buf = []
    for i in range(n_rec):
        b = add_n(neurons, "E", 0.1, -2.0)
        add_s(synapses, b, b, 4.0)
        add_s(synapses, q_l[i], b, 10.0)
        add_s(synapses, odor_on_i, b, -5.0)
        buf.append(b)

    out_hold_i = add_n(neurons, "I", 0.15, -1.0)
    add_i(inputs, 72, out_hold_i, 12.0)
    add_i(inputs, 73, out_hold_i, 12.0)

    occ_pre = []
    occ = []
    occ_i = []
    not_occ_i = []
    free_next = []
    write_new = []
    match = []
    set_app = []
    set_avs = []
    val = []
    val_i = []
    for s in range(n_slots):
        occ_pre.append(add_n(neurons, "E", 0.1, -2.0))
        occ.append(add_n(neurons, "E", 0.1, -2.0))
        occ_i.append(add_n(neurons, "I", 0.1, -1.5))
        not_occ_i.append(add_n(neurons, "I", 0.1, 2.0))
        if s == 0:
            fn_bias = 2.0
        else:
            fn_bias = -2.0
        free_next.append(add_n(neurons, "E", 0.1, fn_bias))
        write_new.append(add_n(neurons, "E", 0.1, -8.0))
        match.append(add_n(neurons, "E", 0.1, -7.5))
        set_app.append(add_n(neurons, "E", 0.1, -8.0))
        set_avs.append(add_n(neurons, "I", 0.1, -8.0))
        val.append(add_n(neurons, "E", 0.1, -2.0))
        val_i.append(add_n(neurons, "I", 0.1, -1.5))

    any_match_i = add_n(neurons, "I", 0.1, -1.5)

    for s in range(n_slots):
        add_s(synapses, occ_pre[s], occ_pre[s], 4.0)
        add_s(synapses, write_new[s], occ_pre[s], 8.0)

        add_s(synapses, occ[s], occ[s], 7.0)
        add_s(synapses, occ_pre[s], occ[s], 3.5)
        add_s(synapses, out_hold_i, occ[s], -6.0)

        add_s(synapses, occ[s], occ_i[s], 4.0)
        add_s(synapses, occ_i[s], not_occ_i[s], -5.0)
        add_s(synapses, not_occ_i[s], match[s], -6.0)
        add_s(synapses, match[s], any_match_i, 4.0)

        if s == 0:
            add_s(synapses, occ_i[0], free_next[0], -5.0)
            add_s(synapses, any_match_i, free_next[0], -5.0)
        else:
            add_s(synapses, occ[s - 1], free_next[s], 4.0)
            add_s(synapses, occ_i[s], free_next[s], -6.0)
            add_s(synapses, any_match_i, free_next[s], -6.0)

        add_i(inputs, 72, write_new[s], 6.0)
        add_i(inputs, 73, write_new[s], 6.0)
        add_s(synapses, free_next[s], write_new[s], 6.0)

        add_i(inputs, 72, set_app[s], 6.0)
        add_s(synapses, free_next[s], set_app[s], 6.0)
        add_s(synapses, match[s], set_app[s], 6.0)

        add_i(inputs, 73, set_avs[s], 6.0)
        add_s(synapses, free_next[s], set_avs[s], 6.0)
        add_s(synapses, match[s], set_avs[s], 6.0)

        add_s(synapses, val[s], val[s], 4.0)
        add_s(synapses, set_app[s], val[s], 10.0)
        add_s(synapses, set_avs[s], val[s], -10.0)
        add_s(synapses, val[s], val_i[s], 4.0)

    mem = []
    for s in range(n_slots):
        row = []
        for i in range(n_rec):
            m = add_n(neurons, "E", 0.1, -6.0)
            add_s(synapses, m, m, 10.0)
            add_s(synapses, buf[i], m, 5.0)
            add_s(synapses, write_new[s], m, 5.0)

            ba = add_n(neurons, "E", 0.1, -8.0)
            add_s(synapses, m, ba, 6.0)
            add_s(synapses, buf[i], ba, 6.0)
            add_s(synapses, ba, match[s], 1.5)
            row.append(m)
        mem.append(row)

    outputs = []
    w_ov = 1.0 / 6.0
    w_cnt = 1.0 / 12.0
    for q_side in [q_l, q_r]:
        cnt_i = add_n(neurons, "I", 0.1, 0.0)
        cnt_i2 = add_n(neurons, "I", 0.1, 0.0)
        for i in range(n_rec):
            add_s(synapses, q_side[i], cnt_i, w_cnt)
            add_s(synapses, q_side[i], cnt_i2, w_cnt)

        ov_e = []
        ov_e2 = []
        ov_i = []
        ov_i2 = []
        allow = []
        for s in range(n_slots):
            oe = add_n(neurons, "E", 0.1, 0.0)
            oe2 = add_n(neurons, "E", 0.1, 0.0)
            oi = add_n(neurons, "I", 0.1, 0.0)
            oi2 = add_n(neurons, "I", 0.1, 0.0)
            for i in range(n_rec):
                an = add_n(neurons, "E", 0.1, -8.0)
                add_s(synapses, mem[s][i], an, 6.0)
                add_s(synapses, q_side[i], an, 6.0)
                add_s(synapses, an, oe, w_ov)
                add_s(synapses, an, oe2, w_ov)
                add_s(synapses, an, oi, w_ov)
                add_s(synapses, an, oi2, w_ov)

            al = add_n(neurons, "E", 0.1, -6.0)
            add_s(synapses, oe, al, 12.0)
            add_s(synapses, oe2, al, 12.0)
            add_s(synapses, cnt_i, al, -12.0)
            add_s(synapses, cnt_i2, al, -12.0)
            add_i(inputs, 74, al, 12.0)
            add_s(synapses, ctx_e, al, 12.0)

            ov_e.append(oe)
            ov_e2.append(oe2)
            ov_i.append(oi)
            ov_i2.append(oi2)
            allow.append(al)

        v_app = []
        v_avs = []
        for s in range(n_slots):
            va = add_n(neurons, "E", 0.1, -7.5)
            add_s(synapses, occ[s], va, 3.0)
            add_s(synapses, allow[s], va, 3.0)
            add_s(synapses, val[s], va, 3.0)

            vv = add_n(neurons, "E", 0.1, -4.5)
            add_s(synapses, occ[s], vv, 3.0)
            add_s(synapses, allow[s], vv, 3.0)
            add_s(synapses, val_i[s], vv, -6.0)

            v_app.append(va)
            v_avs.append(vv)

        for s in range(n_slots):
            for t in range(n_slots):
                if t != s:
                    bt = add_n(neurons, "I", 0.1, -2.0)
                    add_s(synapses, ov_e[t], bt, 12.0)
                    add_s(synapses, ov_e2[t], bt, 12.0)
                    add_s(synapses, ov_i[s], bt, -12.0)
                    add_s(synapses, ov_i2[s], bt, -12.0)
                    add_s(synapses, bt, v_app[s], -6.0)
                    add_s(synapses, bt, v_avs[s], -6.0)

        has_app = add_n(neurons, "E", 0.1, -1.5)
        has_avs = add_n(neurons, "I", 0.1, -1.5)
        for s in range(n_slots):
            add_s(synapses, v_app[s], has_app, 4.0)
            add_s(synapses, v_avs[s], has_avs, 4.0)

        out_n = add_n(neurons, "E", 0.1, 0.5)
        add_s(synapses, has_app, out_n, 0.5)
        add_s(synapses, has_avs, out_n, -0.5)
        outputs.append(out_n)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": outputs,
    }
