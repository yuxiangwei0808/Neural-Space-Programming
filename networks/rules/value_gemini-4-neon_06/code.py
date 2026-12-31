def add_neuron(neurons, ntype, tau, bias):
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
    tau = 0.1
    n_rec = 36
    n_slots = 4

    buf = []
    for i in range(n_rec):
        nid = add_neuron(neurons, "E", tau, -1.5)
        buf.append(nid)
        add_syn(synapses, nid, nid, 3.0)
        for j in range(n_rec):
            if j == i:
                add_inp(inputs, j, nid, 10.0)
            else:
                add_inp(inputs, j, nid, -0.8)

    mem = []
    for s in range(n_slots):
        row = []
        for i in range(n_rec):
            nid = add_neuron(neurons, "E", tau, -6.0)
            row.append(nid)
            add_syn(synapses, nid, nid, 11.5)
            add_syn(synapses, buf[i], nid, 2.5)
            add_inp(inputs, 72, nid, 2.5)
            add_inp(inputs, 73, nid, 2.5)
        mem.append(row)

    ab = []
    match = []
    match_i = []
    for s in range(n_slots):
        row = []
        m_e = add_neuron(neurons, "E", tau, -7.0)
        m_i = add_neuron(neurons, "I", tau, -7.0)
        match.append(m_e)
        match_i.append(m_i)
        for i in range(n_rec):
            nid = add_neuron(neurons, "E", tau, -4.5)
            row.append(nid)
            add_syn(synapses, buf[i], nid, 3.0)
            add_syn(synapses, mem[s][i], nid, 3.0)
            add_syn(synapses, nid, m_e, 1.5)
            add_syn(synapses, nid, m_i, 1.5)
        ab.append(row)

    occ_pre = []
    occ = []
    occ_i = []
    alloc = []
    sel = []
    for s in range(n_slots):
        op = add_neuron(neurons, "E", tau, -4.5)
        oc = add_neuron(neurons, "E", tau, -2.0)
        oi = add_neuron(neurons, "I", tau, -1.5)
        if s == 0:
            al_bias = 1.5
        else:
            al_bias = -1.5
        al = add_neuron(neurons, "E", tau, al_bias)
        sl = add_neuron(neurons, "E", tau, -1.5)
        occ_pre.append(op)
        occ.append(oc)
        occ_i.append(oi)
        alloc.append(al)
        sel.append(sl)

    for s in range(n_slots):
        add_syn(synapses, occ_pre[s], occ_pre[s], 8.0)
        add_syn(synapses, alloc[s], occ_pre[s], 3.0)
        add_inp(inputs, 72, occ_pre[s], 3.0)
        add_inp(inputs, 73, occ_pre[s], 3.0)

        add_syn(synapses, occ[s], occ[s], 10.0)
        add_syn(synapses, occ_pre[s], occ[s], 3.5)
        add_inp(inputs, 72, occ[s], -6.0)
        add_inp(inputs, 73, occ[s], -6.0)

        add_syn(synapses, occ[s], occ_i[s], 3.0)

        if s == 0:
            add_syn(synapses, occ_i[0], alloc[0], -3.0)
        else:
            add_syn(synapses, occ[s - 1], alloc[s], 3.0)
            add_syn(synapses, occ_i[s], alloc[s], -4.0)
            for prev in range(s):
                add_syn(synapses, match_i[prev], alloc[s], -4.0)

        for i in range(n_rec):
            add_syn(synapses, alloc[s], mem[s][i], 2.5)

        add_syn(synapses, alloc[s], sel[s], 3.0)
        add_syn(synapses, match[s], sel[s], 3.0)

    val_pos = []
    val_neg = []
    for s in range(n_slots):
        vp = add_neuron(neurons, "E", tau, -1.5)
        vn = add_neuron(neurons, "E", tau, -1.5)
        sp = add_neuron(neurons, "E", tau, -6.0)
        sn = add_neuron(neurons, "E", tau, -6.0)
        rp = add_neuron(neurons, "I", tau, -6.0)
        rn = add_neuron(neurons, "I", tau, -6.0)
        val_pos.append(vp)
        val_neg.append(vn)

        add_syn(synapses, sel[s], sp, 4.0)
        add_inp(inputs, 72, sp, 4.0)

        add_syn(synapses, sel[s], rn, 4.0)
        add_inp(inputs, 72, rn, 4.0)

        add_syn(synapses, sel[s], sn, 4.0)
        add_inp(inputs, 73, sn, 4.0)

        add_syn(synapses, sel[s], rp, 4.0)
        add_inp(inputs, 73, rp, 4.0)

        add_syn(synapses, vp, vp, 4.0)
        add_syn(synapses, sp, vp, 6.0)
        add_syn(synapses, rp, vp, -8.0)

        add_syn(synapses, vn, vn, 4.0)
        add_syn(synapses, sn, vn, 6.0)
        add_syn(synapses, rn, vn, -8.0)

    conf_pos = []
    conf_neg = []
    w_sixth = 1.0 / 6.0
    for side in range(2):
        port_off = side * n_rec

        x_inv = []
        for i in range(n_rec):
            xi = add_neuron(neurons, "I", tau, -1.0)
            x_inv.append(xi)
            add_inp(inputs, port_off + i, xi, 4.0)

        a_gate = []
        for s in range(n_slots):
            row = []
            for i in range(n_rec):
                ag = add_neuron(neurons, "E", tau, -6.8)
                row.append(ag)
                add_inp(inputs, port_off + i, ag, 5.0)
                add_syn(synapses, mem[s][i], ag, 6.0)
            a_gate.append(row)

        o_pos = []
        o_neg = []
        close = []
        for s in range(n_slots):
            op0 = add_neuron(neurons, "E", tau, 0.0)
            op1 = add_neuron(neurons, "E", tau, 0.0)
            on0 = add_neuron(neurons, "I", tau, 0.0)
            on1 = add_neuron(neurons, "I", tau, 0.0)
            cl = add_neuron(neurons, "E", tau, -6.5)
            o_pos.append([op0, op1])
            o_neg.append([on0, on1])
            close.append(cl)
            for i in range(n_rec):
                ag = a_gate[s][i]
                add_syn(synapses, ag, op0, w_sixth)
                add_syn(synapses, ag, op1, w_sixth)
                add_syn(synapses, ag, on0, w_sixth)
                add_syn(synapses, ag, on1, w_sixth)
                add_syn(synapses, ag, cl, 4.0)
                add_syn(synapses, x_inv[i], cl, -2.0)

        beats_all_neg = []
        beats_all_pos = []
        for a in range(n_slots):
            ban = add_neuron(neurons, "E", tau, -1.5)
            bap = add_neuron(neurons, "E", tau, -1.5)
            beats_all_neg.append(ban)
            beats_all_pos.append(bap)
            add_syn(synapses, val_pos[a], ban, 5.0)
            add_syn(synapses, val_neg[a], bap, 5.0)
            for b in range(n_slots):
                if b != a:
                    bt = add_neuron(neurons, "I", tau, -1.5)
                    add_syn(synapses, o_pos[a][0], bt, 12.0)
                    add_syn(synapses, o_pos[a][1], bt, 12.0)
                    add_syn(synapses, o_neg[b][0], bt, -12.0)
                    add_syn(synapses, o_neg[b][1], bt, -12.0)

                    bp = add_neuron(neurons, "I", tau, -1.5)
                    add_syn(synapses, val_neg[b], bp, 4.0)
                    add_syn(synapses, bt, bp, -6.0)
                    add_syn(synapses, bp, ban, -6.0)

                    bn = add_neuron(neurons, "I", tau, -1.5)
                    add_syn(synapses, val_pos[b], bn, 4.0)
                    add_syn(synapses, bt, bn, -6.0)
                    add_syn(synapses, bn, bap, -6.0)

        cp = add_neuron(neurons, "E", tau, -1.5)
        cn = add_neuron(neurons, "E", tau, -1.5)
        conf_pos.append(cp)
        conf_neg.append(cn)

        t2p = add_neuron(neurons, "E", tau, -7.5)
        t2n = add_neuron(neurons, "E", tau, -7.5)
        add_inp(inputs, 74, t2p, 3.25)
        add_inp(inputs, 74, t2n, 3.25)
        add_syn(synapses, t2p, cp, 5.0)
        add_syn(synapses, t2n, cn, 5.0)

        for a in range(n_slots):
            cwp = add_neuron(neurons, "E", tau, -7.5)
            add_syn(synapses, close[a], cwp, 6.0)
            add_syn(synapses, beats_all_neg[a], cwp, 6.0)
            add_syn(synapses, cwp, cp, 5.0)

            cwn = add_neuron(neurons, "E", tau, -7.5)
            add_syn(synapses, close[a], cwn, 6.0)
            add_syn(synapses, beats_all_pos[a], cwn, 6.0)
            add_syn(synapses, cwn, cn, 5.0)

            add_syn(synapses, beats_all_neg[a], t2p, 3.25)
            add_syn(synapses, beats_all_pos[a], t2n, 3.25)

    out_l = add_neuron(neurons, "E", tau, -7.5)
    add_syn(synapses, conf_pos[0], out_l, 6.0)
    add_syn(synapses, conf_neg[1], out_l, 6.0)

    out_r = add_neuron(neurons, "E", tau, -7.5)
    add_syn(synapses, conf_pos[1], out_r, 6.0)
    add_syn(synapses, conf_neg[0], out_r, 6.0)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [out_l, out_r],
    }