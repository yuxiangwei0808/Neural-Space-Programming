def add_neuron(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": tau, "bias": bias})
    return idx


def build():
    neurons = []
    synapses = []
    inputs = []

    both = []
    for i in range(36):
        n = add_neuron(neurons, "E", 0.1, -4.8)
        both.append(n)
        inputs.append([i, n, 3.8])
        inputs.append([36 + i, n, 3.8])

    cond_odor = add_neuron(neurons, "E", 0.1, -7.5)
    for i in range(36):
        synapses.append([both[i], cond_odor, 1.5])

    odor_on_i = add_neuron(neurons, "I", 0.1, -0.5)
    for i in range(72):
        inputs.append([i, odor_on_i, 2.0])

    outcome_i = add_neuron(neurons, "I", 0.1, -0.5)
    inputs.append([72, outcome_i, 3.0])
    inputs.append([73, outcome_i, 3.0])

    trace = []
    for i in range(36):
        trace.append(add_neuron(neurons, "E", 0.1, -5.5))

    trace_active = add_neuron(neurons, "E", 0.1, -1.5)
    bt1 = add_neuron(neurons, "E", 0.4, 0.0)
    bt2 = add_neuron(neurons, "E", 0.4, 0.0)
    reset_trace = add_neuron(neurons, "I", 0.1, -4.8)

    for i in range(36):
        synapses.append([trace[i], trace[i], 10.0])
        synapses.append([both[i], trace[i], 3.5])
        synapses.append([cond_odor, trace[i], 3.5])
        synapses.append([reset_trace, trace[i], -12.0])
        synapses.append([trace[i], trace_active, 4.0])

    synapses.append([trace_active, bt1, 1.0])
    synapses.append([odor_on_i, bt1, -2.0])
    synapses.append([outcome_i, bt1, -2.0])
    synapses.append([bt1, bt2, 1.0])
    synapses.append([odor_on_i, bt2, -2.0])
    synapses.append([outcome_i, bt2, -2.0])
    synapses.append([bt2, reset_trace, 12.0])
    synapses.append([odor_on_i, reset_trace, -12.0])
    synapses.append([outcome_i, reset_trace, -12.0])

    mem = []
    occ = []
    occ_i = []
    empty_i = []
    next_free = []
    at_and = []
    match = []
    cand = []
    w_app = []
    w_app_i = []
    w_ave = []
    w_ave_i = []
    v_pos = []
    v_neg = []

    any_match_i = add_neuron(neurons, "I", 0.1, -1.0)

    for s in range(4):
        m_row = []
        a_row = []
        for i in range(36):
            m_row.append(add_neuron(neurons, "E", 0.1, -6.0))
            a_row.append(add_neuron(neurons, "E", 0.1, -4.5))
        mem.append(m_row)
        at_and.append(a_row)
        occ.append(add_neuron(neurons, "E", 0.1, -4.5))
        occ_i.append(add_neuron(neurons, "I", 0.1, -1.0))
        empty_i.append(add_neuron(neurons, "I", 0.1, 1.5))
        if s == 0:
            next_free.append(add_neuron(neurons, "E", 0.1, 1.5))
        else:
            next_free.append(add_neuron(neurons, "E", 0.1, -1.5))
        match.append(add_neuron(neurons, "E", 0.1, -7.0))
        cand.append(add_neuron(neurons, "E", 0.1, -1.5))
        w_app.append(add_neuron(neurons, "E", 0.1, -4.5))
        w_app_i.append(add_neuron(neurons, "I", 0.1, -4.5))
        w_ave.append(add_neuron(neurons, "E", 0.1, -4.5))
        w_ave_i.append(add_neuron(neurons, "I", 0.1, -4.5))
        v_pos.append(add_neuron(neurons, "E", 0.1, -3.5))
        v_neg.append(add_neuron(neurons, "E", 0.1, -3.5))

    for s in range(4):
        synapses.append([occ[s], occ[s], 12.0])
        synapses.append([outcome_i, occ[s], -8.0])
        synapses.append([occ[s], occ_i[s], 3.0])
        synapses.append([occ_i[s], empty_i[s], -3.0])
        synapses.append([occ_i[s], next_free[s], -3.0])
        if s > 0:
            synapses.append([occ[s - 1], next_free[s], 3.0])
        synapses.append([match[s], any_match_i, 3.0])
        synapses.append([match[s], cand[s], 6.0])
        synapses.append([next_free[s], cand[s], 3.0])
        synapses.append([any_match_i, cand[s], -3.0])
        synapses.append([cand[s], w_app[s], 3.0])
        inputs.append([72, w_app[s], 3.0])
        synapses.append([cand[s], w_app_i[s], 3.0])
        inputs.append([72, w_app_i[s], 3.0])
        synapses.append([cand[s], w_ave[s], 3.0])
        inputs.append([73, w_ave[s], 3.0])
        synapses.append([cand[s], w_ave_i[s], 3.0])
        inputs.append([73, w_ave_i[s], 3.0])
        synapses.append([v_pos[s], v_pos[s], 8.0])
        synapses.append([w_app[s], v_pos[s], 8.0])
        synapses.append([w_ave_i[s], v_pos[s], -12.0])
        synapses.append([v_neg[s], v_neg[s], 8.0])
        synapses.append([w_ave[s], v_neg[s], 8.0])
        synapses.append([w_app_i[s], v_neg[s], -12.0])
        for i in range(36):
            synapses.append([mem[s][i], mem[s][i], 12.0])
            synapses.append([trace[i], mem[s][i], 4.5])
            synapses.append([w_app[s], mem[s][i], 4.5])
            synapses.append([w_ave[s], mem[s][i], 4.5])
            synapses.append([mem[s][i], occ[s], 1.0])
            synapses.append([trace[i], at_and[s][i], 3.0])
            synapses.append([mem[s][i], at_and[s][i], 3.0])
            synapses.append([at_and[s][i], match[s], 1.5])

    inv6 = 1.0 / 6.0
    side_app = []
    side_ave = []

    for h in range(2):
        offset = 36 * h
        x = []
        for i in range(36):
            n = add_neuron(neurons, "E", 0.1, -1.5)
            x.append(n)
            inputs.append([offset + i, n, 4.0])

        nx = []
        for k in range(6):
            nk = add_neuron(neurons, "I", 0.1, -float(k))
            nx.append(nk)
            for i in range(36):
                synapses.append([x[i], nk, inv6])

        oe1 = []
        oe2 = []
        oi = []
        p2 = []
        p4 = []
        p6 = []
        for s in range(4):
            e1 = add_neuron(neurons, "E", 0.1, 0.0)
            e2 = add_neuron(neurons, "E", 0.1, 0.0)
            o_in = add_neuron(neurons, "I", 0.1, 0.0)
            oe1.append(e1)
            oe2.append(e2)
            oi.append(o_in)
            for i in range(36):
                an = add_neuron(neurons, "E", 0.1, -5.5)
                inputs.append([offset + i, an, 4.0])
                synapses.append([mem[s][i], an, 4.5])
                synapses.append([an, e1, inv6])
                synapses.append([an, e2, inv6])
                synapses.append([an, o_in, inv6])

            p2n = add_neuron(neurons, "E", 0.1, -6.5)
            p4n = add_neuron(neurons, "E", 0.1, -2.5)
            p6n = add_neuron(neurons, "I", 0.1, 1.5)
            p2.append(p2n)
            p4.append(p4n)
            p6.append(p6n)
            plist = [p2n, p4n, p6n]
            for pn in plist:
                synapses.append([e1, pn, 12.0])
                synapses.append([e2, pn, 12.0])
                synapses.append([empty_i[s], pn, -12.0])
                for k in range(6):
                    synapses.append([nx[k], pn, -12.0])

        beats = []
        for s1 in range(4):
            brow = []
            for s2 in range(4):
                if s1 == s2:
                    brow.append(-1)
                else:
                    bn = add_neuron(neurons, "I", 0.1, -0.5)
                    brow.append(bn)
                    synapses.append([oe1[s1], bn, 12.0])
                    synapses.append([oi[s2], bn, -12.0])
                    synapses.append([empty_i[s1], bn, -12.0])
            beats.append(brow)

        near2 = add_neuron(neurons, "E", 0.1, -1.5)
        near2_i = add_neuron(neurons, "I", 0.1, -1.5)
        any_p4 = add_neuron(neurons, "E", 0.1, -1.5)
        for s in range(4):
            synapses.append([p2[s], near2, 6.0])
            synapses.append([p2[s], near2_i, 6.0])
            synapses.append([p4[s], any_p4, 6.0])

        near4_ctx1 = add_neuron(neurons, "E", 0.1, -8.0)
        inputs.append([74, near4_ctx1, 6.0])
        synapses.append([any_p4, near4_ctx1, 9.0])
        synapses.append([near2_i, near4_ctx1, -9.0])
        for s in range(4):
            synapses.append([p6[s], near4_ctx1, -4.5])

        best_app = []
        best_ave = []
        for s in range(4):
            ba = add_neuron(neurons, "E", 0.1, -2.0)
            bv = add_neuron(neurons, "E", 0.1, -2.0)
            best_app.append(ba)
            best_ave.append(bv)
            synapses.append([v_pos[s], ba, 4.0])
            synapses.append([v_neg[s], bv, 4.0])
            synapses.append([empty_i[s], ba, -6.0])
            synapses.append([empty_i[s], bv, -6.0])
            for s1 in range(4):
                if s1 != s:
                    synapses.append([beats[s1][s], ba, -6.0])
                    synapses.append([beats[s1][s], bv, -6.0])

        has_app = add_neuron(neurons, "E", 0.1, -1.5)
        has_app_i = add_neuron(neurons, "I", 0.1, -1.5)
        has_ave = add_neuron(neurons, "E", 0.1, -1.5)
        has_ave_i = add_neuron(neurons, "I", 0.1, -1.5)
        for s in range(4):
            synapses.append([best_app[s], has_app, 6.0])
            synapses.append([best_app[s], has_app_i, 6.0])
            synapses.append([best_ave[s], has_ave, 6.0])
            synapses.append([best_ave[s], has_ave_i, 6.0])

        s_app = add_neuron(neurons, "E", 0.1, -7.5)
        s_ave = add_neuron(neurons, "E", 0.1, -7.5)
        synapses.append([near2, s_app, 6.0])
        synapses.append([near4_ctx1, s_app, 6.0])
        synapses.append([has_app, s_app, 6.0])
        synapses.append([has_ave_i, s_app, -12.0])

        synapses.append([near2, s_ave, 6.0])
        synapses.append([near4_ctx1, s_ave, 6.0])
        synapses.append([has_ave, s_ave, 6.0])
        synapses.append([has_app_i, s_ave, -12.0])

        side_app.append(s_app)
        side_ave.append(s_ave)

    out_l = add_neuron(neurons, "E", 0.1, -7.5)
    out_r = add_neuron(neurons, "E", 0.1, -7.5)
    synapses.append([side_app[0], out_l, 6.0])
    synapses.append([side_ave[1], out_l, 6.0])
    synapses.append([side_app[1], out_r, 6.0])
    synapses.append([side_ave[0], out_r, 6.0])

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [out_l, out_r],
    }