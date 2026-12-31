def add_neuron(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": tau, "bias": bias})
    return idx


def build():
    neurons = []
    synapses = []
    inputs = []
    num_rec = 36
    num_slots = 4
    tau = 0.1

    const_i = add_neuron(neurons, "I", tau, 8.0)

    left_in = []
    right_in = []
    for j in range(num_rec):
        li = add_neuron(neurons, "E", tau, -4.0)
        ri = add_neuron(neurons, "E", tau, -4.0)
        left_in.append(li)
        right_in.append(ri)
        inputs.append([j, li, 10.0])
        inputs.append([num_rec + j, ri, 10.0])

    odor_on_i = add_neuron(neurons, "I", tau, -4.0)
    for j in range(num_rec):
        inputs.append([j, odor_on_i, 3.0])

    outcome_on_i = add_neuron(neurons, "I", tau, -4.0)
    inputs.append([72, outcome_on_i, 10.0])
    inputs.append([73, outcome_on_i, 10.0])

    cnt_l = []
    cnt_r = []
    inv12 = 1.0 / 12.0
    for c in range(3):
        cl = add_neuron(neurons, "I", tau, 0.0)
        cr = add_neuron(neurons, "I", tau, 0.0)
        cnt_l.append(cl)
        cnt_r.append(cr)
        for j in range(num_rec):
            synapses.append([left_in[j], cl, inv12])
            synapses.append([right_in[j], cr, inv12])

    trace = []
    for j in range(num_rec):
        tj = add_neuron(neurons, "E", tau, -2.0)
        trace.append(tj)
        synapses.append([tj, tj, 5.0])
        synapses.append([left_in[j], tj, 12.0])
        synapses.append([odor_on_i, tj, -6.0])

    mem = []
    v_pos = []
    v_neg = []
    u_master = []
    u_slave = []
    u_slave_i = []
    for s in range(num_slots):
        slot_m = []
        for j in range(num_rec):
            mj = add_neuron(neurons, "E", tau, -4.0)
            slot_m.append(mj)
            synapses.append([mj, mj, 9.0])
            synapses.append([trace[j], mj, 3.0])
        mem.append(slot_m)

        vp = add_neuron(neurons, "E", tau, -2.0)
        vn = add_neuron(neurons, "E", tau, -2.0)
        um = add_neuron(neurons, "E", tau, -2.0)
        us = add_neuron(neurons, "E", tau, -2.5)
        usi = add_neuron(neurons, "I", tau, -1.5)
        v_pos.append(vp)
        v_neg.append(vn)
        u_master.append(um)
        u_slave.append(us)
        u_slave_i.append(usi)

        synapses.append([vp, vp, 5.0])
        synapses.append([vn, vn, 5.0])
        synapses.append([um, um, 5.0])
        synapses.append([us, us, 5.0])
        synapses.append([um, us, 4.5])
        synapses.append([outcome_on_i, us, -4.5])
        synapses.append([us, usi, 4.0])

    at = []
    match_e = []
    match_i = []
    for s in range(num_slots):
        slot_at = []
        for j in range(num_rec):
            aj = add_neuron(neurons, "E", tau, -8.0)
            slot_at.append(aj)
            synapses.append([trace[j], aj, 6.0])
            synapses.append([mem[s][j], aj, 6.0])
        at.append(slot_at)

        me = add_neuron(neurons, "E", tau, -7.5)
        mi = add_neuron(neurons, "I", tau, -7.5)
        match_e.append(me)
        match_i.append(mi)
        synapses.append([const_i, me, -6.0])
        synapses.append([const_i, mi, -6.0])
        synapses.append([u_slave[s], me, 4.0])
        synapses.append([u_slave[s], mi, 4.0])
        for j in range(num_rec):
            synapses.append([slot_at[j], me, 2.0])
            synapses.append([slot_at[j], mi, 2.0])

    first_free = []
    ff_biases = [2.0, -2.0, -6.0, -6.0]
    for s in range(num_slots):
        ff = add_neuron(neurons, "E", tau, ff_biases[s])
        first_free.append(ff)
        if s == 3:
            synapses.append([const_i, ff, -4.0])
        for r in range(s):
            synapses.append([u_slave[r], ff, 4.0])
        synapses.append([u_slave_i[s], ff, -4.0])
        for r in range(num_slots):
            synapses.append([match_i[r], ff, -4.0])

    target = []
    for s in range(num_slots):
        tg = add_neuron(neurons, "E", tau, -1.5)
        target.append(tg)
        synapses.append([match_e[s], tg, 3.5])
        synapses.append([first_free[s], tg, 3.5])

        wp = add_neuron(neurons, "E", tau, -6.0)
        synapses.append([tg, wp, 4.0])
        inputs.append([72, wp, 4.0])
        inputs.append([73, wp, 4.0])
        synapses.append([wp, u_master[s], 6.0])
        for j in range(num_rec):
            synapses.append([wp, mem[s][j], 3.0])

        wpe = add_neuron(neurons, "E", tau, -6.0)
        wpi = add_neuron(neurons, "I", tau, -6.0)
        wne = add_neuron(neurons, "E", tau, -6.0)
        wni = add_neuron(neurons, "I", tau, -6.0)
        synapses.append([tg, wpe, 4.0])
        synapses.append([tg, wpi, 4.0])
        synapses.append([tg, wne, 4.0])
        synapses.append([tg, wni, 4.0])
        inputs.append([72, wpe, 4.0])
        inputs.append([72, wpi, 4.0])
        inputs.append([73, wne, 4.0])
        inputs.append([73, wni, 4.0])
        synapses.append([wpe, v_pos[s], 6.0])
        synapses.append([wni, v_pos[s], -8.0])
        synapses.append([wne, v_neg[s], 6.0])
        synapses.append([wpi, v_neg[s], -8.0])

    det_biases = [-4.0, -7.0, -5.0, -7.0, -8.0]
    det_const = [0.0, 0.0, -5.0, -6.0, -8.0]
    side_inputs = [left_in, right_in]
    side_counts = [cnt_l, cnt_r]
    has_pos_e = []
    has_pos_i = []
    has_neg_e = []
    has_neg_i = []

    for side in range(2):
        xin = side_inputs[side]
        xcnt = side_counts[side]
        det_e = []
        det_i = []
        for s in range(num_slots):
            slot_act = []
            for j in range(num_rec):
                aj = add_neuron(neurons, "E", tau, -2.0)
                slot_act.append(aj)
                synapses.append([xin[j], aj, 1.0])
                synapses.append([mem[s][j], aj, 2.0])

            s_de = []
            s_di = []
            for k in range(5):
                de = add_neuron(neurons, "E", tau, det_biases[k])
                s_de.append(de)
                if det_const[k] < 0.0:
                    synapses.append([const_i, de, det_const[k]])
                for j in range(num_rec):
                    synapses.append([slot_act[j], de, 6.0])
                for c in range(3):
                    synapses.append([xcnt[c], de, -12.0])

                if k > 0:
                    di = add_neuron(neurons, "I", tau, det_biases[k])
                    s_di.append(di)
                    if det_const[k] < 0.0:
                        synapses.append([const_i, di, det_const[k]])
                    for j in range(num_rec):
                        synapses.append([slot_act[j], di, 6.0])
                    for c in range(3):
                        synapses.append([xcnt[c], di, -12.0])
                else:
                    s_di.append(-1)
            det_e.append(s_de)
            det_i.append(s_di)

        hpe = add_neuron(neurons, "E", tau, -1.5)
        hpi = add_neuron(neurons, "I", tau, -1.5)
        hne = add_neuron(neurons, "E", tau, -1.5)
        hni = add_neuron(neurons, "I", tau, -1.5)
        has_pos_e.append(hpe)
        has_pos_i.append(hpi)
        has_neg_e.append(hne)
        has_neg_i.append(hni)

        for s in range(num_slots):
            for k in range(5):
                wpn = add_neuron(neurons, "E", tau, -6.0)
                wnn = add_neuron(neurons, "E", tau, -6.0)
                synapses.append([det_e[s][k], wpn, 4.0])
                synapses.append([det_e[s][k], wnn, 4.0])
                synapses.append([v_pos[s], wpn, 4.0])
                synapses.append([v_neg[s], wnn, 4.0])
                if k < 4:
                    for r in range(num_slots):
                        synapses.append([det_i[r][k + 1], wpn, -6.0])
                        synapses.append([det_i[r][k + 1], wnn, -6.0])
                if k == 0:
                    synapses.append([const_i, wpn, -4.0])
                    synapses.append([const_i, wnn, -4.0])
                    inputs.append([74, wpn, 4.0])
                    inputs.append([74, wnn, 4.0])
                synapses.append([wpn, hpe, 4.0])
                synapses.append([wpn, hpi, 4.0])
                synapses.append([wnn, hne, 4.0])
                synapses.append([wnn, hni, 4.0])

    out_l = add_neuron(neurons, "E", tau, 0.5)
    out_r = add_neuron(neurons, "E", tau, 0.5)
    synapses.append([has_pos_e[0], out_l, 0.4])
    synapses.append([has_neg_i[0], out_l, -0.4])
    synapses.append([has_pos_i[1], out_l, -0.4])
    synapses.append([has_neg_e[1], out_l, 0.4])
    synapses.append([has_pos_e[1], out_r, 0.4])
    synapses.append([has_neg_i[1], out_r, -0.4])
    synapses.append([has_pos_i[0], out_r, -0.4])
    synapses.append([has_neg_e[0], out_r, 0.4])

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [out_l, out_r],
    }
