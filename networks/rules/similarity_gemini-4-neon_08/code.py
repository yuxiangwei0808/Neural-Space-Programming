def add_neuron(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": tau, "bias": bias})
    return idx


def build():
    neurons = []
    synapses = []
    inputs = []
    tau = 0.1
    n_rec = 36
    n_mem = 4

    left_e = []
    right_e = []
    for i in range(n_rec):
        u = add_neuron(neurons, "E", tau, -3.0)
        left_e.append(u)
        inputs.append([i, u, 8.0])
        v = add_neuron(neurons, "E", tau, -3.0)
        right_e.append(v)
        inputs.append([n_rec + i, v, 8.0])

    odor_on_i = add_neuron(neurons, "I", tau, -1.5)
    odor_on_e = [
        add_neuron(neurons, "E", tau, -1.5),
        add_neuron(neurons, "E", tau, -1.5),
    ]
    for i in range(n_rec):
        inputs.append([i, odor_on_i, 4.0])
        inputs.append([i, odor_on_e[0], 4.0])
        inputs.append([n_rec + i, odor_on_e[1], 4.0])

    buf = []
    for i in range(n_rec):
        u = add_neuron(neurons, "E", tau, -2.0)
        buf.append(u)
        synapses.append([u, u, 4.0])
        synapses.append([left_e[i], u, 10.0])
        synapses.append([odor_on_i, u, -5.0])

    writing = []
    used_e = []
    used_i = []
    for m in range(n_mem):
        if m == 0:
            wbias = -3.5
        else:
            wbias = -4.5
        writing.append(add_neuron(neurons, "E", tau, wbias))
        used_e.append(add_neuron(neurons, "E", tau, -3.0))
        used_i.append(add_neuron(neurons, "I", tau, -3.0))

    for m in range(n_mem):
        w_n = writing[m]
        ue_n = used_e[m]
        ui_n = used_i[m]
        synapses.append([w_n, w_n, 6.0])
        if m == 0:
            inputs.append([72, w_n, 6.0])
            inputs.append([73, w_n, 6.0])
        else:
            inputs.append([72, w_n, 3.0])
            inputs.append([73, w_n, 3.0])
            synapses.append([used_e[m - 1], w_n, 3.0])

        inputs.append([72, ue_n, -4.0])
        inputs.append([73, ue_n, -4.0])
        synapses.append([ue_n, ue_n, 8.0])
        synapses.append([w_n, ue_n, 5.0])

        inputs.append([72, ui_n, -4.0])
        inputs.append([73, ui_n, -4.0])
        synapses.append([ue_n, ui_n, 8.0])
        synapses.append([w_n, ui_n, 5.0])

    mem = []
    for m in range(n_mem):
        row = []
        if m == 0:
            mbias = -4.5
        else:
            mbias = -6.5
        for i in range(n_rec):
            u = add_neuron(neurons, "E", tau, mbias)
            row.append(u)
            synapses.append([u, u, 11.0])
            synapses.append([used_i[m], u, -4.0])
            if m == 0:
                inputs.append([72, u, 3.0])
                inputs.append([73, u, 3.0])
                synapses.append([buf[i], u, 3.0])
            else:
                inputs.append([72, u, 2.7])
                inputs.append([73, u, 2.7])
                synapses.append([buf[i], u, 2.7])
                synapses.append([used_e[m - 1], u, 2.7])
        mem.append(row)

    val_e = []
    val_i = []
    for m in range(n_mem):
        em_n = add_neuron(neurons, "E", tau, -7.8)
        for i in range(n_rec):
            u = add_neuron(neurons, "E", tau, -7.5)
            synapses.append([buf[i], u, 6.0])
            synapses.append([mem[m][i], u, 6.0])
            synapses.append([u, em_n, 1.6])

        if m == 0:
            nfbias = 2.0
        else:
            nfbias = -2.0
        nf_n = add_neuron(neurons, "E", tau, nfbias)
        synapses.append([used_i[m], nf_n, -4.0])
        if m > 0:
            synapses.append([used_e[m - 1], nf_n, 4.0])

        ts_n = add_neuron(neurons, "E", tau, -2.0)
        synapses.append([nf_n, ts_n, 4.0])
        synapses.append([em_n, ts_n, 4.0])

        sv_n = add_neuron(neurons, "E", tau, -5.5)
        inputs.append([72, sv_n, 4.0])
        synapses.append([ts_n, sv_n, 4.0])

        rv_n = add_neuron(neurons, "I", tau, -5.5)
        inputs.append([73, rv_n, 4.0])
        synapses.append([ts_n, rv_n, 4.0])

        ve_n = add_neuron(neurons, "E", tau, -2.0)
        val_e.append(ve_n)
        synapses.append([ve_n, ve_n, 4.0])
        synapses.append([sv_n, ve_n, 10.0])
        synapses.append([rv_n, ve_n, -10.0])

        vi_n = add_neuron(neurons, "I", tau, -1.5)
        val_i.append(vi_n)
        synapses.append([ve_n, vi_n, 4.0])

    side_rec = [left_e, right_e]
    win_app = [[], []]
    win_av = [[], []]
    inv18 = 1.0 / 18.0
    inv6 = 1.0 / 6.0

    for s in range(2):
        rec_s = side_rec[s]
        count_i = []
        for c in range(3):
            ci_n = add_neuron(neurons, "I", tau, 0.0)
            count_i.append(ci_n)
            for i in range(n_rec):
                synapses.append([rec_s[i], ci_n, inv18])

        ov_e = []
        ov_i = []
        le2 = []
        le4 = []
        le6_i = []
        for m in range(n_mem):
            oe_n = add_neuron(neurons, "E", tau, 0.0)
            oi_n = add_neuron(neurons, "I", tau, 0.0)
            l2_n = add_neuron(neurons, "E", tau, -6.5)
            l4_n = add_neuron(neurons, "E", tau, -2.5)
            l6_n = add_neuron(neurons, "I", tau, -0.5)
            ov_e.append(oe_n)
            ov_i.append(oi_n)
            le2.append(l2_n)
            le4.append(l4_n)
            le6_i.append(l6_n)

            for i in range(n_rec):
                a_n = add_neuron(neurons, "E", tau, -7.5)
                synapses.append([rec_s[i], a_n, 6.0])
                synapses.append([mem[m][i], a_n, 6.0])
                synapses.append([a_n, oe_n, inv6])
                synapses.append([a_n, oi_n, inv6])
                synapses.append([a_n, l2_n, 4.0])
                synapses.append([a_n, l4_n, 4.0])
                synapses.append([a_n, l6_n, 4.0])

            for c in range(3):
                synapses.append([count_i[c], l2_n, -12.0])
                synapses.append([count_i[c], l4_n, -12.0])
                synapses.append([count_i[c], l6_n, -12.0])

            synapses.append([odor_on_e[s], l6_n, 2.0])

        lt_mat = []
        for m in range(n_mem):
            row = []
            for m2 in range(n_mem):
                if m == m2:
                    row.append(-1)
                else:
                    lt_n = add_neuron(neurons, "E", tau, -0.5)
                    row.append(lt_n)
                    synapses.append([ov_e[m], lt_n, 12.0])
                    synapses.append([ov_i[m2], lt_n, -12.0])
            lt_mat.append(row)

        for m in range(n_mem):
            w0_n = add_neuron(neurons, "E", tau, -7.7)
            synapses.append([used_e[m], w0_n, 1.8])
            synapses.append([le2[m], w0_n, 1.8])
            for m2 in range(n_mem):
                if m2 != m:
                    synapses.append([lt_mat[m][m2], w0_n, 1.8])

            w1_n = add_neuron(neurons, "E", tau, -7.5)
            inputs.append([74, w1_n, 3.0])
            synapses.append([used_e[m], w1_n, 3.0])
            synapses.append([le4[m], w1_n, 3.0])
            for m2 in range(n_mem):
                if m2 != m:
                    synapses.append([le6_i[m2], w1_n, -4.0])

            wa_n = add_neuron(neurons, "E", tau, -7.5)
            synapses.append([w0_n, wa_n, 3.0])
            synapses.append([w1_n, wa_n, 3.0])
            synapses.append([val_e[m], wa_n, 6.0])
            win_app[s].append(wa_n)

            wv_n = add_neuron(neurons, "E", tau, -1.5)
            synapses.append([w0_n, wv_n, 3.0])
            synapses.append([w1_n, wv_n, 3.0])
            synapses.append([val_i[m], wv_n, -8.0])
            win_av[s].append(wv_n)

    out_left = add_neuron(neurons, "E", tau, -6.0)
    out_right = add_neuron(neurons, "E", tau, -6.0)
    for m in range(n_mem):
        synapses.append([win_app[0][m], out_left, 4.0])
        synapses.append([win_av[1][m], out_left, 4.0])
        synapses.append([win_app[1][m], out_right, 4.0])
        synapses.append([win_av[0][m], out_right, 4.0])

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [out_left, out_right],
    }