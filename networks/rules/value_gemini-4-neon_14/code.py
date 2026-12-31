def add_n(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": tau, "bias": bias})
    return idx


def add_s(synapses, src, dst, w):
    synapses.append([src, dst, w])


def add_in(inputs, port, dst, w):
    inputs.append([port, dst, w])


def build():
    neurons = []
    synapses = []
    inputs = []
    nrec = 36
    nslot = 4

    xe = [[], []]
    xi = [[], []]
    for side in range(2):
        for i in range(nrec):
            port = side * nrec + i
            e_idx = add_n(neurons, "E", 0.1, -1.5)
            i_idx = add_n(neurons, "I", 0.1, -1.5)
            add_in(inputs, port, e_idx, 4.0)
            add_in(inputs, port, i_idx, 4.0)
            xe[side].append(e_idx)
            xi[side].append(i_idx)

    ctx_e = add_n(neurons, "E", 0.1, -1.5)
    add_in(inputs, 74, ctx_e, 4.0)

    hold_i = add_n(neurons, "I", 0.4, -3.0)
    for side in range(2):
        for i in range(nrec):
            add_s(synapses, xe[side][i], hold_i, 0.5)
    add_in(inputs, 72, hold_i, 4.5)
    add_in(inputs, 73, hold_i, 4.5)

    clear_i = add_n(neurons, "I", 0.1, 2.5)
    add_s(synapses, hold_i, clear_i, -10.0)

    buf = []
    for i in range(nrec):
        b_idx = add_n(neurons, "E", 0.1, -3.0)
        buf.append(b_idx)
        add_s(synapses, b_idx, b_idx, 6.0)
        add_s(synapses, xe[0][i], b_idx, 2.5)
        add_s(synapses, xe[1][i], b_idx, 2.5)
        add_s(synapses, clear_i, b_idx, -8.0)

    buf_full = add_n(neurons, "E", 0.1, -3.5)
    xl_full = add_n(neurons, "E", 0.1, -4.5)
    for i in range(nrec):
        add_s(synapses, buf[i], buf_full, 1.0)
        add_s(synapses, xe[0][i], xl_full, 1.0)

    cond_gate = add_n(neurons, "E", 0.1, -6.0)
    add_s(synapses, buf_full, cond_gate, 4.0)
    add_s(synapses, xl_full, cond_gate, 4.0)
    add_in(inputs, 72, cond_gate, -8.0)
    add_in(inputs, 73, cond_gate, -8.0)

    mem = []
    used_e = []
    used_i = []
    v_app = []
    v_av = []
    for s in range(nslot):
        row = []
        for i in range(nrec):
            m_idx = add_n(neurons, "E", 0.1, -4.0)
            row.append(m_idx)
            add_s(synapses, m_idx, m_idx, 8.0)
            add_s(synapses, buf[i], m_idx, 3.2)
        mem.append(row)

        ue = add_n(neurons, "E", 0.1, -3.0)
        ui = add_n(neurons, "I", 0.1, -1.5)
        add_s(synapses, ue, ue, 6.0)
        add_s(synapses, ue, ui, 4.0)
        used_e.append(ue)
        used_i.append(ui)

        va = add_n(neurons, "E", 0.1, -2.0)
        vb = add_n(neurons, "E", 0.1, -2.0)
        add_s(synapses, va, va, 4.0)
        add_s(synapses, vb, vb, 4.0)
        v_app.append(va)
        v_av.append(vb)

    near2_e = [[], []]
    near4_e = [[], []]
    near4_i = [[], []]
    near6_e = [[], []]
    near6_i = [[], []]
    near8_e = [[], []]
    for side in range(2):
        for s in range(nslot):
            prow = []
            for i in range(nrec):
                p_idx = add_n(neurons, "E", 0.1, -7.5)
                add_in(inputs, side * nrec + i, p_idx, 5.5)
                add_s(synapses, mem[s][i], p_idx, 5.5)
                prow.append(p_idx)

            n2e = add_n(neurons, "E", 0.1, -7.0)
            n4e = add_n(neurons, "E", 0.1, -2.0)
            n4i = add_n(neurons, "I", 0.1, -2.0)
            n6e = add_n(neurons, "E", 0.1, 2.0)
            n6i = add_n(neurons, "I", 0.1, 2.0)
            n8e = add_n(neurons, "E", 0.1, 6.0)
            near2_e[side].append(n2e)
            near4_e[side].append(n4e)
            near4_i[side].append(n4i)
            near6_e[side].append(n6e)
            near6_i[side].append(n6i)
            near8_e[side].append(n8e)

            targets = [n2e, n4e, n4i, n6e, n6i, n8e]
            for dst in targets:
                for i in range(nrec):
                    add_s(synapses, prow[i], dst, 4.0)
                    add_s(synapses, xi[side][i], dst, -2.0)

    match_e = []
    any_match_i = add_n(neurons, "I", 0.1, -1.5)
    for s in range(nslot):
        me = add_n(neurons, "E", 0.1, -6.0)
        add_s(synapses, used_e[s], me, 4.0)
        add_s(synapses, near2_e[0][s], me, 4.0)
        add_s(synapses, me, any_match_i, 4.0)
        match_e.append(me)

    any_target_i = add_n(neurons, "I", 0.1, -4.5)
    target_e = []
    for s in range(nslot):
        if s == 0:
            fu = add_n(neurons, "E", 0.1, 2.0)
        else:
            fu = add_n(neurons, "E", 0.1, -2.0)
            add_s(synapses, used_e[s - 1], fu, 4.0)
        add_s(synapses, used_i[s], fu, -4.0)
        add_s(synapses, any_match_i, fu, -4.0)
        add_s(synapses, any_target_i, fu, -8.0)

        te = add_n(neurons, "E", 0.1, -3.0)
        add_s(synapses, te, te, 6.0)
        add_s(synapses, cond_gate, te, 2.5)
        add_s(synapses, match_e[s], te, 2.5)
        add_s(synapses, fu, te, 2.5)
        add_s(synapses, clear_i, te, -8.0)
        add_s(synapses, te, any_target_i, 6.0)
        target_e.append(te)

    for s in range(nslot):
        wm = add_n(neurons, "E", 0.1, -6.0)
        add_s(synapses, target_e[s], wm, 4.0)
        add_in(inputs, 72, wm, 4.0)
        add_in(inputs, 73, wm, 4.0)
        add_s(synapses, wm, used_e[s], 6.0)
        for i in range(nrec):
            add_s(synapses, wm, mem[s][i], 3.2)

        wae = add_n(neurons, "E", 0.1, -6.0)
        wai = add_n(neurons, "I", 0.1, -6.0)
        wbe = add_n(neurons, "E", 0.1, -6.0)
        wbi = add_n(neurons, "I", 0.1, -6.0)
        add_s(synapses, target_e[s], wae, 4.0)
        add_in(inputs, 72, wae, 4.0)
        add_s(synapses, target_e[s], wai, 4.0)
        add_in(inputs, 72, wai, 4.0)
        add_s(synapses, target_e[s], wbe, 4.0)
        add_in(inputs, 73, wbe, 4.0)
        add_s(synapses, target_e[s], wbi, 4.0)
        add_in(inputs, 73, wbi, 4.0)

        add_s(synapses, wae, v_app[s], 6.0)
        add_s(synapses, wbi, v_app[s], -8.0)
        add_s(synapses, wbe, v_av[s], 6.0)
        add_s(synapses, wai, v_av[s], -8.0)

    valid_app = [[], []]
    valid_av = [[], []]
    for side in range(2):
        has_e = [[], [], [], []]
        has_i = [[], [], [], []]
        for band in range(4):
            for val in range(2):
                he = add_n(neurons, "E", 0.1, -1.5)
                hi = add_n(neurons, "I", 0.1, -1.5)
                has_e[band].append(he)
                has_i[band].append(hi)

        for s in range(nslot):
            for val in range(2):
                if val == 0:
                    v_src = v_app[s]
                else:
                    v_src = v_av[s]

                b2 = add_n(neurons, "E", 0.1, -6.0)
                add_s(synapses, near2_e[side][s], b2, 4.0)
                add_s(synapses, v_src, b2, 4.0)
                add_s(synapses, b2, has_e[0][val], 4.0)
                add_s(synapses, b2, has_i[0][val], 4.0)

                b4 = add_n(neurons, "E", 0.1, -6.0)
                add_s(synapses, near4_e[side][s], b4, 4.0)
                add_s(synapses, v_src, b4, 4.0)
                add_s(synapses, b4, has_e[1][val], 4.0)
                add_s(synapses, b4, has_i[1][val], 4.0)

                b6 = add_n(neurons, "E", 0.1, -6.0)
                add_s(synapses, near6_e[side][s], b6, 4.0)
                add_s(synapses, near4_i[side][s], b6, -4.0)
                add_s(synapses, v_src, b6, 4.0)
                add_s(synapses, b6, has_e[2][val], 4.0)
                add_s(synapses, b6, has_i[2][val], 4.0)

                b8 = add_n(neurons, "E", 0.1, -6.0)
                add_s(synapses, near8_e[side][s], b8, 4.0)
                add_s(synapses, near6_i[side][s], b8, -4.0)
                add_s(synapses, v_src, b8, 4.0)
                add_s(synapses, b8, has_e[3][val], 4.0)
                add_s(synapses, b8, has_i[3][val], 4.0)

        for val in range(2):
            opp = 1 - val
            v2 = add_n(neurons, "E", 0.1, -2.0)
            add_s(synapses, has_e[0][val], v2, 4.0)
            add_s(synapses, has_i[0][opp], v2, -6.0)

            v46 = add_n(neurons, "E", 0.1, -7.5)
            add_s(synapses, ctx_e, v46, 3.0)
            add_s(synapses, has_e[1][val], v46, 3.0)
            add_s(synapses, has_e[2][val], v46, 3.0)
            add_s(synapses, has_i[0][0], v46, -6.0)
            add_s(synapses, has_i[0][1], v46, -6.0)
            add_s(synapses, has_i[1][opp], v46, -6.0)
            add_s(synapses, has_i[2][opp], v46, -6.0)

            v48 = add_n(neurons, "E", 0.1, -7.5)
            add_s(synapses, ctx_e, v48, 3.0)
            add_s(synapses, has_e[1][val], v48, 3.0)
            add_s(synapses, has_e[3][val], v48, 3.0)
            add_s(synapses, has_i[0][0], v48, -6.0)
            add_s(synapses, has_i[0][1], v48, -6.0)
            add_s(synapses, has_i[1][opp], v48, -6.0)
            add_s(synapses, has_i[2][0], v48, -6.0)
            add_s(synapses, has_i[2][1], v48, -6.0)
            add_s(synapses, has_i[3][opp], v48, -6.0)

            if val == 0:
                valid_app[side].append(v2)
                valid_app[side].append(v46)
                valid_app[side].append(v48)
            else:
                valid_av[side].append(v2)
                valid_av[side].append(v46)
                valid_av[side].append(v48)

    out_l = add_n(neurons, "E", 0.1, -6.0)
    out_r = add_n(neurons, "E", 0.1, -6.0)
    for idx in valid_app[0]:
        add_s(synapses, idx, out_l, 4.0)
    for idx in valid_av[1]:
        add_s(synapses, idx, out_l, 4.0)
    for idx in valid_app[1]:
        add_s(synapses, idx, out_r, 4.0)
    for idx in valid_av[0]:
        add_s(synapses, idx, out_r, 4.0)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [out_l, out_r],
    }