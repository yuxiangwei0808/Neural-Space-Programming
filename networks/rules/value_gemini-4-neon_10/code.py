def add_neuron(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": tau, "bias": bias})
    return idx


def build():
    neurons = []
    synapses = []
    inputs = []

    n_rec = 36
    n_slots = 4
    tau = 0.1

    buf = []
    for i in range(n_rec):
        nid = add_neuron(neurons, "E", tau, -2.0)
        buf.append(nid)
        synapses.append([nid, nid, 4.0])
        inputs.append([i, nid, 12.0])
        inputs.append([i + n_rec, nid, 12.0])
        for j in range(n_rec):
            if j != i:
                inputs.append([j, nid, -1.6])

    pat = []
    for m in range(n_slots):
        row = []
        for i in range(n_rec):
            nid = add_neuron(neurons, "E", tau, -7.0)
            row.append(nid)
            synapses.append([nid, nid, 9.0])
            synapses.append([buf[i], nid, 3.0])
            inputs.append([72, nid, 3.0])
            inputs.append([73, nid, 3.0])
        pat.append(row)

    used_e = []
    used_i = []
    for m in range(n_slots):
        ue = add_neuron(neurons, "E", tau, -5.0)
        ui = add_neuron(neurons, "I", tau, -0.5)
        used_e.append(ue)
        used_i.append(ui)
        synapses.append([ue, ue, 7.0])
        inputs.append([72, ue, 4.0])
        inputs.append([73, ue, 4.0])
        synapses.append([ue, ui, 2.0])

    v_app_e = []
    v_app_i = []
    v_av_e = []
    v_av_i = []
    r_app = []
    r_av = []
    for m in range(n_slots):
        ra = add_neuron(neurons, "I", tau, -5.0)
        rv = add_neuron(neurons, "I", tau, -5.0)
        vae = add_neuron(neurons, "E", tau, -3.0)
        vai = add_neuron(neurons, "I", tau, -0.5)
        vve = add_neuron(neurons, "E", tau, -3.0)
        vvi = add_neuron(neurons, "I", tau, -0.5)
        r_app.append(ra)
        r_av.append(rv)
        v_app_e.append(vae)
        v_app_i.append(vai)
        v_av_e.append(vve)
        v_av_i.append(vvi)

        inputs.append([73, ra, 4.0])
        inputs.append([72, rv, 4.0])

        synapses.append([vae, vae, 6.0])
        synapses.append([ra, vae, -12.0])
        inputs.append([72, vae, 2.5])
        synapses.append([vae, vai, 2.0])

        synapses.append([vve, vve, 6.0])
        synapses.append([rv, vve, -12.0])
        inputs.append([73, vve, 2.5])
        synapses.append([vve, vvi, 2.0])

    q_side = []
    and_side = []
    for s in range(2):
        offset = s * n_rec
        q_list = []
        for i in range(n_rec):
            qid = add_neuron(neurons, "I", tau, -2.0)
            q_list.append(qid)
            inputs.append([offset + i, qid, 5.0])
        q_side.append(q_list)

        a_slots = []
        for m in range(n_slots):
            a_row = []
            for i in range(n_rec):
                aid = add_neuron(neurons, "E", tau, -5.0)
                a_row.append(aid)
                synapses.append([pat[m][i], aid, 4.0])
                inputs.append([offset + i, aid, 3.0])
            a_slots.append(a_row)
        and_side.append(a_slots)

    free_on = []
    match_slot = []
    sel = []
    for m in range(n_slots):
        if m == 0:
            fid = add_neuron(neurons, "E", tau, -1.4)
        else:
            fid = add_neuron(neurons, "E", tau, -5.4)
            synapses.append([used_e[m - 1], fid, 4.0])
        synapses.append([used_i[m], fid, -8.0])
        for j in range(n_rec):
            inputs.append([j, fid, 0.5])
        free_on.append(fid)

        mid = add_neuron(neurons, "E", tau, -7.5)
        for i in range(n_rec):
            synapses.append([and_side[0][m][i], mid, 1.6])
        match_slot.append(mid)

        sid = add_neuron(neurons, "E", tau, -2.0)
        synapses.append([sid, sid, 4.0])
        synapses.append([fid, sid, 12.0])
        synapses.append([mid, sid, 12.0])
        for j in range(n_rec):
            inputs.append([j, sid, -1.0])
        sel.append(sid)

        for i in range(n_rec):
            synapses.append([sid, pat[m][i], 3.0])
        synapses.append([sid, used_e[m], 4.0])
        synapses.append([sid, r_app[m], 4.0])
        synapses.append([sid, r_av[m], 4.0])
        synapses.append([sid, v_app_e[m], 2.5])
        synapses.append([sid, v_av_e[m], 2.5])

    thresh_biases = [-8.0, -6.5, -6.5]
    thresh_w_same = [1.5, 8.0, 12.0]
    ev_biases = [-2.0, -6.0, -6.0]
    dale_types = ["E", "I"]

    ev_side = []
    for s in range(2):
        match_grid = []
        for m in range(n_slots):
            m_val = []
            for v in range(2):
                m_thr = []
                for t in range(3):
                    pair = []
                    for d_idx in range(2):
                        nid = add_neuron(neurons, dale_types[d_idx], tau, thresh_biases[t])
                        for i in range(n_rec):
                            synapses.append([and_side[s][m][i], nid, 4.0])
                            synapses.append([q_side[s][i], nid, -2.0])
                        if v == 0:
                            synapses.append([v_app_e[m], nid, thresh_w_same[t]])
                            synapses.append([v_av_i[m], nid, -12.0])
                        else:
                            synapses.append([v_av_e[m], nid, thresh_w_same[t]])
                            synapses.append([v_app_i[m], nid, -12.0])
                        pair.append(nid)
                    m_thr.append(pair)
                m_val.append(m_thr)
            match_grid.append(m_val)

        s_ev = []
        for v in range(2):
            v_ev = []
            other_v = 1 - v
            for t in range(3):
                eid = add_neuron(neurons, "E", tau, ev_biases[t])
                for m in range(n_slots):
                    synapses.append([match_grid[m][v][t][0], eid, 4.0])
                    synapses.append([match_grid[m][other_v][t][1], eid, -10.0])
                v_ev.append(eid)
            s_ev.append(v_ev)
        ev_side.append(s_ev)

    outputs = []
    for choice in range(2):
        out_id = add_neuron(neurons, "E", tau, -1.0)
        outputs.append(out_id)
        if choice == 0:
            v_left = 0
            v_right = 1
        else:
            v_left = 1
            v_right = 0

        go_conf = add_neuron(neurons, "E", tau, -6.0)
        synapses.append([ev_side[0][v_left][0], go_conf, 4.0])
        synapses.append([ev_side[1][v_right][0], go_conf, 4.0])
        synapses.append([go_conf, out_id, 4.0])

        for tl in range(1, 3):
            for tr in range(1, 3):
                go_ctx = add_neuron(neurons, "E", tau, -8.0)
                synapses.append([ev_side[0][v_left][tl], go_ctx, 3.5])
                synapses.append([ev_side[1][v_right][tr], go_ctx, 3.5])
                inputs.append([74, go_ctx, 3.5])
                synapses.append([go_ctx, out_id, 4.0])

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": outputs,
    }