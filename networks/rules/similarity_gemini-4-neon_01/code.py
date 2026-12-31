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

    num_rec = 36
    num_slots = 4

    neg_one = add_neuron(neurons, "I", 0.1, 2.0)

    keep_timer = add_neuron(neurons, "E", 0.4, -0.5)
    buf_hold = add_neuron(neurons, "E", 0.1, -2.4)
    for port in range(72):
        add_inp(inputs, port, keep_timer, 3.0)
        add_inp(inputs, port, buf_hold, 3.0)
    add_inp(inputs, 72, keep_timer, 10.0)
    add_inp(inputs, 73, keep_timer, 10.0)
    add_inp(inputs, 72, buf_hold, 10.0)
    add_inp(inputs, 73, buf_hold, 10.0)
    add_syn(synapses, keep_timer, buf_hold, 10.0)

    buf = []
    for j in range(num_rec):
        nid = add_neuron(neurons, "E", 0.1, -5.5)
        buf.append(nid)
        add_syn(synapses, nid, nid, 4.5)
        add_syn(synapses, buf_hold, nid, 4.5)
        add_inp(inputs, j, nid, 5.0)

    xr = []
    for j in range(num_rec):
        nid = add_neuron(neurons, "E", 0.1, -3.2)
        xr.append(nid)
        add_inp(inputs, 36 + j, nid, 8.0)

    mem = []
    for s in range(num_slots):
        row = []
        for j in range(num_rec):
            nid = add_neuron(neurons, "E", 0.1, -7.0)
            row.append(nid)
        mem.append(row)

    used_pre = []
    used = []
    used_i = []
    next_slot = []
    exact_match = []
    target_slot = []
    set_val = []
    clr_val = []
    val_app = []
    val_app_i = []
    val_av = []

    next_biases = [1.5, -1.5, -4.5, -7.5]
    for s in range(num_slots):
        used_pre.append(add_neuron(neurons, "E", 0.1, -5.5))
        used.append(add_neuron(neurons, "E", 0.1, -3.0))
        used_i.append(add_neuron(neurons, "I", 0.1, -0.5))
        next_slot.append(add_neuron(neurons, "E", 0.1, next_biases[s]))
        exact_match.append(add_neuron(neurons, "E", 0.1, -7.5))
        target_slot.append(add_neuron(neurons, "E", 0.1, -0.5))
        set_val.append(add_neuron(neurons, "E", 0.1, -4.5))
        clr_val.append(add_neuron(neurons, "I", 0.1, -4.5))
        val_app.append(add_neuron(neurons, "E", 0.1, -2.5))
        val_app_i.append(add_neuron(neurons, "I", 0.1, -0.5))
        val_av.append(add_neuron(neurons, "E", 0.1, -1.5))

    any_exact_i = add_neuron(neurons, "I", 0.1, -0.5)

    for s in range(num_slots):
        for j in range(num_rec):
            mid = mem[s][j]
            add_syn(synapses, mid, mid, 12.0)
            add_syn(synapses, next_slot[s], mid, 3.2)
            add_syn(synapses, buf[j], mid, 3.2)
            add_inp(inputs, 72, mid, 3.2)
            add_inp(inputs, 73, mid, 3.2)

        add_syn(synapses, used_pre[s], used_pre[s], 10.0)
        add_syn(synapses, next_slot[s], used_pre[s], 4.0)
        add_inp(inputs, 72, used_pre[s], 4.0)
        add_inp(inputs, 73, used_pre[s], 4.0)

        add_syn(synapses, used[s], used[s], 12.0)
        add_syn(synapses, used_pre[s], used[s], 4.5)
        add_inp(inputs, 72, used[s], -8.0)
        add_inp(inputs, 73, used[s], -8.0)

        add_syn(synapses, used[s], used_i[s], 2.0)

        add_syn(synapses, used_i[s], next_slot[s], -4.0)
        add_syn(synapses, any_exact_i, next_slot[s], -4.0)
        if s == 1:
            add_syn(synapses, used[0], next_slot[s], 4.0)
        elif s >= 2:
            for prev in range(s):
                add_syn(synapses, used[prev], next_slot[s], 3.0)

        add_syn(synapses, used[s], exact_match[s], 2.5)
        add_syn(synapses, exact_match[s], any_exact_i, 2.0)

        add_syn(synapses, next_slot[s], target_slot[s], 2.0)
        add_syn(synapses, exact_match[s], target_slot[s], 2.0)

        add_syn(synapses, target_slot[s], set_val[s], 3.0)
        add_inp(inputs, 72, set_val[s], 3.0)

        add_syn(synapses, target_slot[s], clr_val[s], 3.0)
        add_inp(inputs, 73, clr_val[s], 3.0)

        add_syn(synapses, val_app[s], val_app[s], 5.0)
        add_syn(synapses, set_val[s], val_app[s], 10.0)
        add_syn(synapses, clr_val[s], val_app[s], -10.0)

        add_syn(synapses, val_app[s], val_app_i[s], 2.0)
        add_syn(synapses, used[s], val_av[s], 3.0)
        add_syn(synapses, val_app_i[s], val_av[s], -4.0)

    and_l = []
    and_r = []
    for s in range(num_slots):
        row_l = []
        row_r = []
        for j in range(num_rec):
            al = add_neuron(neurons, "E", 0.1, -6.0)
            add_syn(synapses, buf[j], al, 4.0)
            add_syn(synapses, mem[s][j], al, 4.0)
            add_syn(synapses, al, exact_match[s], 1.1)
            row_l.append(al)

            ar = add_neuron(neurons, "E", 0.1, -6.0)
            add_syn(synapses, xr[j], ar, 4.0)
            add_syn(synapses, mem[s][j], ar, 4.0)
            row_r.append(ar)
        and_l.append(row_l)
        and_r.append(row_r)

    cnt_l = []
    cnt_r = []
    inv_12 = 1.0 / 12.0
    for c in range(3):
        cl = add_neuron(neurons, "I", 0.1, 0.0)
        cr = add_neuron(neurons, "I", 0.1, 0.0)
        for j in range(num_rec):
            add_syn(synapses, buf[j], cl, inv_12)
            add_syn(synapses, xr[j], cr, inv_12)
        cnt_l.append(cl)
        cnt_r.append(cr)

    side_ands = [and_l, and_r]
    side_cnts = [cnt_l, cnt_r]
    win_app = [[], []]
    win_av = [[], []]

    for side in range(2):
        le2 = []
        le4 = []
        le6 = []
        for s in range(num_slots):
            n2 = add_neuron(neurons, "E", 0.1, -5.75)
            n4 = add_neuron(neurons, "E", 0.1, -3.75)
            n6 = add_neuron(neurons, "E", 0.1, 1.25)
            add_syn(synapses, neg_one, n2, -3.0)
            for j in range(num_rec):
                src_a = side_ands[side][s][j]
                add_syn(synapses, src_a, n2, 5.0)
                add_syn(synapses, src_a, n4, 5.0)
                add_syn(synapses, src_a, n6, 5.0)
            for c in range(3):
                src_c = side_cnts[side][c]
                add_syn(synapses, src_c, n2, -10.0)
                add_syn(synapses, src_c, n4, -10.0)
                add_syn(synapses, src_c, n6, -10.0)
            le2.append(n2)
            le4.append(n4)
            le6.append(n6)

        ge2_2 = add_neuron(neurons, "I", 0.1, -4.5)
        ge1_2 = add_neuron(neurons, "I", 0.1, -1.5)
        ge2_6 = add_neuron(neurons, "I", 0.1, -4.5)
        for s in range(num_slots):
            add_syn(synapses, le2[s], ge2_2, 3.0)
            add_syn(synapses, le2[s], ge1_2, 3.0)
            add_syn(synapses, le6[s], ge2_6, 3.0)

        for s in range(num_slots):
            wca = add_neuron(neurons, "E", 0.1, -5.5)
            add_syn(synapses, le2[s], wca, 4.0)
            add_syn(synapses, val_app[s], wca, 4.0)
            add_syn(synapses, ge2_2, wca, -6.0)
            win_app[side].append(wca)

            wcv = add_neuron(neurons, "E", 0.1, -5.5)
            add_syn(synapses, le2[s], wcv, 4.0)
            add_syn(synapses, val_av[s], wcv, 4.0)
            add_syn(synapses, ge2_2, wcv, -6.0)
            win_av[side].append(wcv)

            wfa = add_neuron(neurons, "E", 0.1, -7.0)
            add_syn(synapses, le4[s], wfa, 3.0)
            add_syn(synapses, val_app[s], wfa, 3.0)
            add_inp(inputs, 74, wfa, 3.0)
            add_syn(synapses, ge1_2, wfa, -6.0)
            add_syn(synapses, ge2_6, wfa, -6.0)
            win_app[side].append(wfa)

            wfv = add_neuron(neurons, "E", 0.1, -7.0)
            add_syn(synapses, le4[s], wfv, 3.0)
            add_syn(synapses, val_av[s], wfv, 3.0)
            add_inp(inputs, 74, wfv, 3.0)
            add_syn(synapses, ge1_2, wfv, -6.0)
            add_syn(synapses, ge2_6, wfv, -6.0)
            win_av[side].append(wfv)

    out_l = add_neuron(neurons, "E", 0.1, -5.5)
    out_r = add_neuron(neurons, "E", 0.1, -5.5)
    for k in range(len(win_app[0])):
        add_syn(synapses, win_app[0][k], out_l, 4.0)
        add_syn(synapses, win_av[1][k], out_l, 4.0)
        add_syn(synapses, win_app[1][k], out_r, 4.0)
        add_syn(synapses, win_av[0][k], out_r, 4.0)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [out_l, out_r],
    }