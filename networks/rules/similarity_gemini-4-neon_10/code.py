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
    nrec = 36
    nslots = 4

    left_rec = []
    right_rec = []
    left_only = []
    right_only = []
    for i in range(nrec):
        li = add_n(neurons, "E", 0.1, -1.5)
        add_i(inputs, i, li, 4.0)
        left_rec.append(li)

        ri = add_n(neurons, "E", 0.1, -1.5)
        add_i(inputs, 36 + i, ri, 4.0)
        right_rec.append(ri)

        loi = add_n(neurons, "I", 0.1, -1.5)
        add_i(inputs, i, loi, 5.0)
        add_i(inputs, 36 + i, loi, -8.0)
        left_only.append(loi)

        roi = add_n(neurons, "I", 0.1, -1.5)
        add_i(inputs, 36 + i, roi, 5.0)
        add_i(inputs, i, roi, -8.0)
        right_only.append(roi)

    cond_now = add_n(neurons, "E", 0.1, -3.0)
    for i in range(nrec):
        add_s(synapses, left_rec[i], cond_now, 1.0)
        add_s(synapses, left_only[i], cond_now, -10.0)
        add_s(synapses, right_only[i], cond_now, -10.0)
    add_i(inputs, 72, cond_now, -8.0)
    add_i(inputs, 73, cond_now, -8.0)

    cond_d1 = add_n(neurons, "E", 0.15, -2.0)
    add_s(synapses, cond_now, cond_d1, 3.0)
    add_i(inputs, 72, cond_d1, -8.0)
    add_i(inputs, 73, cond_d1, -8.0)

    cond_ready = add_n(neurons, "E", 0.1, -2.2)
    add_s(synapses, cond_d1, cond_ready, 4.0)
    add_i(inputs, 72, cond_ready, -8.0)
    add_i(inputs, 73, cond_ready, -8.0)

    out_seen = add_n(neurons, "E", 0.1, -2.0)
    reset_pulse = add_n(neurons, "E", 0.1, -2.0)
    reset_slot = add_n(neurons, "I", 0.1, -0.5)
    rst_d1 = add_n(neurons, "E", 0.15, -1.5)
    rst_seen = add_n(neurons, "I", 0.15, -1.5)

    add_s(synapses, out_seen, out_seen, 4.0)
    add_i(inputs, 72, out_seen, 8.0)
    add_i(inputs, 73, out_seen, 8.0)
    add_s(synapses, rst_seen, out_seen, -8.0)

    add_s(synapses, out_seen, reset_pulse, 4.0)
    add_i(inputs, 72, reset_pulse, -8.0)
    add_i(inputs, 73, reset_pulse, -8.0)

    add_s(synapses, reset_pulse, reset_slot, 3.0)
    add_s(synapses, reset_pulse, rst_d1, 3.0)
    add_s(synapses, rst_d1, rst_seen, 3.0)

    occ = []
    occ_i = []
    empty_i = []
    next_free = []
    exact_match = []
    sel_match = []
    sel_new = []
    active_slot = []
    write_en = []
    set_app = []
    rst_app = []
    set_ave = []
    rst_ave = []
    val_app = []
    val_ave = []
    val_app_i = []
    val_ave_i = []

    for m in range(nslots):
        occ.append(add_n(neurons, "E", 0.1, -2.0))
        occ_i.append(add_n(neurons, "I", 0.1, -0.5))
        empty_i.append(add_n(neurons, "I", 0.1, 1.5))
        if m == 0:
            next_free.append(add_n(neurons, "E", 0.1, 1.5))
        else:
            next_free.append(add_n(neurons, "E", 0.1, -1.5))
        exact_match.append(add_n(neurons, "E", 0.1, -7.5))
        sel_match.append(add_n(neurons, "E", 0.1, -3.5))
        sel_new.append(add_n(neurons, "E", 0.1, -3.5))
        active_slot.append(add_n(neurons, "E", 0.1, -2.0))
        write_en.append(add_n(neurons, "E", 0.1, -3.5))
        set_app.append(add_n(neurons, "E", 0.1, -4.0))
        rst_app.append(add_n(neurons, "I", 0.1, -4.0))
        set_ave.append(add_n(neurons, "E", 0.1, -4.0))
        rst_ave.append(add_n(neurons, "I", 0.1, -4.0))
        val_app.append(add_n(neurons, "E", 0.1, -2.0))
        val_ave.append(add_n(neurons, "E", 0.1, -2.0))
        val_app_i.append(add_n(neurons, "I", 0.1, -0.5))
        val_ave_i.append(add_n(neurons, "I", 0.1, -0.5))

    any_match_i = add_n(neurons, "I", 0.1, -0.5)
    any_active_i = add_n(neurons, "I", 0.1, -2.5)

    for m in range(nslots):
        add_s(synapses, occ[m], occ[m], 4.0)
        add_s(synapses, set_app[m], occ[m], 8.0)
        add_s(synapses, set_ave[m], occ[m], 8.0)

        add_s(synapses, occ[m], occ_i[m], 3.0)
        add_s(synapses, occ_i[m], empty_i[m], -4.0)

        add_s(synapses, occ_i[m], next_free[m], -4.0)
        if m > 0:
            add_s(synapses, occ[m - 1], next_free[m], 3.0)

        add_s(synapses, exact_match[m], any_match_i, 4.0)

        add_s(synapses, cond_ready, sel_match[m], 3.0)
        add_s(synapses, exact_match[m], sel_match[m], 3.0)
        add_s(synapses, any_active_i, sel_match[m], -8.0)

        add_s(synapses, cond_ready, sel_new[m], 3.0)
        add_s(synapses, next_free[m], sel_new[m], 3.0)
        add_s(synapses, any_match_i, sel_new[m], -8.0)
        add_s(synapses, any_active_i, sel_new[m], -8.0)

        add_s(synapses, active_slot[m], active_slot[m], 4.0)
        add_s(synapses, sel_match[m], active_slot[m], 8.0)
        add_s(synapses, sel_new[m], active_slot[m], 8.0)
        add_s(synapses, reset_slot, active_slot[m], -8.0)

        add_s(synapses, active_slot[m], any_active_i, 4.0)

        add_s(synapses, active_slot[m], write_en[m], 3.0)
        add_s(synapses, cond_now, write_en[m], 3.0)
        add_s(synapses, occ_i[m], write_en[m], -8.0)

        add_i(inputs, 72, set_app[m], 3.0)
        add_s(synapses, active_slot[m], set_app[m], 3.0)

        add_i(inputs, 73, rst_app[m], 3.0)
        add_s(synapses, active_slot[m], rst_app[m], 3.0)

        add_i(inputs, 73, set_ave[m], 3.0)
        add_s(synapses, active_slot[m], set_ave[m], 3.0)

        add_i(inputs, 72, rst_ave[m], 3.0)
        add_s(synapses, active_slot[m], rst_ave[m], 3.0)

        add_s(synapses, val_app[m], val_app[m], 4.0)
        add_s(synapses, set_app[m], val_app[m], 8.0)
        add_s(synapses, rst_app[m], val_app[m], -8.0)

        add_s(synapses, val_ave[m], val_ave[m], 4.0)
        add_s(synapses, set_ave[m], val_ave[m], 8.0)
        add_s(synapses, rst_ave[m], val_ave[m], -8.0)

        add_s(synapses, val_app[m], val_app_i[m], 3.0)
        add_s(synapses, val_ave[m], val_ave_i[m], 3.0)

    and_left = []
    and_right = []
    for m in range(nslots):
        row_al = []
        row_ar = []
        for i in range(nrec):
            mi = add_n(neurons, "E", 0.1, -3.0)
            add_s(synapses, mi, mi, 6.0)
            add_s(synapses, left_rec[i], mi, 2.2)
            add_s(synapses, write_en[m], mi, 2.2)

            ali = add_n(neurons, "E", 0.1, -6.0)
            add_s(synapses, left_rec[i], ali, 4.0)
            add_s(synapses, mi, ali, 4.0)
            add_s(synapses, ali, exact_match[m], 1.5)
            row_al.append(ali)

            ari = add_n(neurons, "E", 0.1, -6.0)
            add_s(synapses, right_rec[i], ari, 4.0)
            add_s(synapses, mi, ari, 4.0)
            row_ar.append(ari)

        and_left.append(row_al)
        and_right.append(row_ar)

    side_recs = [left_rec, right_rec]
    side_ands = [and_left, and_right]
    side_app_list = []
    side_ave_list = []

    for s in range(2):
        recs = side_recs[s]
        ands = side_ands[s]

        q_parts = []
        for k in range(3):
            qk = add_n(neurons, "I", 0.1, -float(k))
            for i in range(nrec):
                add_s(synapses, recs[i], qk, 0.25)
            q_parts.append(qk)

        has_q = add_n(neurons, "E", 0.15, -1.5)
        for i in range(nrec):
            add_s(synapses, recs[i], has_q, 1.5)

        i2_app = []
        i2_ave = []
        i4_app = []
        i4_ave = []
        i7 = []

        for m in range(nslots):
            n2a = add_n(neurons, "E", 0.1, -7.35)
            n2v = add_n(neurons, "E", 0.1, -7.35)
            n4a = add_n(neurons, "E", 0.1, -3.15)
            n4v = add_n(neurons, "E", 0.1, -3.15)
            n7 = add_n(neurons, "E", 0.1, -0.85)

            for i in range(nrec):
                am = ands[m][i]
                add_s(synapses, am, n2a, 4.2)
                add_s(synapses, am, n2v, 4.2)
                add_s(synapses, am, n4a, 4.2)
                add_s(synapses, am, n4v, 4.2)
                add_s(synapses, am, n7, 4.2)

            for k in range(3):
                qk = q_parts[k]
                add_s(synapses, qk, n2a, -8.4)
                add_s(synapses, qk, n2v, -8.4)
                add_s(synapses, qk, n4a, -8.4)
                add_s(synapses, qk, n4v, -8.4)
                add_s(synapses, qk, n7, -8.4)

            add_s(synapses, val_ave_i[m], n2a, -12.0)
            add_s(synapses, empty_i[m], n2a, -12.0)

            add_s(synapses, val_app_i[m], n2v, -12.0)
            add_s(synapses, empty_i[m], n2v, -12.0)

            add_s(synapses, val_ave_i[m], n4a, -12.0)
            add_s(synapses, empty_i[m], n4a, -12.0)

            add_s(synapses, val_app_i[m], n4v, -12.0)
            add_s(synapses, empty_i[m], n4v, -12.0)

            add_s(synapses, has_q, n7, 4.0)
            add_s(synapses, empty_i[m], n7, -12.0)

            i2_app.append(n2a)
            i2_ave.append(n2v)
            i4_app.append(n4a)
            i4_ave.append(n4v)
            i7.append(n7)

        has_i2_app = add_n(neurons, "E", 0.1, -1.0)
        has_i2_ave = add_n(neurons, "E", 0.1, -1.0)
        c2_ge2 = add_n(neurons, "I", 0.1, -3.5)
        has_i4_app = add_n(neurons, "E", 0.1, -1.0)
        has_i4_ave = add_n(neurons, "E", 0.1, -1.0)
        c7_ge2 = add_n(neurons, "I", 0.1, -3.5)

        for m in range(nslots):
            add_s(synapses, i2_app[m], has_i2_app, 2.5)
            add_s(synapses, i2_ave[m], has_i2_ave, 2.5)
            add_s(synapses, i2_app[m], c2_ge2, 2.5)
            add_s(synapses, i2_ave[m], c2_ge2, 2.5)
            add_s(synapses, i4_app[m], has_i4_app, 2.5)
            add_s(synapses, i4_ave[m], has_i4_ave, 2.5)
            add_s(synapses, i7[m], c7_ge2, 2.5)

        side_a_app = add_n(neurons, "E", 0.1, -1.0)
        add_s(synapses, has_i2_app, side_a_app, 2.5)
        add_s(synapses, c2_ge2, side_a_app, -5.0)

        side_a_ave = add_n(neurons, "E", 0.1, -1.0)
        add_s(synapses, has_i2_ave, side_a_ave, 2.5)
        add_s(synapses, c2_ge2, side_a_ave, -5.0)

        side_b_app = add_n(neurons, "E", 0.1, -3.5)
        add_i(inputs, 74, side_b_app, 2.5)
        add_s(synapses, has_i4_app, side_b_app, 2.5)
        add_s(synapses, c7_ge2, side_b_app, -5.0)

        side_b_ave = add_n(neurons, "E", 0.1, -3.5)
        add_i(inputs, 74, side_b_ave, 2.5)
        add_s(synapses, has_i4_ave, side_b_ave, 2.5)
        add_s(synapses, c7_ge2, side_b_ave, -5.0)

        side_app = add_n(neurons, "E", 0.1, -1.0)
        add_s(synapses, side_a_app, side_app, 2.5)
        add_s(synapses, side_b_app, side_app, 2.5)

        side_ave = add_n(neurons, "E", 0.1, -1.0)
        add_s(synapses, side_a_ave, side_ave, 2.5)
        add_s(synapses, side_b_ave, side_ave, 2.5)

        side_app_list.append(side_app)
        side_ave_list.append(side_ave)

    out_left = add_n(neurons, "E", 0.1, -3.5)
    add_s(synapses, side_app_list[0], out_left, 2.5)
    add_s(synapses, side_ave_list[1], out_left, 2.5)

    out_right = add_n(neurons, "E", 0.1, -3.5)
    add_s(synapses, side_app_list[1], out_right, 2.5)
    add_s(synapses, side_ave_list[0], out_right, 2.5)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [out_left, out_right],
    }