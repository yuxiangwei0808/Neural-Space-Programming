def build():
    neurons = []
    synapses = []
    inputs = []

    def add_n(ntype, tau, bias):
        neurons.append({"type": ntype, "tau": tau, "bias": bias})
        return len(neurons) - 1

    def add_s(src, dst, w):
        synapses.append([src, dst, w])

    def add_i(port, dst, w):
        inputs.append([port, dst, w])

    n_rec = 36
    n_slots = 4

    i_one = add_n("I", 0.1, 4.0)
    ctx = add_n("E", 0.1, -3.0)
    add_i(74, ctx, 10.0)

    l_in = []
    r_in = []
    x_l = []
    lr_and = []
    buf = []
    for i in range(n_rec):
        li = add_n("E", 0.1, -3.5)
        ri = add_n("E", 0.1, -3.5)
        xi = add_n("E", 0.1, -3.5)
        ai = add_n("E", 0.1, -8.0)
        bi = add_n("E", 0.1, -6.5)
        l_in.append(li)
        r_in.append(ri)
        x_l.append(xi)
        lr_and.append(ai)
        buf.append(bi)
        add_i(i, li, 10.0)
        add_i(36 + i, ri, 10.0)
        add_i(i, xi, 10.0)
        add_s(li, ai, 6.0)
        add_s(ri, ai, 6.0)

    i_sum_l = []
    for j in range(3):
        n = add_n("I", 0.1, 0.0)
        i_sum_l.append(n)
        for i in range(n_rec):
            add_s(l_in[i], n, 0.0625)

    i_nx_l = []
    i_nx_r = []
    for j in range(4):
        nl = add_n("I", 0.1, 0.0)
        nr = add_n("I", 0.1, 0.0)
        i_nx_l.append(nl)
        i_nx_r.append(nr)
        for i in range(n_rec):
            add_s(x_l[i], nl, 0.0625)
            add_s(r_in[i], nr, 0.0625)

    bilat_ok = add_n("E", 0.1, -1.5)
    for i in range(n_rec):
        add_s(lr_and[i], bilat_ok, 5.0)
    for j in range(3):
        add_s(i_sum_l[j], bilat_ok, -12.0)
        add_s(i_nx_r[j], bilat_ok, -12.0)

    i_keep_buf = add_n("I", 0.5, 0.0)
    i_timeout_buf = add_n("I", 0.1, 2.6)
    add_s(i_keep_buf, i_timeout_buf, -12.0)

    lat_pos = add_n("E", 0.1, -6.0)
    lat_neg = add_n("E", 0.1, -6.0)
    lat_any = add_n("E", 0.1, -6.0)
    add_i(72, lat_pos, 8.0)
    add_i(73, lat_neg, 8.0)
    add_i(72, lat_any, 8.0)
    add_i(73, lat_any, 8.0)
    add_s(lat_pos, lat_pos, 8.0)
    add_s(lat_neg, lat_neg, 8.0)
    add_s(lat_any, lat_any, 8.0)

    add_s(bilat_ok, i_keep_buf, 2.0)
    add_s(lat_any, i_keep_buf, 2.0)

    i_port_out = add_n("I", 0.1, -2.0)
    add_i(72, i_port_out, 10.0)
    add_i(73, i_port_out, 10.0)

    commit_occ = add_n("E", 0.1, -2.0)
    add_s(lat_any, commit_occ, 6.0)
    add_s(i_port_out, commit_occ, -12.0)

    timer_clear = add_n("E", 0.3, 0.0)
    add_s(commit_occ, timer_clear, 1.0)

    i_clear_trial = add_n("I", 0.1, -6.5)
    add_s(timer_clear, i_clear_trial, 10.0)

    add_s(i_clear_trial, lat_pos, -12.0)
    add_s(i_clear_trial, lat_neg, -12.0)
    add_s(i_clear_trial, lat_any, -12.0)

    for i in range(n_rec):
        bi = buf[i]
        add_s(bi, bi, 8.0)
        add_s(l_in[i], bi, 3.0)
        add_s(r_in[i], bi, 3.0)
        add_s(bilat_ok, bi, 3.0)
        add_s(i_clear_trial, bi, -12.0)
        add_s(i_timeout_buf, bi, -12.0)
        add_s(bi, x_l[i], 6.0)

    mem = []
    occ = []
    i_occ = []
    val_pos = []
    val_neg = []
    i_clr_pos = []
    i_clr_neg = []
    cand_slot = []
    target = []
    le2_l = []
    le4_l = []
    le6_l = []
    le2_r = []
    le4_r = []
    le6_r = []

    for s in range(n_slots):
        ms = []
        for i in range(n_rec):
            ms.append(add_n("E", 0.1, -6.0))
        mem.append(ms)
        occ.append(add_n("E", 0.1, -6.0))
        i_occ.append(add_n("I", 0.1, -2.0))
        val_pos.append(add_n("E", 0.1, -6.0))
        val_neg.append(add_n("E", 0.1, -6.0))
        i_clr_pos.append(add_n("I", 0.1, -8.0))
        i_clr_neg.append(add_n("I", 0.1, -8.0))
        cand_slot.append(add_n("E", 0.1, -2.0))
        target.append(add_n("E", 0.1, -6.0))
        le2_l.append(add_n("E", 0.1, -8.0))
        le4_l.append(add_n("E", 0.1, -8.0))
        le6_l.append(add_n("E", 0.1, -8.0))
        le2_r.append(add_n("E", 0.1, -8.0))
        le4_r.append(add_n("E", 0.1, -8.0))
        le6_r.append(add_n("E", 0.1, -8.0))

    i_any_match = add_n("I", 0.1, -2.0)
    for s in range(n_slots):
        add_s(le2_l[s], i_any_match, 6.0)

    fe_biases = [2.0, -2.0, -6.0, -7.0]
    fe_inhib = [-6.0, -6.0, -10.0, -12.0]
    fe_pos_w = [0.0, 4.0, 4.0, 3.0]
    first_empty = []
    for s in range(n_slots):
        fe = add_n("E", 0.1, fe_biases[s])
        first_empty.append(fe)
        for prev in range(s):
            add_s(occ[prev], fe, fe_pos_w[s])
        add_s(i_occ[s], fe, fe_inhib[s])
        add_s(i_any_match, fe, fe_inhib[s])

    for s in range(n_slots):
        add_s(le2_l[s], cand_slot[s], 6.0)
        add_s(first_empty[s], cand_slot[s], 6.0)

        ts = target[s]
        add_i(72, ts, 4.0)
        add_i(73, ts, 4.0)
        add_s(ts, ts, 8.0)
        add_s(cand_slot[s], ts, 4.0)
        add_s(i_clear_trial, ts, -12.0)

        os = occ[s]
        add_s(os, os, 8.0)
        add_s(ts, os, 4.0)
        add_s(commit_occ, os, 4.0)
        add_s(os, i_occ[s], 6.0)

        add_s(ts, i_clr_pos[s], 6.0)
        add_s(lat_neg, i_clr_pos[s], 6.0)
        add_s(ts, i_clr_neg[s], 6.0)
        add_s(lat_pos, i_clr_neg[s], 6.0)

        vp = val_pos[s]
        add_s(vp, vp, 8.0)
        add_s(ts, vp, 4.0)
        add_s(lat_pos, vp, 4.0)
        add_s(i_clr_pos[s], vp, -12.0)

        vn = val_neg[s]
        add_s(vn, vn, 8.0)
        add_s(ts, vn, 4.0)
        add_s(lat_neg, vn, 4.0)
        add_s(i_clr_neg[s], vn, -12.0)

        for i in range(n_rec):
            msi = mem[s][i]
            add_s(msi, msi, 8.0)
            add_s(ts, msi, 4.0)
            add_s(buf[i], msi, 4.0)

            ml = add_n("E", 0.1, -8.0)
            add_s(x_l[i], ml, 6.0)
            add_s(msi, ml, 6.0)
            add_s(ml, le2_l[s], 6.0)
            add_s(ml, le4_l[s], 6.0)
            add_s(ml, le6_l[s], 6.0)

            mr = add_n("E", 0.1, -8.0)
            add_s(r_in[i], mr, 6.0)
            add_s(msi, mr, 6.0)
            add_s(mr, le2_r[s], 6.0)
            add_s(mr, le4_r[s], 6.0)
            add_s(mr, le6_r[s], 6.0)

        for j in range(4):
            add_s(i_nx_l[j], le2_l[s], -12.0)
            add_s(i_nx_l[j], le4_l[s], -12.0)
            add_s(i_nx_l[j], le6_l[s], -12.0)
            add_s(i_nx_r[j], le2_r[s], -12.0)
            add_s(i_nx_r[j], le4_r[s], -12.0)
            add_s(i_nx_r[j], le6_r[s], -12.0)

        add_s(os, le2_l[s], 10.0)
        add_s(os, le4_l[s], 10.0)
        add_s(os, le6_l[s], 10.0)
        add_s(os, le2_r[s], 10.0)
        add_s(os, le4_r[s], 10.0)
        add_s(os, le6_r[s], 10.0)

        add_s(i_one, le2_l[s], -12.0)
        add_s(i_one, le2_r[s], -12.0)
        add_s(i_one, le4_l[s], -6.0)
        add_s(i_one, le4_r[s], -6.0)

    def build_side(le2_list, le4_list, le6_list):
        i_any_le2 = add_n("I", 0.1, -2.0)
        i_multi_le6 = add_n("I", 0.1, -8.0)
        s_near_pos = add_n("E", 0.1, -2.0)
        s_near_neg = add_n("E", 0.1, -2.0)
        s_far_pos = add_n("E", 0.1, -7.0)
        s_far_neg = add_n("E", 0.1, -7.0)

        add_s(ctx, s_far_pos, 5.0)
        add_s(ctx, s_far_neg, 5.0)
        add_s(i_any_le2, s_far_pos, -12.0)
        add_s(i_any_le2, s_far_neg, -12.0)
        add_s(i_multi_le6, s_far_pos, -12.0)
        add_s(i_multi_le6, s_far_neg, -12.0)

        for s in range(n_slots):
            add_s(le2_list[s], i_any_le2, 6.0)
            add_s(le6_list[s], i_multi_le6, 6.0)

            np = add_n("E", 0.1, -8.0)
            nn = add_n("E", 0.1, -8.0)
            inp = add_n("I", 0.1, -8.0)
            inn = add_n("I", 0.1, -8.0)
            fp = add_n("E", 0.1, -8.0)
            fn = add_n("E", 0.1, -8.0)

            add_s(le2_list[s], np, 6.0)
            add_s(val_pos[s], np, 6.0)
            add_s(le2_list[s], inp, 6.0)
            add_s(val_pos[s], inp, 6.0)

            add_s(le2_list[s], nn, 6.0)
            add_s(val_neg[s], nn, 6.0)
            add_s(le2_list[s], inn, 6.0)
            add_s(val_neg[s], inn, 6.0)

            add_s(le4_list[s], fp, 6.0)
            add_s(val_pos[s], fp, 6.0)
            add_s(le4_list[s], fn, 6.0)
            add_s(val_neg[s], fn, 6.0)

            add_s(np, s_near_pos, 6.0)
            add_s(inn, s_near_pos, -12.0)
            add_s(nn, s_near_neg, 6.0)
            add_s(inp, s_near_neg, -12.0)

            add_s(fp, s_far_pos, 5.0)
            add_s(fn, s_far_neg, 5.0)

        return (s_near_pos, s_near_neg, s_far_pos, s_far_neg)

    snp_l, snn_l, sfp_l, sfn_l = build_side(le2_l, le4_l, le6_l)
    snp_r, snn_r, sfp_r, sfn_r = build_side(le2_r, le4_r, le6_r)

    out_l = add_n("E", 0.1, -8.0)
    out_r = add_n("E", 0.1, -8.0)

    add_s(snp_l, out_l, 6.0)
    add_s(sfp_l, out_l, 6.0)
    add_s(snn_r, out_l, 6.0)
    add_s(sfn_r, out_l, 6.0)

    add_s(snp_r, out_r, 6.0)
    add_s(sfp_r, out_r, 6.0)
    add_s(snn_l, out_r, 6.0)
    add_s(sfn_l, out_r, 6.0)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [out_l, out_r],
    }