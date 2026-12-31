def add_n(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": tau, "bias": bias})
    return idx


def add_s(synapses, src, dst, w):
    synapses.append([src, dst, w])


def add_in(inputs, port, dst, w):
    inputs.append([port, dst, w])


def build_side(neurons, synapses, inputs, coinc_s, in_neg, stim_on, v_pos, v_neg):
    thresh_specs = [
        (1, -7.6, 0.0),
        (2, -5.8, 0.0),
        (3, -4.0, 0.0),
        (4, -2.2, 0.0),
        (6, -2.6, 4.0),
        (8, -3.0, 8.0),
    ]
    d_le = {}
    for spec in thresh_specs:
        th = spec[0]
        b = spec[1]
        ws = spec[2]
        row = []
        for j in range(4):
            dn = add_n(neurons, "E", 0.1, b)
            for i in range(36):
                add_s(synapses, coinc_s[j][i], dn, 3.6)
                add_s(synapses, in_neg[i], dn, -1.8)
            if ws > 0.0:
                add_s(synapses, stim_on, dn, ws)
            row.append(dn)
        d_le[th] = row

    dp = {}
    dn_map = {}
    for th in [1, 2, 4, 6, 8]:
        prow = []
        nrow = []
        for j in range(4):
            pnode = add_n(neurons, "E", 0.1, -4.5)
            add_s(synapses, d_le[th][j], pnode, 4.0)
            add_s(synapses, v_pos[j], pnode, 4.0)
            prow.append(pnode)

            nnode = add_n(neurons, "E", 0.1, -4.5)
            add_s(synapses, d_le[th][j], nnode, 4.0)
            add_s(synapses, v_neg[j], nnode, 4.0)
            nrow.append(nnode)
        dp[th] = prow
        dn_map[th] = nrow

    has_pos1 = add_n(neurons, "E", 0.1, -1.0)
    has_neg1 = add_n(neurons, "E", 0.1, -1.0)
    has_pos1_i = add_n(neurons, "I", 0.1, -1.0)
    has_neg1_i = add_n(neurons, "I", 0.1, -1.0)
    any_le1_i = add_n(neurons, "I", 0.1, -1.0)

    has_pos2 = add_n(neurons, "E", 0.1, -1.0)
    has_neg2 = add_n(neurons, "E", 0.1, -1.0)
    has_pos2_i = add_n(neurons, "I", 0.1, -1.0)
    has_neg2_i = add_n(neurons, "I", 0.1, -1.0)

    any_le3_i = add_n(neurons, "I", 0.1, -1.0)

    has_pos4 = add_n(neurons, "E", 0.1, -1.0)
    has_neg4 = add_n(neurons, "E", 0.1, -1.0)
    has_pos4_i = add_n(neurons, "I", 0.1, -1.0)
    has_neg4_i = add_n(neurons, "I", 0.1, -1.0)

    two_pos6 = add_n(neurons, "E", 0.1, -6.0)
    two_neg6 = add_n(neurons, "E", 0.1, -6.0)
    has_pos6_i = add_n(neurons, "I", 0.1, -1.0)
    has_neg6_i = add_n(neurons, "I", 0.1, -1.0)

    two_pos8 = add_n(neurons, "E", 0.1, -6.0)
    two_neg8 = add_n(neurons, "E", 0.1, -6.0)
    has_pos8_i = add_n(neurons, "I", 0.1, -1.0)
    has_neg8_i = add_n(neurons, "I", 0.1, -1.0)

    for j in range(4):
        add_s(synapses, dp[1][j], has_pos1, 4.0)
        add_s(synapses, dn_map[1][j], has_neg1, 4.0)
        add_s(synapses, dp[1][j], has_pos1_i, 4.0)
        add_s(synapses, dn_map[1][j], has_neg1_i, 4.0)
        add_s(synapses, dp[1][j], any_le1_i, 4.0)
        add_s(synapses, dn_map[1][j], any_le1_i, 4.0)

        add_s(synapses, dp[2][j], has_pos2, 4.0)
        add_s(synapses, dn_map[2][j], has_neg2, 4.0)
        add_s(synapses, dp[2][j], has_pos2_i, 4.0)
        add_s(synapses, dn_map[2][j], has_neg2_i, 4.0)

        add_s(synapses, d_le[3][j], any_le3_i, 4.0)

        add_s(synapses, dp[4][j], has_pos4, 4.0)
        add_s(synapses, dn_map[4][j], has_neg4, 4.0)
        add_s(synapses, dp[4][j], has_pos4_i, 4.0)
        add_s(synapses, dn_map[4][j], has_neg4_i, 4.0)

        add_s(synapses, dp[6][j], two_pos6, 5.0)
        add_s(synapses, dn_map[6][j], two_neg6, 5.0)
        add_s(synapses, dp[6][j], has_pos6_i, 4.0)
        add_s(synapses, dn_map[6][j], has_neg6_i, 4.0)

        add_s(synapses, dp[8][j], two_pos8, 5.0)
        add_s(synapses, dn_map[8][j], two_neg8, 5.0)
        add_s(synapses, dp[8][j], has_pos8_i, 4.0)
        add_s(synapses, dn_map[8][j], has_neg8_i, 4.0)

    cl1_pos = add_n(neurons, "E", 0.1, -1.0)
    add_s(synapses, has_pos1, cl1_pos, 4.0)
    add_s(synapses, has_neg1_i, cl1_pos, -5.0)

    cl1_neg = add_n(neurons, "E", 0.1, -1.0)
    add_s(synapses, has_neg1, cl1_neg, 4.0)
    add_s(synapses, has_pos1_i, cl1_neg, -5.0)

    cl2_pos = add_n(neurons, "E", 0.1, -1.0)
    add_s(synapses, has_pos2, cl2_pos, 4.0)
    add_s(synapses, has_neg2_i, cl2_pos, -5.0)
    add_s(synapses, any_le1_i, cl2_pos, -5.0)

    cl2_neg = add_n(neurons, "E", 0.1, -1.0)
    add_s(synapses, has_neg2, cl2_neg, 4.0)
    add_s(synapses, has_pos2_i, cl2_neg, -5.0)
    add_s(synapses, any_le1_i, cl2_neg, -5.0)

    cl6_pos = add_n(neurons, "E", 0.1, -7.5)
    add_in(inputs, 74, cl6_pos, 3.5)
    add_s(synapses, has_pos4, cl6_pos, 3.5)
    add_s(synapses, two_pos6, cl6_pos, 3.5)
    add_s(synapses, any_le3_i, cl6_pos, -5.0)
    add_s(synapses, has_neg4_i, cl6_pos, -5.0)
    add_s(synapses, has_neg6_i, cl6_pos, -5.0)

    cl6_neg = add_n(neurons, "E", 0.1, -7.5)
    add_in(inputs, 74, cl6_neg, 3.5)
    add_s(synapses, has_neg4, cl6_neg, 3.5)
    add_s(synapses, two_neg6, cl6_neg, 3.5)
    add_s(synapses, any_le3_i, cl6_neg, -5.0)
    add_s(synapses, has_pos4_i, cl6_neg, -5.0)
    add_s(synapses, has_pos6_i, cl6_neg, -5.0)

    cl8_pos = add_n(neurons, "E", 0.1, -7.5)
    add_in(inputs, 74, cl8_pos, 3.5)
    add_s(synapses, has_pos4, cl8_pos, 3.5)
    add_s(synapses, two_pos8, cl8_pos, 3.5)
    add_s(synapses, any_le3_i, cl8_pos, -5.0)
    add_s(synapses, has_neg4_i, cl8_pos, -5.0)
    add_s(synapses, has_neg6_i, cl8_pos, -5.0)
    add_s(synapses, has_neg8_i, cl8_pos, -5.0)

    cl8_neg = add_n(neurons, "E", 0.1, -7.5)
    add_in(inputs, 74, cl8_neg, 3.5)
    add_s(synapses, has_neg4, cl8_neg, 3.5)
    add_s(synapses, two_neg8, cl8_neg, 3.5)
    add_s(synapses, any_le3_i, cl8_neg, -5.0)
    add_s(synapses, has_pos4_i, cl8_neg, -5.0)
    add_s(synapses, has_pos6_i, cl8_neg, -5.0)
    add_s(synapses, has_pos8_i, cl8_neg, -5.0)

    side_pos = add_n(neurons, "E", 0.1, -1.0)
    add_s(synapses, cl1_pos, side_pos, 4.0)
    add_s(synapses, cl2_pos, side_pos, 4.0)
    add_s(synapses, cl6_pos, side_pos, 4.0)
    add_s(synapses, cl8_pos, side_pos, 4.0)

    side_neg = add_n(neurons, "E", 0.1, -1.0)
    add_s(synapses, cl1_neg, side_neg, 4.0)
    add_s(synapses, cl2_neg, side_neg, 4.0)
    add_s(synapses, cl6_neg, side_neg, 4.0)
    add_s(synapses, cl8_neg, side_neg, 4.0)

    return side_pos, side_neg


def build():
    neurons = []
    synapses = []
    inputs = []

    l_in = []
    r_in = []
    l_in_neg = []
    r_in_neg = []
    for i in range(36):
        li = add_n(neurons, "E", 0.1, -1.2)
        add_in(inputs, i, li, 3.0)
        l_in.append(li)

        ri = add_n(neurons, "E", 0.1, -1.2)
        add_in(inputs, 36 + i, ri, 3.0)
        r_in.append(ri)

        lin = add_n(neurons, "I", 0.1, -0.5)
        add_s(synapses, li, lin, 4.0)
        l_in_neg.append(lin)

        rin = add_n(neurons, "I", 0.1, -0.5)
        add_s(synapses, ri, rin, 4.0)
        r_in_neg.append(rin)

    l_stim_on = add_n(neurons, "E", 0.1, -0.5)
    r_stim_on = add_n(neurons, "E", 0.1, -0.5)
    stim_on_i = add_n(neurons, "I", 0.1, -1.2)
    for i in range(36):
        add_s(synapses, l_in[i], l_stim_on, 4.0)
        add_s(synapses, r_in[i], r_stim_on, 4.0)
        add_in(inputs, i, stim_on_i, 3.0)

    odor_buf = []
    for i in range(36):
        bi = add_n(neurons, "E", 0.1, -1.0)
        add_s(synapses, bi, bi, 2.5)
        add_s(synapses, l_in[i], bi, 5.5)
        add_s(synapses, stim_on_i, bi, -3.0)
        odor_buf.append(bi)

    write_slot = []
    for j in range(4):
        write_slot.append(add_n(neurons, "E", 0.1, -2.5))

    mem = []
    coinc_l = []
    coinc_r = []
    for j in range(4):
        mrow = []
        clrow = []
        crrow = []
        for i in range(36):
            mi = add_n(neurons, "E", 0.1, -4.5)
            add_s(synapses, mi, mi, 11.0)
            add_s(synapses, write_slot[j], mi, 4.0)
            add_s(synapses, odor_buf[i], mi, 4.0)
            mrow.append(mi)

            cli = add_n(neurons, "E", 0.1, -4.5)
            add_s(synapses, l_in[i], cli, 4.0)
            add_s(synapses, mi, cli, 4.0)
            clrow.append(cli)

            cri = add_n(neurons, "E", 0.1, -4.5)
            add_s(synapses, r_in[i], cri, 4.0)
            add_s(synapses, mi, cri, 4.0)
            crrow.append(cri)
        mem.append(mrow)
        coinc_l.append(clrow)
        coinc_r.append(crrow)

    match_now = []
    match_buf = []
    for j in range(4):
        mn = add_n(neurons, "E", 0.1, -8.0)
        for i in range(36):
            add_s(synapses, coinc_l[j][i], mn, 1.8)
        match_now.append(mn)

        mb = add_n(neurons, "E", 0.1, -1.0)
        add_s(synapses, mb, mb, 2.5)
        add_s(synapses, mn, mb, 8.0)
        add_s(synapses, stim_on_i, mb, -4.0)
        match_buf.append(mb)

    any_match_i = add_n(neurons, "I", 0.1, -0.5)
    for j in range(4):
        add_s(synapses, match_buf[j], any_match_i, 4.0)

    out_gate_i = add_n(neurons, "I", 0.1, -0.5)
    add_in(inputs, 72, out_gate_i, 4.0)
    add_in(inputs, 73, out_gate_i, 4.0)

    occ_pre = []
    occ = []
    occ_i = []
    for j in range(4):
        op = add_n(neurons, "E", 0.1, -1.5)
        add_s(synapses, op, op, 4.0)
        add_s(synapses, write_slot[j], op, 5.0)
        occ_pre.append(op)

        oc = add_n(neurons, "E", 0.1, -1.5)
        add_s(synapses, oc, oc, 4.0)
        add_s(synapses, op, oc, 3.0)
        add_s(synapses, out_gate_i, oc, -3.0)
        occ.append(oc)

        oci = add_n(neurons, "I", 0.1, -1.0)
        add_s(synapses, oc, oci, 4.0)
        occ_i.append(oci)

    next_free = []
    for j in range(4):
        if j == 0:
            nf = add_n(neurons, "E", 0.1, 1.5)
            add_s(synapses, occ_i[0], nf, -4.0)
            add_s(synapses, any_match_i, nf, -4.0)
        else:
            nf = add_n(neurons, "E", 0.1, -1.5)
            add_s(synapses, occ[j - 1], nf, 3.0)
            add_s(synapses, occ_i[j], nf, -4.0)
            add_s(synapses, any_match_i, nf, -4.0)
        next_free.append(nf)

    v_pos = []
    v_neg = []
    for j in range(4):
        add_s(synapses, match_buf[j], write_slot[j], 2.0)
        add_s(synapses, next_free[j], write_slot[j], 2.0)
        add_in(inputs, 72, write_slot[j], 2.0)
        add_in(inputs, 73, write_slot[j], 2.0)

        sp = add_n(neurons, "E", 0.1, -2.5)
        add_s(synapses, match_buf[j], sp, 2.0)
        add_s(synapses, next_free[j], sp, 2.0)
        add_in(inputs, 72, sp, 2.0)

        sn = add_n(neurons, "E", 0.1, -2.5)
        add_s(synapses, match_buf[j], sn, 2.0)
        add_s(synapses, next_free[j], sn, 2.0)
        add_in(inputs, 73, sn, 2.0)

        cpi = add_n(neurons, "I", 0.1, -2.5)
        add_s(synapses, match_buf[j], cpi, 2.0)
        add_s(synapses, next_free[j], cpi, 2.0)
        add_in(inputs, 73, cpi, 2.0)

        cni = add_n(neurons, "I", 0.1, -2.5)
        add_s(synapses, match_buf[j], cni, 2.0)
        add_s(synapses, next_free[j], cni, 2.0)
        add_in(inputs, 72, cni, 2.0)

        vp = add_n(neurons, "E", 0.1, -1.5)
        add_s(synapses, vp, vp, 4.0)
        add_s(synapses, sp, vp, 5.0)
        add_s(synapses, cpi, vp, -6.0)
        v_pos.append(vp)

        vn = add_n(neurons, "E", 0.1, -1.5)
        add_s(synapses, vn, vn, 4.0)
        add_s(synapses, sn, vn, 5.0)
        add_s(synapses, cni, vn, -6.0)
        v_neg.append(vn)

    l_pos, l_neg = build_side(
        neurons, synapses, inputs, coinc_l, l_in_neg, l_stim_on, v_pos, v_neg
    )
    r_pos, r_neg = build_side(
        neurons, synapses, inputs, coinc_r, r_in_neg, r_stim_on, v_pos, v_neg
    )

    out_l = add_n(neurons, "E", 0.1, -4.5)
    add_s(synapses, l_pos, out_l, 4.0)
    add_s(synapses, r_neg, out_l, 4.0)

    out_r = add_n(neurons, "E", 0.1, -4.5)
    add_s(synapses, r_pos, out_r, 4.0)
    add_s(synapses, l_neg, out_r, 4.0)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [out_l, out_r],
    }