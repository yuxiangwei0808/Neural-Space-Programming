def add_n(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": tau, "bias": bias})
    return idx


def add_s(synapses, src, dst, w):
    synapses.append([src, dst, w])


def add_i(inputs, port, dst, w):
    inputs.append([port, dst, w])


def build():
    neurons = []
    synapses = []
    inputs = []

    c1 = add_n(neurons, "I", 0.1, 4.0)
    c2 = add_n(neurons, "I", 0.1, 4.0)

    xl = []
    xr = []
    for i in range(36):
        u = add_n(neurons, "E", 0.1, -4.0)
        add_i(inputs, i, u, 10.0)
        xl.append(u)
        v = add_n(neurons, "E", 0.1, -4.0)
        add_i(inputs, 36 + i, v, 10.0)
        xr.append(v)

    buf = []
    buf_bin = []
    for i in range(36):
        b = add_n(neurons, "E", 0.6, -8.0)
        add_i(inputs, i, b, 6.5)
        add_i(inputs, 36 + i, b, 6.5)
        buf.append(b)
        bb = add_n(neurons, "E", 0.1, -1.4)
        add_s(synapses, b, bb, 12.0)
        buf_bin.append(bb)

    out_any_i = add_n(neurons, "I", 0.1, -2.0)
    add_i(inputs, 72, out_any_i, 10.0)
    add_i(inputs, 73, out_any_i, 10.0)

    mem = []
    occ_set = []
    occ = []
    occ_i = []
    vpos = []
    vneg = []
    for s in range(4):
        slot_m = []
        oset = add_n(neurons, "E", 0.1, -2.5)
        add_s(synapses, out_any_i, oset, -10.0)
        for i in range(36):
            m = add_n(neurons, "E", 0.1, -3.0)
            add_s(synapses, m, m, 7.0)
            add_s(synapses, buf_bin[i], m, 2.6)
            add_s(synapses, m, oset, 1.0)
            slot_m.append(m)
        mem.append(slot_m)
        occ_set.append(oset)

        oc = add_n(neurons, "E", 0.1, -2.0)
        add_s(synapses, oc, oc, 5.0)
        add_s(synapses, oset, oc, 4.0)
        occ.append(oc)

        oci = add_n(neurons, "I", 0.1, -2.0)
        add_s(synapses, oc, oci, 6.0)
        occ_i.append(oci)

        vp = add_n(neurons, "E", 0.1, -2.0)
        add_s(synapses, vp, vp, 5.0)
        vpos.append(vp)

        vn = add_n(neurons, "E", 0.1, -2.0)
        add_s(synapses, vn, vn, 5.0)
        vneg.append(vn)

    match = []
    match_any_i = add_n(neurons, "I", 0.1, -2.0)
    for s in range(4):
        mt = add_n(neurons, "E", 0.1, -7.7)
        add_s(synapses, occ[s], mt, 3.0)
        for i in range(36):
            ac = add_n(neurons, "E", 0.1, -6.0)
            add_s(synapses, buf_bin[i], ac, 4.0)
            add_s(synapses, mem[s][i], ac, 4.0)
            add_s(synapses, ac, mt, 1.0)
        add_s(synapses, mt, match_any_i, 6.0)
        match.append(mt)

    alloc_biases = [2.0, -2.0, -6.0, -8.0]
    alloc_prev_w = [0.0, 4.0, 4.0, 3.3]
    alloc = []
    for s in range(4):
        al = add_n(neurons, "E", 0.1, alloc_biases[s])
        for prev in range(s):
            add_s(synapses, occ[prev], al, alloc_prev_w[s])
        add_s(synapses, occ_i[s], al, -6.0)
        add_s(synapses, match_any_i, al, -6.0)
        alloc.append(al)

    for s in range(4):
        wm = add_n(neurons, "E", 0.1, -6.0)
        add_s(synapses, alloc[s], wm, 4.0)
        add_i(inputs, 72, wm, 4.0)
        add_i(inputs, 73, wm, 4.0)
        for i in range(36):
            add_s(synapses, wm, mem[s][i], 2.6)

        sp = add_n(neurons, "E", 0.1, -6.0)
        cn = add_n(neurons, "I", 0.1, -6.0)
        sn = add_n(neurons, "E", 0.1, -6.0)
        cp = add_n(neurons, "I", 0.1, -6.0)

        for g in [sp, cn]:
            add_s(synapses, alloc[s], g, 4.0)
            add_s(synapses, match[s], g, 4.0)
            add_i(inputs, 72, g, 4.0)

        for g in [sn, cp]:
            add_s(synapses, alloc[s], g, 4.0)
            add_s(synapses, match[s], g, 4.0)
            add_i(inputs, 73, g, 4.0)

        add_s(synapses, sp, vpos[s], 8.0)
        add_s(synapses, cp, vpos[s], -9.0)
        add_s(synapses, sn, vneg[s], 8.0)
        add_s(synapses, cn, vneg[s], -9.0)

    x_sides = [xl, xr]
    app = []
    av = []
    inv12 = 1.0 / 12.0

    for p in range(2):
        port_off = 36 * p
        and_side = []
        for s in range(4):
            slot_and = []
            for i in range(36):
                a = add_n(neurons, "E", 0.1, -7.5)
                add_i(inputs, port_off + i, a, 6.0)
                add_s(synapses, mem[s][i], a, 6.0)
                slot_and.append(a)
            and_side.append(slot_and)

        slot_pos_ge = []
        slot_neg_ge = []
        for s in range(4):
            spg_s = []
            sng_s = []
            for m in range(1, 7):
                bm = 9.5 - 2.0 * m
                spg = add_n(neurons, "E", 0.1, bm)
                sng = add_n(neurons, "E", 0.1, bm)
                add_s(synapses, c1, spg, -10.0)
                add_s(synapses, c2, spg, -10.0)
                add_s(synapses, vpos[s], spg, 12.0)
                add_s(synapses, c1, sng, -10.0)
                add_s(synapses, c2, sng, -10.0)
                add_s(synapses, vneg[s], sng, 12.0)
                for i in range(36):
                    add_s(synapses, and_side[s][i], spg, 2.0)
                    add_s(synapses, and_side[s][i], sng, 2.0)
                spg_s.append(spg)
                sng_s.append(sng)
            slot_pos_ge.append(spg_s)
            slot_neg_ge.append(sng_s)

        pos_ge = []
        pos_ge_i = []
        neg_ge = []
        neg_ge_i = []
        any_ge = []
        for k in range(6):
            pg = add_n(neurons, "E", 0.1, -2.0)
            pgi = add_n(neurons, "I", 0.1, -2.0)
            ng = add_n(neurons, "E", 0.1, -2.0)
            ngi = add_n(neurons, "I", 0.1, -2.0)
            ag = add_n(neurons, "E", 0.1, -2.0)
            for s in range(4):
                add_s(synapses, slot_pos_ge[s][k], pg, 6.0)
                add_s(synapses, slot_pos_ge[s][k], pgi, 6.0)
                add_s(synapses, slot_neg_ge[s][k], ng, 6.0)
                add_s(synapses, slot_neg_ge[s][k], ngi, 6.0)
                add_s(synapses, slot_pos_ge[s][k], ag, 6.0)
                add_s(synapses, slot_neg_ge[s][k], ag, 6.0)
            pos_ge.append(pg)
            pos_ge_i.append(pgi)
            neg_ge.append(ng)
            neg_ge_i.append(ngi)
            any_ge.append(ag)

        sum_ia = add_n(neurons, "I", 0.1, 0.0)
        sum_ib = add_n(neurons, "I", 0.1, 0.0)
        for i in range(36):
            add_s(synapses, x_sides[p][i], sum_ia, inv12)
            add_s(synapses, x_sides[p][i], sum_ib, inv12)

        win_pos = add_n(neurons, "E", 0.1, -1.0)
        win_neg = add_n(neurons, "E", 0.1, -1.0)
        close_ctx = add_n(neurons, "E", 0.1, -5.5)
        add_s(synapses, sum_ia, close_ctx, -12.0)
        add_s(synapses, sum_ib, close_ctx, -12.0)
        add_i(inputs, 74, close_ctx, 12.0)
        for k in range(6):
            add_s(synapses, pos_ge[k], win_pos, 2.5)
            add_s(synapses, neg_ge_i[k], win_pos, -2.5)
            add_s(synapses, neg_ge[k], win_neg, 2.5)
            add_s(synapses, pos_ge_i[k], win_neg, -2.5)
            add_s(synapses, any_ge[k], close_ctx, 4.0)

        ap = add_n(neurons, "E", 0.1, -6.0)
        add_s(synapses, win_pos, ap, 4.0)
        add_s(synapses, close_ctx, ap, 4.0)
        app.append(ap)

        an = add_n(neurons, "E", 0.1, -6.0)
        add_s(synapses, win_neg, an, 4.0)
        add_s(synapses, close_ctx, an, 4.0)
        av.append(an)

    out_l = add_n(neurons, "E", 0.1, 0.0)
    add_s(synapses, app[0], out_l, 1.0)
    add_s(synapses, av[1], out_l, 1.0)

    out_r = add_n(neurons, "E", 0.1, 0.0)
    add_s(synapses, app[1], out_r, 1.0)
    add_s(synapses, av[0], out_r, 1.0)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [out_l, out_r],
    }
