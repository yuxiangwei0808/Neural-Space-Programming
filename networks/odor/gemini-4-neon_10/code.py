def add_n(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": tau, "bias": bias})
    return idx


def add_s(synapses, src, dst, w):
    synapses.append([src, dst, w])


def add_u(inputs, port, dst, w):
    inputs.append([port, dst, w])


def build():
    neurons = []
    synapses = []
    inputs = []

    nrec = 36
    nslots = 4
    w_ov = 1.0 / 6.0
    w_cnt = 1.0 / 12.0

    xl = []
    xr = []
    tr = []
    for i in range(nrec):
        xl.append(add_n(neurons, "E", 0.1, -2.0))
        xr.append(add_n(neurons, "E", 0.1, -2.0))
        tr.append(add_n(neurons, "E", 0.1, -4.0))

    b_blank = add_n(neurons, "E", 0.42, 1.0)
    i_clear = add_n(neurons, "I", 0.1, -7.6)

    mem = []
    al = []
    ar = []
    for m in range(nslots):
        row_m = []
        row_al = []
        row_ar = []
        for i in range(nrec):
            row_m.append(add_n(neurons, "E", 0.1, -7.5))
            row_al.append(add_n(neurons, "E", 0.1, -6.5))
            row_ar.append(add_n(neurons, "E", 0.1, -6.5))
        mem.append(row_m)
        al.append(row_al)
        ar.append(row_ar)

    occ = []
    iocc = []
    vp = []
    vn = []
    rp = []
    rn = []
    match = []
    alloc = []
    sel = []
    for m in range(nslots):
        occ.append(add_n(neurons, "E", 0.1, -4.5))
        iocc.append(add_n(neurons, "I", 0.1, -1.0))
        vp.append(add_n(neurons, "E", 0.1, -3.5))
        vn.append(add_n(neurons, "E", 0.1, -3.5))
        rp.append(add_n(neurons, "I", 0.1, -7.5))
        rn.append(add_n(neurons, "I", 0.1, -7.5))
        match.append(add_n(neurons, "E", 0.1, -7.5))
        alloc.append(add_n(neurons, "E", 0.1, -(2.2 * m + 1.0)))
        sel.append(add_n(neurons, "E", 0.1, -1.5))

    m_any = add_n(neurons, "I", 0.1, -1.5)
    c_odor = add_n(neurons, "E", 0.1, -6.8)
    c_alloc = add_n(neurons, "E", 0.1, -2.2)

    nl_i = add_n(neurons, "I", 0.1, 0.0)
    nr_i = add_n(neurons, "I", 0.1, 0.0)

    ole = []
    oli = []
    ore = []
    ori = []
    dl = []
    dr = []
    pl = []
    ql = []
    pr = []
    qr = []
    for m in range(nslots):
        ole.append(add_n(neurons, "E", 0.1, 0.0))
        oli.append(add_n(neurons, "I", 0.1, 0.0))
        ore.append(add_n(neurons, "E", 0.1, 0.0))
        ori.append(add_n(neurons, "I", 0.1, 0.0))
        dl.append(add_n(neurons, "E", 0.1, -2.5))
        dr.append(add_n(neurons, "E", 0.1, -2.5))
        pl.append(add_n(neurons, "E", 0.1, -4.5))
        ql.append(add_n(neurons, "E", 0.1, -4.5))
        pr.append(add_n(neurons, "E", 0.1, -4.5))
        qr.append(add_n(neurons, "E", 0.1, -4.5))

    beat_l = []
    beat_r = []
    for mp in range(nslots):
        row_bl = []
        row_br = []
        for m in range(nslots):
            if mp == m:
                row_bl.append(-1)
                row_br.append(-1)
            else:
                row_bl.append(add_n(neurons, "I", 0.1, -0.5))
                row_br.append(add_n(neurons, "I", 0.1, -0.5))
        beat_l.append(row_bl)
        beat_r.append(row_br)

    epl = add_n(neurons, "E", 0.1, -1.5)
    ipl = add_n(neurons, "I", 0.1, -1.5)
    enl = add_n(neurons, "E", 0.1, -1.5)
    inl = add_n(neurons, "I", 0.1, -1.5)
    epr = add_n(neurons, "E", 0.1, -1.5)
    ipr = add_n(neurons, "I", 0.1, -1.5)
    enr = add_n(neurons, "E", 0.1, -1.5)
    inr = add_n(neurons, "I", 0.1, -1.5)

    out_l = add_n(neurons, "E", 0.1, 0.5)
    out_r = add_n(neurons, "E", 0.1, 0.5)

    for p in range(74):
        add_u(inputs, p, b_blank, -5.0)
        add_u(inputs, p, i_clear, -6.0)
    add_s(synapses, b_blank, i_clear, 10.5)

    for i in range(nrec):
        add_u(inputs, i, xl[i], 5.0)
        add_u(inputs, 36 + i, xr[i], 5.0)
        add_s(synapses, xl[i], tr[i], 3.0)
        add_s(synapses, xr[i], tr[i], 3.0)
        add_s(synapses, tr[i], tr[i], 6.0)
        add_s(synapses, i_clear, tr[i], -10.0)
        add_s(synapses, tr[i], c_odor, 0.7)
        add_s(synapses, xl[i], c_odor, 0.7)
        add_s(synapses, xl[i], nl_i, w_cnt)
        add_s(synapses, xr[i], nr_i, w_cnt)

    add_s(synapses, c_odor, c_alloc, 4.0)

    for m in range(nslots):
        for i in range(nrec):
            add_s(synapses, mem[m][i], mem[m][i], 11.0)
            add_s(synapses, sel[m], mem[m][i], 3.0)
            add_s(synapses, tr[i], mem[m][i], 3.0)
            add_u(inputs, 72, mem[m][i], 3.0)
            add_u(inputs, 73, mem[m][i], 3.0)

            add_u(inputs, i, al[m][i], 4.0)
            add_s(synapses, mem[m][i], al[m][i], 6.0)
            add_u(inputs, 36 + i, ar[m][i], 4.0)
            add_s(synapses, mem[m][i], ar[m][i], 6.0)

            add_s(synapses, al[m][i], match[m], 1.5)
            add_s(synapses, al[m][i], ole[m], w_ov)
            add_s(synapses, al[m][i], oli[m], w_ov)
            add_s(synapses, ar[m][i], ore[m], w_ov)
            add_s(synapses, ar[m][i], ori[m], w_ov)

        add_s(synapses, occ[m], occ[m], 8.0)
        add_s(synapses, sel[m], occ[m], 3.0)
        add_u(inputs, 72, occ[m], 3.0)
        add_u(inputs, 73, occ[m], 3.0)
        add_s(synapses, occ[m], iocc[m], 4.0)

        add_s(synapses, vp[m], vp[m], 6.0)
        add_s(synapses, sel[m], vp[m], 2.5)
        add_u(inputs, 72, vp[m], 2.5)
        add_s(synapses, rp[m], vp[m], -12.0)

        add_s(synapses, vn[m], vn[m], 6.0)
        add_s(synapses, sel[m], vn[m], 2.5)
        add_u(inputs, 73, vn[m], 2.5)
        add_s(synapses, rn[m], vn[m], -12.0)

        add_s(synapses, sel[m], rp[m], 5.0)
        add_u(inputs, 73, rp[m], 5.0)
        add_s(synapses, sel[m], rn[m], 5.0)
        add_u(inputs, 72, rn[m], 5.0)

        add_s(synapses, match[m], m_any, 5.0)
        add_s(synapses, c_alloc, alloc[m], 2.2)
        add_s(synapses, iocc[m], alloc[m], -6.0)
        add_s(synapses, m_any, alloc[m], -6.0)
        add_u(inputs, 72, alloc[m], -6.0)
        add_u(inputs, 73, alloc[m], -6.0)
        for j in range(m):
            add_s(synapses, occ[j], alloc[m], 2.2)

        add_s(synapses, sel[m], sel[m], 4.0)
        add_s(synapses, match[m], sel[m], 3.5)
        add_s(synapses, alloc[m], sel[m], 3.5)
        add_s(synapses, i_clear, sel[m], -8.0)

        add_s(synapses, ole[m], dl[m], 12.0)
        add_s(synapses, nl_i, dl[m], -12.0)
        add_u(inputs, 74, dl[m], 2.0)

        add_s(synapses, ore[m], dr[m], 12.0)
        add_s(synapses, nr_i, dr[m], -12.0)
        add_u(inputs, 74, dr[m], 2.0)

        add_s(synapses, dl[m], pl[m], 3.0)
        add_s(synapses, vp[m], pl[m], 3.0)
        add_s(synapses, dl[m], ql[m], 3.0)
        add_s(synapses, vn[m], ql[m], 3.0)

        add_s(synapses, dr[m], pr[m], 3.0)
        add_s(synapses, vp[m], pr[m], 3.0)
        add_s(synapses, dr[m], qr[m], 3.0)
        add_s(synapses, vn[m], qr[m], 3.0)

        add_s(synapses, pl[m], epl, 3.0)
        add_s(synapses, pl[m], ipl, 3.0)
        add_s(synapses, ql[m], enl, 3.0)
        add_s(synapses, ql[m], inl, 3.0)

        add_s(synapses, pr[m], epr, 3.0)
        add_s(synapses, pr[m], ipr, 3.0)
        add_s(synapses, qr[m], enr, 3.0)
        add_s(synapses, qr[m], inr, 3.0)

    for mp in range(nslots):
        for m in range(nslots):
            if mp != m:
                add_s(synapses, ole[mp], beat_l[mp][m], 12.0)
                add_s(synapses, oli[m], beat_l[mp][m], -12.0)
                add_s(synapses, ore[mp], beat_r[mp][m], 12.0)
                add_s(synapses, ori[m], beat_r[mp][m], -12.0)
                add_s(synapses, beat_l[mp][m], pl[m], -6.0)
                add_s(synapses, beat_l[mp][m], ql[m], -6.0)
                add_s(synapses, beat_r[mp][m], pr[m], -6.0)
                add_s(synapses, beat_r[mp][m], qr[m], -6.0)

    add_s(synapses, epl, out_l, 0.5)
    add_s(synapses, inl, out_l, -0.5)
    add_s(synapses, enr, out_l, 0.5)
    add_s(synapses, ipr, out_l, -0.5)

    add_s(synapses, epr, out_r, 0.5)
    add_s(synapses, inr, out_r, -0.5)
    add_s(synapses, enl, out_r, 0.5)
    add_s(synapses, ipl, out_r, -0.5)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [out_l, out_r],
    }
