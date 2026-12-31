def add_n(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": tau, "bias": bias})
    return idx


def add_s(synapses, src, dst, weight):
    synapses.append([src, dst, weight])


def add_in(inputs, port, dst, weight):
    inputs.append([port, dst, weight])


def build():
    neurons = []
    synapses = []
    inputs = []

    const1 = add_n(neurons, "I", 0.1, 2.0)
    const2 = add_n(neurons, "I", 0.1, 2.0)

    xl = []
    xr = []
    for i in range(36):
        nl = add_n(neurons, "E", 0.1, -3.0)
        add_in(inputs, i, nl, 10.0)
        xl.append(nl)
        nr = add_n(neurons, "E", 0.1, -3.0)
        add_in(inputs, 36 + i, nr, 10.0)
        xr.append(nr)

    t_act = add_n(neurons, "I", 0.4, 0.0)
    i_clr = add_n(neurons, "I", 0.1, 2.8)
    for i in range(36):
        add_in(inputs, i, t_act, 1.0)
        add_in(inputs, i, i_clr, -1.0)
    add_in(inputs, 72, t_act, 4.0)
    add_in(inputs, 73, t_act, 4.0)
    add_in(inputs, 72, i_clr, -4.0)
    add_in(inputs, 73, i_clr, -4.0)
    add_s(synapses, t_act, i_clr, -10.0)

    buf = []
    for i in range(36):
        nb = add_n(neurons, "E", 0.1, -4.0)
        add_s(synapses, nb, nb, 8.0)
        add_s(synapses, xl[i], nb, 3.0)
        add_s(synapses, xr[i], nb, 3.0)
        add_s(synapses, i_clr, nb, -7.0)
        buf.append(nb)

    mem = []
    for s in range(4):
        row = []
        for i in range(36):
            row.append(add_n(neurons, "E", 0.1, -4.0))
        mem.append(row)

    vpos = []
    vneg = []
    o_pend = []
    o_cdrv = []
    o_comm = []
    io_comm = []
    for s in range(4):
        vpos.append(add_n(neurons, "E", 0.1, -1.5))
        vneg.append(add_n(neurons, "E", 0.1, -1.5))
        o_pend.append(add_n(neurons, "E", 0.1, -1.5))
        o_cdrv.append(add_n(neurons, "E", 0.1, -2.0))
        o_comm.append(add_n(neurons, "E", 0.1, -1.5))
        io_comm.append(add_n(neurons, "I", 0.1, -1.5))

    ab = []
    for s in range(4):
        row = []
        for i in range(36):
            nab = add_n(neurons, "E", 0.1, -7.5)
            add_s(synapses, buf[i], nab, 5.0)
            add_s(synapses, mem[s][i], nab, 5.0)
            row.append(nab)
        ab.append(row)

    match = []
    for s in range(4):
        nm = add_n(neurons, "E", 0.1, 0.0)
        for i in range(36):
            add_s(synapses, ab[s][i], nm, 2.5)
        add_s(synapses, o_comm[s], nm, 6.0)
        add_s(synapses, const1, nm, -12.0)
        add_s(synapses, const2, nm, -7.0)
        match.append(nm)

    i_anym = add_n(neurons, "I", 0.1, -1.5)
    for s in range(4):
        add_s(synapses, match[s], i_anym, 4.0)

    ff = []
    for s in range(4):
        if s == 0:
            nf = add_n(neurons, "E", 0.1, 2.0)
            add_s(synapses, io_comm[0], nf, -6.0)
            add_s(synapses, i_anym, nf, -6.0)
        else:
            nf = add_n(neurons, "E", 0.1, -2.0)
            add_s(synapses, o_comm[s - 1], nf, 5.0)
            add_s(synapses, io_comm[s], nf, -6.0)
            add_s(synapses, i_anym, nf, -6.0)
        ff.append(nf)

    sel = []
    for s in range(4):
        ns = add_n(neurons, "E", 0.1, -1.5)
        add_s(synapses, ff[s], ns, 4.0)
        add_s(synapses, match[s], ns, 4.0)
        sel.append(ns)

    e_wep = []
    i_wep = []
    e_wen = []
    i_wen = []
    for s in range(4):
        ep = add_n(neurons, "E", 0.1, -7.0)
        ip = add_n(neurons, "I", 0.1, -7.0)
        en = add_n(neurons, "E", 0.1, -7.0)
        inn = add_n(neurons, "I", 0.1, -7.0)
        add_in(inputs, 72, ep, 5.0)
        add_s(synapses, sel[s], ep, 5.0)
        add_in(inputs, 72, ip, 5.0)
        add_s(synapses, sel[s], ip, 5.0)
        add_in(inputs, 73, en, 5.0)
        add_s(synapses, sel[s], en, 5.0)
        add_in(inputs, 73, inn, 5.0)
        add_s(synapses, sel[s], inn, 5.0)
        e_wep.append(ep)
        i_wep.append(ip)
        e_wen.append(en)
        i_wen.append(inn)

    for s in range(4):
        for i in range(36):
            add_s(synapses, mem[s][i], mem[s][i], 8.0)
            add_s(synapses, buf[i], mem[s][i], 3.0)
            add_s(synapses, e_wep[s], mem[s][i], 3.0)
            add_s(synapses, e_wen[s], mem[s][i], 3.0)

        add_s(synapses, vpos[s], vpos[s], 4.0)
        add_s(synapses, e_wep[s], vpos[s], 5.0)
        add_s(synapses, i_wen[s], vpos[s], -6.0)

        add_s(synapses, vneg[s], vneg[s], 4.0)
        add_s(synapses, e_wen[s], vneg[s], 5.0)
        add_s(synapses, i_wep[s], vneg[s], -6.0)

        add_s(synapses, o_pend[s], o_pend[s], 4.0)
        add_s(synapses, e_wep[s], o_pend[s], 5.0)
        add_s(synapses, e_wen[s], o_pend[s], 5.0)

        add_in(inputs, 72, o_cdrv[s], -10.0)
        add_in(inputs, 73, o_cdrv[s], -10.0)
        add_s(synapses, o_pend[s], o_cdrv[s], 4.0)

        add_s(synapses, o_comm[s], o_comm[s], 4.0)
        add_s(synapses, o_cdrv[s], o_comm[s], 5.0)

        add_s(synapses, o_comm[s], io_comm[s], 4.0)

    xside = [xl, xr]
    h_biases = [-5.2, -2.8, -0.4, 2.0, 4.4]
    outs = []

    for p in range(2):
        xp = xside[p]
        aside = []
        for s in range(4):
            row = []
            for i in range(36):
                na = add_n(neurons, "E", 0.1, -7.5)
                add_s(synapses, xp[i], na, 5.0)
                add_s(synapses, mem[s][i], na, 5.0)
                row.append(na)
            aside.append(row)

        ix_sum = []
        for k in range(4):
            nix = add_n(neurons, "I", 0.1, 0.0)
            for i in range(36):
                add_s(synapses, xp[i], nix, 0.0625)
            ix_sum.append(nix)

        hp = []
        hn = []
        for s in range(4):
            hp_s = []
            hn_s = []
            for d in range(5):
                b = h_biases[d]
                nhp = add_n(neurons, "E", 0.1, b)
                nhn = add_n(neurons, "E", 0.1, b)
                for i in range(36):
                    add_s(synapses, aside[s][i], nhp, 4.8)
                    add_s(synapses, aside[s][i], nhn, 4.8)
                for k in range(4):
                    add_s(synapses, ix_sum[k], nhp, -9.6)
                    add_s(synapses, ix_sum[k], nhn, -9.6)
                add_s(synapses, vpos[s], nhp, 12.0)
                add_s(synapses, vneg[s], nhn, 12.0)
                add_s(synapses, const1, nhp, -10.0)
                add_s(synapses, const2, nhp, -10.0)
                add_s(synapses, const1, nhn, -10.0)
                add_s(synapses, const2, nhn, -10.0)
                hp_s.append(nhp)
                hn_s.append(nhn)
            hp.append(hp_s)
            hn.append(hn_s)

        i_any = []
        for d in range(4):
            nia = add_n(neurons, "I", 0.1, -1.5)
            for s in range(4):
                add_s(synapses, hp[s][d], nia, 4.0)
                add_s(synapses, hn[s][d], nia, 4.0)
            i_any.append(nia)

        win_p = []
        win_n = []
        for d in range(5):
            if d == 4:
                wp = add_n(neurons, "E", 0.1, -8.0)
                wn = add_n(neurons, "I", 0.1, -8.0)
                add_in(inputs, 74, wp, 7.0)
                add_in(inputs, 74, wn, 7.0)
                for s in range(4):
                    add_s(synapses, hp[s][4], wp, 2.5)
                    add_s(synapses, hn[s][4], wn, 2.5)
                add_s(synapses, i_any[3], wp, -12.0)
                add_s(synapses, i_any[3], wn, -12.0)
            else:
                wp = add_n(neurons, "E", 0.1, -1.0)
                wn = add_n(neurons, "I", 0.1, -1.0)
                for s in range(4):
                    add_s(synapses, hp[s][d], wp, 3.0)
                    add_s(synapses, hn[s][d], wn, 3.0)
                if d > 0:
                    add_s(synapses, i_any[d - 1], wp, -12.0)
                    add_s(synapses, i_any[d - 1], wn, -12.0)
            win_p.append(wp)
            win_n.append(wn)

        nout = add_n(neurons, "E", 0.1, 0.5)
        for d in range(5):
            add_s(synapses, win_p[d], nout, 0.5)
            add_s(synapses, win_n[d], nout, -0.5)
        outs.append(nout)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [outs[0], outs[1]],
    }
