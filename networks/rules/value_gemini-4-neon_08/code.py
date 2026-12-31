def add_n(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": tau, "bias": bias})
    return idx


def add_s(synapses, src, dst, w):
    synapses.append([src, dst, w])


def add_i(inputs, port, dst, w):
    inputs.append([port, dst, w])


def add_neg_bias(synapses, const_i, dst, extra):
    rem = float(extra)
    for k in range(len(const_i)):
        if rem > 0.0:
            w = min(12.0, rem)
            add_s(synapses, const_i[k], dst, -w)
            rem = rem - w


def build():
    neurons = []
    synapses = []
    inputs = []

    const_i = []
    for k in range(4):
        const_i.append(add_n(neurons, "I", 0.1, 8.0))

    l_bin = []
    r_bin = []
    for i in range(36):
        nl = add_n(neurons, "E", 0.1, -4.0)
        add_i(inputs, i, nl, 12.0)
        l_bin.append(nl)
        nr = add_n(neurons, "E", 0.1, -4.0)
        add_i(inputs, 36 + i, nr, 12.0)
        r_bin.append(nr)

    no_stim_timer = add_n(neurons, "E", 0.5, 1.0)
    blank_reset_i = add_n(neurons, "I", 0.1, -8.0)
    for p in range(74):
        add_i(inputs, p, no_stim_timer, -12.0)
        add_i(inputs, p, blank_reset_i, -12.0)
    add_s(synapses, no_stim_timer, blank_reset_i, 12.0)

    any_odor = add_n(neurons, "E", 0.1, -4.0)
    odor_timer = add_n(neurons, "E", 0.3, -4.0)
    for i in range(36):
        add_i(inputs, i, any_odor, 12.0)
        add_i(inputs, i, odor_timer, 12.0)

    odor_settled = add_n(neurons, "E", 0.1, -8.0)
    add_s(synapses, any_odor, odor_settled, 8.0)
    add_s(synapses, odor_timer, odor_settled, 8.0)
    add_s(synapses, const_i[0], odor_settled, -5.0)
    add_i(inputs, 72, odor_settled, -12.0)
    add_i(inputs, 73, odor_settled, -12.0)

    trace = []
    for i in range(36):
        nt = add_n(neurons, "E", 0.1, -4.0)
        add_s(synapses, nt, nt, 10.0)
        add_s(synapses, l_bin[i], nt, 6.0)
        add_s(synapses, blank_reset_i, nt, -12.0)
        trace.append(nt)

    mem = []
    for s in range(4):
        row = []
        for i in range(36):
            nm = add_n(neurons, "E", 0.1, -7.0)
            add_s(synapses, nm, nm, 12.0)
            add_s(synapses, trace[i], nm, 5.0)
            row.append(nm)
        mem.append(row)

    and_sides = []
    bins = [l_bin, r_bin]
    for h in range(2):
        side_and = []
        for s in range(4):
            row = []
            for i in range(36):
                na = add_n(neurons, "E", 0.1, -8.0)
                add_s(synapses, bins[h][i], na, 6.0)
                add_s(synapses, mem[s][i], na, 6.0)
                row.append(na)
            side_and.append(row)
        and_sides.append(side_and)

    count_i = []
    inv15 = 1.0 / 15.0
    for h in range(2):
        copies = []
        for c in range(3):
            nc = add_n(neurons, "I", 0.1, 0.0)
            for i in range(36):
                add_s(synapses, bins[h][i], nc, inv15)
            copies.append(nc)
        count_i.append(copies)

    occ = []
    occ_i = []
    for s in range(4):
        no = add_n(neurons, "E", 0.1, -3.5)
        add_s(synapses, no, no, 8.0)
        occ.append(no)
        noi = add_n(neurons, "I", 0.1, -2.0)
        add_s(synapses, no, noi, 4.0)
        occ_i.append(noi)

    next_empty = []
    for s in range(4):
        if s == 0:
            nne = add_n(neurons, "E", 0.1, 2.0)
            add_s(synapses, occ_i[0], nne, -4.0)
        else:
            nne = add_n(neurons, "E", 0.1, -2.0)
            add_s(synapses, occ[s - 1], nne, 4.0)
            add_s(synapses, occ_i[s], nne, -4.0)
        next_empty.append(nne)

    exact_match = []
    any_match_i = add_n(neurons, "I", 0.1, -2.0)
    for s in range(4):
        nem = add_n(neurons, "E", 0.1, -8.0)
        for i in range(36):
            add_s(synapses, and_sides[0][s][i], nem, 4.0)
        add_neg_bias(synapses, const_i, nem, 14.0)
        add_i(inputs, 72, nem, -12.0)
        add_i(inputs, 73, nem, -12.0)
        add_s(synapses, nem, any_match_i, 4.0)
        exact_match.append(nem)

    alloc_select = []
    target = []
    set_app = []
    set_app_i = []
    set_av = []
    set_av_i = []
    val_app_a = []
    val_app_b = []
    val_av_a = []
    val_av_b = []

    for s in range(4):
        nas = add_n(neurons, "E", 0.1, -8.0)
        add_s(synapses, next_empty[s], nas, 6.0)
        add_s(synapses, odor_settled, nas, 6.0)
        add_s(synapses, any_match_i, nas, -12.0)
        add_s(synapses, const_i[0], nas, -2.0)
        add_i(inputs, 72, nas, -12.0)
        add_i(inputs, 73, nas, -12.0)
        alloc_select.append(nas)

        ntg = add_n(neurons, "E", 0.1, -4.0)
        add_s(synapses, ntg, ntg, 10.0)
        add_s(synapses, exact_match[s], ntg, 6.0)
        add_s(synapses, nas, ntg, 6.0)
        add_s(synapses, blank_reset_i, ntg, -12.0)
        target.append(ntg)

        nsa = add_n(neurons, "E", 0.1, -8.0)
        add_s(synapses, ntg, nsa, 6.0)
        add_i(inputs, 72, nsa, 6.0)
        set_app.append(nsa)

        nsai = add_n(neurons, "I", 0.1, -8.0)
        add_s(synapses, ntg, nsai, 6.0)
        add_i(inputs, 72, nsai, 6.0)
        set_app_i.append(nsai)

        nsv = add_n(neurons, "E", 0.1, -8.0)
        add_s(synapses, ntg, nsv, 6.0)
        add_i(inputs, 73, nsv, 6.0)
        set_av.append(nsv)

        nsvi = add_n(neurons, "I", 0.1, -8.0)
        add_s(synapses, ntg, nsvi, 6.0)
        add_i(inputs, 73, nsvi, 6.0)
        set_av_i.append(nsvi)

        for i in range(36):
            add_s(synapses, nsa, mem[s][i], 5.0)
            add_s(synapses, nsv, mem[s][i], 5.0)

        add_s(synapses, nsa, occ[s], 8.0)
        add_s(synapses, nsv, occ[s], 8.0)

        vaa = add_n(neurons, "E", 0.1, -3.5)
        add_s(synapses, vaa, vaa, 8.0)
        add_s(synapses, nsa, vaa, 8.0)
        add_s(synapses, nsvi, vaa, -12.0)
        val_app_a.append(vaa)

        vab = add_n(neurons, "E", 0.1, -3.5)
        add_s(synapses, vab, vab, 8.0)
        add_s(synapses, nsa, vab, 8.0)
        add_s(synapses, nsvi, vab, -12.0)
        val_app_b.append(vab)

        vva = add_n(neurons, "E", 0.1, -3.5)
        add_s(synapses, vva, vva, 8.0)
        add_s(synapses, nsv, vva, 8.0)
        add_s(synapses, nsai, vva, -12.0)
        val_av_a.append(vva)

        vvb = add_n(neurons, "E", 0.1, -3.5)
        add_s(synapses, vvb, vvb, 8.0)
        add_s(synapses, nsv, vvb, 8.0)
        add_s(synapses, nsai, vvb, -12.0)
        val_av_b.append(vvb)

    side_app = []
    side_av = []
    for h in range(2):
        ge_app = []
        ge_av = []
        for s in range(4):
            row_a = []
            row_v = []
            for t in range(1, 7):
                extra = 4.0 * t + 14.0
                nga = add_n(neurons, "E", 0.1, -8.0)
                for i in range(36):
                    add_s(synapses, and_sides[h][s][i], nga, 4.0)
                add_s(synapses, val_app_a[s], nga, 12.0)
                add_s(synapses, val_app_b[s], nga, 12.0)
                add_neg_bias(synapses, const_i, nga, extra)
                row_a.append(nga)

                ngv = add_n(neurons, "E", 0.1, -8.0)
                for i in range(36):
                    add_s(synapses, and_sides[h][s][i], ngv, 4.0)
                add_s(synapses, val_av_a[s], ngv, 12.0)
                add_s(synapses, val_av_b[s], ngv, 12.0)
                add_neg_bias(synapses, const_i, ngv, extra)
                row_v.append(ngv)
            ge_app.append(row_a)
            ge_av.append(row_v)

        max_app = []
        max_app_i = []
        min_app = []
        max_av = []
        max_av_i = []
        min_av = []
        for ti in range(6):
            nma = add_n(neurons, "E", 0.1, -2.0)
            nmai = add_n(neurons, "I", 0.1, -2.0)
            nmia = add_n(neurons, "E", 0.1, -6.0)
            nmv = add_n(neurons, "E", 0.1, -2.0)
            nmvi = add_n(neurons, "I", 0.1, -2.0)
            nmiv = add_n(neurons, "E", 0.1, -6.0)
            for s in range(4):
                add_s(synapses, ge_app[s][ti], nma, 4.0)
                add_s(synapses, ge_app[s][ti], nmai, 4.0)
                add_s(synapses, ge_app[s][ti], nmia, 4.0)
                add_s(synapses, ge_av[s][ti], nmv, 4.0)
                add_s(synapses, ge_av[s][ti], nmvi, 4.0)
                add_s(synapses, ge_av[s][ti], nmiv, 4.0)
            max_app.append(nma)
            max_app_i.append(nmai)
            min_app.append(nmia)
            max_av.append(nmv)
            max_av_i.append(nmvi)
            min_av.append(nmiv)

        app_beats_av = add_n(neurons, "E", 0.1, -2.0)
        av_beats_app = add_n(neurons, "E", 0.1, -2.0)
        both_app = add_n(neurons, "E", 0.1, -2.0)
        both_av = add_n(neurons, "E", 0.1, -2.0)
        near2_app = add_n(neurons, "E", 0.1, -6.0)
        near2_av = add_n(neurons, "E", 0.1, -6.0)

        for ti in range(6):
            add_s(synapses, max_app[ti], app_beats_av, 4.0)
            add_s(synapses, max_av_i[ti], app_beats_av, -4.0)

            add_s(synapses, max_av[ti], av_beats_app, 4.0)
            add_s(synapses, max_app_i[ti], av_beats_app, -4.0)

            add_s(synapses, min_app[ti], both_app, 4.0)
            add_s(synapses, max_av_i[ti], both_app, -4.0)

            add_s(synapses, min_av[ti], both_av, 4.0)
            add_s(synapses, max_app_i[ti], both_av, -4.0)

            add_s(synapses, max_app[ti], near2_app, 4.0)
            add_s(synapses, max_av[ti], near2_av, 4.0)

        for c in range(3):
            add_s(synapses, count_i[h][c], near2_app, -10.0)
            add_s(synapses, count_i[h][c], near2_av, -10.0)

        c_app = add_n(neurons, "E", 0.1, -6.0)
        add_s(synapses, near2_app, c_app, 4.0)
        add_s(synapses, app_beats_av, c_app, 4.0)

        c_av = add_n(neurons, "E", 0.1, -6.0)
        add_s(synapses, near2_av, c_av, 4.0)
        add_s(synapses, av_beats_app, c_av, 4.0)

        f_app = add_n(neurons, "E", 0.1, -6.0)
        add_s(synapses, both_app, f_app, 4.0)
        add_i(inputs, 74, f_app, 4.0)

        f_av = add_n(neurons, "E", 0.1, -6.0)
        add_s(synapses, both_av, f_av, 4.0)
        add_i(inputs, 74, f_av, 4.0)

        sa = add_n(neurons, "E", 0.1, -2.0)
        add_s(synapses, c_app, sa, 4.0)
        add_s(synapses, f_app, sa, 4.0)
        side_app.append(sa)

        sv = add_n(neurons, "E", 0.1, -2.0)
        add_s(synapses, c_av, sv, 4.0)
        add_s(synapses, f_av, sv, 4.0)
        side_av.append(sv)

    out_l = add_n(neurons, "E", 0.1, -6.0)
    add_s(synapses, side_app[0], out_l, 4.0)
    add_s(synapses, side_av[1], out_l, 4.0)

    out_r = add_n(neurons, "E", 0.1, -6.0)
    add_s(synapses, side_app[1], out_r, 4.0)
    add_s(synapses, side_av[0], out_r, 4.0)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [out_l, out_r],
    }