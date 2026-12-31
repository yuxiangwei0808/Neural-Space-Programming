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

    n_rec = 36
    n_slots = 4

    i_const = add_neuron(neurons, "I", 0.1, 4.0)

    x_l = []
    ix_l = []
    ix_r = []
    for i in range(n_rec):
        nl = add_neuron(neurons, "E", 0.1, -3.0)
        add_inp(inputs, i, nl, 10.0)
        x_l.append(nl)

        inl = add_neuron(neurons, "I", 0.1, -3.0)
        add_inp(inputs, i, inl, 10.0)
        ix_l.append(inl)

        inr = add_neuron(neurons, "I", 0.1, -3.0)
        add_inp(inputs, 36 + i, inr, 10.0)
        ix_r.append(inr)

    e_any_l = add_neuron(neurons, "E", 0.1, -3.0)
    e_any_r = add_neuron(neurons, "E", 0.1, -3.0)
    i_any_l = add_neuron(neurons, "I", 0.1, -3.0)
    for i in range(n_rec):
        add_inp(inputs, i, e_any_l, 10.0)
        add_inp(inputs, i, i_any_l, 10.0)
        add_inp(inputs, 36 + i, e_any_r, 10.0)

    i_out_fast = add_neuron(neurons, "I", 0.1, -3.0)
    add_inp(inputs, 72, i_out_fast, 10.0)
    add_inp(inputs, 73, i_out_fast, 10.0)

    i_out_slow = add_neuron(neurons, "I", 0.2, -3.0)
    add_inp(inputs, 72, i_out_slow, 10.0)
    add_inp(inputs, 73, i_out_slow, 10.0)

    buf = []
    for i in range(n_rec):
        nb = add_neuron(neurons, "E", 0.1, -2.5)
        add_syn(synapses, nb, nb, 5.0)
        add_syn(synapses, x_l[i], nb, 12.0)
        add_syn(synapses, i_any_l, nb, -7.0)
        buf.append(nb)

    new_sel = []
    occ_m = []
    gate_occ = []
    occ_s = []
    i_occ_s = []
    for s in range(n_slots):
        if s == 0:
            ns = add_neuron(neurons, "E", 0.1, 3.0)
        else:
            ns = add_neuron(neurons, "E", 0.1, -3.0)
        new_sel.append(ns)
        occ_m.append(add_neuron(neurons, "E", 0.1, -7.6))
        gate_occ.append(add_neuron(neurons, "E", 0.1, -3.0))
        occ_s.append(add_neuron(neurons, "E", 0.1, -3.0))
        i_occ_s.append(add_neuron(neurons, "I", 0.1, -3.0))

    for s in range(n_slots):
        add_syn(synapses, i_occ_s[s], new_sel[s], -6.0)
        if s > 0:
            add_syn(synapses, occ_s[s - 1], new_sel[s], 6.0)

        add_syn(synapses, occ_m[s], occ_m[s], 12.0)
        add_syn(synapses, new_sel[s], occ_m[s], 4.5)
        add_inp(inputs, 72, occ_m[s], 4.5)
        add_inp(inputs, 73, occ_m[s], 4.5)

        add_syn(synapses, occ_m[s], gate_occ[s], 6.0)
        add_syn(synapses, i_out_fast, gate_occ[s], -10.0)
        add_syn(synapses, i_out_slow, gate_occ[s], -10.0)

        add_syn(synapses, occ_s[s], occ_s[s], 6.0)
        add_syn(synapses, gate_occ[s], occ_s[s], 6.0)

        add_syn(synapses, occ_s[s], i_occ_s[s], 6.0)

    mem = []
    and_l = []
    and_r = []
    for s in range(n_slots):
        mem_s = []
        al_s = []
        ar_s = []
        for i in range(n_rec):
            nm = add_neuron(neurons, "E", 0.1, -7.6)
            add_syn(synapses, nm, nm, 12.0)
            add_syn(synapses, new_sel[s], nm, 3.2)
            add_syn(synapses, buf[i], nm, 3.2)
            add_inp(inputs, 72, nm, 3.2)
            add_inp(inputs, 73, nm, 3.2)
            mem_s.append(nm)

            nal = add_neuron(neurons, "E", 0.1, -8.0)
            add_inp(inputs, i, nal, 6.2)
            add_syn(synapses, nm, nal, 7.0)
            al_s.append(nal)

            nar = add_neuron(neurons, "E", 0.1, -8.0)
            add_inp(inputs, 36 + i, nar, 6.2)
            add_syn(synapses, nm, nar, 7.0)
            ar_s.append(nar)

        mem.append(mem_s)
        and_l.append(al_s)
        and_r.append(ar_s)

    exact_l = []
    match_buf = []
    sel = []
    set_v = []
    reset_v = []
    val = []
    ival = []
    for s in range(n_slots):
        ex = add_neuron(neurons, "E", 0.1, -7.0)
        add_syn(synapses, i_const, ex, -8.0)
        for i in range(n_rec):
            add_syn(synapses, and_l[s][i], ex, 3.0)
        exact_l.append(ex)

        mb = add_neuron(neurons, "E", 0.1, -2.5)
        add_syn(synapses, mb, mb, 5.0)
        add_syn(synapses, ex, mb, 12.0)
        add_syn(synapses, i_any_l, mb, -7.0)
        match_buf.append(mb)

        sl = add_neuron(neurons, "E", 0.1, -2.0)
        add_syn(synapses, new_sel[s], sl, 6.0)
        add_syn(synapses, mb, sl, 6.0)
        sel.append(sl)

        sv = add_neuron(neurons, "E", 0.1, -7.0)
        add_syn(synapses, sl, sv, 5.0)
        add_inp(inputs, 72, sv, 5.0)
        set_v.append(sv)

        rv = add_neuron(neurons, "I", 0.1, -7.0)
        add_syn(synapses, sl, rv, 5.0)
        add_inp(inputs, 73, rv, 5.0)
        reset_v.append(rv)

        vn = add_neuron(neurons, "E", 0.1, -3.0)
        add_syn(synapses, vn, vn, 6.0)
        add_syn(synapses, sv, vn, 8.0)
        add_syn(synapses, rv, vn, -8.0)
        val.append(vn)

        ivn = add_neuron(neurons, "I", 0.1, -3.0)
        add_syn(synapses, vn, ivn, 6.0)
        ival.append(ivn)

    side_app = []
    side_avr = []
    for side in range(2):
        if side == 0:
            and_side = and_l
            ix_side = ix_l
            e_any_side = e_any_l
        else:
            and_side = and_r
            ix_side = ix_r
            e_any_side = e_any_r

        t2 = []
        t4 = []
        t6 = []
        for s in range(n_slots):
            n2 = add_neuron(neurons, "E", 0.1, -4.0)
            add_syn(synapses, i_const, n2, -6.0)
            n4 = add_neuron(neurons, "E", 0.1, -4.0)
            n6 = add_neuron(neurons, "E", 0.1, -1.0)
            add_syn(synapses, e_any_side, n6, 3.0)
            for i in range(n_rec):
                add_syn(synapses, and_side[s][i], n2, 6.0)
                add_syn(synapses, ix_side[i], n2, -3.0)
                add_syn(synapses, and_side[s][i], n4, 6.0)
                add_syn(synapses, ix_side[i], n4, -3.0)
                add_syn(synapses, and_side[s][i], n6, 6.0)
                add_syn(synapses, ix_side[i], n6, -3.0)
            t2.append(n2)
            t4.append(n4)
            t6.append(n6)

        i_n2_ge2 = add_neuron(neurons, "I", 0.1, -4.5)
        i_n6_ge2 = add_neuron(neurons, "I", 0.1, -4.5)
        app2 = []
        avr2 = []
        app4 = []
        avr4 = []
        for s in range(n_slots):
            add_syn(synapses, t2[s], i_n2_ge2, 3.0)
            add_syn(synapses, t6[s], i_n6_ge2, 3.0)

            ap2 = add_neuron(neurons, "E", 0.1, -4.5)
            add_syn(synapses, t2[s], ap2, 3.0)
            add_syn(synapses, val[s], ap2, 3.0)
            app2.append(ap2)

            av2 = add_neuron(neurons, "E", 0.1, -1.5)
            add_syn(synapses, t2[s], av2, 3.0)
            add_syn(synapses, ival[s], av2, -3.0)
            avr2.append(av2)

            ap4 = add_neuron(neurons, "E", 0.1, -4.5)
            add_syn(synapses, t4[s], ap4, 3.0)
            add_syn(synapses, val[s], ap4, 3.0)
            app4.append(ap4)

            av4 = add_neuron(neurons, "E", 0.1, -1.5)
            add_syn(synapses, t4[s], av4, 3.0)
            add_syn(synapses, ival[s], av4, -3.0)
            avr4.append(av4)

        sapp2 = add_neuron(neurons, "E", 0.1, -1.5)
        savr2 = add_neuron(neurons, "E", 0.1, -1.5)
        sapp4 = add_neuron(neurons, "E", 0.1, -4.5)
        savr4 = add_neuron(neurons, "E", 0.1, -4.5)

        add_syn(synapses, i_n2_ge2, sapp2, -12.0)
        add_syn(synapses, i_n2_ge2, savr2, -12.0)
        add_syn(synapses, i_n6_ge2, sapp4, -12.0)
        add_syn(synapses, i_n6_ge2, savr4, -12.0)
        add_inp(inputs, 74, sapp4, 3.0)
        add_inp(inputs, 74, savr4, 3.0)
        for s in range(n_slots):
            add_syn(synapses, app2[s], sapp2, 3.0)
            add_syn(synapses, avr2[s], savr2, 3.0)
            add_syn(synapses, app4[s], sapp4, 3.0)
            add_syn(synapses, avr4[s], savr4, 3.0)

        sapp = add_neuron(neurons, "E", 0.1, -1.5)
        add_syn(synapses, sapp2, sapp, 3.0)
        add_syn(synapses, sapp4, sapp, 3.0)

        savr = add_neuron(neurons, "E", 0.1, -1.5)
        add_syn(synapses, savr2, savr, 3.0)
        add_syn(synapses, savr4, savr, 3.0)

        side_app.append(sapp)
        side_avr.append(savr)

    out_l = add_neuron(neurons, "E", 0.1, -4.5)
    add_syn(synapses, side_app[0], out_l, 3.0)
    add_syn(synapses, side_avr[1], out_l, 3.0)

    out_r = add_neuron(neurons, "E", 0.1, -4.5)
    add_syn(synapses, side_app[1], out_r, 3.0)
    add_syn(synapses, side_avr[0], out_r, 3.0)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [out_l, out_r],
    }