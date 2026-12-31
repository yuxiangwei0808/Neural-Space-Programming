def addn(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": tau, "bias": bias})
    return idx


def build():
    neurons = []
    synapses = []
    inputs = []
    tau = 0.1
    nrec = 36
    nslot = 4

    xle = []
    xli = []
    xre = []
    xri = []
    for i in range(nrec):
        u = addn(neurons, "E", tau, -2.0)
        inputs.append([i, u, 6.0])
        xle.append(u)

        u = addn(neurons, "I", tau, -2.0)
        inputs.append([i, u, 6.0])
        xli.append(u)

        u = addn(neurons, "E", tau, -2.0)
        inputs.append([36 + i, u, 6.0])
        xre.append(u)

        u = addn(neurons, "I", tau, -2.0)
        inputs.append([36 + i, u, 6.0])
        xri.append(u)

    ple = addn(neurons, "E", tau, -2.0)
    pli = addn(neurons, "I", tau, -2.0)
    pre = addn(neurons, "E", tau, -2.0)
    for i in range(nrec):
        inputs.append([i, ple, 6.0])
        inputs.append([i, pli, 6.0])
        inputs.append([36 + i, pre, 6.0])

    bl = []
    for i in range(nrec):
        u = addn(neurons, "E", tau, -1.0)
        synapses.append([u, u, 3.0])
        synapses.append([xle[i], u, 10.0])
        synapses.append([pli, u, -4.5])
        bl.append(u)

    mem = []
    val = []
    occm = []
    occse = []
    occsi = []
    for s in range(nslot):
        row = []
        for i in range(nrec):
            u = addn(neurons, "E", tau, -2.5)
            synapses.append([u, u, 8.0])
            synapses.append([bl[i], u, 2.0])
            row.append(u)
        mem.append(row)

        v = addn(neurons, "E", tau, -1.5)
        synapses.append([v, v, 4.0])
        val.append(v)

        om = addn(neurons, "E", tau, -2.0)
        synapses.append([om, om, 6.0])
        occm.append(om)

        ose = addn(neurons, "E", tau, -2.0)
        synapses.append([ose, ose, 6.0])
        synapses.append([om, ose, 4.0])
        inputs.append([72, ose, -6.0])
        inputs.append([73, ose, -6.0])
        occse.append(ose)

        osi = addn(neurons, "I", tau, -1.5)
        synapses.append([ose, osi, 4.0])
        occsi.append(osi)

    andl = []
    andr = []
    for s in range(nslot):
        rl = []
        rr = []
        for i in range(nrec):
            ul = addn(neurons, "E", tau, -5.0)
            synapses.append([xle[i], ul, 4.0])
            synapses.append([mem[s][i], ul, 4.0])
            rl.append(ul)

            ur = addn(neurons, "E", tau, -5.0)
            synapses.append([xre[i], ur, 4.0])
            synapses.append([mem[s][i], ur, 4.0])
            rr.append(ur)
        andl.append(rl)
        andr.append(rr)

    exm = []
    lme = []
    lmi = []
    for s in range(nslot):
        em = addn(neurons, "E", tau, -7.5)
        for i in range(nrec):
            synapses.append([andl[s][i], em, 1.1])
        synapses.append([occse[s], em, 2.2])
        exm.append(em)

        le = addn(neurons, "E", tau, -1.0)
        synapses.append([le, le, 3.0])
        synapses.append([em, le, 10.0])
        synapses.append([pli, le, -4.5])
        lme.append(le)

        li = addn(neurons, "I", tau, -1.5)
        synapses.append([le, li, 4.0])
        lmi.append(li)

    nemp = []
    wnew = []
    sapp = []
    sav = []
    for s in range(nslot):
        if s == 0:
            ne = addn(neurons, "E", tau, 1.5)
        else:
            ne = addn(neurons, "E", tau, -1.5)
            synapses.append([occse[s - 1], ne, 3.0])
        synapses.append([occsi[s], ne, -3.0])
        for k in range(nslot):
            synapses.append([lmi[k], ne, -3.0])
        nemp.append(ne)

        wn = addn(neurons, "E", tau, -7.5)
        inputs.append([72, wn, 5.0])
        inputs.append([73, wn, 5.0])
        synapses.append([ne, wn, 5.0])
        wnew.append(wn)

        for i in range(nrec):
            synapses.append([wn, mem[s][i], 2.0])
        synapses.append([wn, occm[s], 6.0])

        sa = addn(neurons, "E", tau, -7.5)
        inputs.append([72, sa, 5.0])
        synapses.append([ne, sa, 5.0])
        synapses.append([lme[s], sa, 5.0])
        synapses.append([sa, val[s], 7.0])
        sapp.append(sa)

        sv = addn(neurons, "I", tau, -7.5)
        inputs.append([73, sv, 5.0])
        synapses.append([ne, sv, 5.0])
        synapses.append([lme[s], sv, 5.0])
        synapses.append([sv, val[s], -7.0])
        sav.append(sv)

    sideands = [andl, andr]
    sidexi = [xli, xri]
    sidepe = [ple, pre]
    strg = []
    rel = []
    sas = []
    sar = []

    for side in range(2):
        sands = sideands[side]
        sxi = sidexi[side]
        spe = sidepe[side]

        n2e = []
        n2i = []
        n4e = []
        n6e = []
        for s in range(nslot):
            u2e = addn(neurons, "E", tau, -6.5)
            u2i = addn(neurons, "I", tau, -6.5)
            u4e = addn(neurons, "E", tau, -2.5)
            u6e = addn(neurons, "E", tau, -3.5)
            for i in range(nrec):
                synapses.append([sands[s][i], u2e, 4.0])
                synapses.append([sxi[i], u2e, -2.0])
                synapses.append([sands[s][i], u2i, 4.0])
                synapses.append([sxi[i], u2i, -2.0])
                synapses.append([sands[s][i], u4e, 4.0])
                synapses.append([sxi[i], u4e, -2.0])
                synapses.append([sands[s][i], u6e, 4.0])
                synapses.append([sxi[i], u6e, -2.0])
            synapses.append([occse[s], u6e, 2.5])
            synapses.append([spe, u6e, 2.5])
            n2e.append(u2e)
            n2i.append(u2i)
            n4e.append(u4e)
            n6e.append(u6e)

        g2 = addn(neurons, "I", tau, -7.0)
        g6 = addn(neurons, "I", tau, -7.0)
        for s in range(nslot):
            synapses.append([n2e[s], g2, 5.0])
            synapses.append([n6e[s], g6, 5.0])

        st = addn(neurons, "E", tau, -1.0)
        for s in range(nslot):
            synapses.append([n2e[s], st, 2.5])
        synapses.append([g2, st, -10.0])
        strg.append(st)

        rlx = addn(neurons, "E", tau, -5.0)
        inputs.append([74, rlx, 4.0])
        for s in range(nslot):
            synapses.append([n4e[s], rlx, 2.5])
            synapses.append([n2i[s], rlx, -4.0])
        synapses.append([g6, rlx, -10.0])
        rel.append(rlx)

        a2 = addn(neurons, "E", tau, -2.5)
        a4 = addn(neurons, "E", tau, -2.5)
        for s in range(nslot):
            p2 = addn(neurons, "E", tau, -7.5)
            synapses.append([n2e[s], p2, 5.0])
            synapses.append([val[s], p2, 5.0])
            synapses.append([p2, a2, 6.0])

            p4 = addn(neurons, "E", tau, -7.5)
            synapses.append([n4e[s], p4, 5.0])
            synapses.append([val[s], p4, 5.0])
            synapses.append([p4, a4, 6.0])

        vs = addn(neurons, "E", tau, -7.5)
        synapses.append([st, vs, 5.0])
        synapses.append([a2, vs, 5.0])
        sas.append(vs)

        vr = addn(neurons, "E", tau, -7.5)
        synapses.append([rlx, vr, 5.0])
        synapses.append([a4, vr, 5.0])
        sar.append(vr)

    outl = addn(neurons, "E", tau, -7.5)
    synapses.append([sas[0], outl, 5.0])
    synapses.append([sar[0], outl, 5.0])
    synapses.append([strg[1], outl, 5.0])
    synapses.append([rel[1], outl, 5.0])

    outr = addn(neurons, "E", tau, -7.5)
    synapses.append([sas[1], outr, 5.0])
    synapses.append([sar[1], outr, 5.0])
    synapses.append([strg[0], outr, 5.0])
    synapses.append([rel[0], outr, 5.0])

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [outl, outr],
    }