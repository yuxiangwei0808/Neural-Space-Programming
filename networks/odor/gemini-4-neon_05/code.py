def addn(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": tau, "bias": bias})
    return idx


def build():
    neurons = []
    synapses = []
    inputs = []

    nrec = 36
    nslots = 4
    nlev = 6

    lbin = []
    rbin = []
    lslow = []
    for r in range(nrec):
        idx = addn(neurons, "E", 0.1, -2.0)
        lbin.append(idx)
        inputs.append([r, idx, 5.0])

        idx = addn(neurons, "E", 0.1, -2.0)
        rbin.append(idx)
        inputs.append([36 + r, idx, 5.0])

        idx = addn(neurons, "E", 0.2, -2.0)
        lslow.append(idx)
        inputs.append([r, idx, 5.0])

    iclr = addn(neurons, "I", 0.1, -1.0)
    for r in range(nrec):
        inputs.append([r, iclr, 2.0])

    buf = []
    for r in range(nrec):
        idx = addn(neurons, "E", 0.1, -3.0)
        buf.append(idx)
        inputs.append([r, idx, 6.0])
        synapses.append([idx, idx, 6.0])
        synapses.append([lslow[r], idx, 6.0])
        synapses.append([iclr, idx, -6.0])

    mem = []
    andbuf = []
    for j in range(nslots):
        mrow = []
        abrow = []
        for r in range(nrec):
            mrow.append(addn(neurons, "E", 0.1, -8.0))
            abrow.append(addn(neurons, "E", 0.1, -5.5))
        mem.append(mrow)
        andbuf.append(abrow)

    occpre = []
    occ = []
    iocc = []
    match = []
    sel = []
    iclrapp = []
    iclrav = []
    app = []
    av = []

    for j in range(nslots):
        occpre.append(addn(neurons, "E", 0.1, -4.0))
        occ.append(addn(neurons, "E", 0.1, -3.0))
        iocc.append(addn(neurons, "I", 0.1, -1.5))
        match.append(addn(neurons, "E", 0.1, -7.9))
        sel.append(addn(neurons, "E", 0.1, round(-(2.5 * j - 1.5), 4)))
        iclrapp.append(addn(neurons, "I", 0.1, -8.0))
        iclrav.append(addn(neurons, "I", 0.1, -8.0))
        app.append(addn(neurons, "E", 0.1, -3.0))
        av.append(addn(neurons, "E", 0.1, -3.0))

    ianymatch = addn(neurons, "I", 0.1, -1.5)

    for j in range(nslots):
        for r in range(nrec):
            m = mem[j][r]
            inputs.append([72, m, 3.2])
            inputs.append([73, m, 3.2])
            synapses.append([m, m, 11.0])
            synapses.append([buf[r], m, 3.2])
            synapses.append([sel[j], m, 3.2])

            ab = andbuf[j][r]
            synapses.append([buf[r], ab, 4.0])
            synapses.append([m, ab, 4.0])
            synapses.append([ab, match[j], 1.2])

        op = occpre[j]
        inputs.append([72, op, 2.6])
        inputs.append([73, op, 2.6])
        synapses.append([op, op, 7.0])
        synapses.append([sel[j], op, 2.6])

        oc = occ[j]
        inputs.append([72, oc, -6.0])
        inputs.append([73, oc, -6.0])
        synapses.append([oc, oc, 10.0])
        synapses.append([op, oc, 4.5])

        synapses.append([oc, iocc[j], 4.0])
        synapses.append([oc, match[j], 2.0])
        synapses.append([match[j], ianymatch, 5.0])

        sj = sel[j]
        synapses.append([match[j], sj, 12.0])
        synapses.append([ianymatch, sj, -5.0])
        synapses.append([iocc[j], sj, -5.0])
        for i in range(j):
            synapses.append([occ[i], sj, 2.5])

        inputs.append([73, iclrapp[j], 6.0])
        synapses.append([sj, iclrapp[j], 6.0])

        inputs.append([72, iclrav[j], 6.0])
        synapses.append([sj, iclrav[j], 6.0])

        aj = app[j]
        inputs.append([72, aj, 2.2])
        synapses.append([aj, aj, 6.0])
        synapses.append([sj, aj, 2.0])
        synapses.append([iclrapp[j], aj, -12.0])

        vj = av[j]
        inputs.append([73, vj, 2.2])
        synapses.append([vj, vj, 6.0])
        synapses.append([sj, vj, 2.0])
        synapses.append([iclrav[j], vj, -12.0])

    out = []
    for s in range(2):
        base = 36 * s
        sbin = lbin if s == 0 else rbin

        ands = []
        ge = []
        for j in range(nslots):
            arow = []
            for r in range(nrec):
                idx = addn(neurons, "E", 0.1, -5.5)
                arow.append(idx)
                inputs.append([base + r, idx, 4.0])
                synapses.append([mem[j][r], idx, 4.0])
            ands.append(arow)

            grow = []
            for ki in range(nlev):
                k = ki + 1
                gidx = addn(neurons, "E", 0.1, round(-(1.54 * k - 1.32), 4))
                grow.append(gidx)
                for r in range(nrec):
                    synapses.append([arow[r], gidx, 1.54])
            ge.append(grow)

        anyge = []
        for ki in range(nlev):
            agidx = addn(neurons, "I", 0.1, -1.5)
            anyge.append(agidx)
            for j in range(nslots):
                synapses.append([ge[j][ki], agidx, 5.0])

        winapp = []
        iwinav = []
        for j in range(nslots):
            wa = addn(neurons, "E", 0.1, -4.5)
            wv = addn(neurons, "I", 0.1, -4.5)
            winapp.append(wa)
            iwinav.append(wv)
            for ki in range(nlev):
                gw = 6.0 if ki == 0 else 3.0
                synapses.append([ge[j][ki], wa, gw])
                synapses.append([ge[j][ki], wv, gw])
                synapses.append([anyge[ki], wa, -3.0])
                synapses.append([anyge[ki], wv, -3.0])
            synapses.append([app[j], wa, 3.0])
            synapses.append([av[j], wv, 3.0])

        idistbad = addn(neurons, "I", 0.1, 3.5)
        inputs.append([74, idistbad, -12.0])
        for r in range(nrec):
            synapses.append([sbin[r], idistbad, 1.0])
        for ki in range(nlev):
            synapses.append([anyge[ki], idistbad, -2.0])

        oidx = addn(neurons, "E", 0.1, -1.5)
        for j in range(nslots):
            synapses.append([winapp[j], oidx, 5.0])
            synapses.append([iwinav[j], oidx, -12.0])
        synapses.append([idistbad, oidx, -12.0])
        out.append(oidx)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [out[0], out[1]],
    }
