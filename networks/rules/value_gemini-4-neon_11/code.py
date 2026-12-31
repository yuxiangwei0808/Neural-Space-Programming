def addn(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": tau, "bias": bias})
    return idx


def adds(synapses, src, dst, weight):
    synapses.append([src, dst, weight])


def addi(inputs, port, dst, weight):
    inputs.append([port, dst, weight])


def build():
    neurons = []
    synapses = []
    inputs = []
    tau = 0.1
    nrec = 36
    nslot = 4

    xl = []
    for j in range(nrec):
        nid = addn(neurons, "E", tau, -1.0)
        addi(inputs, j, nid, 3.0)
        xl.append(nid)

    xi = []
    for side in range(2):
        row = []
        base = side * nrec
        for j in range(nrec):
            nid = addn(neurons, "I", tau, -1.0)
            addi(inputs, base + j, nid, 3.0)
            row.append(nid)
        xi.append(row)

    stime = []
    for side in range(2):
        nid = addn(neurons, "E", tau, -0.5)
        base = side * nrec
        for j in range(nrec):
            addi(inputs, base + j, nid, 2.0)
        stime.append(nid)

    stimli = addn(neurons, "I", tau, -0.5)
    for j in range(nrec):
        addi(inputs, j, stimli, 2.0)

    mem = []
    occ = []
    occi = []
    vapp = []
    vav = []
    rstapp = []
    rstav = []
    for s in range(nslot):
        mrow = []
        for j in range(nrec):
            mrow.append(addn(neurons, "E", tau, -5.5))
        mem.append(mrow)
        occ.append(addn(neurons, "E", tau, -3.0))
        occi.append(addn(neurons, "I", tau, -0.5))
        vapp.append(addn(neurons, "E", tau, -3.0))
        vav.append(addn(neurons, "E", tau, -3.0))
        rstapp.append(addn(neurons, "I", tau, -4.5))
        rstav.append(addn(neurons, "I", tau, -4.5))

    andg = []
    for side in range(2):
        sgrid = []
        base = side * nrec
        for s in range(nslot):
            row = []
            for j in range(nrec):
                nid = addn(neurons, "E", tau, -4.4)
                addi(inputs, base + j, nid, 3.2)
                adds(synapses, mem[s][j], nid, 3.2)
                row.append(nid)
            sgrid.append(row)
        andg.append(sgrid)

    buf = []
    for j in range(nrec):
        nid = addn(neurons, "E", tau, -1.5)
        adds(synapses, nid, nid, 4.0)
        adds(synapses, xl[j], nid, 9.0)
        adds(synapses, stimli, nid, -5.0)
        buf.append(nid)

    matche = []
    matchi = []
    for s in range(nslot):
        me = addn(neurons, "E", tau, -7.5)
        mi = addn(neurons, "I", tau, -7.5)
        for j in range(nrec):
            adds(synapses, andg[0][s][j], me, 1.5)
            adds(synapses, andg[0][s][j], mi, 1.5)
        matche.append(me)
        matchi.append(mi)

    freeslot = []
    for s in range(nslot):
        nid = addn(neurons, "E", tau, -0.5 - 2.0 * s)
        adds(synapses, stime[0], nid, 2.0)
        for k in range(s):
            adds(synapses, occ[k], nid, 2.0)
        adds(synapses, occi[s], nid, -3.0)
        for k in range(nslot):
            adds(synapses, matchi[k], nid, -3.0)
        freeslot.append(nid)

    target = []
    for s in range(nslot):
        nid = addn(neurons, "E", tau, -1.5)
        adds(synapses, nid, nid, 4.0)
        adds(synapses, matche[s], nid, 10.0)
        adds(synapses, freeslot[s], nid, 10.0)
        adds(synapses, stimli, nid, -5.0)
        target.append(nid)

    for s in range(nslot):
        ts = target[s]
        for j in range(nrec):
            mj = mem[s][j]
            addi(inputs, 72, mj, 2.5)
            addi(inputs, 73, mj, 2.5)
            adds(synapses, mj, mj, 8.5)
            adds(synapses, buf[j], mj, 2.5)
            adds(synapses, ts, mj, 2.5)

        os = occ[s]
        addi(inputs, 72, os, 2.2)
        addi(inputs, 73, os, 2.2)
        adds(synapses, os, os, 6.0)
        adds(synapses, ts, os, 2.2)
        adds(synapses, os, occi[s], 2.0)

        addi(inputs, 73, rstapp[s], 3.0)
        adds(synapses, ts, rstapp[s], 3.0)
        addi(inputs, 72, rstav[s], 3.0)
        adds(synapses, ts, rstav[s], 3.0)

        va = vapp[s]
        addi(inputs, 72, va, 2.2)
        adds(synapses, va, va, 6.0)
        adds(synapses, ts, va, 2.2)
        adds(synapses, rstapp[s], va, -12.0)

        vv = vav[s]
        addi(inputs, 73, vv, 2.2)
        adds(synapses, vv, vv, 6.0)
        adds(synapses, ts, vv, 2.2)
        adds(synapses, rstav[s], vv, -12.0)

    de2 = []
    di2 = []
    de4 = []
    di4 = []
    de6 = []
    di6 = []
    de8 = []
    for side in range(2):
        rde2 = []
        rdi2 = []
        rde4 = []
        rdi4 = []
        rde6 = []
        rdi6 = []
        rde8 = []
        for s in range(nslot):
            n1 = addn(neurons, "E", tau, -6.5)
            n2 = addn(neurons, "I", tau, -6.5)
            n3 = addn(neurons, "E", tau, -2.5)
            n4 = addn(neurons, "I", tau, -2.5)
            n5 = addn(neurons, "E", tau, -3.0)
            n6 = addn(neurons, "I", tau, -3.0)
            n7 = addn(neurons, "E", tau, -2.0)
            dlist = [n1, n2, n3, n4, n5, n6, n7]
            for dn in dlist:
                for j in range(nrec):
                    adds(synapses, andg[side][s][j], dn, 4.0)
                    adds(synapses, xi[side][j], dn, -2.0)
            adds(synapses, stime[side], n5, 4.5)
            adds(synapses, stime[side], n6, 4.5)
            adds(synapses, stime[side], n7, 7.5)
            rde2.append(n1)
            rdi2.append(n2)
            rde4.append(n3)
            rdi4.append(n4)
            rde6.append(n5)
            rdi6.append(n6)
            rde8.append(n7)
        de2.append(rde2)
        di2.append(rdi2)
        de4.append(rde4)
        di4.append(rdi4)
        de6.append(rde6)
        di6.append(rdi6)
        de8.append(rde8)

    anye = []
    anyi = []
    for side in range(2):
        sanye = []
        sanyi = []
        for band in range(4):
            banye = []
            banyi = []
            for val in range(2):
                ae = addn(neurons, "E", tau, -0.5)
                ai = addn(neurons, "I", tau, -0.5)
                for s in range(nslot):
                    vsrc = vapp[s] if val == 0 else vav[s]
                    bp = addn(neurons, "E", tau, -2.5)
                    adds(synapses, vsrc, bp, 2.0)
                    if band == 0:
                        adds(synapses, de2[side][s], bp, 2.0)
                    elif band == 1:
                        adds(synapses, de4[side][s], bp, 2.0)
                        adds(synapses, di2[side][s], bp, -4.0)
                    elif band == 2:
                        adds(synapses, de6[side][s], bp, 2.0)
                        adds(synapses, di4[side][s], bp, -4.0)
                    else:
                        adds(synapses, de8[side][s], bp, 2.0)
                        adds(synapses, di6[side][s], bp, -4.0)
                    adds(synapses, bp, ae, 2.0)
                    adds(synapses, bp, ai, 2.0)
                banye.append(ae)
                banyi.append(ai)
            sanye.append(banye)
            sanyi.append(banyi)
        anye.append(sanye)
        anyi.append(sanyi)

    sle2 = []
    sc16 = []
    sc18 = []
    for side in range(2):
        rs2 = []
        rs6 = []
        rs8 = []
        for val in range(2):
            opp = 1 - val
            n2 = addn(neurons, "E", tau, -0.5)
            adds(synapses, anye[side][0][val], n2, 2.0)
            adds(synapses, anyi[side][0][opp], n2, -3.0)

            n6 = addn(neurons, "E", tau, -4.5)
            addi(inputs, 74, n6, 2.0)
            adds(synapses, anye[side][1][val], n6, 2.0)
            adds(synapses, anye[side][2][val], n6, 2.0)
            adds(synapses, anyi[side][0][0], n6, -3.0)
            adds(synapses, anyi[side][0][1], n6, -3.0)
            adds(synapses, anyi[side][1][opp], n6, -3.0)
            adds(synapses, anyi[side][2][opp], n6, -3.0)

            n8 = addn(neurons, "E", tau, -4.5)
            addi(inputs, 74, n8, 2.0)
            adds(synapses, anye[side][1][val], n8, 2.0)
            adds(synapses, anye[side][3][val], n8, 2.0)
            adds(synapses, anyi[side][0][0], n8, -3.0)
            adds(synapses, anyi[side][0][1], n8, -3.0)
            adds(synapses, anyi[side][1][opp], n8, -3.0)
            adds(synapses, anyi[side][2][0], n8, -3.0)
            adds(synapses, anyi[side][2][1], n8, -3.0)
            adds(synapses, anyi[side][3][opp], n8, -3.0)

            rs2.append(n2)
            rs6.append(n6)
            rs8.append(n8)
        sle2.append(rs2)
        sc16.append(rs6)
        sc18.append(rs8)

    outs = []
    for side in range(2):
        other = 1 - side
        on = addn(neurons, "E", tau, -2.5)
        adds(synapses, sle2[side][0], on, 2.0)
        adds(synapses, sc16[side][0], on, 2.0)
        adds(synapses, sc18[side][0], on, 2.0)
        adds(synapses, sle2[other][1], on, 2.0)
        adds(synapses, sc16[other][1], on, 2.0)
        adds(synapses, sc18[other][1], on, 2.0)
        outs.append(on)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [outs[0], outs[1]],
    }