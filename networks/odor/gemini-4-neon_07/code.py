def addN(neurons, ntype, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": 0.1, "bias": bias})
    return idx


def addSide(neurons, synapses, inputs, rec, mem, vPosI, vNegI):
    andM = []
    for j in range(4):
        row = []
        for i in range(36):
            nid = addN(neurons, "E", -7.5)
            synapses.append([rec[i], nid, 5.0])
            synapses.append([mem[j][i], nid, 5.0])
            row.append(nid)
        andM.append(row)

    cnt = addN(neurons, "I", 0.0)
    wCnt = 1.0 / 36.0
    for i in range(36):
        synapses.append([rec[i], cnt, wCnt])

    simE = []
    simI = []
    wAnd = 1.0 / 3.0
    for j in range(4):
        se = addN(neurons, "E", 0.0)
        si = addN(neurons, "I", 0.0)
        for i in range(36):
            synapses.append([andM[j][i], se, wAnd])
            synapses.append([andM[j][i], si, wAnd])
        synapses.append([cnt, se, -6.0])
        synapses.append([cnt, si, -6.0])
        simE.append(se)
        simI.append(si)

    beat = []
    for j in range(4):
        row = []
        for k in range(4):
            if k == j:
                row.append(-1)
            else:
                b = addN(neurons, "I", -1.2)
                synapses.append([simE[k], b, 12.0])
                synapses.append([simI[j], b, -12.0])
                row.append(b)
        beat.append(row)

    winPos = []
    winNeg = []
    for j in range(4):
        wp = addN(neurons, "E", -6.0)
        wn = addN(neurons, "E", -6.0)
        synapses.append([simE[j], wp, 12.0])
        synapses.append([simE[j], wn, 12.0])
        inputs.append([74, wp, 3.2])
        inputs.append([74, wn, 3.2])
        for k in range(4):
            if k != j:
                synapses.append([beat[j][k], wp, -12.0])
                synapses.append([beat[j][k], wn, -12.0])
        synapses.append([vNegI[j], wp, -12.0])
        synapses.append([vPosI[j], wn, -12.0])
        winPos.append(wp)
        winNeg.append(wn)

    hasPosE = addN(neurons, "E", -2.0)
    hasPosI = addN(neurons, "I", -2.0)
    hasNegE = addN(neurons, "E", -2.0)
    hasNegI = addN(neurons, "I", -2.0)
    for j in range(4):
        synapses.append([winPos[j], hasPosE, 4.0])
        synapses.append([winPos[j], hasPosI, 4.0])
        synapses.append([winNeg[j], hasNegE, 4.0])
        synapses.append([winNeg[j], hasNegI, 4.0])

    return [hasPosE, hasPosI, hasNegE, hasNegI]


def build():
    neurons = []
    synapses = []
    inputs = []

    left = []
    right = []
    for i in range(36):
        nl = addN(neurons, "E", -4.0)
        inputs.append([i, nl, 10.0])
        left.append(nl)
        nr = addN(neurons, "E", -4.0)
        inputs.append([36 + i, nr, 10.0])
        right.append(nr)

    leftPresI = addN(neurons, "I", -4.0)
    for i in range(36):
        inputs.append([i, leftPresI, 10.0])

    trace = []
    for i in range(36):
        nt = addN(neurons, "E", -1.0)
        synapses.append([nt, nt, 2.0])
        synapses.append([left[i], nt, 8.0])
        synapses.append([leftPresI, nt, -4.0])
        trace.append(nt)

    mem = []
    for j in range(4):
        row = []
        for i in range(36):
            nm = addN(neurons, "E", -6.0)
            synapses.append([nm, nm, 12.0])
            synapses.append([trace[i], nm, 2.6])
            inputs.append([72, nm, 2.6])
            inputs.append([73, nm, 2.6])
            row.append(nm)
        mem.append(row)

    andT = []
    for j in range(4):
        row = []
        for i in range(36):
            na = addN(neurons, "E", -7.5)
            synapses.append([trace[i], na, 5.0])
            synapses.append([mem[j][i], na, 5.0])
            row.append(na)
        andT.append(row)

    matchE = []
    matchI = []
    for j in range(4):
        me = addN(neurons, "E", -7.5)
        mi = addN(neurons, "I", -7.5)
        for i in range(36):
            synapses.append([andT[j][i], me, 1.5])
            synapses.append([andT[j][i], mi, 1.5])
        matchE.append(me)
        matchI.append(mi)

    busy = []
    used = []
    usedI = []
    for j in range(4):
        nb = addN(neurons, "E", -5.0)
        synapses.append([nb, nb, 10.0])
        inputs.append([72, nb, 3.5])
        inputs.append([73, nb, 3.5])
        busy.append(nb)

        nu = addN(neurons, "E", -2.0)
        synapses.append([nu, nu, 6.0])
        synapses.append([nb, nu, 4.0])
        inputs.append([72, nu, -6.0])
        inputs.append([73, nu, -6.0])
        used.append(nu)

        nui = addN(neurons, "I", -2.0)
        synapses.append([nu, nui, 4.0])
        usedI.append(nui)

    nextFree = []
    for j in range(4):
        if j == 0:
            nf = addN(neurons, "E", 2.0)
        else:
            nf = addN(neurons, "E", -2.0)
            synapses.append([used[j - 1], nf, 4.0])
        synapses.append([usedI[j], nf, -4.0])
        for m in range(4):
            synapses.append([matchI[m], nf, -4.0])
        nextFree.append(nf)

    sel = []
    for j in range(4):
        ns = addN(neurons, "E", -1.5)
        synapses.append([matchE[j], ns, 4.0])
        synapses.append([nextFree[j], ns, 4.0])
        sel.append(ns)

    for j in range(4):
        synapses.append([sel[j], busy[j], 3.5])
        for i in range(36):
            synapses.append([sel[j], mem[j][i], 2.6])

    vPos = []
    vNeg = []
    vPosI = []
    vNegI = []
    for j in range(4):
        ep = addN(neurons, "I", -7.5)
        synapses.append([sel[j], ep, 5.0])
        inputs.append([73, ep, 5.0])

        en = addN(neurons, "I", -7.5)
        synapses.append([sel[j], en, 5.0])
        inputs.append([72, en, 5.0])

        vp = addN(neurons, "E", -2.5)
        synapses.append([vp, vp, 5.0])
        synapses.append([sel[j], vp, 1.8])
        synapses.append([ep, vp, -12.0])
        inputs.append([72, vp, 1.8])
        vPos.append(vp)

        vn = addN(neurons, "E", -2.5)
        synapses.append([vn, vn, 5.0])
        synapses.append([sel[j], vn, 1.8])
        synapses.append([en, vn, -12.0])
        inputs.append([73, vn, 1.8])
        vNeg.append(vn)

        vpi = addN(neurons, "I", -2.0)
        synapses.append([vp, vpi, 4.0])
        vPosI.append(vpi)

        vni = addN(neurons, "I", -2.0)
        synapses.append([vn, vni, 4.0])
        vNegI.append(vni)

    resL = addSide(neurons, synapses, inputs, left, mem, vPosI, vNegI)
    resR = addSide(neurons, synapses, inputs, right, mem, vPosI, vNegI)

    outL = addN(neurons, "E", 0.5)
    outR = addN(neurons, "E", 0.5)

    synapses.append([resL[0], outL, 0.5])
    synapses.append([resL[3], outL, -0.5])
    synapses.append([resR[1], outL, -0.5])
    synapses.append([resR[2], outL, 0.5])

    synapses.append([resR[0], outR, 0.5])
    synapses.append([resR[3], outR, -0.5])
    synapses.append([resL[1], outR, -0.5])
    synapses.append([resL[2], outR, 0.5])

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [outL, outR],
    }
