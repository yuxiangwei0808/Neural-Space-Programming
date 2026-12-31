def addN(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": tau, "bias": bias})
    return idx


def build():
    neurons = []
    synapses = []
    inputs = []

    biasI = addN(neurons, "I", 0.1, 4.0)

    recL = []
    recR = []
    both = []
    for i in range(36):
        nL = addN(neurons, "E", 0.1, -4.0)
        inputs.append([i, nL, 12.0])
        recL.append(nL)

        nR = addN(neurons, "E", 0.1, -4.0)
        inputs.append([36 + i, nR, 12.0])
        recR.append(nR)

        nB = addN(neurons, "E", 0.1, -7.5)
        inputs.append([i, nB, 5.5])
        inputs.append([36 + i, nB, 5.5])
        both.append(nB)

    recSide = [recL, recR]

    negSumSide = [[], []]
    w12 = 1.0 / 12.0
    w24 = 1.0 / 24.0
    for side in range(2):
        for c in range(3):
            ns = addN(neurons, "I", 0.1, 0.0)
            for i in range(36):
                synapses.append([recSide[side][i], ns, w12])
            negSumSide[side].append(ns)

    sumLR = []
    for c in range(2):
        slr = addN(neurons, "E", 0.1, 0.0)
        for i in range(36):
            synapses.append([recL[i], slr, w24])
            synapses.append([recR[i], slr, w24])
        sumLR.append(slr)

    sumBothI = []
    for c in range(2):
        sb = addN(neurons, "I", 0.1, 0.0)
        for i in range(36):
            synapses.append([both[i], sb, w12])
        sumBothI.append(sb)

    mismatchI = addN(neurons, "I", 0.1, -1.0)
    for c in range(2):
        synapses.append([sumLR[c], mismatchI, 12.0])
        synapses.append([sumBothI[c], mismatchI, -12.0])

    anyInputI = addN(neurons, "I", 0.1, -1.0)
    for p in range(72):
        inputs.append([p, anyInputI, 4.0])
    inputs.append([72, anyInputI, 8.0])
    inputs.append([73, anyInputI, 8.0])

    blankDurE = addN(neurons, "E", 0.4, 2.0)
    synapses.append([anyInputI, blankDurE, -6.0])

    blankResetI = addN(neurons, "I", 0.1, -6.0)
    synapses.append([blankDurE, blankResetI, 8.0])
    synapses.append([anyInputI, blankResetI, -10.0])
    for p in range(72):
        inputs.append([p, blankResetI, -2.0])
    inputs.append([72, blankResetI, -8.0])
    inputs.append([73, blankResetI, -8.0])

    outFastI = addN(neurons, "I", 0.1, -1.0)
    inputs.append([72, outFastI, 8.0])
    inputs.append([73, outFastI, 8.0])

    outSlowE = addN(neurons, "E", 0.35, -1.0)
    inputs.append([72, outSlowE, 12.0])
    inputs.append([73, outSlowE, 12.0])

    postOutE = addN(neurons, "E", 0.1, -1.5)
    synapses.append([outSlowE, postOutE, 12.0])
    synapses.append([outFastI, postOutE, -12.0])

    postOutI = addN(neurons, "I", 0.1, -1.5)
    synapses.append([outSlowE, postOutI, 12.0])
    synapses.append([outFastI, postOutI, -12.0])

    condBuf = []
    for i in range(36):
        cb = addN(neurons, "E", 0.1, -2.5)
        synapses.append([cb, cb, 4.5])
        synapses.append([both[i], cb, 4.0])
        synapses.append([mismatchI, cb, -12.0])
        synapses.append([postOutI, cb, -8.0])
        synapses.append([blankResetI, cb, -5.0])
        condBuf.append(cb)

    mem = []
    pendOcc = []
    occ = []
    occI = []
    valP = []
    valN = []
    for s in range(4):
        slotMem = []
        for i in range(36):
            m = addN(neurons, "E", 0.1, -4.0)
            synapses.append([m, m, 8.0])
            synapses.append([condBuf[i], m, 2.5])
            slotMem.append(m)
        mem.append(slotMem)

        po = addN(neurons, "E", 0.1, -2.0)
        synapses.append([po, po, 4.0])
        pendOcc.append(po)

        oc = addN(neurons, "E", 0.1, -3.0)
        synapses.append([oc, oc, 6.0])
        synapses.append([po, oc, 2.5])
        synapses.append([postOutE, oc, 2.5])
        occ.append(oc)

        oci = addN(neurons, "I", 0.1, -2.0)
        synapses.append([oc, oci, 4.0])
        occI.append(oci)

        vp = addN(neurons, "E", 0.1, -2.0)
        synapses.append([vp, vp, 4.0])
        valP.append(vp)

        vn = addN(neurons, "E", 0.1, -2.0)
        synapses.append([vn, vn, 4.0])
        valN.append(vn)

    matchE = []
    matchI = []
    for s in range(4):
        andCond = []
        for i in range(36):
            ac = addN(neurons, "E", 0.1, -8.0)
            synapses.append([condBuf[i], ac, 6.0])
            synapses.append([mem[s][i], ac, 6.0])
            andCond.append(ac)

        me = addN(neurons, "E", 0.1, -8.0)
        mi = addN(neurons, "I", 0.1, -8.0)
        for dst in [me, mi]:
            for i in range(36):
                synapses.append([andCond[i], dst, 3.0])
            synapses.append([occ[s], dst, 6.0])
            synapses.append([biasI, dst, -12.0])
        matchE.append(me)
        matchI.append(mi)

    nextFree = []
    nf0 = addN(neurons, "E", 0.1, 2.0)
    synapses.append([occI[0], nf0, -4.0])
    nextFree.append(nf0)

    nf1 = addN(neurons, "E", 0.1, -2.0)
    synapses.append([occ[0], nf1, 4.0])
    synapses.append([occI[1], nf1, -4.0])
    nextFree.append(nf1)

    nf2 = addN(neurons, "E", 0.1, -6.0)
    synapses.append([occ[0], nf2, 4.0])
    synapses.append([occ[1], nf2, 4.0])
    synapses.append([occI[2], nf2, -4.0])
    nextFree.append(nf2)

    nf3 = addN(neurons, "E", 0.1, -6.0)
    synapses.append([occ[0], nf3, 4.0])
    synapses.append([occ[1], nf3, 4.0])
    synapses.append([occ[2], nf3, 4.0])
    synapses.append([occI[3], nf3, -4.0])
    synapses.append([biasI, nf3, -4.0])
    nextFree.append(nf3)

    for s in range(4):
        ts = addN(neurons, "E", 0.1, -2.0)
        synapses.append([matchE[s], ts, 8.0])
        synapses.append([nextFree[s], ts, 4.0])
        for k in range(4):
            synapses.append([matchI[k], ts, -4.0])

        ws = addN(neurons, "E", 0.1, -6.0)
        inputs.append([72, ws, 4.0])
        inputs.append([73, ws, 4.0])
        synapses.append([nextFree[s], ws, 4.0])
        for k in range(4):
            synapses.append([matchI[k], ws, -8.0])

        synapses.append([ws, pendOcc[s], 4.0])
        for i in range(36):
            synapses.append([ws, mem[s][i], 3.0])

        upe = addN(neurons, "E", 0.1, -6.0)
        upi = addN(neurons, "I", 0.1, -6.0)
        for dst in [upe, upi]:
            inputs.append([72, dst, 4.0])
            synapses.append([ts, dst, 4.0])
        synapses.append([upe, valP[s], 6.0])
        synapses.append([upi, valN[s], -8.0])

        une = addN(neurons, "E", 0.1, -6.0)
        uni = addN(neurons, "I", 0.1, -6.0)
        for dst in [une, uni]:
            inputs.append([73, dst, 4.0])
            synapses.append([ts, dst, 4.0])
        synapses.append([une, valN[s], 6.0])
        synapses.append([uni, valP[s], -8.0])

    validSide = []
    sidePESide = []
    sidePISide = []
    sideNESide = []
    sideNISide = []

    for side in range(2):
        strong = []
        weak = []
        near = []
        for s in range(4):
            andSide = []
            for i in range(36):
                an = addN(neurons, "E", 0.1, -1.0)
                synapses.append([recSide[side][i], an, 1.0])
                synapses.append([mem[s][i], an, 1.0])
                andSide.append(an)

            st = addN(neurons, "E", 0.1, -6.0)
            for i in range(36):
                synapses.append([andSide[i], st, 6.0])
            for c in range(3):
                synapses.append([negSumSide[side][c], st, -12.0])
            synapses.append([biasI, st, -4.0])
            strong.append(st)

            wk = addN(neurons, "E", 0.1, -4.0)
            for i in range(36):
                synapses.append([andSide[i], wk, 6.0])
            for c in range(3):
                synapses.append([negSumSide[side][c], wk, -12.0])
            weak.append(wk)

            nr = addN(neurons, "E", 0.1, -3.5)
            for i in range(36):
                synapses.append([andSide[i], nr, 6.0])
            for c in range(3):
                synapses.append([negSumSide[side][c], nr, -12.0])
            synapses.append([occ[s], nr, 6.0])
            near.append(nr)

        hasStrongE = addN(neurons, "E", 0.1, -2.0)
        hasStrongI = addN(neurons, "I", 0.1, -2.0)
        hasWeakE = addN(neurons, "E", 0.1, -2.0)
        multiNearI = addN(neurons, "I", 0.1, -6.0)
        for s in range(4):
            synapses.append([strong[s], hasStrongE, 4.0])
            synapses.append([strong[s], hasStrongI, 4.0])
            synapses.append([weak[s], hasWeakE, 4.0])
            synapses.append([near[s], multiNearI, 4.0])

        spE = []
        spI = []
        snE = []
        snI = []
        wpE = []
        wnE = []
        for s in range(4):
            spe = addN(neurons, "E", 0.1, -6.0)
            spi = addN(neurons, "I", 0.1, -6.0)
            for dst in [spe, spi]:
                synapses.append([strong[s], dst, 4.0])
                synapses.append([valP[s], dst, 4.0])
            spE.append(spe)
            spI.append(spi)

            sne = addN(neurons, "E", 0.1, -6.0)
            sni = addN(neurons, "I", 0.1, -6.0)
            for dst in [sne, sni]:
                synapses.append([strong[s], dst, 4.0])
                synapses.append([valN[s], dst, 4.0])
            snE.append(sne)
            snI.append(sni)

            wpe = addN(neurons, "E", 0.1, -6.0)
            synapses.append([weak[s], wpe, 4.0])
            synapses.append([valP[s], wpe, 4.0])
            wpE.append(wpe)

            wne = addN(neurons, "E", 0.1, -6.0)
            synapses.append([weak[s], wne, 4.0])
            synapses.append([valN[s], wne, 4.0])
            wnE.append(wne)

        valGate = addN(neurons, "E", 0.1, -6.0)
        inputs.append([74, valGate, 4.0])
        synapses.append([hasStrongE, valGate, 10.0])
        synapses.append([hasWeakE, valGate, 4.0])
        synapses.append([multiNearI, valGate, -6.0])
        validSide.append(valGate)

        sPE = addN(neurons, "E", 0.1, -2.0)
        sPI = addN(neurons, "I", 0.1, -2.0)
        for dst in [sPE, sPI]:
            for s in range(4):
                synapses.append([spE[s], dst, 8.0])
                synapses.append([snI[s], dst, -10.0])
                synapses.append([wpE[s], dst, 4.0])
            synapses.append([hasStrongI, dst, -6.0])
        sidePESide.append(sPE)
        sidePISide.append(sPI)

        sNE = addN(neurons, "E", 0.1, -2.0)
        sNI = addN(neurons, "I", 0.1, -2.0)
        for dst in [sNE, sNI]:
            for s in range(4):
                synapses.append([snE[s], dst, 8.0])
                synapses.append([spI[s], dst, -10.0])
                synapses.append([wnE[s], dst, 4.0])
            synapses.append([hasStrongI, dst, -6.0])
        sideNESide.append(sNE)
        sideNISide.append(sNI)

    outL = addN(neurons, "E", 0.1, -7.0)
    synapses.append([validSide[0], outL, 5.0])
    synapses.append([validSide[1], outL, 5.0])
    synapses.append([sidePESide[0], outL, 2.0])
    synapses.append([sideNESide[1], outL, 2.0])
    synapses.append([sideNISide[0], outL, -2.0])
    synapses.append([sidePISide[1], outL, -2.0])
    synapses.append([biasI, outL, -4.0])

    outR = addN(neurons, "E", 0.1, -7.0)
    synapses.append([validSide[0], outR, 5.0])
    synapses.append([validSide[1], outR, 5.0])
    synapses.append([sidePESide[1], outR, 2.0])
    synapses.append([sideNESide[0], outR, 2.0])
    synapses.append([sideNISide[1], outR, -2.0])
    synapses.append([sidePISide[0], outR, -2.0])
    synapses.append([biasI, outR, -4.0])

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [outL, outR],
    }