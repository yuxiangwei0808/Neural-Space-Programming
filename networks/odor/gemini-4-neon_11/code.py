def addn(neurons, kind, tau, bias):
    idx = len(neurons)
    neurons.append({"type": kind, "tau": tau, "bias": bias})
    return idx

def build():
    neurons = []
    synapses = []
    inputs = []

    nRec = 36
    nSlot = 4
    nLev = 6

    xL = []
    xR = []
    for i in range(nRec):
        nl = addn(neurons, "E", 0.1, -4.5)
        nr = addn(neurons, "E", 0.1, -4.5)
        xL.append(nl)
        xR.append(nr)
        inputs.append([i, nl, 12.0])
        inputs.append([36 + i, nr, 12.0])

    pInh = addn(neurons, "I", 0.1, -4.5)
    for i in range(nRec):
        inputs.append([i, pInh, 12.0])

    nL1 = addn(neurons, "E", 0.1, 0.0)
    nL2 = addn(neurons, "E", 0.1, 0.0)
    nR1 = addn(neurons, "E", 0.1, 0.0)
    nR2 = addn(neurons, "E", 0.1, 0.0)
    inv12 = 1.0 / 12.0
    for i in range(nRec):
        synapses.append([xL[i], nL1, inv12])
        synapses.append([xL[i], nL2, inv12])
        synapses.append([xR[i], nR1, inv12])
        synapses.append([xR[i], nR2, inv12])

    buf = []
    for i in range(nRec):
        bi = addn(neurons, "E", 0.1, -1.5)
        buf.append(bi)
        synapses.append([bi, bi, 4.0])
        synapses.append([xL[i], bi, 8.0])
        synapses.append([pInh, bi, -4.5])

    oTail = addn(neurons, "I", 0.3, 0.0)
    inputs.append([72, oTail, 12.0])
    inputs.append([73, oTail, 12.0])

    uM = []
    uS = []
    uSI = []
    fSel = []
    wGate = []
    mLat = []
    tSlot = []
    sP = []
    rP = []
    sM = []
    rM = []
    vP = []
    vM = []
    for s in range(nSlot):
        uM.append(addn(neurons, "E", 0.1, -4.0))
        uS.append(addn(neurons, "E", 0.1, -4.5))
        uSI.append(addn(neurons, "I", 0.1, -4.5))
        if s == 0:
            fSel.append(addn(neurons, "E", 0.1, 2.0))
        else:
            fSel.append(addn(neurons, "E", 0.1, -2.0))
        wGate.append(addn(neurons, "E", 0.1, -7.5))
        mLat.append(addn(neurons, "E", 0.1, -1.5))
        tSlot.append(addn(neurons, "E", 0.1, -2.0))
        sP.append(addn(neurons, "E", 0.1, -7.5))
        rP.append(addn(neurons, "I", 0.1, -7.5))
        sM.append(addn(neurons, "E", 0.1, -7.5))
        rM.append(addn(neurons, "I", 0.1, -7.5))
        vP.append(addn(neurons, "E", 0.1, -2.0))
        vM.append(addn(neurons, "E", 0.1, -2.0))

    for s in range(nSlot):
        synapses.append([uM[s], uM[s], 12.0])
        synapses.append([wGate[s], uM[s], 7.5])

        inputs.append([72, uS[s], -12.0])
        inputs.append([73, uS[s], -12.0])
        synapses.append([uS[s], uS[s], 12.0])
        synapses.append([uM[s], uS[s], 6.5])
        synapses.append([oTail, uS[s], -8.0])

        synapses.append([uS[s], uSI[s], 12.0])

        synapses.append([uSI[s], fSel[s], -5.0])
        if s > 0:
            synapses.append([uS[s - 1], fSel[s], 5.0])

        inputs.append([72, wGate[s], 5.0])
        inputs.append([73, wGate[s], 5.0])
        synapses.append([fSel[s], wGate[s], 5.0])

        synapses.append([mLat[s], mLat[s], 4.0])
        synapses.append([pInh, mLat[s], -4.5])

        synapses.append([fSel[s], tSlot[s], 5.0])
        synapses.append([mLat[s], tSlot[s], 5.0])

        inputs.append([72, sP[s], 5.0])
        synapses.append([tSlot[s], sP[s], 5.0])

        inputs.append([73, rP[s], 5.0])
        synapses.append([tSlot[s], rP[s], 5.0])

        inputs.append([73, sM[s], 5.0])
        synapses.append([tSlot[s], sM[s], 5.0])

        inputs.append([72, rM[s], 5.0])
        synapses.append([tSlot[s], rM[s], 5.0])

        synapses.append([vP[s], vP[s], 5.0])
        synapses.append([sP[s], vP[s], 5.0])
        synapses.append([rP[s], vP[s], -10.0])

        synapses.append([vM[s], vM[s], 5.0])
        synapses.append([sM[s], vM[s], 5.0])
        synapses.append([rM[s], vM[s], -10.0])

    mem = []
    aL = []
    aR = []
    for s in range(nSlot):
        ms = []
        al = []
        ar = []
        for i in range(nRec):
            mi = addn(neurons, "E", 0.1, -4.5)
            ms.append(mi)
            synapses.append([mi, mi, 12.0])
            synapses.append([buf[i], mi, 3.2])
            synapses.append([wGate[s], mi, 3.2])

            ali = addn(neurons, "E", 0.1, -7.5)
            ari = addn(neurons, "E", 0.1, -7.5)
            al.append(ali)
            ar.append(ari)
            synapses.append([xL[i], ali, 5.5])
            synapses.append([mi, ali, 5.5])
            synapses.append([xR[i], ari, 5.5])
            synapses.append([mi, ari, 5.5])
        mem.append(ms)
        aL.append(al)
        aR.append(ar)

    levW = [4.0, 4.0, 3.0, 2.2, 1.82, 1.53]
    levB = [-2.0, -6.0, -7.5, -7.7, -8.0, -8.0]

    hL = []
    hR = []
    hLp = []
    hLm = []
    hRp = []
    hRm = []
    for s in range(nSlot):
        hls = []
        hrs = []
        hlps = []
        hlms = []
        hrps = []
        hrms = []
        for k in range(nLev):
            hlk = addn(neurons, "E", 0.1, levB[k])
            hrk = addn(neurons, "E", 0.1, levB[k])
            hls.append(hlk)
            hrs.append(hrk)
            wk = levW[k]
            for i in range(nRec):
                synapses.append([aL[s][i], hlk, wk])
                synapses.append([aR[s][i], hrk, wk])

            hlpk = addn(neurons, "E", 0.1, -7.5)
            hlmk = addn(neurons, "E", 0.1, -7.5)
            hrpk = addn(neurons, "E", 0.1, -7.5)
            hrmk = addn(neurons, "E", 0.1, -7.5)
            hlps.append(hlpk)
            hlms.append(hlmk)
            hrps.append(hrpk)
            hrms.append(hrmk)

            synapses.append([hlk, hlpk, 5.5])
            synapses.append([vP[s], hlpk, 5.5])
            synapses.append([hlk, hlmk, 5.5])
            synapses.append([vM[s], hlmk, 5.5])

            synapses.append([hrk, hrpk, 5.5])
            synapses.append([vP[s], hrpk, 5.5])
            synapses.append([hrk, hrmk, 5.5])
            synapses.append([vM[s], hrmk, 5.5])
        hL.append(hls)
        hR.append(hrs)
        hLp.append(hlps)
        hLm.append(hlms)
        hRp.append(hrps)
        hRm.append(hrms)
        synapses.append([hls[4], mLat[s], 8.0])

    mLp = []
    mLm = []
    mLany = []
    mRp = []
    mRm = []
    mRany = []
    for k in range(nLev):
        mlp = addn(neurons, "E", 0.1, -2.0)
        mlm = addn(neurons, "I", 0.1, -2.0)
        mla = addn(neurons, "I", 0.1, -2.0)
        mrp = addn(neurons, "E", 0.1, -2.0)
        mrm = addn(neurons, "I", 0.1, -2.0)
        mra = addn(neurons, "I", 0.1, -2.0)
        mLp.append(mlp)
        mLm.append(mlm)
        mLany.append(mla)
        mRp.append(mrp)
        mRm.append(mrm)
        mRany.append(mra)
        for s in range(nSlot):
            synapses.append([hLp[s][k], mlp, 6.0])
            synapses.append([hLm[s][k], mlm, 6.0])
            synapses.append([hL[s][k], mla, 6.0])
            synapses.append([hRp[s][k], mrp, 6.0])
            synapses.append([hRm[s][k], mrm, 6.0])
            synapses.append([hR[s][k], mra, 6.0])

    decL = addn(neurons, "I", 0.1, 6.0)
    decR = addn(neurons, "I", 0.1, 6.0)
    inputs.append([74, decL, -12.0])
    inputs.append([74, decR, -12.0])
    synapses.append([nL1, decL, 12.0])
    synapses.append([nL2, decL, 12.0])
    synapses.append([nR1, decR, 12.0])
    synapses.append([nR2, decR, 12.0])
    for k in range(nLev):
        synapses.append([mLany[k], decL, -4.0])
        synapses.append([mRany[k], decR, -4.0])

    outL = addn(neurons, "E", 0.1, -1.0)
    outR = addn(neurons, "E", 0.1, -1.0)
    for k in range(nLev):
        synapses.append([mLp[k], outL, 2.0])
        synapses.append([mLm[k], outL, -2.0])
        synapses.append([mRp[k], outR, 2.0])
        synapses.append([mRm[k], outR, -2.0])
    synapses.append([decL, outL, -12.0])
    synapses.append([decR, outL, -12.0])
    synapses.append([decL, outR, -12.0])
    synapses.append([decR, outR, -12.0])

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [outL, outR],
    }
