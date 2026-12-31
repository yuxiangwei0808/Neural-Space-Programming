def addN(neurons, kind, tau, bias):
    idx = len(neurons)
    neurons.append({"type": kind, "tau": tau, "bias": bias})
    return idx


def build():
    neurons = []
    synapses = []
    inputs = []

    nRec = 36
    nSlots = 4
    nPop = 4
    popWeight = 1.0 / 18.0

    recL = []
    recR = []
    for i in range(nRec):
        nl = addN(neurons, "E", 0.1, -2.0)
        recL.append(nl)
        inputs.append([i, nl, 6.0])
        nr = addN(neurons, "E", 0.1, -2.0)
        recR.append(nr)
        inputs.append([nRec + i, nr, 6.0])

    anyL = addN(neurons, "E", 0.1, -1.5)
    anyR = addN(neurons, "E", 0.1, -1.5)
    for i in range(nRec):
        synapses.append([recL[i], anyL, 4.0])
        synapses.append([recR[i], anyR, 4.0])

    popL = []
    popR = []
    for k in range(nPop):
        pl = addN(neurons, "I", 0.1, 0.0)
        pr = addN(neurons, "I", 0.1, 0.0)
        popL.append(pl)
        popR.append(pr)
        for i in range(nRec):
            synapses.append([recL[i], pl, popWeight])
            synapses.append([recR[i], pr, popWeight])

    blankTimer = addN(neurons, "E", 0.1, 0.1)
    synapses.append([blankTimer, blankTimer, 1.0])
    for p in range(74):
        inputs.append([p, blankTimer, -2.0])

    clearW = addN(neurons, "I", 0.1, -5.0)
    synapses.append([blankTimer, clearW, 11.0])

    bufW = []
    for i in range(nRec):
        wi = addN(neurons, "E", 0.1, -5.0)
        bufW.append(wi)
        synapses.append([wi, wi, 10.0])
        synapses.append([recL[i], wi, 4.0])
        synapses.append([recR[i], wi, 4.0])
        synapses.append([clearW, wi, -11.5])

    mem = []
    occPending = []
    occ = []
    occI = []
    vPos = []
    vNeg = []
    aw = []
    exactMatch = []
    freeSlot = []
    cand = []
    writePos = []
    writeNeg = []
    writePosI = []
    writeNegI = []

    for s in range(nSlots):
        rowM = []
        rowAW = []
        for i in range(nRec):
            rowM.append(addN(neurons, "E", 0.1, -5.5))
            rowAW.append(addN(neurons, "E", 0.1, -4.5))
        mem.append(rowM)
        aw.append(rowAW)
        occPending.append(addN(neurons, "E", 0.1, -3.0))
        occ.append(addN(neurons, "E", 0.1, -3.0))
        occI.append(addN(neurons, "I", 0.1, -1.5))
        vPos.append(addN(neurons, "E", 0.1, -3.0))
        vNeg.append(addN(neurons, "E", 0.1, -3.0))
        exactMatch.append(addN(neurons, "E", 0.1, -7.5))
        if s == 0:
            freeSlot.append(addN(neurons, "E", 0.1, 2.0))
        else:
            freeSlot.append(addN(neurons, "E", 0.1, -2.0))
        cand.append(addN(neurons, "E", 0.1, -1.5))
        writePos.append(addN(neurons, "E", 0.1, -4.5))
        writeNeg.append(addN(neurons, "E", 0.1, -4.5))
        writePosI.append(addN(neurons, "I", 0.1, -4.5))
        writeNegI.append(addN(neurons, "I", 0.1, -4.5))

    anyMatch = addN(neurons, "I", 0.1, -1.5)

    for s in range(nSlots):
        for i in range(nRec):
            msi = mem[s][i]
            synapses.append([msi, msi, 11.5])
            synapses.append([bufW[i], msi, 4.5])
            synapses.append([writePos[s], msi, 4.5])
            synapses.append([writeNeg[s], msi, 4.5])

            awi = aw[s][i]
            synapses.append([msi, awi, 3.0])
            synapses.append([bufW[i], awi, 3.0])
            synapses.append([awi, exactMatch[s], 1.5])

        synapses.append([exactMatch[s], anyMatch, 4.0])

        synapses.append([occPending[s], occPending[s], 7.0])
        synapses.append([writePos[s], occPending[s], 6.0])
        synapses.append([writeNeg[s], occPending[s], 6.0])

        synapses.append([occ[s], occ[s], 7.0])
        synapses.append([occPending[s], occ[s], 6.0])
        inputs.append([72, occ[s], -6.0])
        inputs.append([73, occ[s], -6.0])

        synapses.append([occ[s], occI[s], 4.0])

        synapses.append([vPos[s], vPos[s], 7.0])
        synapses.append([writePos[s], vPos[s], 6.0])
        synapses.append([writeNegI[s], vPos[s], -11.5])

        synapses.append([vNeg[s], vNeg[s], 7.0])
        synapses.append([writeNeg[s], vNeg[s], 6.0])
        synapses.append([writePosI[s], vNeg[s], -11.5])

        synapses.append([occI[s], freeSlot[s], -6.0])
        if s > 0:
            synapses.append([occ[s - 1], freeSlot[s], 4.0])

        synapses.append([exactMatch[s], cand[s], 10.0])
        synapses.append([freeSlot[s], cand[s], 3.5])
        synapses.append([anyMatch, cand[s], -6.0])

        synapses.append([cand[s], writePos[s], 3.5])
        inputs.append([72, writePos[s], 3.5])
        synapses.append([cand[s], writeNeg[s], 3.5])
        inputs.append([73, writeNeg[s], 3.5])
        synapses.append([cand[s], writePosI[s], 3.5])
        inputs.append([72, writePosI[s], 3.5])
        synapses.append([cand[s], writeNegI[s], 3.5])
        inputs.append([73, writeNegI[s], 3.5])

    sideRecs = [recL, recR]
    sideAnys = [anyL, anyR]
    sidePops = [popL, popR]
    sideApp = []
    sideAv = []

    for side in range(2):
        sRec = sideRecs[side]
        sAny = sideAnys[side]
        sPop = sidePops[side]

        near = []
        at4 = []
        le6 = []
        for s in range(nSlots):
            ns = addN(neurons, "E", 0.1, -7.2)
            a4 = addN(neurons, "E", 0.1, -2.5)
            l6 = addN(neurons, "E", 0.1, -5.0)
            near.append(ns)
            at4.append(a4)
            le6.append(l6)

            for i in range(nRec):
                ai = addN(neurons, "E", 0.1, -4.5)
                synapses.append([mem[s][i], ai, 3.0])
                synapses.append([sRec[i], ai, 3.0])
                synapses.append([ai, ns, 4.4])
                synapses.append([ai, a4, 4.0])
                synapses.append([ai, l6, 4.0])

            for k in range(nPop):
                synapses.append([sPop[k], ns, -9.9])
                synapses.append([sPop[k], a4, -9.0])
                synapses.append([sPop[k], l6, -9.0])

            synapses.append([occ[s], l6, 4.0])
            synapses.append([sAny, l6, 4.0])

        nearGe2 = addN(neurons, "I", 0.1, -5.5)
        le6Ge2 = addN(neurons, "I", 0.1, -5.5)
        for s in range(nSlots):
            synapses.append([near[s], nearGe2, 4.0])
            synapses.append([le6[s], le6Ge2, 4.0])

        sideNearPos = addN(neurons, "E", 0.1, -1.0)
        sideNearNeg = addN(neurons, "E", 0.1, -1.0)
        sideFar4Pos = addN(neurons, "E", 0.1, -4.5)
        sideFar4Neg = addN(neurons, "E", 0.1, -4.5)

        synapses.append([nearGe2, sideNearPos, -11.5])
        synapses.append([nearGe2, sideNearNeg, -11.5])
        synapses.append([le6Ge2, sideFar4Pos, -11.5])
        synapses.append([le6Ge2, sideFar4Neg, -11.5])
        inputs.append([74, sideFar4Pos, 3.5])
        inputs.append([74, sideFar4Neg, 3.5])

        for s in range(nSlots):
            snPos = addN(neurons, "E", 0.1, -4.5)
            synapses.append([near[s], snPos, 3.0])
            synapses.append([vPos[s], snPos, 3.0])
            synapses.append([snPos, sideNearPos, 2.5])

            snNeg = addN(neurons, "E", 0.1, -4.5)
            synapses.append([near[s], snNeg, 3.0])
            synapses.append([vNeg[s], snNeg, 3.0])
            synapses.append([snNeg, sideNearNeg, 2.5])

            saPos = addN(neurons, "E", 0.1, -4.5)
            synapses.append([at4[s], saPos, 3.0])
            synapses.append([vPos[s], saPos, 3.0])
            synapses.append([saPos, sideFar4Pos, 2.5])

            saNeg = addN(neurons, "E", 0.1, -4.5)
            synapses.append([at4[s], saNeg, 3.0])
            synapses.append([vNeg[s], saNeg, 3.0])
            synapses.append([saNeg, sideFar4Neg, 2.5])

        sApp = addN(neurons, "E", 0.1, -1.0)
        synapses.append([sideNearPos, sApp, 3.0])
        synapses.append([sideFar4Pos, sApp, 3.0])
        sideApp.append(sApp)

        sAv = addN(neurons, "E", 0.1, -1.0)
        synapses.append([sideNearNeg, sAv, 3.0])
        synapses.append([sideFar4Neg, sAv, 3.0])
        sideAv.append(sAv)

    outL = addN(neurons, "E", 0.1, -4.5)
    outR = addN(neurons, "E", 0.1, -4.5)
    synapses.append([sideApp[0], outL, 3.0])
    synapses.append([sideAv[1], outL, 3.0])
    synapses.append([sideApp[1], outR, 3.0])
    synapses.append([sideAv[0], outR, 3.0])

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [outL, outR],
    }