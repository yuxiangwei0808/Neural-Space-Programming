def addN(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": tau, "bias": bias})
    return idx

def addS(synapses, src, dst, w):
    synapses.append([src, dst, w])

def addI(inputs, port, dst, w):
    inputs.append([port, dst, w])

def buildSide(neurons, synapses, t, dotE, dotE2, dotI, iSum, iSum2, vPos, vPosI, vNeg, vNegI, ctx):
    anyClose2 = addN(neurons, "E", t, -1.0)
    anyClose4 = addN(neurons, "E", t, -1.0)
    for m in range(4):
        c2 = addN(neurons, "E", t, -6.0)
        addS(synapses, dotE[m], c2, 12.0)
        addS(synapses, dotE2[m], c2, 12.0)
        addS(synapses, iSum, c2, -12.0)
        addS(synapses, iSum2, c2, -12.0)
        addS(synapses, c2, anyClose2, 3.0)
        c4 = addN(neurons, "E", t, -2.0)
        addS(synapses, dotE[m], c4, 12.0)
        addS(synapses, dotE2[m], c4, 12.0)
        addS(synapses, iSum, c4, -12.0)
        addS(synapses, iSum2, c4, -12.0)
        addS(synapses, c4, anyClose4, 3.0)
    posC1 = addN(neurons, "E", t, -7.0)
    addS(synapses, anyClose2, posC1, 6.0)
    posC2 = addN(neurons, "E", t, -8.0)
    addS(synapses, ctx, posC2, 2.4)
    addS(synapses, anyClose4, posC2, 2.4)
    negC1 = addN(neurons, "E", t, -7.0)
    addS(synapses, anyClose2, negC1, 6.0)
    negC2 = addN(neurons, "E", t, -8.0)
    addS(synapses, ctx, negC2, 2.4)
    addS(synapses, anyClose4, negC2, 2.4)
    for a in range(4):
        wPos = addN(neurons, "E", t, -2.0)
        addS(synapses, vPos[a], wPos, 4.0)
        addS(synapses, wPos, posC1, 2.5)
        addS(synapses, wPos, posC2, 2.4)
        wNeg = addN(neurons, "E", t, -2.0)
        addS(synapses, vNeg[a], wNeg, 4.0)
        addS(synapses, wNeg, negC1, 2.5)
        addS(synapses, wNeg, negC2, 2.4)
        for b in range(4):
            if b != a:
                blkNeg = addN(neurons, "I", t, -6.0)
                addS(synapses, dotE[b], blkNeg, 12.0)
                addS(synapses, dotI[a], blkNeg, -12.0)
                addS(synapses, vNeg[b], blkNeg, 7.2)
                addS(synapses, vPosI[b], blkNeg, -12.0)
                addS(synapses, blkNeg, wPos, -8.0)
                blkPos = addN(neurons, "I", t, -6.0)
                addS(synapses, dotE[b], blkPos, 12.0)
                addS(synapses, dotI[a], blkPos, -12.0)
                addS(synapses, vPos[b], blkPos, 7.2)
                addS(synapses, vNegI[b], blkPos, -12.0)
                addS(synapses, blkPos, wNeg, -8.0)
    sidePos = addN(neurons, "E", t, -1.0)
    addS(synapses, posC1, sidePos, 3.0)
    addS(synapses, posC2, sidePos, 3.0)
    sideNeg = addN(neurons, "E", t, -1.0)
    addS(synapses, negC1, sideNeg, 3.0)
    addS(synapses, negC2, sideNeg, 3.0)
    return [sidePos, sideNeg]

def build():
    neurons = []
    synapses = []
    inputs = []
    t = 0.1
    nRec = 36
    nSlot = 4
    w12 = 1.0 / 12.0
    w6 = 1.0 / 6.0

    leftR = []
    rightR = []
    for i in range(nRec):
        lIdx = addN(neurons, "E", t, -2.4)
        addI(inputs, i, lIdx, 6.0)
        leftR.append(lIdx)
        rIdx = addN(neurons, "E", t, -2.4)
        addI(inputs, nRec + i, rIdx, 6.0)
        rightR.append(rIdx)

    ctx = addN(neurons, "E", t, -1.0)
    addI(inputs, 74, ctx, 3.0)

    lOnly = []
    rOnly = []
    for i in range(nRec):
        lo = addN(neurons, "I", t, -1.5)
        addI(inputs, i, lo, 4.0)
        addI(inputs, nRec + i, lo, -6.0)
        lOnly.append(lo)
        ro = addN(neurons, "I", t, -1.5)
        addI(inputs, nRec + i, ro, 4.0)
        addI(inputs, i, ro, -6.0)
        rOnly.append(ro)

    iSumL = addN(neurons, "I", t, 0.0)
    iSumL2 = addN(neurons, "I", t, 0.0)
    iSumR = addN(neurons, "I", t, 0.0)
    iSumR2 = addN(neurons, "I", t, 0.0)
    for i in range(nRec):
        addS(synapses, leftR[i], iSumL, w12)
        addS(synapses, leftR[i], iSumL2, w12)
        addS(synapses, rightR[i], iSumR, w12)
        addS(synapses, rightR[i], iSumR2, w12)

    isCond = addN(neurons, "E", t, -4.0)
    isCondI = addN(neurons, "I", t, -4.0)
    addI(inputs, 74, isCond, -12.0)
    addI(inputs, 74, isCondI, -12.0)
    for i in range(nRec):
        addS(synapses, leftR[i], isCond, 1.0)
        addS(synapses, leftR[i], isCondI, 1.0)
        addS(synapses, lOnly[i], isCond, -6.0)
        addS(synapses, lOnly[i], isCondI, -6.0)
        addS(synapses, rOnly[i], isCond, -6.0)
        addS(synapses, rOnly[i], isCondI, -6.0)

    occ = []
    occI = []
    nextFree = []
    writeE = []
    writeI = []
    alloc = []
    for m in range(nSlot):
        occ.append(addN(neurons, "E", t, -3.0))
        occI.append(addN(neurons, "I", t, -2.0))
        if m == 0:
            nextFree.append(addN(neurons, "E", t, 2.0))
        else:
            nextFree.append(addN(neurons, "E", t, -2.0))
        writeE.append(addN(neurons, "E", t, -6.0))
        writeI.append(addN(neurons, "I", t, -6.0))
        alloc.append(addN(neurons, "E", t, -3.0))

    for m in range(nSlot):
        addS(synapses, occ[m], occ[m], 8.0)
        addS(synapses, alloc[m], occ[m], 4.0)
        addS(synapses, isCondI, occ[m], -6.0)
        addS(synapses, occ[m], occI[m], 4.0)
        addS(synapses, occI[m], nextFree[m], -4.0)
        if m > 0:
            addS(synapses, occ[m - 1], nextFree[m], 4.0)
        addS(synapses, isCond, writeE[m], 4.0)
        addS(synapses, nextFree[m], writeE[m], 4.0)
        addS(synapses, isCond, writeI[m], 4.0)
        addS(synapses, nextFree[m], writeI[m], 4.0)
        addS(synapses, alloc[m], alloc[m], 6.0)
        addS(synapses, writeE[m], alloc[m], 6.0)

    dotL = []
    dotL2 = []
    dotLI = []
    dotR = []
    dotR2 = []
    dotRI = []
    for m in range(nSlot):
        dL = addN(neurons, "E", t, 0.0)
        dL2 = addN(neurons, "E", t, 0.0)
        dLI = addN(neurons, "I", t, 0.0)
        dR = addN(neurons, "E", t, 0.0)
        dR2 = addN(neurons, "E", t, 0.0)
        dRI = addN(neurons, "I", t, 0.0)
        dotL.append(dL)
        dotL2.append(dL2)
        dotLI.append(dLI)
        dotR.append(dR)
        dotR2.append(dR2)
        dotRI.append(dRI)
        for i in range(nRec):
            mi = addN(neurons, "E", t, -4.5)
            addS(synapses, mi, mi, 8.0)
            addS(synapses, leftR[i], mi, 3.0)
            addS(synapses, writeE[m], mi, 3.0)
            mL = addN(neurons, "E", t, -8.0)
            addI(inputs, i, mL, 6.0)
            addS(synapses, mi, mL, 6.0)
            addS(synapses, mL, dL, w6)
            addS(synapses, mL, dL2, w6)
            addS(synapses, mL, dLI, w6)
            mR = addN(neurons, "E", t, -8.0)
            addI(inputs, nRec + i, mR, 6.0)
            addS(synapses, mi, mR, 6.0)
            addS(synapses, mR, dR, w6)
            addS(synapses, mR, dR2, w6)
            addS(synapses, mR, dRI, w6)

    condM = []
    condMI = []
    elig = []
    setPos = []
    setPosI = []
    setNeg = []
    setNegI = []
    vPos = []
    vPosI = []
    vNeg = []
    vNegI = []
    for m in range(nSlot):
        cm = addN(neurons, "E", t, -8.0)
        addS(synapses, dotL[m], cm, 7.2)
        addS(synapses, isCond, cm, 2.5)
        condM.append(cm)
        cmi = addN(neurons, "I", t, -8.0)
        addS(synapses, dotL[m], cmi, 7.2)
        addS(synapses, isCond, cmi, 2.5)
        condMI.append(cmi)
        elig.append(addN(neurons, "E", t, -3.0))
        setPos.append(addN(neurons, "E", t, -6.0))
        setPosI.append(addN(neurons, "I", t, -6.0))
        setNeg.append(addN(neurons, "E", t, -6.0))
        setNegI.append(addN(neurons, "I", t, -6.0))
        vPos.append(addN(neurons, "E", t, -3.0))
        vPosI.append(addN(neurons, "I", t, -2.0))
        vNeg.append(addN(neurons, "E", t, -3.0))
        vNegI.append(addN(neurons, "I", t, -2.0))

    for m in range(nSlot):
        addS(synapses, elig[m], elig[m], 6.0)
        addS(synapses, writeE[m], elig[m], 6.0)
        addS(synapses, condM[m], elig[m], 6.0)
        for k in range(nSlot):
            if k != m:
                addS(synapses, writeI[k], elig[m], -10.0)
                addS(synapses, condMI[k], elig[m], -10.0)
        addI(inputs, 72, setPos[m], 4.0)
        addS(synapses, elig[m], setPos[m], 4.0)
        addI(inputs, 72, setPosI[m], 4.0)
        addS(synapses, elig[m], setPosI[m], 4.0)
        addI(inputs, 73, setNeg[m], 4.0)
        addS(synapses, elig[m], setNeg[m], 4.0)
        addI(inputs, 73, setNegI[m], 4.0)
        addS(synapses, elig[m], setNegI[m], 4.0)
        addS(synapses, vPos[m], vPos[m], 6.0)
        addS(synapses, setPos[m], vPos[m], 10.0)
        addS(synapses, setNegI[m], vPos[m], -12.0)
        addS(synapses, vPos[m], vPosI[m], 4.0)
        addS(synapses, vNeg[m], vNeg[m], 6.0)
        addS(synapses, setNeg[m], vNeg[m], 10.0)
        addS(synapses, setPosI[m], vNeg[m], -12.0)
        addS(synapses, vNeg[m], vNegI[m], 4.0)

    leftDec = buildSide(neurons, synapses, t, dotL, dotL2, dotLI, iSumL, iSumL2, vPos, vPosI, vNeg, vNegI, ctx)
    rightDec = buildSide(neurons, synapses, t, dotR, dotR2, dotRI, iSumR, iSumR2, vPos, vPosI, vNeg, vNegI, ctx)

    outL = addN(neurons, "E", t, -6.0)
    addS(synapses, leftDec[0], outL, 4.0)
    addS(synapses, rightDec[1], outL, 4.0)

    outR = addN(neurons, "E", t, -6.0)
    addS(synapses, rightDec[0], outR, 4.0)
    addS(synapses, leftDec[1], outR, 4.0)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": [outL, outR]}