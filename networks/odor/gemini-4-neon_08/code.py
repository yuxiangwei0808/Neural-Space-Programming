def addNeuron(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": tau, "bias": bias})
    return idx


def addSyn(synapses, src, dst, wt):
    synapses.append([src, dst, wt])


def addInp(inputs, port, dst, wt):
    inputs.append([port, dst, wt])


def build():
    neurons = []
    synapses = []
    inputs = []
    numRec = 36
    numSlots = 4
    invSix = 1.0 / 6.0

    leftE = []
    leftI = []
    rightE = []
    rightI = []
    for c in range(numRec):
        le = addNeuron(neurons, "E", 0.1, -2.0)
        li = addNeuron(neurons, "I", 0.1, -2.0)
        re = addNeuron(neurons, "E", 0.1, -2.0)
        ri = addNeuron(neurons, "I", 0.1, -2.0)
        leftE.append(le)
        leftI.append(li)
        rightE.append(re)
        rightI.append(ri)
        addInp(inputs, c, le, 5.0)
        addInp(inputs, c, li, 5.0)
        addInp(inputs, numRec + c, re, 5.0)
        addInp(inputs, numRec + c, ri, 5.0)

    b1 = addNeuron(neurons, "E", 0.2, 1.0)
    b2 = addNeuron(neurons, "E", 0.2, 0.0)
    b3 = addNeuron(neurons, "E", 0.2, 0.0)
    resetI = addNeuron(neurons, "I", 0.1, -5.2)
    addSyn(synapses, b1, b2, 1.0)
    addSyn(synapses, b2, b3, 1.0)
    addSyn(synapses, b3, resetI, 10.0)
    for p in range(72):
        addInp(inputs, p, b1, -6.0)
        addInp(inputs, p, b2, -6.0)
        addInp(inputs, p, b3, -6.0)
        addInp(inputs, p, resetI, -6.0)
    for p in [72, 73]:
        addInp(inputs, p, b1, -6.0)
        addInp(inputs, p, b2, -6.0)
        addInp(inputs, p, b3, -6.0)
        addInp(inputs, p, resetI, -12.0)

    trace = []
    for c in range(numRec):
        tid = addNeuron(neurons, "E", 0.1, -4.2)
        trace.append(tid)
        addSyn(synapses, tid, tid, 7.0)
        addSyn(synapses, leftE[c], tid, 3.2)
        addSyn(synapses, rightE[c], tid, 3.2)
        addSyn(synapses, resetI, tid, -9.0)

    writePat = []
    setAppE = []
    setAppI = []
    setAvE = []
    setAvI = []
    occE = []
    occI = []
    vAppE = []
    vAppI = []
    vAvE = []
    vAvI = []
    notAppI = []
    notAvI = []
    for s in range(numSlots):
        writePat.append(addNeuron(neurons, "E", 0.1, -4.2))
        setAppE.append(addNeuron(neurons, "E", 0.1, -4.2))
        setAppI.append(addNeuron(neurons, "I", 0.1, -4.2))
        setAvE.append(addNeuron(neurons, "E", 0.1, -4.2))
        setAvI.append(addNeuron(neurons, "I", 0.1, -4.2))
        occE.append(addNeuron(neurons, "E", 0.1, -2.5))
        occI.append(addNeuron(neurons, "I", 0.1, -2.5))
        vAppE.append(addNeuron(neurons, "E", 0.1, -2.2))
        vAppI.append(addNeuron(neurons, "I", 0.1, -2.2))
        vAvE.append(addNeuron(neurons, "E", 0.1, -2.2))
        vAvI.append(addNeuron(neurons, "I", 0.1, -2.2))
        notAppI.append(addNeuron(neurons, "I", 0.1, 2.0))
        notAvI.append(addNeuron(neurons, "I", 0.1, 2.0))

    mem = []
    for s in range(numSlots):
        row = []
        for c in range(numRec):
            mid = addNeuron(neurons, "E", 0.1, -3.3)
            row.append(mid)
            addSyn(synapses, mid, mid, 6.0)
            addSyn(synapses, trace[c], mid, 2.5)
            addSyn(synapses, writePat[s], mid, 2.5)
        mem.append(row)

    andL = []
    andR = []
    dotLE = []
    dotLI = []
    dotRE = []
    dotRI = []
    for s in range(numSlots):
        dle = addNeuron(neurons, "E", 0.1, 0.0)
        dli = addNeuron(neurons, "I", 0.1, 0.0)
        dre = addNeuron(neurons, "E", 0.1, 0.0)
        dri = addNeuron(neurons, "I", 0.1, 0.0)
        dotLE.append(dle)
        dotLI.append(dli)
        dotRE.append(dre)
        dotRI.append(dri)
        rowL = []
        rowR = []
        for c in range(numRec):
            al = addNeuron(neurons, "E", 0.1, -7.5)
            ar = addNeuron(neurons, "E", 0.1, -7.5)
            rowL.append(al)
            rowR.append(ar)
            addSyn(synapses, leftE[c], al, 6.0)
            addSyn(synapses, mem[s][c], al, 6.0)
            addSyn(synapses, rightE[c], ar, 6.0)
            addSyn(synapses, mem[s][c], ar, 6.0)
            addSyn(synapses, al, dle, invSix)
            addSyn(synapses, al, dli, invSix)
            addSyn(synapses, ar, dre, invSix)
            addSyn(synapses, ar, dri, invSix)
        andL.append(rowL)
        andR.append(rowR)

    match = []
    anyMatchI = addNeuron(neurons, "I", 0.1, -1.0)
    for s in range(numSlots):
        ms = addNeuron(neurons, "E", 0.1, -7.5)
        match.append(ms)
        addSyn(synapses, dotLE[s], ms, 9.6)
        addSyn(synapses, ms, anyMatchI, 4.0)

    odorOn = addNeuron(neurons, "E", 0.1, -2.0)
    condOn = addNeuron(neurons, "E", 0.1, -1.5)
    for c in range(numRec):
        addSyn(synapses, leftE[c], odorOn, 0.5)
        addSyn(synapses, trace[c], condOn, 0.5)

    odorTimer = addNeuron(neurons, "E", 0.15, -2.8)
    addSyn(synapses, condOn, odorTimer, 2.0)
    addSyn(synapses, odorOn, odorTimer, 2.0)
    addSyn(synapses, resetI, odorTimer, -6.0)

    gateLatch = addNeuron(neurons, "E", 0.1, -5.6)
    addSyn(synapses, odorTimer, gateLatch, 4.0)
    addSyn(synapses, odorOn, gateLatch, 4.0)
    addInp(inputs, 72, gateLatch, -12.0)
    addInp(inputs, 73, gateLatch, -12.0)

    nextFree = []
    for s in range(numSlots):
        if s == 0:
            nf = addNeuron(neurons, "E", 0.1, 2.0)
            addSyn(synapses, occI[0], nf, -4.0)
        else:
            nf = addNeuron(neurons, "E", 0.1, -0.5)
            addSyn(synapses, occE[s - 1], nf, 2.0)
            addSyn(synapses, occI[s], nf, -4.0)
        nextFree.append(nf)

    cand = []
    for s in range(numSlots):
        cd = addNeuron(neurons, "E", 0.1, -0.5)
        cand.append(cd)
        addSyn(synapses, match[s], cd, 6.0)
        addSyn(synapses, nextFree[s], cd, 2.0)
        addSyn(synapses, anyMatchI, cd, -4.0)

    targetE = []
    targetI = []
    for s in range(numSlots):
        targetE.append(addNeuron(neurons, "E", 0.1, -4.1))
        targetI.append(addNeuron(neurons, "I", 0.1, -4.1))

    for s in range(numSlots):
        for dst in [targetE[s], targetI[s]]:
            addSyn(synapses, targetE[s], dst, 7.5)
            for j in range(numSlots):
                if j != s:
                    addSyn(synapses, targetI[j], dst, -8.0)
            addSyn(synapses, resetI, dst, -9.5)
            addSyn(synapses, gateLatch, dst, 3.2)
            addSyn(synapses, cand[s], dst, 3.2)

    for s in range(numSlots):
        addSyn(synapses, targetE[s], writePat[s], 3.0)
        addInp(inputs, 72, writePat[s], 3.0)
        addInp(inputs, 73, writePat[s], 3.0)
        for dst in [setAppE[s], setAppI[s]]:
            addSyn(synapses, targetE[s], dst, 3.0)
            addInp(inputs, 72, dst, 3.0)
        for dst in [setAvE[s], setAvI[s]]:
            addSyn(synapses, targetE[s], dst, 3.0)
            addInp(inputs, 73, dst, 3.0)
        for dst in [occE[s], occI[s]]:
            addSyn(synapses, occE[s], dst, 6.0)
            addSyn(synapses, writePat[s], dst, 5.0)
        for dst in [vAppE[s], vAppI[s]]:
            addSyn(synapses, vAppE[s], dst, 5.0)
            addSyn(synapses, setAppE[s], dst, 5.0)
            addSyn(synapses, setAvI[s], dst, -12.0)
        for dst in [vAvE[s], vAvI[s]]:
            addSyn(synapses, vAvE[s], dst, 5.0)
            addSyn(synapses, setAvE[s], dst, 5.0)
            addSyn(synapses, setAppI[s], dst, -12.0)
        addSyn(synapses, vAppI[s], notAppI[s], -4.0)
        addSyn(synapses, vAvI[s], notAvI[s], -4.0)

    outL = addNeuron(neurons, "E", 0.1, 0.0)
    outR = addNeuron(neurons, "E", 0.1, 0.0)

    for side in range(2):
        if side == 0:
            sideI = leftI
            andSide = andL
            dotE = dotLE
            dotI = dotLI
            outApp = outL
            outAv = outR
        else:
            sideI = rightI
            andSide = andR
            dotE = dotRE
            dotI = dotRI
            outApp = outR
            outAv = outL
        for s in range(numSlots):
            cApp = addNeuron(neurons, "E", 0.1, -3.75)
            cAv = addNeuron(neurons, "E", 0.1, -3.75)
            for c in range(numRec):
                addSyn(synapses, andSide[s][c], cApp, 2.5)
                addSyn(synapses, sideI[c], cApp, -1.25)
                addSyn(synapses, andSide[s][c], cAv, 2.5)
                addSyn(synapses, sideI[c], cAv, -1.25)
            addSyn(synapses, notAppI[s], cApp, -12.0)
            addSyn(synapses, notAvI[s], cAv, -12.0)
            addInp(inputs, 74, cApp, 2.5)
            addInp(inputs, 74, cAv, 2.5)
            winApp = addNeuron(neurons, "E", 0.1, -0.5)
            winAv = addNeuron(neurons, "E", 0.1, -0.5)
            addSyn(synapses, cApp, winApp, 2.0)
            addSyn(synapses, cAv, winAv, 2.0)
            for t in range(numSlots):
                if t != s:
                    blkApp = addNeuron(neurons, "I", 0.1, 1.0)
                    addSyn(synapses, dotE[t], blkApp, 10.2)
                    addSyn(synapses, dotI[s], blkApp, -10.2)
                    addSyn(synapses, notAvI[t], blkApp, -12.0)
                    addSyn(synapses, blkApp, winApp, -3.0)
                    blkAv = addNeuron(neurons, "I", 0.1, 1.0)
                    addSyn(synapses, dotE[t], blkAv, 10.2)
                    addSyn(synapses, dotI[s], blkAv, -10.2)
                    addSyn(synapses, notAppI[t], blkAv, -12.0)
                    addSyn(synapses, blkAv, winAv, -3.0)
            addSyn(synapses, winApp, outApp, 0.5)
            addSyn(synapses, winAv, outAv, 0.5)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [outL, outR],
    }
