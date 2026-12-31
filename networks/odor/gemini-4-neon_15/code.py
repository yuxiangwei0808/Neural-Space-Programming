def addNeuron(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": float(tau), "bias": float(bias)})
    return idx


def addSyn(synapses, src, dst, w):
    synapses.append([src, dst, float(w)])


def addIn(inputs, port, dst, w):
    inputs.append([port, dst, float(w)])


def build():
    neurons = []
    synapses = []
    inputs = []

    numRec = 36
    numSlots = 4

    anyActiveI = addNeuron(neurons, "I", 0.1, -1.0)
    holdI = addNeuron(neurons, "I", 0.45, -1.0)
    resetT = addNeuron(neurons, "I", 0.1, 3.0)

    for p in range(74):
        addIn(inputs, p, anyActiveI, 6.0)
        addIn(inputs, p, holdI, 6.0)
    addSyn(synapses, anyActiveI, resetT, -6.0)
    addSyn(synapses, holdI, resetT, -12.0)

    traceL = []
    qR = []
    for i in range(numRec):
        ti = addNeuron(neurons, "E", 0.1, -2.0)
        addIn(inputs, i, ti, 10.0)
        addSyn(synapses, ti, ti, 5.0)
        addSyn(synapses, resetT, ti, -10.0)
        traceL.append(ti)

        ri = addNeuron(neurons, "E", 0.1, -2.0)
        addIn(inputs, 36 + i, ri, 6.0)
        qR.append(ri)

    outPulseI = addNeuron(neurons, "I", 0.1, -1.0)
    addIn(inputs, 72, outPulseI, 4.0)
    addIn(inputs, 73, outPulseI, 4.0)

    anyMatchI = addNeuron(neurons, "I", 0.1, -1.0)

    mem = []
    vPos = []
    vNeg = []
    pendingOcc = []
    commitOcc = []
    occ = []
    occI = []
    nextFree = []
    tMatch = []
    writeSel = []
    writeSlot = []
    writeAppE = []
    writeAppI = []
    writeAvE = []
    writeAvI = []

    for s in range(numSlots):
        slotMem = []
        for i in range(numRec):
            m = addNeuron(neurons, "E", 0.1, -5.0)
            addSyn(synapses, m, m, 12.0)
            addSyn(synapses, traceL[i], m, 3.5)
            slotMem.append(m)
        mem.append(slotMem)

        vp = addNeuron(neurons, "E", 0.1, -2.0)
        addSyn(synapses, vp, vp, 5.0)
        vPos.append(vp)

        vn = addNeuron(neurons, "E", 0.1, -2.0)
        addSyn(synapses, vn, vn, 5.0)
        vNeg.append(vn)

        po = addNeuron(neurons, "E", 0.1, -2.0)
        addSyn(synapses, po, po, 5.0)
        pendingOcc.append(po)

        co = addNeuron(neurons, "E", 0.1, -2.0)
        addSyn(synapses, po, co, 4.0)
        addSyn(synapses, outPulseI, co, -8.0)
        commitOcc.append(co)

        oc = addNeuron(neurons, "E", 0.1, -2.0)
        addSyn(synapses, oc, oc, 5.0)
        addSyn(synapses, co, oc, 6.0)
        occ.append(oc)

        oci = addNeuron(neurons, "I", 0.1, -1.0)
        addSyn(synapses, oc, oci, 3.0)
        occI.append(oci)

        if s == 0:
            nf = addNeuron(neurons, "E", 0.1, 2.0)
            addSyn(synapses, oci, nf, -6.0)
        else:
            nf = addNeuron(neurons, "E", 0.1, -2.0)
            addSyn(synapses, occ[s - 1], nf, 4.0)
            addSyn(synapses, oci, nf, -6.0)
        nextFree.append(nf)

        tm = addNeuron(neurons, "E", 0.1, -7.5)
        addSyn(synapses, tm, anyMatchI, 4.0)
        tMatch.append(tm)

        wsel = addNeuron(neurons, "E", 0.1, -2.0)
        addSyn(synapses, tm, wsel, 10.0)
        addSyn(synapses, nf, wsel, 4.0)
        addSyn(synapses, anyMatchI, wsel, -6.0)
        writeSel.append(wsel)

        wslot = addNeuron(neurons, "E", 0.1, -5.0)
        addSyn(synapses, wsel, wslot, 4.0)
        addIn(inputs, 72, wslot, 4.0)
        addIn(inputs, 73, wslot, 4.0)
        addSyn(synapses, wslot, po, 6.0)
        for i in range(numRec):
            addSyn(synapses, wslot, slotMem[i], 3.5)
        writeSlot.append(wslot)

        wae = addNeuron(neurons, "E", 0.1, -5.0)
        addSyn(synapses, wsel, wae, 4.0)
        addIn(inputs, 72, wae, 4.0)
        addSyn(synapses, wae, vp, 6.0)
        writeAppE.append(wae)

        wai = addNeuron(neurons, "I", 0.1, -5.0)
        addSyn(synapses, wsel, wai, 4.0)
        addIn(inputs, 72, wai, 4.0)
        addSyn(synapses, wai, vn, -10.0)
        writeAppI.append(wai)

        wve = addNeuron(neurons, "E", 0.1, -5.0)
        addSyn(synapses, wsel, wve, 4.0)
        addIn(inputs, 73, wve, 4.0)
        addSyn(synapses, wve, vn, 6.0)
        writeAvE.append(wve)

        wvi = addNeuron(neurons, "I", 0.1, -5.0)
        addSyn(synapses, wsel, wvi, 4.0)
        addIn(inputs, 73, wvi, 4.0)
        addSyn(synapses, wvi, vp, -10.0)
        writeAvI.append(wvi)

    sideCues = [traceL, qR]
    appE = []
    appI = []
    avE = []
    avI = []

    invSix = 1.0 / 6.0
    invTwelve = 1.0 / 12.0

    for side in range(2):
        cue = sideCues[side]

        qCountI = addNeuron(neurons, "I", 0.1, 0.0)
        for i in range(numRec):
            addSyn(synapses, cue[i], qCountI, invTwelve)

        ovE = []
        ovI = []
        for s in range(numSlots):
            oe = addNeuron(neurons, "E", 0.1, 0.0)
            oi = addNeuron(neurons, "I", 0.1, 0.0)
            for i in range(numRec):
                g = addNeuron(neurons, "E", 0.1, -6.0)
                addSyn(synapses, cue[i], g, 4.0)
                addSyn(synapses, mem[s][i], g, 4.0)
                addSyn(synapses, g, oe, invSix)
                addSyn(synapses, g, oi, invSix)
            ovE.append(oe)
            ovI.append(oi)
            if side == 0:
                addSyn(synapses, oe, tMatch[s], 9.0)

        beat = []
        for s1 in range(numSlots):
            row = []
            for s2 in range(numSlots):
                if s1 == s2:
                    row.append(-1)
                else:
                    b = addNeuron(neurons, "I", 0.1, -1.0)
                    addSyn(synapses, ovE[s1], b, 12.0)
                    addSyn(synapses, ovI[s2], b, -12.0)
                    row.append(b)
            beat.append(row)

        allow = addNeuron(neurons, "E", 0.1, -2.0)
        addIn(inputs, 74, allow, 4.0)
        for s in range(numSlots):
            cl = addNeuron(neurons, "E", 0.1, -5.0)
            addSyn(synapses, ovE[s], cl, 12.0)
            addSyn(synapses, qCountI, cl, -12.0)
            addSyn(synapses, occ[s], cl, 2.0)
            addSyn(synapses, cl, allow, 4.0)

        ae = addNeuron(neurons, "E", 0.1, -1.0)
        ai = addNeuron(neurons, "I", 0.1, -1.0)
        ve = addNeuron(neurons, "E", 0.1, -1.0)
        vi = addNeuron(neurons, "I", 0.1, -1.0)

        for s in range(numSlots):
            wa = addNeuron(neurons, "E", 0.1, -4.5)
            addSyn(synapses, vPos[s], wa, 3.0)
            addSyn(synapses, allow, wa, 3.0)
            wv = addNeuron(neurons, "E", 0.1, -4.5)
            addSyn(synapses, vNeg[s], wv, 3.0)
            addSyn(synapses, allow, wv, 3.0)
            for s1 in range(numSlots):
                if s1 != s:
                    addSyn(synapses, beat[s1][s], wa, -6.0)
                    addSyn(synapses, beat[s1][s], wv, -6.0)
            addSyn(synapses, wa, ae, 3.0)
            addSyn(synapses, wa, ai, 3.0)
            addSyn(synapses, wv, ve, 3.0)
            addSyn(synapses, wv, vi, 3.0)

        appE.append(ae)
        appI.append(ai)
        avE.append(ve)
        avI.append(vi)

    outL = addNeuron(neurons, "E", 0.1, -0.2)
    addSyn(synapses, appE[0], outL, 1.0)
    addSyn(synapses, avI[0], outL, -1.0)
    addSyn(synapses, avE[1], outL, 1.0)
    addSyn(synapses, appI[1], outL, -1.0)

    outR = addNeuron(neurons, "E", 0.1, -0.2)
    addSyn(synapses, appE[1], outR, 1.0)
    addSyn(synapses, avI[1], outR, -1.0)
    addSyn(synapses, avE[0], outR, 1.0)
    addSyn(synapses, appI[0], outR, -1.0)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [outL, outR],
    }
