def addn(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": tau, "bias": bias})
    return idx


def adds(synapses, src, dst, w):
    synapses.append([src, dst, w])


def addi(inputs, port, dst, w):
    inputs.append([port, dst, w])


def build():
    nrec = 36
    nslot = 4
    tau = 0.1
    neurons = []
    synapses = []
    inputs = []

    bl = []
    br = []
    tr = []
    for j in range(nrec):
        bl.append(addn(neurons, "E", tau, -2.0))
        br.append(addn(neurons, "E", tau, -2.0))
        tr.append(addn(neurons, "E", tau, -2.0))

    odori = addn(neurons, "I", tau, -1.0)

    pat = []
    andl = []
    andr = []
    for m in range(nslot):
        pm = []
        alm = []
        arm = []
        for j in range(nrec):
            pm.append(addn(neurons, "E", tau, -7.0))
            alm.append(addn(neurons, "E", tau, -7.5))
            arm.append(addn(neurons, "E", tau, -7.5))
        pat.append(pm)
        andl.append(alm)
        andr.append(arm)

    sumi = [addn(neurons, "I", tau, 0.0), addn(neurons, "I", tau, 0.0)]

    dote = [[], []]
    doti = [[], []]
    for s in range(2):
        for m in range(nslot):
            dote[s].append(addn(neurons, "E", tau, 0.0))
            doti[s].append(addn(neurons, "I", tau, 0.0))

    exact = []
    mtrack = []
    occpre = []
    occ = []
    occi = []
    nfree = []
    targ = []
    setapp = []
    setav = []
    val = []
    vali = []
    for m in range(nslot):
        exact.append(addn(neurons, "E", tau, -7.5))
        mtrack.append(addn(neurons, "E", tau, -2.0))
        occpre.append(addn(neurons, "E", tau, -5.5))
        occ.append(addn(neurons, "E", tau, -5.5))
        occi.append(addn(neurons, "I", tau, -1.5))
        if m == 0:
            nfree.append(addn(neurons, "E", tau, 2.0))
        else:
            nfree.append(addn(neurons, "E", tau, -2.0))
        targ.append(addn(neurons, "E", tau, -1.5))
        setapp.append(addn(neurons, "E", tau, -6.0))
        setav.append(addn(neurons, "I", tau, -6.0))
        val.append(addn(neurons, "E", tau, -2.0))
        vali.append(addn(neurons, "I", tau, -1.5))

    anymatchi = addn(neurons, "I", tau, -1.5)

    beat1 = []
    beat2 = []
    for s in range(2):
        b1s = []
        b2s = []
        for m in range(nslot):
            b1m = []
            b2m = []
            for k in range(nslot):
                if k != m:
                    b1m.append(addn(neurons, "E", tau, -0.5))
                    b2m.append(addn(neurons, "E", tau, -2.5))
                else:
                    b1m.append(-1)
                    b2m.append(-1)
            b1s.append(b1m)
            b2s.append(b2m)
        beat1.append(b1s)
        beat2.append(b2s)

    close2 = [[], []]
    close4 = [[], []]
    wclose = [[], []]
    wwide = [[], []]
    sapp = [[], []]
    sav = [[], []]
    for s in range(2):
        for m in range(nslot):
            close2[s].append(addn(neurons, "E", tau, -2.5))
            close4[s].append(addn(neurons, "E", tau, -0.5))
            wclose[s].append(addn(neurons, "E", tau, -7.8))
            wwide[s].append(addn(neurons, "E", tau, -7.6))
            sapp[s].append(addn(neurons, "E", tau, -6.0))
            sav[s].append(addn(neurons, "E", tau, -1.5))

    outl = addn(neurons, "E", tau, -5.5)
    outr = addn(neurons, "E", tau, -5.5)

    wsum = 1.0 / 12.0
    wdot = 1.0 / 6.0

    for j in range(nrec):
        addi(inputs, j, bl[j], 6.0)
        addi(inputs, nrec + j, br[j], 6.0)
        addi(inputs, j, odori, 2.5)
        adds(synapses, bl[j], sumi[0], wsum)
        adds(synapses, br[j], sumi[1], wsum)
        adds(synapses, tr[j], tr[j], 4.0)
        adds(synapses, bl[j], tr[j], 8.0)
        adds(synapses, odori, tr[j], -4.0)

    for m in range(nslot):
        for j in range(nrec):
            adds(synapses, pat[m][j], pat[m][j], 12.0)
            adds(synapses, targ[m], pat[m][j], 2.8)
            adds(synapses, tr[j], pat[m][j], 2.8)
            addi(inputs, 72, pat[m][j], 2.8)
            addi(inputs, 73, pat[m][j], 2.8)
            addi(inputs, j, andl[m][j], 5.0)
            adds(synapses, pat[m][j], andl[m][j], 6.0)
            addi(inputs, nrec + j, andr[m][j], 5.0)
            adds(synapses, pat[m][j], andr[m][j], 6.0)
            adds(synapses, andl[m][j], dote[0][m], wdot)
            adds(synapses, andl[m][j], doti[0][m], wdot)
            adds(synapses, andr[m][j], dote[1][m], wdot)
            adds(synapses, andr[m][j], doti[1][m], wdot)

    for m in range(nslot):
        adds(synapses, dote[0][m], exact[m], 12.0)
        adds(synapses, sumi[0], exact[m], -5.0)
        adds(synapses, mtrack[m], mtrack[m], 4.0)
        adds(synapses, exact[m], mtrack[m], 8.0)
        adds(synapses, odori, mtrack[m], -4.0)
        adds(synapses, mtrack[m], anymatchi, 4.0)
        adds(synapses, occpre[m], occpre[m], 12.0)
        adds(synapses, targ[m], occpre[m], 4.0)
        addi(inputs, 72, occpre[m], 4.0)
        addi(inputs, 73, occpre[m], 4.0)
        adds(synapses, occ[m], occ[m], 12.0)
        adds(synapses, occpre[m], occ[m], 7.0)
        addi(inputs, 72, occ[m], -8.0)
        addi(inputs, 73, occ[m], -8.0)
        adds(synapses, occ[m], occi[m], 4.0)
        adds(synapses, occi[m], nfree[m], -4.0)
        if m > 0:
            adds(synapses, occ[m - 1], nfree[m], 4.0)
        adds(synapses, mtrack[m], targ[m], 8.0)
        adds(synapses, nfree[m], targ[m], 3.5)
        adds(synapses, anymatchi, targ[m], -5.0)
        adds(synapses, targ[m], setapp[m], 5.0)
        addi(inputs, 72, setapp[m], 5.0)
        adds(synapses, targ[m], setav[m], 5.0)
        addi(inputs, 73, setav[m], 5.0)
        adds(synapses, val[m], val[m], 5.0)
        adds(synapses, setapp[m], val[m], 12.0)
        adds(synapses, setav[m], val[m], -12.0)
        adds(synapses, val[m], vali[m], 4.0)

    for s in range(2):
        for m in range(nslot):
            adds(synapses, dote[s][m], close2[s][m], 12.0)
            adds(synapses, sumi[s], close2[s][m], -12.0)
            adds(synapses, dote[s][m], close4[s][m], 12.0)
            adds(synapses, sumi[s], close4[s][m], -12.0)
            adds(synapses, close2[s][m], wclose[s][m], 2.4)
            adds(synapses, close4[s][m], wwide[s][m], 1.8)
            addi(inputs, 74, wwide[s][m], 1.8)
            for k in range(nslot):
                if k != m:
                    adds(synapses, dote[s][m], beat1[s][m][k], 12.0)
                    adds(synapses, doti[s][k], beat1[s][m][k], -12.0)
                    adds(synapses, dote[s][m], beat2[s][m][k], 12.0)
                    adds(synapses, doti[s][k], beat2[s][m][k], -12.0)
                    adds(synapses, beat1[s][m][k], wclose[s][m], 2.4)
                    adds(synapses, beat2[s][m][k], wwide[s][m], 1.8)
            adds(synapses, wclose[s][m], sapp[s][m], 2.7)
            adds(synapses, wwide[s][m], sapp[s][m], 2.7)
            adds(synapses, val[m], sapp[s][m], 4.8)
            adds(synapses, wclose[s][m], sav[s][m], 3.0)
            adds(synapses, wwide[s][m], sav[s][m], 3.0)
            adds(synapses, vali[m], sav[s][m], -6.5)

    for m in range(nslot):
        adds(synapses, sapp[0][m], outl, 3.5)
        adds(synapses, sav[1][m], outl, 3.5)
        adds(synapses, sapp[1][m], outr, 3.5)
        adds(synapses, sav[0][m], outr, 3.5)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [outl, outr],
    }