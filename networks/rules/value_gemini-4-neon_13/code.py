def add_neuron(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": tau, "bias": bias})
    return idx


def build_query_side(neurons, synapses, inputs, q_rec, mem, vp, vn, num_slots, num_rec):
    aq = []
    for s in range(num_slots):
        row = []
        for r in range(num_rec):
            nid = add_neuron(neurons, "E", 0.1, -7.5)
            synapses.append([q_rec[r], nid, 5.0])
            synapses.append([mem[s][r], nid, 5.0])
            row.append(nid)
        aq.append(row)

    sum_q_i1 = add_neuron(neurons, "I", 0.1, 0.0)
    sum_q_i2 = add_neuron(neurons, "I", 0.1, 0.0)
    w_sum = 1.0 / 12.0
    for r in range(num_rec):
        synapses.append([q_rec[r], sum_q_i1, w_sum])
        synapses.append([q_rec[r], sum_q_i2, w_sum])

    close_q = []
    for s in range(num_slots):
        nid = add_neuron(neurons, "E", 0.1, -6.5)
        for r in range(num_rec):
            synapses.append([aq[s][r], nid, 4.0])
        synapses.append([sum_q_i1, nid, -12.0])
        synapses.append([sum_q_i2, nid, -12.0])
        close_q.append(nid)

    mq_e1 = []
    mq_e2 = []
    mq_i1 = []
    mq_i2 = []
    w_m = 1.0 / 6.0
    for s in range(num_slots):
        e1 = add_neuron(neurons, "E", 0.1, 0.0)
        e2 = add_neuron(neurons, "E", 0.1, 0.0)
        i1 = add_neuron(neurons, "I", 0.1, 0.0)
        i2 = add_neuron(neurons, "I", 0.1, 0.0)
        for r in range(num_rec):
            src = aq[s][r]
            synapses.append([src, e1, w_m])
            synapses.append([src, e2, w_m])
            synapses.append([src, i1, w_m])
            synapses.append([src, i2, w_m])
        mq_e1.append(e1)
        mq_e2.append(e2)
        mq_i1.append(i1)
        mq_i2.append(i2)

    lt_q = []
    blk_neg_q = []
    blk_pos_q = []
    for i in range(num_slots):
        lt_row = []
        bn_row = []
        bp_row = []
        for j in range(num_slots):
            if i == j:
                lt_row.append(-1)
                bn_row.append(-1)
                bp_row.append(-1)
            else:
                lt_id = add_neuron(neurons, "I", 0.1, -1.5)
                synapses.append([mq_e1[i], lt_id, 12.0])
                synapses.append([mq_e2[i], lt_id, 12.0])
                synapses.append([mq_i1[j], lt_id, -12.0])
                synapses.append([mq_i2[j], lt_id, -12.0])

                bn_id = add_neuron(neurons, "I", 0.1, -2.5)
                synapses.append([vn[j], bn_id, 5.0])
                synapses.append([lt_id, bn_id, -5.0])

                bp_id = add_neuron(neurons, "I", 0.1, -2.5)
                synapses.append([vp[j], bp_id, 5.0])
                synapses.append([lt_id, bp_id, -5.0])

                lt_row.append(lt_id)
                bn_row.append(bn_id)
                bp_row.append(bp_id)
        lt_q.append(lt_row)
        blk_neg_q.append(bn_row)
        blk_pos_q.append(bp_row)

    win_pos_q = []
    win_neg_q = []
    cwin_pos_q = []
    cwin_neg_q = []
    for i in range(num_slots):
        wp = add_neuron(neurons, "E", 0.1, -2.5)
        wn = add_neuron(neurons, "E", 0.1, -2.5)
        cwp = add_neuron(neurons, "E", 0.1, -6.0)
        cwn = add_neuron(neurons, "E", 0.1, -6.0)

        synapses.append([vp[i], wp, 5.0])
        synapses.append([vn[i], wn, 5.0])
        synapses.append([vp[i], cwp, 4.0])
        synapses.append([close_q[i], cwp, 4.0])
        synapses.append([vn[i], cwn, 4.0])
        synapses.append([close_q[i], cwn, 4.0])

        for j in range(num_slots):
            if i != j:
                synapses.append([blk_neg_q[i][j], wp, -5.0])
                synapses.append([blk_pos_q[i][j], wn, -5.0])
                synapses.append([blk_neg_q[i][j], cwp, -7.0])
                synapses.append([blk_pos_q[i][j], cwn, -7.0])

        win_pos_q.append(wp)
        win_neg_q.append(wn)
        cwin_pos_q.append(cwp)
        cwin_neg_q.append(cwn)

    conf_pos_q = add_neuron(neurons, "E", 0.1, -2.5)
    conf_neg_q = add_neuron(neurons, "E", 0.1, -2.5)
    ctx1_pos_q = add_neuron(neurons, "E", 0.1, -7.5)
    ctx1_neg_q = add_neuron(neurons, "E", 0.1, -7.5)
    for i in range(num_slots):
        synapses.append([cwin_pos_q[i], conf_pos_q, 5.0])
        synapses.append([cwin_neg_q[i], conf_neg_q, 5.0])
        synapses.append([win_pos_q[i], ctx1_pos_q, 3.0])
        synapses.append([win_neg_q[i], ctx1_neg_q, 3.0])
    inputs.append([74, ctx1_pos_q, 3.0])
    inputs.append([74, ctx1_neg_q, 3.0])

    is_pos_q = add_neuron(neurons, "E", 0.1, -2.5)
    synapses.append([conf_pos_q, is_pos_q, 5.0])
    synapses.append([ctx1_pos_q, is_pos_q, 5.0])

    is_neg_q = add_neuron(neurons, "E", 0.1, -2.5)
    synapses.append([conf_neg_q, is_neg_q, 5.0])
    synapses.append([ctx1_neg_q, is_neg_q, 5.0])

    return is_pos_q, is_neg_q


def build():
    num_rec = 36
    num_slots = 4
    neurons = []
    synapses = []
    inputs = []

    left_rec = []
    right_rec = []
    for r in range(num_rec):
        lid = add_neuron(neurons, "E", 0.1, -3.0)
        inputs.append([r, lid, 10.0])
        left_rec.append(lid)

        rid = add_neuron(neurons, "E", 0.1, -3.0)
        inputs.append([36 + r, rid, 10.0])
        right_rec.append(rid)

    left_odor_on_i = add_neuron(neurons, "I", 0.1, -3.0)
    for r in range(num_rec):
        inputs.append([r, left_odor_on_i, 10.0])

    buf = []
    for r in range(num_rec):
        tid = add_neuron(neurons, "E", 0.1, -2.0)
        synapses.append([tid, tid, 4.0])
        synapses.append([left_rec[r], tid, 11.0])
        synapses.append([left_odor_on_i, tid, -6.0])
        buf.append(tid)

    mem = []
    for s in range(num_slots):
        row = []
        for r in range(num_rec):
            mid = add_neuron(neurons, "E", 0.1, -5.2)
            row.append(mid)
        mem.append(row)

    at = []
    for s in range(num_slots):
        row = []
        for r in range(num_rec):
            aid = add_neuron(neurons, "E", 0.1, -7.5)
            synapses.append([buf[r], aid, 5.0])
            synapses.append([mem[s][r], aid, 5.0])
            row.append(aid)
        at.append(row)

    pend = []
    occ = []
    occ_i = []
    match_t = []
    next_empty = []
    sel = []
    for s in range(num_slots):
        pend.append(add_neuron(neurons, "E", 0.1, -3.0))
        occ.append(add_neuron(neurons, "E", 0.1, -3.0))
        occ_i.append(add_neuron(neurons, "I", 0.1, -2.0))
        match_t.append(add_neuron(neurons, "E", 0.1, -7.8))
        if s == 0:
            next_empty.append(add_neuron(neurons, "E", 0.1, 2.0))
        else:
            next_empty.append(add_neuron(neurons, "E", 0.1, -2.0))
        sel.append(add_neuron(neurons, "E", 0.1, -2.0))

    any_match_i = add_neuron(neurons, "I", 0.1, -2.0)

    for s in range(num_slots):
        for r in range(num_rec):
            mid = mem[s][r]
            synapses.append([mid, mid, 8.5])
            synapses.append([next_empty[s], mid, 2.2])
            synapses.append([buf[r], mid, 2.2])
            inputs.append([72, mid, 2.2])
            inputs.append([73, mid, 2.2])
            synapses.append([at[s][r], match_t[s], 1.1])

        synapses.append([occ[s], match_t[s], 2.6])
        synapses.append([match_t[s], any_match_i, 5.0])

        synapses.append([pend[s], pend[s], 5.5])
        synapses.append([next_empty[s], pend[s], 2.2])
        inputs.append([72, pend[s], 2.2])
        inputs.append([73, pend[s], 2.2])

        synapses.append([occ[s], occ[s], 10.0])
        synapses.append([pend[s], occ[s], 4.5])
        inputs.append([72, occ[s], -4.5])
        inputs.append([73, occ[s], -4.5])

        synapses.append([occ[s], occ_i[s], 5.0])

        if s > 0:
            synapses.append([occ[s - 1], next_empty[s], 4.0])
        synapses.append([occ_i[s], next_empty[s], -5.0])
        synapses.append([any_match_i, next_empty[s], -5.0])

        synapses.append([next_empty[s], sel[s], 5.0])
        synapses.append([match_t[s], sel[s], 5.0])

    vp = []
    vn = []
    for s in range(num_slots):
        set_vp = add_neuron(neurons, "E", 0.1, -6.0)
        rst_vp = add_neuron(neurons, "I", 0.1, -6.0)
        set_vn = add_neuron(neurons, "E", 0.1, -6.0)
        rst_vn = add_neuron(neurons, "I", 0.1, -6.0)

        synapses.append([sel[s], set_vp, 4.0])
        inputs.append([72, set_vp, 4.0])

        synapses.append([sel[s], rst_vp, 4.0])
        inputs.append([73, rst_vp, 4.0])

        synapses.append([sel[s], set_vn, 4.0])
        inputs.append([73, set_vn, 4.0])

        synapses.append([sel[s], rst_vn, 4.0])
        inputs.append([72, rst_vn, 4.0])

        vpid = add_neuron(neurons, "E", 0.1, -2.5)
        synapses.append([vpid, vpid, 5.0])
        synapses.append([set_vp, vpid, 11.0])
        synapses.append([rst_vp, vpid, -11.0])
        vp.append(vpid)

        vnid = add_neuron(neurons, "E", 0.1, -2.5)
        synapses.append([vnid, vnid, 5.0])
        synapses.append([set_vn, vnid, 11.0])
        synapses.append([rst_vn, vnid, -11.0])
        vn.append(vnid)

    is_pos_l, is_neg_l = build_query_side(
        neurons, synapses, inputs, left_rec, mem, vp, vn, num_slots, num_rec
    )
    is_pos_r, is_neg_r = build_query_side(
        neurons, synapses, inputs, right_rec, mem, vp, vn, num_slots, num_rec
    )

    out_l = add_neuron(neurons, "E", 0.1, -7.5)
    synapses.append([is_pos_l, out_l, 6.0])
    synapses.append([is_neg_r, out_l, 6.0])

    out_r = add_neuron(neurons, "E", 0.1, -7.5)
    synapses.append([is_pos_r, out_r, 6.0])
    synapses.append([is_neg_l, out_r, 6.0])

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [out_l, out_r],
    }