"""TileLang implementation of Indexer TopK Transform."""
import tilelang
import tilelang.language as T

_compiled = {}


def _build(B, S, stride, P, K, page, mode, device):
    signature = (B, S, stride, P, K, page, mode, device)
    if signature in _compiled:
        return _compiled[signature]

    @T.macro
    def store(b, raw, slot, table, offsets, out):
        if mode == 0:
            out[b, slot] = table[b, raw // page] * page + raw % page
        else:
            out[b, slot] = offsets[b] + raw

    PARTS = (32 if B == 1 or S >= 65536 else 16) if S >= 16384 else 1
    NT = 256
    CAP = S

    @T.macro
    def coarse(bits, bucket):
        # Preserve 32 broad negative bins. For the upper tail, use 192
        # distinct bins from 1.0 to 3.0, with exact saturated endpoints.
        magnitude = bits & 2147483647
        wide = magnitude >> 22
        if bits < 0:
            bucket[0] = 31-T.min(31,T.max(0,wide-232))
        else:
            bucket[0] = T.if_then_else(wide < 254,T.max(32,wide-206),
                        T.if_then_else(wide < 257,(magnitude>>16)-16208,T.min(255,wide-17)))

    @T.macro
    def select(hist, sums, selected, target, lane):
        # Each of 16 groups sums 16 adjacent bins. Each nonempty bin
        # independently checks whether it contains the requested rank.
        total = T.alloc_local((1,), "int32")
        higher = T.alloc_local((1,), "int32")
        if lane < 16:
            total[0] = 0
            for j in T.unroll(16):
                total[0] += hist[lane*16+j]
            sums[lane] = total[0]
        T.sync_threads()
        if lane < 256:
            higher[0] = 0
            for j in T.unroll(16):
                if j > lane // 16:
                    higher[0] += sums[j]
                if j > lane % 16:
                    higher[0] += hist[lane // 16 * 16+j]
            if higher[0] < target[0] and higher[0] + hist[lane] >= target[0]:
                selected[0] = lane
                selected[1] = target[0] - higher[0]
                selected[2] = hist[lane]
        T.sync_threads()

    @T.prim_func
    def main(X: T.StridedTensor((B, S), (stride, 1), "float32"),
             L: T.Tensor((B,), "int32"), Pages: T.Tensor((B, P), "int32"),
             Off: T.Tensor((B,), "int32"), Start: T.Tensor((B,), "int32"),
             Out: T.Tensor((B, K), "int32"),
             Work: T.Tensor((B, PARTS*256+8+2*CAP), "int32")):
        # Each launch boundary orders all producer blocks before the next stage.
        with T.Kernel(PARTS*B, threads=NT) as grid:
            part = grid % PARTS
            b = grid // PARTS
            tid = T.get_thread_binding()
            # Skew the four histogram replicas across 32 shared-memory banks.
            stripe = T.alloc_shared((4,257), "int32", scope="shared")
            bits = T.alloc_local((1,), "int32")
            bucket = T.alloc_local((1,), "int32")
            for q in T.unroll(4):
                stripe[q,tid] = 0
            T.sync_threads()
            if L[b] > K:
                for j in T.serial(T.ceildiv(S, PARTS*NT)):
                    i = (j*PARTS+part)*NT+tid
                    if i < L[b]:
                        bits[0] = T.reinterpret("int32", X[b,Start[b]+i])
                        coarse(bits[0], bucket)
                        T.atomic_add(stripe[tid % 4, bucket[0]], 1)
            T.sync_threads()
            # Inclusive suffixes. Each lane combines its own warp and
            # all higher warps. Separate arrays avoid packed-count overflow.
            warp_totals = T.alloc_shared((8,),"int32", scope="shared")
            suffix = T.alloc_local((1,),"int32")
            other = T.alloc_local((1,),"int32")
            suffix[0] = stripe[0,tid]+stripe[1,tid]+stripe[2,tid]+stripe[3,tid]
            for j in T.unroll(5):
                other[0] = T.shfl_down(suffix[0],1 << j,32)
                if tid%32 + (1 << j) < 32:
                    suffix[0] += other[0]
            if tid%32 == 0:
                warp_totals[tid//32] = suffix[0]
            T.sync_threads()
            for j in T.unroll(8):
                if j > tid//32:
                    suffix[0] += warp_totals[j]
            Work[b,part*256+tid] = suffix[0]

        # Replicate the small histogram merge per partition to fuse the
        # lookup and scatter. Only partition zero publishes the row pivot.
        with T.Kernel(PARTS*B, threads=NT) as grid_s2:
            part_s2 = grid_s2 % PARTS
            b_s2 = grid_s2 // PARTS
            tid_s2 = T.get_thread_binding()
            h_s2 = T.alloc_shared((257,), "int32", scope="shared")
            before_s2 = T.alloc_shared((257,), "int32", scope="shared")
            picked_s2 = T.alloc_shared((3,), "int32", scope="shared")
            bounds_s2 = T.alloc_shared((2,), "int32", scope="shared")
            acc_s2 = T.alloc_local((1,), "int32")
            prior_s2 = T.alloc_local((1,), "int32")
            base_s2 = T.alloc_shared((2,), "int32", scope="shared")
            if L[b_s2] <= K:
                for j_s2 in T.serial(T.ceildiv(K,PARTS*NT)):
                    raw_s2 = (j_s2*PARTS+part_s2)*NT+tid_s2
                    if raw_s2 < K:
                        if raw_s2 < L[b_s2]:
                            store(b_s2, raw_s2, raw_s2, Pages, Off, Out)
                        else:
                            Out[b_s2,raw_s2] = -1
            else:
                acc_s2[0] = 0
                prior_s2[0] = 0
                for q_s2 in T.unroll(PARTS):
                    acc_s2[0] += Work[b_s2,q_s2*256+tid_s2]
                    if q_s2 < part_s2:
                        prior_s2[0] += Work[b_s2,q_s2*256+tid_s2]
                h_s2[tid_s2] = acc_s2[0]
                before_s2[tid_s2] = prior_s2[0]
                if tid_s2 == 0:
                    h_s2[256] = 0
                    before_s2[256] = 0
                T.sync_threads()
                # All shards locate the same pivot, but own disjoint ranges.
                if h_s2[tid_s2] >= K and h_s2[tid_s2+1] < K:
                    picked_s2[0] = tid_s2
                    picked_s2[1] = K-h_s2[tid_s2+1]
                    picked_s2[2] = h_s2[tid_s2]-h_s2[tid_s2+1]
                    # Invert the coarse map once per partition. Boundaries
                    # are inclusive signed ordered keys, including both tails.
                    if tid_s2 < 32:
                        bounds_s2[0] = T.if_then_else(tid_s2 == 0,-2147483647-1,-((264-tid_s2)<<22))
                        bounds_s2[1] = T.if_then_else(tid_s2 == 31,-1,-1-((263-tid_s2)<<22))
                    else:
                        bounds_s2[0] = T.if_then_else(tid_s2 == 32,0,T.if_then_else(tid_s2 < 48,
                            (tid_s2+206)<<22,T.if_then_else(tid_s2 < 240,(tid_s2+16208)<<16,(tid_s2+17)<<22)))
                        bounds_s2[1] = T.if_then_else(tid_s2 == 255,2147483647,T.if_then_else(tid_s2 < 48,
                            ((tid_s2+207)<<22)-1,T.if_then_else(tid_s2 < 240,((tid_s2+16209)<<16)-1,((tid_s2+18)<<22)-1)))
                    base_s2[0] = before_s2[tid_s2+1]
                    base_s2[1] = before_s2[tid_s2]-before_s2[tid_s2+1]
                T.sync_threads()
                if part_s2 == 0 and tid_s2 < 3:
                    Work[b_s2,PARTS*256+tid_s2] = picked_s2[tid_s2]
                val_s2 = T.alloc_local((1,), "int32")
                digit_s2 = T.alloc_local((1,), "int32")
                slot_s2 = T.alloc_local((1,), "int32")
                if picked_s2[2] > 0:
                    lower_s2 = bounds_s2[0]
                    upper_s2 = bounds_s2[1]
                    for q_s2 in T.serial(T.ceildiv(S, PARTS*NT)):
                        i_s2 = (q_s2*PARTS+part_s2)*NT+tid_s2
                        if i_s2 < L[b_s2]:
                            val_s2[0] = T.reinterpret("int32", X[b_s2,Start[b_s2]+i_s2])
                            digit_s2[0] = T.if_then_else(val_s2[0] < 0, val_s2[0] ^ 2147483647, val_s2[0])
                            if digit_s2[0] > upper_s2:
                                slot_s2[0] = T.atomic_add(base_s2[0],1,return_prev=True)
                                store(b_s2, i_s2, slot_s2[0], Pages, Off, Out)
                            elif digit_s2[0] >= lower_s2:
                                slot_s2[0] = T.atomic_add(base_s2[1],1,return_prev=True)
                                Work[b_s2,PARTS*256+8+0*CAP+slot_s2[0]] = digit_s2[0]
                                Work[b_s2,PARTS*256+8+1*CAP+slot_s2[0]] = i_s2

        with T.Kernel(B, threads=NT) as b_s3:
            tid_s3 = T.get_thread_binding()
            hist_s3 = T.alloc_shared((256,), "int32", scope="shared")
            sums_s3 = T.alloc_shared((16,), "int32", scope="shared")
            selected_s3 = T.alloc_shared((3,), "int32", scope="shared")
            cursors_s3 = T.alloc_shared((3,), "int32", scope="shared")
            pos_s3 = T.alloc_local((1,), "int32")
            key_s3 = T.alloc_local((1,), "int32")
            target_s3 = T.alloc_local((1,), "int32")
            prefix_s3 = T.alloc_local((1,), "int32")
            count_s3 = T.alloc_local((1,), "int32")
            source_s3 = T.alloc_local((1,), "int32")
            length_s3 = L[b_s3]
            if length_s3 > K:
                count_s3[0] = Work[b_s3,PARTS*256+2]
                target_s3[0] = Work[b_s3,PARTS*256+1]
                if tid_s3 == 0:
                    cursors_s3[0] = K-target_s3[0]
                    cursors_s3[2] = 0
                T.sync_threads()
                # Direct rank for small boundary bins, deterministic ties by slot.
                small_s3 = T.alloc_shared((128,), "int32", scope="shared")
                rank_s3 = T.alloc_local((1,), "int32")
                if count_s3[0] == target_s3[0]:
                    for q_s3 in T.serial(T.ceildiv(count_s3[0],NT)):
                        idx_s3 = q_s3*NT+tid_s3
                        if idx_s3 < count_s3[0]:
                            source_s3[0] = Work[b_s3,PARTS*256+8+CAP+idx_s3]
                            store(b_s3, source_s3[0], K-count_s3[0]+idx_s3, Pages, Off, Out)
                elif count_s3[0] <= 128:
                    if tid_s3 < count_s3[0]:
                        small_s3[tid_s3] = Work[b_s3,PARTS*256+8+tid_s3]
                    T.sync_threads()
                    if tid_s3 < count_s3[0]:
                        key_s3[0] = small_s3[tid_s3]
                        rank_s3[0] = 0
                        for q_s3 in T.serial(count_s3[0]):
                            if small_s3[q_s3] > key_s3[0] or (small_s3[q_s3] == key_s3[0] and q_s3 < tid_s3):
                                rank_s3[0] += 1
                        if rank_s3[0] < target_s3[0]:
                            source_s3[0] = Work[b_s3,PARTS*256+8+CAP+tid_s3]
                            store(b_s3, source_s3[0], K-target_s3[0]+rank_s3[0], Pages, Off, Out)
                else:
                    # Every key in this bin has the same sign. XOR with a
                    # representative is nonnegative. Its maximum identifies
                    # the first byte that may vary over the entire bin.
                    size_s3 = count_s3[0]
                    delta_s3 = T.alloc_local((1,), "int32")
                    first_s3 = T.alloc_local((1,), "int32")
                    diff_s3 = T.alloc_shared((1,), "int32", scope="shared")
                    if tid_s3 == 0:
                        diff_s3[0] = 0
                    T.sync_threads()
                    anchor_s3 = Work[b_s3,PARTS*256+8]
                    delta_s3[0] = 0
                    for j_s3 in T.serial(T.ceildiv(size_s3,NT)):
                        at_s3 = j_s3*NT+tid_s3
                        if at_s3 < size_s3:
                            delta_s3[0] = T.max(delta_s3[0],Work[b_s3,PARTS*256+8+at_s3] ^ anchor_s3)
                    T.atomic_max(diff_s3[0],delta_s3[0])
                    T.sync_threads()
                    if diff_s3[0] == 0:
                        for j_s3 in T.serial(T.ceildiv(target_s3[0],NT)):
                            at_s3 = j_s3*NT+tid_s3
                            if at_s3 < target_s3[0]:
                                source_s3[0] = Work[b_s3,PARTS*256+8+CAP+at_s3]
                                store(b_s3,source_s3[0],K-target_s3[0]+at_s3,Pages,Off,Out)
                    else:
                        first_s3[0] = T.if_then_else(diff_s3[0] < 256,3,T.if_then_else(diff_s3[0] < 65536,2,T.if_then_else(diff_s3[0] < 16777216,1,0)))
                        prefix_s3[0] = T.if_then_else(first_s3[0] == 3,anchor_s3 & -256,T.if_then_else(first_s3[0] == 2,anchor_s3 & -65536,T.if_then_else(first_s3[0] == 1,anchor_s3 & -16777216,0)))
                        for step_s3 in T.serial(4-first_s3[0]):
                            r_s3 = step_s3+first_s3[0]
                            if tid_s3 < 256:
                                hist_s3[tid_s3] = 0
                            T.sync_threads()
                            shift_s3 = 24 - 8*r_s3
                            flip_s3 = T.if_then_else(r_s3 == 0, 128, 0)
                            for j_s3 in T.serial(T.ceildiv(size_s3, NT)):
                                i_s3 = j_s3*NT + tid_s3
                                if i_s3 < size_s3:
                                    key_s3[0] = Work[b_s3,PARTS*256+8+i_s3]
                                    if (r_s3 == 0) or ((((key_s3[0] ^ prefix_s3[0]) >> shift_s3) & -256) == 0):
                                        T.atomic_add(hist_s3[((key_s3[0] >> shift_s3) & 255) ^ flip_s3], 1)
                            T.sync_threads()
                            select(hist_s3, sums_s3, selected_s3, target_s3, tid_s3)
                            prefix_s3[0] = prefix_s3[0] | ((selected_s3[0] ^ flip_s3) << shift_s3)
                            target_s3[0] = selected_s3[1]
                            T.sync_threads()
                        for j_s3 in T.serial(T.ceildiv(size_s3, NT)):
                            i_s3 = j_s3*NT + tid_s3
                            if i_s3 < size_s3:
                                key_s3[0] = Work[b_s3,PARTS*256+8+i_s3]
                                source_s3[0] = Work[b_s3,PARTS*256+8+CAP+i_s3]
                                if key_s3[0] > prefix_s3[0]:
                                    pos_s3[0] = T.atomic_add(cursors_s3[0], 1, return_prev=True)
                                    store(b_s3, source_s3[0], pos_s3[0], Pages, Off, Out)
                                if key_s3[0] == prefix_s3[0]:
                                    pos_s3[0] = T.atomic_add(cursors_s3[2], 1, return_prev=True)
                                    if pos_s3[0] < target_s3[0]:
                                        store(b_s3, source_s3[0], K-target_s3[0]+pos_s3[0], Pages, Off, Out)

    compiled = tilelang.compile(main, execution_backend="tvm_ffi")
    kernel = compiled.adapter.get_exportable_executable()["main"]
    _compiled[signature] = kernel
    return kernel


def _dual(B, S, stride, P, K, page, mode, device):
    signature = (B, S, stride, P, K, page, mode, device)
    if signature in _compiled:
        return _compiled[signature]

    @T.macro
    def store(b, raw, slot, table, offsets, out):
        if mode == 0:
            out[b, slot] = table[b, raw // page] * page + raw % page
        else:
            out[b, slot] = offsets[b] + raw

    PARTS = (32 if B == 1 or S >= 65536 else 16) if S >= 16384 else 1
    NT = 256
    CAP = S
    ROUNDS = (S+PARTS*NT-1)//(PARTS*NT)
    BLOCK = ROUNDS*NT
    BIN = PARTS*256+8+2*CAP

    @T.macro
    def coarse(bits, bucket):
        # Monotone bins. Saturation only affects the amount of refinement.
        # 16 coarse bins below 1, 96 fine bins in [1,3), 16 above.
        # Both breakpoints are exact in FP32. Saturated tails use full radix.
        magnitude = bits & 2147483647
        wide = magnitude >> 22
        mag = T.if_then_else(wide < 254, T.max(0,wide-238),
              T.if_then_else(wide < 257, (magnitude >> 17)-8112, T.min(127,wide-145)))
        bucket[0] = T.if_then_else(bits < 0, 127 - mag, 128 + mag)

    @T.macro
    def select(hist, sums, selected, target, lane):
        # Each of 16 groups sums 16 adjacent bins. Each nonempty bin
        # independently checks whether it contains the requested rank.
        total = T.alloc_local((1,), "int32")
        higher = T.alloc_local((1,), "int32")
        if lane < 16:
            total[0] = 0
            for j in T.unroll(16):
                total[0] += hist[lane*16+j]
            sums[lane] = total[0]
        T.sync_threads()
        if lane < 256:
            higher[0] = 0
            for j in T.unroll(16):
                if j > lane // 16:
                    higher[0] += sums[j]
                if j > lane % 16:
                    higher[0] += hist[lane // 16 * 16+j]
            if higher[0] < target[0] and higher[0] + hist[lane] >= target[0]:
                selected[0] = lane
                selected[1] = target[0] - higher[0]
                selected[2] = hist[lane]
        T.sync_threads()

    @T.prim_func
    def main(X: T.StridedTensor((B, S), (stride, 1), "float32"),
             L: T.Tensor((B,), "int32"), Pages: T.Tensor((B, P), "int32"),
             Off: T.Tensor((B,), "int32"), Start: T.Tensor((B,), "int32"),
             Out: T.Tensor((B, K), "int32"),
             Work: T.Tensor((B, BIN+PARTS*BLOCK), "int32")):
        # Each launch boundary orders all producer blocks before the next stage.
        with T.Kernel(PARTS*B, threads=NT) as grid:
            part = grid % PARTS
            b = grid // PARTS
            tid = T.get_thread_binding()
            # Counting sort into a contiguous slice per shard.
            stripe = T.alloc_shared((256,), "int32", scope="shared")
            tags = T.alloc_local((ROUNDS,), "int32")
            ranks = T.alloc_local((ROUNDS,), "int32")
            bits = T.alloc_local((1,), "int32")
            bucket = T.alloc_local((1,), "int32")
            stripe[tid] = 0
            T.sync_threads()
            if L[b] > K:
                for j in T.unroll(ROUNDS):
                    i = (j*PARTS+part)*NT+tid
                    if i < L[b]:
                        bits[0] = T.reinterpret("int32",X[b,Start[b]+i])
                        coarse(bits[0],bucket)
                        tags[j] = bucket[0]
                        ranks[j] = T.atomic_add(stripe[bucket[0]],1,return_prev=True)
            T.sync_threads()
            # Inclusive suffixes. Each lane combines its own warp and
            # all higher warps. Separate arrays avoid packed-count overflow.
            warp_totals = T.alloc_shared((8,),"int32", scope="shared")
            suffix = T.alloc_local((1,),"int32")
            other = T.alloc_local((1,),"int32")
            suffix[0] = stripe[tid]
            for j in T.unroll(5):
                other[0] = T.shfl_down(suffix[0],1 << j,32)
                if tid%32 + (1 << j) < 32:
                    suffix[0] += other[0]
            if tid%32 == 0:
                warp_totals[tid//32] = suffix[0]
            T.sync_threads()
            for j in T.unroll(8):
                if j > tid//32:
                    suffix[0] += warp_totals[j]
            Work[b,part*256+tid] = suffix[0]
            T.sync_threads()
            stripe[tid] = suffix[0]
            T.sync_threads()
            if L[b] > K:
                for j in T.unroll(ROUNDS):
                    i = (j*PARTS+part)*NT+tid
                    if i < L[b]:
                        Work[b,BIN+part*BLOCK+stripe[tags[j]]-1-ranks[j]] = i

        # Strict winners are a prefix of each slice. Shard zero also
        # gathers the cutoff bucket from every slice for exact selection.
        with T.Kernel(PARTS*B, threads=NT) as grid_s2:
            part_s2 = grid_s2 % PARTS
            b_s2 = grid_s2 // PARTS
            tid_s2 = T.get_thread_binding()
            h_s2 = T.alloc_shared((257,), "int32", scope="shared")
            before_s2 = T.alloc_shared((257,), "int32", scope="shared")
            picked_s2 = T.alloc_shared((3,), "int32", scope="shared")
            acc_s2 = T.alloc_local((1,), "int32")
            prior_s2 = T.alloc_local((1,), "int32")
            if L[b_s2] <= K:
                for j_s2 in T.serial(T.ceildiv(K,PARTS*NT)):
                    raw_s2 = (j_s2*PARTS+part_s2)*NT+tid_s2
                    if raw_s2 < K:
                        if raw_s2 < L[b_s2]:
                            store(b_s2, raw_s2, raw_s2, Pages, Off, Out)
                        else:
                            Out[b_s2,raw_s2] = -1
            else:
                acc_s2[0] = 0
                prior_s2[0] = 0
                for q_s2 in T.unroll(PARTS):
                    acc_s2[0] += Work[b_s2,q_s2*256+tid_s2]
                    if q_s2 < part_s2:
                        prior_s2[0] += Work[b_s2,q_s2*256+tid_s2]
                h_s2[tid_s2] = acc_s2[0]
                before_s2[tid_s2] = prior_s2[0]
                if tid_s2 == 0:
                    h_s2[256] = 0
                    before_s2[256] = 0
                T.sync_threads()
                # All shards locate the same pivot, but own disjoint ranges.
                if h_s2[tid_s2] >= K and h_s2[tid_s2+1] < K:
                    picked_s2[0] = tid_s2
                    picked_s2[1] = K-h_s2[tid_s2+1]
                    picked_s2[2] = h_s2[tid_s2]-h_s2[tid_s2+1]
                T.sync_threads()
                pivot_s2 = picked_s2[0]
                strict_s2 = T.alloc_local((1,), "int32")
                strict_s2[0] = 0
                if pivot_s2 < 255:
                    strict_s2[0] = Work[b_s2,part_s2*256+pivot_s2+1]
                for j_s2 in T.serial(T.ceildiv(strict_s2[0],NT)):
                    loc_s2 = j_s2*NT+tid_s2
                    if loc_s2 < strict_s2[0]:
                        raw_s2 = Work[b_s2,BIN+part_s2*BLOCK+loc_s2]
                        store(b_s2,raw_s2,before_s2[pivot_s2+1]+loc_s2,Pages,Off,Out)
            hist_s2 = T.alloc_shared((256,), "int32", scope="shared")
            sums_s2 = T.alloc_shared((16,), "int32", scope="shared")
            selected_s2 = T.alloc_shared((3,), "int32", scope="shared")
            cursors_s2 = T.alloc_shared((3,), "int32", scope="shared")
            pos_s2 = T.alloc_local((1,), "int32")
            key_s2 = T.alloc_local((1,), "int32")
            target_s2 = T.alloc_local((1,), "int32")
            prefix_s2 = T.alloc_local((1,), "int32")
            count_s2 = T.alloc_local((1,), "int32")
            source_s2 = T.alloc_local((1,), "int32")
            if L[b_s2] > K and part_s2 == 0:
                count_s2[0] = picked_s2[2]
                target_s2[0] = picked_s2[1]
                longest_s2 = T.alloc_shared((1,), "int32", scope="shared")
                rounds_s2 = T.alloc_local((1,), "int32")
                starts_s2 = T.alloc_shared((PARTS,), "int32", scope="shared")
                sizes_s2 = T.alloc_shared((PARTS,), "int32", scope="shared")
                offsets_s2 = T.alloc_shared((PARTS,), "int32", scope="shared")
                if tid_s2 == 0:
                    cursors_s2[1] = 0
                    longest_s2[0] = 0
                T.sync_threads()
                if tid_s2 < PARTS:
                    starts_s2[tid_s2] = 0
                    if picked_s2[0] < 255:
                        starts_s2[tid_s2] = Work[b_s2,tid_s2*256+picked_s2[0]+1]
                    sizes_s2[tid_s2] = Work[b_s2,tid_s2*256+picked_s2[0]]-starts_s2[tid_s2]
                    T.atomic_max(longest_s2[0],sizes_s2[tid_s2])
                    offsets_s2[tid_s2] = T.atomic_add(cursors_s2[1],sizes_s2[tid_s2],return_prev=True)
                T.sync_threads()
                shard_s2 = tid_s2 // (NT//PARTS)
                # All threads execute the same loop, even for empty shards.
                rounds_s2[0] = T.ceildiv(longest_s2[0],NT//PARTS)
                for j_s2 in T.serial(rounds_s2[0]):
                    local_s2 = j_s2*(NT//PARTS)+tid_s2%(NT//PARTS)
                    if local_s2 < sizes_s2[shard_s2]:
                        idx_s2 = offsets_s2[shard_s2]+local_s2
                        raw_s2 = Work[b_s2,BIN+shard_s2*BLOCK+starts_s2[shard_s2]+local_s2]
                        v_s2 = T.reinterpret("int32",X[b_s2,Start[b_s2]+raw_s2])
                        Work[b_s2,PARTS*256+8+idx_s2] = T.if_then_else(v_s2 < 0,v_s2 ^ 2147483647,v_s2)
                        Work[b_s2,PARTS*256+8+CAP+idx_s2] = raw_s2
                T.sync_threads()
                if tid_s2 == 0:
                    cursors_s2[0] = K-target_s2[0]
                    cursors_s2[2] = 0
                T.sync_threads()
                # Direct rank for small boundary bins, deterministic ties by slot.
                small_s2 = T.alloc_shared((128,), "int32", scope="shared")
                rank_s2 = T.alloc_local((1,), "int32")
                if count_s2[0] == target_s2[0]:
                    for q_s2 in T.serial(T.ceildiv(count_s2[0],NT)):
                        idx_s2 = q_s2*NT+tid_s2
                        if idx_s2 < count_s2[0]:
                            source_s2[0] = Work[b_s2,PARTS*256+8+CAP+idx_s2]
                            store(b_s2, source_s2[0], K-count_s2[0]+idx_s2, Pages, Off, Out)
                elif count_s2[0] <= 128:
                    if tid_s2 < count_s2[0]:
                        small_s2[tid_s2] = Work[b_s2,PARTS*256+8+tid_s2]
                    T.sync_threads()
                    if tid_s2 < count_s2[0]:
                        key_s2[0] = small_s2[tid_s2]
                        rank_s2[0] = 0
                        for q_s2 in T.serial(count_s2[0]):
                            if small_s2[q_s2] > key_s2[0] or (small_s2[q_s2] == key_s2[0] and q_s2 < tid_s2):
                                rank_s2[0] += 1
                        if rank_s2[0] < target_s2[0]:
                            source_s2[0] = Work[b_s2,PARTS*256+8+CAP+tid_s2]
                            store(b_s2, source_s2[0], K-target_s2[0]+rank_s2[0], Pages, Off, Out)
                else:
                    # Every key in this bin has the same sign. XOR with a
                    # representative is nonnegative. Its maximum identifies
                    # the first byte that may vary over the entire bin.
                    size_s2 = count_s2[0]
                    delta_s2 = T.alloc_local((1,), "int32")
                    first_s2 = T.alloc_local((1,), "int32")
                    diff_s2 = T.alloc_shared((1,), "int32", scope="shared")
                    if tid_s2 == 0:
                        diff_s2[0] = 0
                    T.sync_threads()
                    anchor_s2 = Work[b_s2,PARTS*256+8]
                    delta_s2[0] = 0
                    for j_s2 in T.serial(T.ceildiv(size_s2,NT)):
                        at_s2 = j_s2*NT+tid_s2
                        if at_s2 < size_s2:
                            delta_s2[0] = T.max(delta_s2[0],Work[b_s2,PARTS*256+8+at_s2] ^ anchor_s2)
                    T.atomic_max(diff_s2[0],delta_s2[0])
                    T.sync_threads()
                    if diff_s2[0] == 0:
                        for j_s2 in T.serial(T.ceildiv(target_s2[0],NT)):
                            at_s2 = j_s2*NT+tid_s2
                            if at_s2 < target_s2[0]:
                                source_s2[0] = Work[b_s2,PARTS*256+8+CAP+at_s2]
                                store(b_s2,source_s2[0],K-target_s2[0]+at_s2,Pages,Off,Out)
                    else:
                        first_s2[0] = T.if_then_else(diff_s2[0] < 256,3,T.if_then_else(diff_s2[0] < 65536,2,T.if_then_else(diff_s2[0] < 16777216,1,0)))
                        prefix_s2[0] = T.if_then_else(first_s2[0] == 3,anchor_s2 & -256,T.if_then_else(first_s2[0] == 2,anchor_s2 & -65536,T.if_then_else(first_s2[0] == 1,anchor_s2 & -16777216,0)))
                        for step_s2 in T.serial(4-first_s2[0]):
                            r_s2 = step_s2+first_s2[0]
                            if tid_s2 < 256:
                                hist_s2[tid_s2] = 0
                            T.sync_threads()
                            shift_s2 = 24 - 8*r_s2
                            flip_s2 = T.if_then_else(r_s2 == 0, 128, 0)
                            for j_s2 in T.serial(T.ceildiv(size_s2, NT)):
                                i_s2 = j_s2*NT + tid_s2
                                if i_s2 < size_s2:
                                    key_s2[0] = Work[b_s2,PARTS*256+8+i_s2]
                                    if (r_s2 == 0) or ((((key_s2[0] ^ prefix_s2[0]) >> shift_s2) & -256) == 0):
                                        T.atomic_add(hist_s2[((key_s2[0] >> shift_s2) & 255) ^ flip_s2], 1)
                            T.sync_threads()
                            select(hist_s2, sums_s2, selected_s2, target_s2, tid_s2)
                            prefix_s2[0] = prefix_s2[0] | ((selected_s2[0] ^ flip_s2) << shift_s2)
                            target_s2[0] = selected_s2[1]
                            T.sync_threads()
                        for j_s2 in T.serial(T.ceildiv(size_s2, NT)):
                            i_s2 = j_s2*NT + tid_s2
                            if i_s2 < size_s2:
                                key_s2[0] = Work[b_s2,PARTS*256+8+i_s2]
                                source_s2[0] = Work[b_s2,PARTS*256+8+CAP+i_s2]
                                if key_s2[0] > prefix_s2[0]:
                                    pos_s2[0] = T.atomic_add(cursors_s2[0], 1, return_prev=True)
                                    store(b_s2, source_s2[0], pos_s2[0], Pages, Off, Out)
                                if key_s2[0] == prefix_s2[0]:
                                    pos_s2[0] = T.atomic_add(cursors_s2[2], 1, return_prev=True)
                                    if pos_s2[0] < target_s2[0]:
                                        store(b_s2, source_s2[0], K-target_s2[0]+pos_s2[0], Pages, Off, Out)

    compiled = tilelang.compile(main, execution_backend="tvm_ffi")
    kernel = compiled.adapter.get_exportable_executable()["main"]
    _compiled[signature] = kernel
    return kernel


def run_kernel(scores, lengths, page_table, offsets, row_starts, out,
               topk: int, page_size: int, mode: int):
    b,s = scores.shape
    # One block gathers the boundary candidates for a single long row.
    # Multiple rows retain the three-launch path with striped histograms.
    dual = b == 1 and 16384 <= s <= 81920
    builder = _dual if dual else _build
    fn = builder(b, s, scores.stride(0), page_table.shape[1], topk, page_size, mode, scores.device)
    parts = (32 if b == 1 or s >= 65536 else 16) if s >= 16384 else 1
    width = parts*256+8+2*s
    if dual:
        width += ((s+parts*256-1)//(parts*256))*parts*256
    work = out.new_empty((b,width))
    fn(scores, lengths, page_table, offsets, row_starts, out, work)
    return out
