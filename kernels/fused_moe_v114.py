"""Group-limited MoE. Torch is used only to allocate device buffers."""
import torch
import tilelang
import tilelang.language as T

_compiled = {}


def _router(M, E, D, G, H, scale):
    signature = ("router", M, E, D, G, H, scale)
    if signature in _compiled:
        return _compiled[signature]
    W = E // G

    @T.prim_func
    def main(Logits: T.Tensor((M,E), "float32"), Bias: T.Tensor((E,), "float32"),
             Id: T.Tensor((M,D), "int32"), Weight: T.Tensor((M,D), "float32")):
        with T.Kernel(M, threads=256) as m:
            tid = T.get_thread_binding()
            scores = T.alloc_shared((E,), "float32")
            choice = T.alloc_shared((E,), "float32")
            group = T.alloc_shared((G,), "float32")
            keep = T.alloc_shared((G,), "int32")
            first = T.alloc_local((1,), "float32")
            second = T.alloc_local((1,), "float32")
            rank = T.alloc_local((1,), "int32")
            chosen = T.alloc_shared((D,), "int32")
            total = T.alloc_local((1,), "float32")
            for j in T.serial(T.ceildiv(E,256)):
                e = j*256+tid
                if e < E:
                    scores[e] = 1.0 / (1.0 + T.exp(-Logits[m,e]))
                    choice[e] = scores[e] + Bias[e]
            T.sync_threads()
            for j in T.serial(T.ceildiv(G,256)):
                g = j*256+tid
                if g < G:
                    first[0] = -T.infinity("float32")
                    second[0] = -T.infinity("float32")
                    for i in T.serial(W):
                        c = choice[g*W+i]
                        second[0] = T.max(second[0], T.min(first[0], c))
                        first[0] = T.max(first[0], c)
                    group[g] = first[0]+second[0]
                    keep[g] = 0
            T.sync_threads()
            # Strict total ordering by (score, -id) breaks interior ties.
            for j in T.serial(T.ceildiv(G,256)):
                g = j*256+tid
                if g < G:
                    rank[0] = 0
                    for other in T.unroll(G):
                        if group[other] > group[g] or (group[other] == group[g] and other < g):
                            rank[0] += 1
                    keep[g] = T.if_then_else(rank[0] < H, 1, 0)
            T.sync_threads()
            for j in T.serial(T.ceildiv(E,256)):
                e = j*256+tid
                if e < E:
                    if keep[e//W] == 0:
                        choice[e] = -T.infinity("float32")
            T.sync_threads()
            for j in T.serial(T.ceildiv(E,256)):
                e = j*256+tid
                if e < E:
                    if keep[e//W] != 0:
                        rank[0] = 0
                        for chunk in T.serial(T.ceildiv(E,8)):
                            for u in T.unroll(8):
                                other = chunk*8+u
                                if other < E:
                                    if choice[other] > choice[e] or (choice[other] == choice[e] and other < e):
                                        rank[0] += 1
                        if rank[0] < D:
                            chosen[rank[0]] = e
            T.sync_threads()
            for chunk_out in T.serial(T.ceildiv(D,256)):
                idx = chunk_out*256+tid
                if idx < D:
                    total[0] = 0.0
                    for t in T.serial(D):
                        total[0] += scores[chosen[t]]
                    Id[m,idx] = chosen[idx]
                    Weight[m,idx] = scores[chosen[idx]] / total[0] * scale

    compiled = tilelang.compile(main, execution_backend="tvm_ffi")
    kernel = compiled.adapter.get_exportable_executable()["main"]
    _compiled[signature] = kernel
    return kernel


def _gate(M,E,K,N,D,dtype):
    signature = ("gate", M, E, K, N, D, dtype)
    if signature in _compiled:
        return _compiled[signature]
    R, C = (4, 256) if K >= 256 else (8, 128)

    @T.prim_func
    def main(X: T.Tensor((M,K), dtype), W: T.Tensor((E,2*N,K), dtype),
             Id: T.Tensor((M,D), "int32"), A: T.Tensor((M,D,N), "float32")):
        with T.Kernel(T.ceildiv(N,R), D, M, threads=128) as (block,t,m):
            ga = T.alloc_fragment((R,C), "float32")
            up = T.alloc_fragment((R,C), "float32")
            gs = T.alloc_fragment((R,), "float32")
            us = T.alloc_fragment((R,), "float32")
            e = Id[m,t]
            T.clear(ga)
            T.clear(up)
            for j in T.serial(T.ceildiv(K,C)):
                for i,lane in T.Parallel(R,C):
                    n = block*R+i
                    k = j*C+lane
                    if n < N and k < K:
                        v = T.cast(X[m,k], "float32")
                        ga[i,lane] += v*T.cast(W[e,n,k], "float32")
                        up[i,lane] += v*T.cast(W[e,N+n,k], "float32")
            T.reduce_sum(ga,gs,dim=1)
            T.reduce_sum(up,us,dim=1)
            for i in T.Parallel(R):
                if block*R+i < N:
                    A[m,t,block*R+i] = gs[i]/(1.0+T.exp(-gs[i]))*us[i]

    compiled = tilelang.compile(main, execution_backend="tvm_ffi")
    kernel = compiled.adapter.get_exportable_executable()["main"]
    _compiled[signature] = kernel
    return kernel


def _down(M,E,K,N,D,dtype):
    signature = ("down", M, E, K, N, D, dtype)
    if signature in _compiled:
        return _compiled[signature]
    R, C = (4, 256) if K >= 256 else (8, 128)

    @T.prim_func
    def main(A: T.Tensor((M,D,N), "float32"), W: T.Tensor((E,K,N), dtype),
             Id: T.Tensor((M,D), "int32"), Weight: T.Tensor((M,D), "float32"),
             Out: T.Tensor((M,K), dtype)):
        with T.Kernel(T.ceildiv(K,R), M, threads=128) as (block,m):
            partial = T.alloc_fragment((R,C), "float32")
            combined = T.alloc_fragment((R,C), "float32")
            acc = T.alloc_fragment((R,), "float32")
            T.clear(combined)
            for t in T.serial(D):
                T.clear(partial)
                e = Id[m,t]
                for j in T.serial(T.ceildiv(N,C)):
                    for i,lane in T.Parallel(R,C):
                        k = block*R+i
                        n = j*C+lane
                        if k < K and n < N:
                            partial[i,lane] += A[m,t,n]*T.cast(W[e,k,n], "float32")
                # Keep the reductions local until all experts contribute.
                for i,lane in T.Parallel(R,C):
                    combined[i,lane] += partial[i,lane]*Weight[m,t]
            T.reduce_sum(combined,acc,dim=1)
            for i in T.Parallel(R):
                if block*R+i < K:
                    Out[m,block*R+i] = T.cast(acc[i], dtype)

    compiled = tilelang.compile(main, execution_backend="tvm_ffi")
    kernel = compiled.adapter.get_exportable_executable()["main"]
    _compiled[signature] = kernel
    return kernel


def _clustered(M,E,K,N,D,dtype):
    # Consecutive blocks visit the same output rows for nearby routes of
    # the same expert. Preserve the original slot for the final FP32 sum.
    signature = ("clustered",M,E,K,N,D,dtype)
    if signature in _compiled:
        return _compiled[signature]
    P = M*D
    # Use the layout that passed the clustered path on S5000.
    R, C, GROUP = 16, 128, 8

    @T.prim_func
    def main(X: T.Tensor((M,K), dtype),
             W1: T.Tensor((E,2*N,K),dtype), W2: T.Tensor((E,K,N),dtype),
             Id: T.Tensor((M,D),"int32"), Weight: T.Tensor((M,D),"float32"),
             Order: T.Tensor((P,),"int32"), A: T.Tensor((P,N),"float32"),
             Y: T.Tensor((P,K),"float32"), Out: T.Tensor((M,K),dtype)):
        with T.Kernel(1,threads=256) as unused:
            tid = T.get_thread_binding()
            counts = T.alloc_shared((E,), "int32")
            base = T.alloc_shared((E,), "int32")
            pos = T.alloc_local((1,), "int32")
            start = T.alloc_local((1,), "int32")
            if tid < E:
                counts[tid] = 0
            T.sync_threads()
            for j in T.serial(T.ceildiv(P,256)):
                slot = j*256+tid
                if slot < P:
                    T.atomic_add(counts[Id[slot//D,slot%D]],1)
            T.sync_threads()
            if tid < E:
                start[0] = 0
                for e in T.serial(E):
                    if e < tid:
                        start[0] += counts[e]
                base[tid] = start[0]
            T.sync_threads()
            for j in T.serial(T.ceildiv(P,256)):
                slot = j*256+tid
                if slot < P:
                    pos[0] = T.atomic_add(base[Id[slot//D,slot%D]],1,return_prev=True)
                    Order[pos[0]] = slot

        with T.Kernel(GROUP,N//R,P//GROUP,threads=128) as (lane_s2,block_s2,batch_s2):
            idx_s2 = batch_s2*GROUP+lane_s2
            raw_s2 = Order[idx_s2]
            expert_s2 = Id[raw_s2//D,raw_s2%D]
            ga_s2 = T.alloc_fragment((R,C),"float32")
            up_s2 = T.alloc_fragment((R,C),"float32")
            gs_s2 = T.alloc_fragment((R,),"float32")
            us_s2 = T.alloc_fragment((R,),"float32")
            T.clear(ga_s2)
            T.clear(up_s2)
            for j_s2 in T.serial(K//C):
                for i_s2,k_s2 in T.Parallel(R,C):
                    v_s2 = T.cast(X[raw_s2//D,j_s2*C+k_s2],"float32")
                    ga_s2[i_s2,k_s2] += v_s2*T.cast(W1[expert_s2,block_s2*R+i_s2,j_s2*C+k_s2],"float32")
                    up_s2[i_s2,k_s2] += v_s2*T.cast(W1[expert_s2,N+block_s2*R+i_s2,j_s2*C+k_s2],"float32")
            T.reduce_sum(ga_s2,gs_s2,dim=1)
            T.reduce_sum(up_s2,us_s2,dim=1)
            for i_s2 in T.Parallel(R):
                A[idx_s2,block_s2*R+i_s2] = gs_s2[i_s2]/(1.0+T.exp(-gs_s2[i_s2]))*us_s2[i_s2]

        with T.Kernel(GROUP,K//R,P//GROUP,threads=128) as (lane_s3,block_s3,batch_s3):
            idx_s3 = batch_s3*GROUP+lane_s3
            raw_s3 = Order[idx_s3]
            expert_s3 = Id[raw_s3//D,raw_s3%D]
            acc_s3 = T.alloc_fragment((R,C),"float32")
            dot_s3 = T.alloc_fragment((R,),"float32")
            T.clear(acc_s3)
            for j_s3 in T.serial(N//C):
                for i_s3,k_s3 in T.Parallel(R,C):
                    acc_s3[i_s3,k_s3] += A[idx_s3,j_s3*C+k_s3]*T.cast(W2[expert_s3,block_s3*R+i_s3,j_s3*C+k_s3],"float32")
            T.reduce_sum(acc_s3,dot_s3,dim=1)
            for i_s3 in T.Parallel(R):
                Y[raw_s3,block_s3*R+i_s3] = dot_s3[i_s3]*Weight[raw_s3//D,raw_s3%D]

        with T.Kernel(K//256,M,threads=256) as (block_s4,m_s4):
            tid_s4 = T.get_thread_binding()
            total_s4 = T.alloc_local((1,), "float32")
            total_s4[0] = 0.0
            for j_s4 in T.unroll(D):
                total_s4[0] += Y[m_s4*D+j_s4,block_s4*256+tid_s4]
            Out[m_s4,block_s4*256+tid_s4] = T.cast(total_s4[0],dtype)

    compiled = tilelang.compile(main, execution_backend="tvm_ffi")
    kernel = compiled.adapter.get_exportable_executable()["main"]
    _compiled[signature] = kernel
    return kernel


def _scaled(M,E,K,N,D,dtype,G,H,scale):
    # Group routes into homogeneous 16-token panels.
    signature = ("scaled",M,E,K,N,D,dtype,G,H,scale)
    if signature in _compiled:
        return _compiled[signature]
    P = M*D
    Q = E*16 if M == 16 else ((P+15*E+15)//16)*16
    R, C = 64, 128

    RW = E // G
    @T.prim_func
    def main(X: T.Tensor((M,K),dtype), W1: T.Tensor((E,2*N,K),dtype),
             W2: T.Tensor((E,K,N),dtype), Logits: T.Tensor((M,E),"float32"),
             Bias: T.Tensor((E,),"float32"), Out: T.Tensor((M,K),dtype),
             Meta: T.Tensor((P+Q+Q//16,),"int32"),
             Values: T.Tensor((2*P+P*K,),"float32"),
             A: T.Tensor((2,P,N),dtype)):
        with T.Kernel(M, threads=256) as rt_m:
            rt_tid = T.get_thread_binding()
            rt_scores = T.alloc_shared((E,), "float32")
            rt_choice = T.alloc_shared((E,), "float32")
            rt_group = T.alloc_shared((G,), "float32")
            rt_keep = T.alloc_shared((G,), "int32")
            rt_first = T.alloc_local((1,), "float32")
            rt_second = T.alloc_local((1,), "float32")
            rt_rank = T.alloc_local((1,), "int32")
            rt_chosen = T.alloc_shared((D,), "int32")
            rt_total = T.alloc_local((1,), "float32")
            for rt_j in T.serial(T.ceildiv(E,256)):
                rt_e = rt_j*256+rt_tid
                if rt_e < E:
                    rt_scores[rt_e] = 1.0 / (1.0 + T.exp(-Logits[rt_m,rt_e]))
                    rt_choice[rt_e] = rt_scores[rt_e] + Bias[rt_e]
            T.sync_threads()
            for rt_j in T.serial(T.ceildiv(G,256)):
                rt_g = rt_j*256+rt_tid
                if rt_g < G:
                    rt_first[0] = -T.infinity("float32")
                    rt_second[0] = -T.infinity("float32")
                    for rt_i in T.serial(RW):
                        rt_c = rt_choice[rt_g*RW+rt_i]
                        rt_second[0] = T.max(rt_second[0], T.min(rt_first[0], rt_c))
                        rt_first[0] = T.max(rt_first[0], rt_c)
                    rt_group[rt_g] = rt_first[0]+rt_second[0]
                    rt_keep[rt_g] = 0
            T.sync_threads()
            # Strict total ordering by (score, -id) breaks interior ties.
            for rt_j in T.serial(T.ceildiv(G,256)):
                rt_g = rt_j*256+rt_tid
                if rt_g < G:
                    rt_rank[0] = 0
                    for rt_other in T.unroll(G):
                        if rt_group[rt_other] > rt_group[rt_g] or (rt_group[rt_other] == rt_group[rt_g] and rt_other < rt_g):
                            rt_rank[0] += 1
                    rt_keep[rt_g] = T.if_then_else(rt_rank[0] < H, 1, 0)
            T.sync_threads()
            for rt_j in T.serial(T.ceildiv(E,256)):
                rt_e = rt_j*256+rt_tid
                if rt_e < E:
                    if rt_keep[rt_e//RW] == 0:
                        rt_choice[rt_e] = -T.infinity("float32")
            T.sync_threads()
            for rt_j in T.serial(T.ceildiv(E,256)):
                rt_e = rt_j*256+rt_tid
                if rt_e < E:
                    if rt_keep[rt_e//RW] != 0:
                        rt_rank[0] = 0
                        for rt_chunk in T.serial(T.ceildiv(E,8)):
                            for rt_u in T.unroll(8):
                                rt_other = rt_chunk*8+rt_u
                                if rt_other < E:
                                    if rt_choice[rt_other] > rt_choice[rt_e] or (rt_choice[rt_other] == rt_choice[rt_e] and rt_other < rt_e):
                                        rt_rank[0] += 1
                        if rt_rank[0] < D:
                            rt_chosen[rt_rank[0]] = rt_e
            T.sync_threads()
            for rt_chunk_out in T.serial(T.ceildiv(D,256)):
                rt_idx = rt_chunk_out*256+rt_tid
                if rt_idx < D:
                    rt_total[0] = 0.0
                    for rt_t in T.serial(D):
                        rt_total[0] += rt_scores[rt_chosen[rt_t]]
                    Meta[0+(rt_m)*D+(rt_idx)] = rt_chosen[rt_idx]
                    Values[0+(rt_m)*D+(rt_idx)] = rt_scores[rt_chosen[rt_idx]] / rt_total[0] * scale

        with T.Kernel(1,threads=256) as unused:
            tid = T.get_thread_binding()
            counts = T.alloc_shared((E,), "int32")
            base = T.alloc_shared((E,), "int32")
            origin = T.alloc_shared((E,), "int32")
            pos = T.alloc_local((1,), "int32")
            start = T.alloc_local((1,), "int32")
            for j in T.serial(T.ceildiv(Q+Q//16,256)):
                if j*256+tid < Q+Q//16:
                    Meta[P+j*256+tid] = -1
            if tid < E:
                counts[tid] = 0
            T.sync_threads()
            if M == 16:
                for it in T.serial(T.ceildiv(P,256)):
                    route = it*256+tid
                    if route < P:
                        owner0 = Meta[route]
                        pos[0] = T.atomic_add(counts[owner0],1,return_prev=True)
                        Meta[P+owner0*16+route//D] = route
                        if pos[0] == 0:
                            Meta[P+Q+owner0] = 1
            else:
                for j in T.serial(T.ceildiv(P,256)):
                    slot = j*256+tid
                    if slot < P:
                        T.atomic_add(counts[Meta[slot]],1)
                T.sync_threads()
                if tid < E:
                    start[0] = 0
                    for e in T.serial(E):
                        if e < tid:
                            start[0] += ((counts[e]+15)//16)*16
                    base[tid] = start[0]
                    origin[tid] = start[0]
                T.sync_threads()
                for j in T.serial(T.ceildiv(P,256)):
                    slot = j*256+tid
                    if slot < P:
                        pos[0] = T.atomic_add(base[Meta[slot]],1,return_prev=True)
                        Meta[P+pos[0]] = slot
                        if pos[0] % 16 == 0:
                            owner = Meta[slot]
                            rel = pos[0]-origin[owner]
                            # Only panel heads publish a task. A 32-row task owns its successor.
                            if rel % 32 == 0:
                                Meta[P+Q+pos[0]//16] = T.if_then_else(counts[owner]-rel > 16,2,1)

        with T.Kernel(N//R,Q//16,threads=128) as (block_s2,panel_s2):
            first_s2 = Meta[P+panel_s2*16]
            if Meta[P+Q+panel_s2] == 1:
                if M == 16:
                    expert_s2 = panel_s2
                else:
                    expert_s2 = Meta[first_s2]
                xs_s2 = T.alloc_shared((16,C),dtype)
                ws_s2 = T.alloc_shared((R,C),dtype)
                gate_s2 = T.alloc_fragment((R,16),"float32")
                up_s2 = T.alloc_fragment((R,16),"float32")
                T.clear(gate_s2)
                T.clear(up_s2)
                for j_s2 in T.serial(K//C):
                    for t_s2,k_s2 in T.Parallel(16,C):
                        if M == 16:
                            xs_s2[t_s2,k_s2] = X[t_s2,j_s2*C+k_s2]
                        else:
                            raw_s2 = Meta[P+panel_s2*16+t_s2]
                            xs_s2[t_s2,k_s2] = X[T.max(raw_s2,0)//D,j_s2*C+k_s2]
                    for i_s2,k_s2 in T.Parallel(R,C):
                        ws_s2[i_s2,k_s2] = W1[expert_s2,block_s2*R+i_s2,j_s2*C+k_s2]
                    T.gemm(ws_s2,xs_s2,gate_s2,transpose_B=True)
                    for i_s2,k_s2 in T.Parallel(R,C):
                        ws_s2[i_s2,k_s2] = W1[expert_s2,N+block_s2*R+i_s2,j_s2*C+k_s2]
                    T.gemm(ws_s2,xs_s2,up_s2,transpose_B=True)
                # Retain the rounded residual for the second projection.
                for i_s2,t_s2 in T.Parallel(R,16):
                    value_s2 = gate_s2[i_s2,t_s2]/(1.0+T.exp(-gate_s2[i_s2,t_s2]))*up_s2[i_s2,t_s2]
                    dst_s2 = Meta[P+panel_s2*16+t_s2]
                    if dst_s2 >= 0:
                        Values[2*P+(dst_s2)*K+(block_s2*R+i_s2)] = value_s2

        # At most 16 tokens can select any expert. Y serves as FP32 scratch
        # until the next projection. Normalize each active row before packing.
        with T.Kernel(P,threads=128) as slot_pack:
            row_pack = slot_pack
            lane_pack = T.get_thread_binding()
            peak_pack = T.alloc_local((1,), "float32")
            buf_pack = T.alloc_shared((128,), "float32")
            peak_pack[0] = 0.0
            for j_pack in T.serial(N//128):
                peak_pack[0] = T.max(peak_pack[0],T.abs(Values[2*P+(row_pack)*K+(j_pack*128+lane_pack)]))
            buf_pack[lane_pack] = peak_pack[0]
            T.sync_threads()
            for step_pack in T.unroll(7):
                if lane_pack < (64 >> step_pack):
                    buf_pack[lane_pack] = T.max(buf_pack[lane_pack],buf_pack[lane_pack+(64 >> step_pack)])
                T.sync_threads()
            scale_pack = T.max(buf_pack[0]*0.000030517578125,1.0)
            if lane_pack == 0:
                Values[P+row_pack] = scale_pack
            for k_pack in T.serial(N//128):
                col_pack = k_pack*128+lane_pack
                value_pack = Values[2*P+(row_pack)*K+(col_pack)]/scale_pack
                hi_pack = T.cast(value_pack,dtype)
                A[0,row_pack,col_pack] = hi_pack
                A[1,row_pack,col_pack] = T.cast(value_pack-T.cast(hi_pack,"float32"),dtype)

        with T.Kernel(K//R,Q//16,threads=128) as (block_s3,panel_s3):
            first_s3 = Meta[P+panel_s3*16]
            if Meta[P+Q+panel_s3] == 1:
                if M == 16:
                    expert_s3 = panel_s3
                else:
                    expert_s3 = Meta[first_s3]
                acts_s3 = T.alloc_shared((16,C),dtype)
                down_s3 = T.alloc_shared((R,C),dtype)
                acc_s3 = T.alloc_fragment((R,16),"float32")
                T.clear(acc_s3)
                for j_s3 in T.serial(N//C):
                    for i_s3,k_s3 in T.Parallel(R,C):
                        down_s3[i_s3,k_s3] = W2[expert_s3,block_s3*R+i_s3,j_s3*C+k_s3]
                    for h_s3 in T.unroll(2):
                        for t_s3,k_s3 in T.Parallel(16,C):
                            acts_s3[t_s3,k_s3] = T.if_then_else(Meta[P+panel_s3*16+t_s3]>=0,A[h_s3,T.max(Meta[P+panel_s3*16+t_s3],0),j_s3*C+k_s3],T.cast(0,dtype))
                        T.gemm(down_s3,acts_s3,acc_s3,transpose_B=True)
                for i_s3,t_s3 in T.Parallel(R,16):
                    raw_s3 = Meta[P+panel_s3*16+t_s3]
                    if raw_s3 >= 0:
                        Values[2*P+(raw_s3)*K+(block_s3*R+i_s3)] = acc_s3[i_s3,t_s3]*Values[P+raw_s3]*Values[raw_s3]

        with T.Kernel(K//256,M,threads=256) as (block_s4,m_s4):
            tid_s4 = T.get_thread_binding()
            total_s4 = T.alloc_local((1,), "float32")
            total_s4[0] = 0.0
            for j_s4 in T.unroll(D):
                total_s4[0] += Values[2*P+(m_s4*D+j_s4)*K+(block_s4*256+tid_s4)]
            Out[m_s4,block_s4*256+tid_s4] = T.cast(total_s4[0],dtype)

    compiled = tilelang.compile(main, execution_backend="tvm_ffi")
    kernel = compiled.adapter.get_exportable_executable()["main"]
    _compiled[signature] = kernel
    return kernel


def _panels(M,E,K,N,D,dtype,G,H,scale):
    # Group routes into homogeneous 16-token panels.
    signature = ("panels",M,E,K,N,D,dtype,G,H,scale)
    if signature in _compiled:
        return _compiled[signature]
    P = M*D
    Q = E*16 if M == 16 else ((P+15*E+15)//16)*16
    R, C = 64, 128

    RW = E // G
    @T.prim_func
    def main(X: T.Tensor((M,K),dtype), W1: T.Tensor((E,2*N,K),dtype),
             W2: T.Tensor((E,K,N),dtype), Logits: T.Tensor((M,E),"float32"),
             Bias: T.Tensor((E,),"float32"), Out: T.Tensor((M,K),dtype),
             Meta: T.Tensor((P+Q+Q//16,),"int32"),
             Values: T.Tensor((2*P+P*K,),"float32"),
             A: T.Tensor((2,P,N),dtype)):
        with T.Kernel(M, threads=256) as rt_m:
            rt_tid = T.get_thread_binding()
            rt_scores = T.alloc_shared((E,), "float32")
            rt_choice = T.alloc_shared((E,), "float32")
            rt_group = T.alloc_shared((G,), "float32")
            rt_keep = T.alloc_shared((G,), "int32")
            rt_first = T.alloc_local((1,), "float32")
            rt_second = T.alloc_local((1,), "float32")
            rt_rank = T.alloc_local((1,), "int32")
            rt_chosen = T.alloc_shared((D,), "int32")
            rt_total = T.alloc_local((1,), "float32")
            for rt_j in T.serial(T.ceildiv(E,256)):
                rt_e = rt_j*256+rt_tid
                if rt_e < E:
                    rt_scores[rt_e] = 1.0 / (1.0 + T.exp(-Logits[rt_m,rt_e]))
                    rt_choice[rt_e] = rt_scores[rt_e] + Bias[rt_e]
            T.sync_threads()
            for rt_j in T.serial(T.ceildiv(G,256)):
                rt_g = rt_j*256+rt_tid
                if rt_g < G:
                    rt_first[0] = -T.infinity("float32")
                    rt_second[0] = -T.infinity("float32")
                    for rt_i in T.serial(RW):
                        rt_c = rt_choice[rt_g*RW+rt_i]
                        rt_second[0] = T.max(rt_second[0], T.min(rt_first[0], rt_c))
                        rt_first[0] = T.max(rt_first[0], rt_c)
                    rt_group[rt_g] = rt_first[0]+rt_second[0]
                    rt_keep[rt_g] = 0
            T.sync_threads()
            # Strict total ordering by (score, -id) breaks interior ties.
            for rt_j in T.serial(T.ceildiv(G,256)):
                rt_g = rt_j*256+rt_tid
                if rt_g < G:
                    rt_rank[0] = 0
                    for rt_other in T.unroll(G):
                        if rt_group[rt_other] > rt_group[rt_g] or (rt_group[rt_other] == rt_group[rt_g] and rt_other < rt_g):
                            rt_rank[0] += 1
                    rt_keep[rt_g] = T.if_then_else(rt_rank[0] < H, 1, 0)
            T.sync_threads()
            for rt_j in T.serial(T.ceildiv(E,256)):
                rt_e = rt_j*256+rt_tid
                if rt_e < E:
                    if rt_keep[rt_e//RW] == 0:
                        rt_choice[rt_e] = -T.infinity("float32")
            T.sync_threads()
            for rt_j in T.serial(T.ceildiv(E,256)):
                rt_e = rt_j*256+rt_tid
                if rt_e < E:
                    if rt_keep[rt_e//RW] != 0:
                        rt_rank[0] = 0
                        for rt_chunk in T.serial(T.ceildiv(E,8)):
                            for rt_u in T.unroll(8):
                                rt_other = rt_chunk*8+rt_u
                                if rt_other < E:
                                    if rt_choice[rt_other] > rt_choice[rt_e] or (rt_choice[rt_other] == rt_choice[rt_e] and rt_other < rt_e):
                                        rt_rank[0] += 1
                        if rt_rank[0] < D:
                            rt_chosen[rt_rank[0]] = rt_e
            T.sync_threads()
            for rt_chunk_out in T.serial(T.ceildiv(D,256)):
                rt_idx = rt_chunk_out*256+rt_tid
                if rt_idx < D:
                    rt_total[0] = 0.0
                    for rt_t in T.serial(D):
                        rt_total[0] += rt_scores[rt_chosen[rt_t]]
                    Meta[0+(rt_m)*D+(rt_idx)] = rt_chosen[rt_idx]
                    Values[0+(rt_m)*D+(rt_idx)] = rt_scores[rt_chosen[rt_idx]] / rt_total[0] * scale

        with T.Kernel(1,threads=256) as unused:
            tid = T.get_thread_binding()
            counts = T.alloc_shared((E,), "int32")
            base = T.alloc_shared((E,), "int32")
            origin = T.alloc_shared((E,), "int32")
            pos = T.alloc_local((1,), "int32")
            start = T.alloc_local((1,), "int32")
            for j in T.serial(T.ceildiv(Q+Q//16,256)):
                if j*256+tid < Q+Q//16:
                    Meta[P+j*256+tid] = -1
            if tid < E:
                counts[tid] = 0
            T.sync_threads()
            if M == 16:
                for it in T.serial(T.ceildiv(P,256)):
                    route = it*256+tid
                    if route < P:
                        owner0 = Meta[route]
                        pos[0] = T.atomic_add(counts[owner0],1,return_prev=True)
                        Meta[P+owner0*16+route//D] = route
                        if pos[0] == 0:
                            Meta[P+Q+owner0] = 1
            else:
                for j in T.serial(T.ceildiv(P,256)):
                    slot = j*256+tid
                    if slot < P:
                        T.atomic_add(counts[Meta[slot]],1)
                T.sync_threads()
                if tid < E:
                    start[0] = 0
                    for e in T.serial(E):
                        if e < tid:
                            start[0] += ((counts[e]+15)//16)*16
                    base[tid] = start[0]
                    origin[tid] = start[0]
                T.sync_threads()
                for j in T.serial(T.ceildiv(P,256)):
                    slot = j*256+tid
                    if slot < P:
                        pos[0] = T.atomic_add(base[Meta[slot]],1,return_prev=True)
                        Meta[P+pos[0]] = slot
                        if pos[0] % 16 == 0:
                            owner = Meta[slot]
                            rel = pos[0]-origin[owner]
                            # Only panel heads publish a task. A 32-row task owns its successor.
                            if rel % 32 == 0:
                                Meta[P+Q+pos[0]//16] = T.if_then_else(counts[owner]-rel > 16,2,1)

        with T.Kernel(N//R,Q//16,threads=128) as (block_s2,panel_s2):
            first_s2 = Meta[P+panel_s2*16]
            if Meta[P+Q+panel_s2] == 1:
                if M == 16:
                    expert_s2 = panel_s2
                else:
                    expert_s2 = Meta[first_s2]
                xs_s2 = T.alloc_shared((16,C),dtype)
                ws_s2 = T.alloc_shared((R,C),dtype)
                gate_s2 = T.alloc_fragment((R,16),"float32")
                up_s2 = T.alloc_fragment((R,16),"float32")
                T.clear(gate_s2)
                T.clear(up_s2)
                for j_s2 in T.serial(K//C):
                    for t_s2,k_s2 in T.Parallel(16,C):
                        if M == 16:
                            xs_s2[t_s2,k_s2] = X[t_s2,j_s2*C+k_s2]
                        else:
                            raw_s2 = Meta[P+panel_s2*16+t_s2]
                            xs_s2[t_s2,k_s2] = X[T.max(raw_s2,0)//D,j_s2*C+k_s2]
                    for i_s2,k_s2 in T.Parallel(R,C):
                        ws_s2[i_s2,k_s2] = W1[expert_s2,block_s2*R+i_s2,j_s2*C+k_s2]
                    T.gemm(ws_s2,xs_s2,gate_s2,transpose_B=True)
                    for i_s2,k_s2 in T.Parallel(R,C):
                        ws_s2[i_s2,k_s2] = W1[expert_s2,N+block_s2*R+i_s2,j_s2*C+k_s2]
                    T.gemm(ws_s2,xs_s2,up_s2,transpose_B=True)
                # Retain the rounded residual for the second projection.
                for i_s2,t_s2 in T.Parallel(R,16):
                    value_s2 = gate_s2[i_s2,t_s2]/(1.0+T.exp(-gate_s2[i_s2,t_s2]))*up_s2[i_s2,t_s2]
                    hi_s2 = T.cast(value_s2,dtype)
                    dst_s2 = Meta[P+panel_s2*16+t_s2]
                    if dst_s2 >= 0:
                        A[0,dst_s2,block_s2*R+i_s2] = hi_s2
                        A[1,dst_s2,block_s2*R+i_s2] = T.cast(value_s2-T.cast(hi_s2,"float32"),dtype)

            if Meta[P+Q+panel_s2] == 2:
                expert_s5 = Meta[first_s2]
                xs_s5 = T.alloc_shared((32,C),dtype)
                ws_s5 = T.alloc_shared((R,C),dtype)
                gate_s5 = T.alloc_fragment((R,32),"float32")
                up_s5 = T.alloc_fragment((R,32),"float32")
                T.clear(gate_s5)
                T.clear(up_s5)
                for j_s5 in T.serial(K//C):
                    for t_s5,k_s5 in T.Parallel(32,C):
                        raw_s5 = Meta[P+panel_s2*16+t_s5]
                        xs_s5[t_s5,k_s5] = X[T.max(raw_s5,0)//D,j_s5*C+k_s5]
                    for i_s5,k_s5 in T.Parallel(R,C):
                        ws_s5[i_s5,k_s5] = W1[expert_s5,block_s2*R+i_s5,j_s5*C+k_s5]
                    T.gemm(ws_s5,xs_s5,gate_s5,transpose_B=True)
                    for i_s5,k_s5 in T.Parallel(R,C):
                        ws_s5[i_s5,k_s5] = W1[expert_s5,N+block_s2*R+i_s5,j_s5*C+k_s5]
                    T.gemm(ws_s5,xs_s5,up_s5,transpose_B=True)
                # Retain the rounded residual for the second projection.
                for i_s5,t_s5 in T.Parallel(R,32):
                    value_s5 = gate_s5[i_s5,t_s5]/(1.0+T.exp(-gate_s5[i_s5,t_s5]))*up_s5[i_s5,t_s5]
                    hi_s5 = T.cast(value_s5,dtype)
                    dst_s5 = Meta[P+panel_s2*16+t_s5]
                    if dst_s5 >= 0:
                        A[0,dst_s5,block_s2*R+i_s5] = hi_s5
                        A[1,dst_s5,block_s2*R+i_s5] = T.cast(value_s5-T.cast(hi_s5,"float32"),dtype)

        with T.Kernel(K//R,Q//16,threads=128) as (block_s3,panel_s3):
            first_s3 = Meta[P+panel_s3*16]
            if Meta[P+Q+panel_s3] == 1:
                if M == 16:
                    expert_s3 = panel_s3
                else:
                    expert_s3 = Meta[first_s3]
                acts_s3 = T.alloc_shared((16,C),dtype)
                down_s3 = T.alloc_shared((R,C),dtype)
                acc_s3 = T.alloc_fragment((R,16),"float32")
                T.clear(acc_s3)
                for j_s3 in T.serial(N//C):
                    for i_s3,k_s3 in T.Parallel(R,C):
                        down_s3[i_s3,k_s3] = W2[expert_s3,block_s3*R+i_s3,j_s3*C+k_s3]
                    for h_s3 in T.unroll(2):
                        for t_s3,k_s3 in T.Parallel(16,C):
                            acts_s3[t_s3,k_s3] = A[h_s3,T.max(Meta[P+panel_s3*16+t_s3],0),j_s3*C+k_s3]
                        T.gemm(down_s3,acts_s3,acc_s3,transpose_B=True)
                for i_s3,t_s3 in T.Parallel(R,16):
                    raw_s3 = Meta[P+panel_s3*16+t_s3]
                    if raw_s3 >= 0:
                        Values[2*P+(raw_s3)*K+(block_s3*R+i_s3)] = acc_s3[i_s3,t_s3]*Values[raw_s3]

            if Meta[P+Q+panel_s3] == 2:
                expert_s6 = Meta[first_s3]
                acts_s6 = T.alloc_shared((32,C),dtype)
                down_s6 = T.alloc_shared((R,C),dtype)
                acc_s6 = T.alloc_fragment((R,32),"float32")
                T.clear(acc_s6)
                for j_s6 in T.serial(N//C):
                    for i_s6,k_s6 in T.Parallel(R,C):
                        down_s6[i_s6,k_s6] = W2[expert_s6,block_s3*R+i_s6,j_s6*C+k_s6]
                    for h_s6 in T.unroll(2):
                        for t_s6,k_s6 in T.Parallel(32,C):
                            acts_s6[t_s6,k_s6] = A[h_s6,T.max(Meta[P+panel_s3*16+t_s6],0),j_s6*C+k_s6]
                        T.gemm(down_s6,acts_s6,acc_s6,transpose_B=True)
                for i_s6,t_s6 in T.Parallel(R,32):
                    raw_s6 = Meta[P+panel_s3*16+t_s6]
                    if raw_s6 >= 0:
                        Values[2*P+(raw_s6)*K+(block_s3*R+i_s6)] = acc_s6[i_s6,t_s6]*Values[raw_s6]

        with T.Kernel(K//256,M,threads=256) as (block_s4,m_s4):
            tid_s4 = T.get_thread_binding()
            total_s4 = T.alloc_local((1,), "float32")
            total_s4[0] = 0.0
            for j_s4 in T.unroll(D):
                total_s4[0] += Values[2*P+(m_s4*D+j_s4)*K+(block_s4*256+tid_s4)]
            Out[m_s4,block_s4*256+tid_s4] = T.cast(total_s4[0],dtype)

    compiled = tilelang.compile(main, execution_backend="tvm_ffi")
    kernel = compiled.adapter.get_exportable_executable()["main"]
    _compiled[signature] = kernel
    return kernel


def _padded(M,E,K,N,D,dtype):
    # Only try the alternate schedule when mean expert load reaches half a panel.
    if M*D >= 8*E:
        return _dense(M,E,K,N,D,dtype)
    return _sparse(M,E,K,N,D,dtype)


def _sparse(M,E,K,N,D,dtype):
    # Group routes into homogeneous 16-token panels.
    signature = ("padded",M,E,K,N,D,dtype)
    if signature in _compiled:
        return _compiled[signature]
    P = M*D
    Q = ((P+15*E+15)//16)*16
    R, C = 64, 128

    @T.prim_func
    def main(X: T.Tensor((M,K), dtype),
             W1: T.Tensor((E,2*N,K),dtype), W2: T.Tensor((E,K,N),dtype),
             Id: T.Tensor((M,D),"int32"), Weight: T.Tensor((M,D),"float32"),
             Inverse: T.Tensor((P,),"int32"), Order: T.Tensor((Q+Q//16,),"int32"), A: T.Tensor((2,Q,N),dtype),
             Y: T.Tensor((Q,K),"float32"), Out: T.Tensor((M,K),dtype)):
        with T.Kernel(1,threads=256) as unused:
            tid = T.get_thread_binding()
            counts = T.alloc_shared((E,), "int32")
            base = T.alloc_shared((E,), "int32")
            origin = T.alloc_shared((E,), "int32")
            pos = T.alloc_local((1,), "int32")
            start = T.alloc_local((1,), "int32")
            for j in T.serial(T.ceildiv(Q+Q//16,256)):
                if j*256+tid < Q+Q//16:
                    Order[j*256+tid] = -1
            if tid < E:
                counts[tid] = 0
            T.sync_threads()
            for j in T.serial(T.ceildiv(P,256)):
                slot = j*256+tid
                if slot < P:
                    T.atomic_add(counts[Id[slot//D,slot%D]],1)
            T.sync_threads()
            if tid < E:
                start[0] = 0
                for e in T.serial(E):
                    if e < tid:
                        start[0] += ((counts[e]+15)//16)*16
                base[tid] = start[0]
                origin[tid] = start[0]
            T.sync_threads()
            for j in T.serial(T.ceildiv(P,256)):
                slot = j*256+tid
                if slot < P:
                    pos[0] = T.atomic_add(base[Id[slot//D,slot%D]],1,return_prev=True)
                    Order[pos[0]] = slot
                    Inverse[slot] = pos[0]
                    if pos[0] % 16 == 0:
                        owner = Id[slot//D,slot%D]
                        rel = pos[0]-origin[owner]
                        # Only panel heads publish a task. A 32-row task owns its successor.
                        if rel % 32 == 0:
                            Order[Q+pos[0]//16] = T.if_then_else(counts[owner]-rel > 16,2,1)

        with T.Kernel(N//R,Q//16,threads=128) as (block_s2,panel_s2):
            first_s2 = Order[panel_s2*16]
            if Order[Q+panel_s2] == 1:
                expert_s2 = Id[first_s2//D,first_s2%D]
                xs_s2 = T.alloc_shared((16,C),dtype)
                ws_s2 = T.alloc_shared((R,C),dtype)
                gate_s2 = T.alloc_fragment((R,16),"float32")
                up_s2 = T.alloc_fragment((R,16),"float32")
                T.clear(gate_s2)
                T.clear(up_s2)
                for j_s2 in T.serial(K//C):
                    for t_s2,k_s2 in T.Parallel(16,C):
                        raw_s2 = Order[panel_s2*16+t_s2]
                        xs_s2[t_s2,k_s2] = X[T.max(raw_s2,0)//D,j_s2*C+k_s2]
                    for i_s2,k_s2 in T.Parallel(R,C):
                        ws_s2[i_s2,k_s2] = W1[expert_s2,block_s2*R+i_s2,j_s2*C+k_s2]
                    T.gemm(ws_s2,xs_s2,gate_s2,transpose_B=True)
                    for i_s2,k_s2 in T.Parallel(R,C):
                        ws_s2[i_s2,k_s2] = W1[expert_s2,N+block_s2*R+i_s2,j_s2*C+k_s2]
                    T.gemm(ws_s2,xs_s2,up_s2,transpose_B=True)
                # Retain the rounded residual for the second projection.
                for i_s2,t_s2 in T.Parallel(R,16):
                    value_s2 = gate_s2[i_s2,t_s2]/(1.0+T.exp(-gate_s2[i_s2,t_s2]))*up_s2[i_s2,t_s2]
                    hi_s2 = T.cast(value_s2,dtype)
                    A[0,panel_s2*16+t_s2,block_s2*R+i_s2] = hi_s2
                    A[1,panel_s2*16+t_s2,block_s2*R+i_s2] = T.cast(value_s2-T.cast(hi_s2,"float32"),dtype)

            if Order[Q+panel_s2] == 2:
                expert_s5 = Id[first_s2//D,first_s2%D]
                xs_s5 = T.alloc_shared((32,C),dtype)
                ws_s5 = T.alloc_shared((R,C),dtype)
                gate_s5 = T.alloc_fragment((R,32),"float32")
                up_s5 = T.alloc_fragment((R,32),"float32")
                T.clear(gate_s5)
                T.clear(up_s5)
                for j_s5 in T.serial(K//C):
                    for t_s5,k_s5 in T.Parallel(32,C):
                        raw_s5 = Order[panel_s2*16+t_s5]
                        xs_s5[t_s5,k_s5] = X[T.max(raw_s5,0)//D,j_s5*C+k_s5]
                    for i_s5,k_s5 in T.Parallel(R,C):
                        ws_s5[i_s5,k_s5] = W1[expert_s5,block_s2*R+i_s5,j_s5*C+k_s5]
                    T.gemm(ws_s5,xs_s5,gate_s5,transpose_B=True)
                    for i_s5,k_s5 in T.Parallel(R,C):
                        ws_s5[i_s5,k_s5] = W1[expert_s5,N+block_s2*R+i_s5,j_s5*C+k_s5]
                    T.gemm(ws_s5,xs_s5,up_s5,transpose_B=True)
                # Retain the rounded residual for the second projection.
                for i_s5,t_s5 in T.Parallel(R,32):
                    value_s5 = gate_s5[i_s5,t_s5]/(1.0+T.exp(-gate_s5[i_s5,t_s5]))*up_s5[i_s5,t_s5]
                    hi_s5 = T.cast(value_s5,dtype)
                    A[0,panel_s2*16+t_s5,block_s2*R+i_s5] = hi_s5
                    A[1,panel_s2*16+t_s5,block_s2*R+i_s5] = T.cast(value_s5-T.cast(hi_s5,"float32"),dtype)

        with T.Kernel(K//R,Q//16,threads=128) as (block_s3,panel_s3):
            first_s3 = Order[panel_s3*16]
            if Order[Q+panel_s3] == 1:
                expert_s3 = Id[first_s3//D,first_s3%D]
                acts_s3 = T.alloc_shared((16,C),dtype)
                down_s3 = T.alloc_shared((R,C),dtype)
                acc_s3 = T.alloc_fragment((16,R),"float32")
                T.clear(acc_s3)
                for j_s3 in T.serial(N//C):
                    for i_s3,k_s3 in T.Parallel(R,C):
                        down_s3[i_s3,k_s3] = W2[expert_s3,block_s3*R+i_s3,j_s3*C+k_s3]
                    for h_s3 in T.unroll(2):
                        for t_s3,k_s3 in T.Parallel(16,C):
                            acts_s3[t_s3,k_s3] = A[h_s3,panel_s3*16+t_s3,j_s3*C+k_s3]
                        T.gemm(acts_s3,down_s3,acc_s3,transpose_B=True)
                for t_s3,i_s3 in T.Parallel(16,R):
                    raw_s3 = Order[panel_s3*16+t_s3]
                    if raw_s3 >= 0:
                        Y[panel_s3*16+t_s3,block_s3*R+i_s3] = acc_s3[t_s3,i_s3]*Weight[raw_s3//D,raw_s3%D]

            if Order[Q+panel_s3] == 2:
                expert_s6 = Id[first_s3//D,first_s3%D]
                acts_s6 = T.alloc_shared((32,C),dtype)
                down_s6 = T.alloc_shared((R,C),dtype)
                acc_s6 = T.alloc_fragment((32,R),"float32")
                T.clear(acc_s6)
                for j_s6 in T.serial(N//C):
                    for i_s6,k_s6 in T.Parallel(R,C):
                        down_s6[i_s6,k_s6] = W2[expert_s6,block_s3*R+i_s6,j_s6*C+k_s6]
                    for h_s6 in T.unroll(2):
                        for t_s6,k_s6 in T.Parallel(32,C):
                            acts_s6[t_s6,k_s6] = A[h_s6,panel_s3*16+t_s6,j_s6*C+k_s6]
                        T.gemm(acts_s6,down_s6,acc_s6,transpose_B=True)
                for t_s6,i_s6 in T.Parallel(32,R):
                    raw_s6 = Order[panel_s3*16+t_s6]
                    if raw_s6 >= 0:
                        Y[panel_s3*16+t_s6,block_s3*R+i_s6] = acc_s6[t_s6,i_s6]*Weight[raw_s6//D,raw_s6%D]

        with T.Kernel(K//256,M,threads=256) as (block_s4,m_s4):
            tid_s4 = T.get_thread_binding()
            total_s4 = T.alloc_local((1,), "float32")
            total_s4[0] = 0.0
            for j_s4 in T.unroll(D):
                total_s4[0] += Y[Inverse[m_s4*D+j_s4],block_s4*256+tid_s4]
            Out[m_s4,block_s4*256+tid_s4] = T.cast(total_s4[0],dtype)

    compiled = tilelang.compile(main, execution_backend="tvm_ffi")
    kernel = compiled.adapter.get_exportable_executable()["main"]
    _compiled[signature] = kernel
    return kernel


def _dense(M,E,K,N,D,dtype):
    # Group routes into homogeneous 16-token panels.
    signature = ("dense",M,E,K,N,D,dtype)
    if signature in _compiled:
        return _compiled[signature]
    P = M*D
    Q = ((P+15*E+15)//16)*16
    R, C = 64, 128

    @T.prim_func
    def main(X: T.Tensor((M,K), dtype),
             W1: T.Tensor((E,2*N,K),dtype), W2: T.Tensor((E,K,N),dtype),
             Id: T.Tensor((M,D),"int32"), Weight: T.Tensor((M,D),"float32"),
             Inverse: T.Tensor((P,),"int32"), Order: T.Tensor((Q+Q//16,),"int32"), A: T.Tensor((2,Q,N),dtype),
             Y: T.Tensor((Q,K),"float32"), Out: T.Tensor((M,K),dtype)):
        with T.Kernel(1,threads=256) as unused:
            tid = T.get_thread_binding()
            counts = T.alloc_shared((E,), "int32")
            base = T.alloc_shared((E,), "int32")
            origin = T.alloc_shared((E,), "int32")
            pos = T.alloc_local((1,), "int32")
            start = T.alloc_local((1,), "int32")
            for j in T.serial(T.ceildiv(Q+Q//16,256)):
                if j*256+tid < Q+Q//16:
                    Order[j*256+tid] = -1
            if tid < E:
                counts[tid] = 0
            T.sync_threads()
            for j in T.serial(T.ceildiv(P,256)):
                slot = j*256+tid
                if slot < P:
                    T.atomic_add(counts[Id[slot//D,slot%D]],1)
            T.sync_threads()
            if tid < E:
                start[0] = 0
                for e in T.serial(E):
                    if e < tid:
                        start[0] += ((counts[e]+15)//16)*16
                base[tid] = start[0]
                origin[tid] = start[0]
            T.sync_threads()
            for j in T.serial(T.ceildiv(P,256)):
                slot = j*256+tid
                if slot < P:
                    pos[0] = T.atomic_add(base[Id[slot//D,slot%D]],1,return_prev=True)
                    Order[pos[0]] = slot
                    Inverse[slot] = pos[0]
                    if pos[0] % 16 == 0:
                        owner = Id[slot//D,slot%D]
                        rel = pos[0]-origin[owner]
                        # Only panel heads publish a task. A 32-row task owns its successor.
                        if rel % 32 == 0:
                            Order[Q+pos[0]//16] = T.if_then_else(counts[owner]-rel > 16,2,1)

        with T.Kernel(N//R,Q//16,threads=128) as (block_s2,panel_s2):
            gate_bar = T.alloc_barrier(128)
            up_bar = T.alloc_barrier(128)
            first_s2 = Order[panel_s2*16]
            if Order[Q+panel_s2] == 1:
                expert_s2 = Id[first_s2//D,first_s2%D]
                xs_s2 = T.alloc_shared((16,64),dtype)
                ws_s2 = T.alloc_shared((R,64),dtype)
                us_s2 = T.alloc_shared((R,64),dtype)
                gate_s2 = T.alloc_fragment((R,16),"float32")
                up_s2 = T.alloc_fragment((R,16),"float32")
                T.clear(gate_s2)
                T.clear(up_s2)
                for j_s2 in T.serial(K//64):
                    T.tma_copy(W1[expert_s2,block_s2*R,j_s2*64],ws_s2,barrier=gate_bar)
                    T.barrier_arrive(gate_bar)
                    T.tma_copy(W1[expert_s2,N+block_s2*R,j_s2*64],us_s2,barrier=up_bar)
                    T.barrier_arrive(up_bar)
                    for t_s2,k_s2 in T.Parallel(16,64):
                        raw_s2 = Order[panel_s2*16+t_s2]
                        xs_s2[t_s2,k_s2] = X[T.max(raw_s2,0)//D,j_s2*64+k_s2]
                    T.mbarrier_wait_parity(gate_bar,j_s2%2)
                    T.gemm(ws_s2,xs_s2,gate_s2,transpose_B=True,wg_wait=-1)
                    T.mbarrier_wait_parity(up_bar,j_s2%2)
                    T.gemm(us_s2,xs_s2,up_s2,transpose_B=True)
                    T.sync_threads()
                # Retain the rounded residual for the second projection.
                for i_s2,t_s2 in T.Parallel(R,16):
                    value_s2 = gate_s2[i_s2,t_s2]/(1.0+T.exp(-gate_s2[i_s2,t_s2]))*up_s2[i_s2,t_s2]
                    hi_s2 = T.cast(value_s2,dtype)
                    A[0,panel_s2*16+t_s2,block_s2*R+i_s2] = hi_s2
                    A[1,panel_s2*16+t_s2,block_s2*R+i_s2] = T.cast(value_s2-T.cast(hi_s2,"float32"),dtype)

            if Order[Q+panel_s2] == 2:
                expert_s5 = Id[first_s2//D,first_s2%D]
                xs_s5 = T.alloc_shared((32,64),dtype)
                ws_s5 = T.alloc_shared((R,64),dtype)
                us_s5 = T.alloc_shared((R,64),dtype)
                gate_s5 = T.alloc_fragment((R,32),"float32")
                up_s5 = T.alloc_fragment((R,32),"float32")
                T.clear(gate_s5)
                T.clear(up_s5)
                for j_s5 in T.serial(K//64):
                    T.tma_copy(W1[expert_s5,block_s2*R,j_s5*64],ws_s5,barrier=gate_bar)
                    T.barrier_arrive(gate_bar)
                    T.tma_copy(W1[expert_s5,N+block_s2*R,j_s5*64],us_s5,barrier=up_bar)
                    T.barrier_arrive(up_bar)
                    for t_s5,k_s5 in T.Parallel(32,64):
                        raw_s5 = Order[panel_s2*16+t_s5]
                        xs_s5[t_s5,k_s5] = X[T.max(raw_s5,0)//D,j_s5*64+k_s5]
                    T.mbarrier_wait_parity(gate_bar,j_s5%2)
                    T.gemm(ws_s5,xs_s5,gate_s5,transpose_B=True,wg_wait=-1)
                    T.mbarrier_wait_parity(up_bar,j_s5%2)
                    T.gemm(us_s5,xs_s5,up_s5,transpose_B=True)
                    T.sync_threads()
                # Retain the rounded residual for the second projection.
                for i_s5,t_s5 in T.Parallel(R,32):
                    value_s5 = gate_s5[i_s5,t_s5]/(1.0+T.exp(-gate_s5[i_s5,t_s5]))*up_s5[i_s5,t_s5]
                    hi_s5 = T.cast(value_s5,dtype)
                    A[0,panel_s2*16+t_s5,block_s2*R+i_s5] = hi_s5
                    A[1,panel_s2*16+t_s5,block_s2*R+i_s5] = T.cast(value_s5-T.cast(hi_s5,"float32"),dtype)

        with T.Kernel(K//R,Q//16,threads=128) as (block_s3,panel_s3):
            first_s3 = Order[panel_s3*16]
            if Order[Q+panel_s3] == 1:
                expert_s3 = Id[first_s3//D,first_s3%D]
                acts_s3 = T.alloc_shared((16,C),dtype)
                down_s3 = T.alloc_shared((R,C),dtype)
                acc_s3 = T.alloc_fragment((16,R),"float32")
                T.clear(acc_s3)
                for j_s3 in T.serial(N//C):
                    for i_s3,k_s3 in T.Parallel(R,C):
                        down_s3[i_s3,k_s3] = W2[expert_s3,block_s3*R+i_s3,j_s3*C+k_s3]
                    for h_s3 in T.unroll(2):
                        for t_s3,k_s3 in T.Parallel(16,C):
                            acts_s3[t_s3,k_s3] = A[h_s3,panel_s3*16+t_s3,j_s3*C+k_s3]
                        T.gemm(acts_s3,down_s3,acc_s3,transpose_B=True)
                for t_s3,i_s3 in T.Parallel(16,R):
                    raw_s3 = Order[panel_s3*16+t_s3]
                    if raw_s3 >= 0:
                        Y[panel_s3*16+t_s3,block_s3*R+i_s3] = acc_s3[t_s3,i_s3]*Weight[raw_s3//D,raw_s3%D]

            if Order[Q+panel_s3] == 2:
                expert_s6 = Id[first_s3//D,first_s3%D]
                acts_s6 = T.alloc_shared((32,C),dtype)
                down_s6 = T.alloc_shared((R,C),dtype)
                acc_s6 = T.alloc_fragment((32,R),"float32")
                T.clear(acc_s6)
                for j_s6 in T.serial(N//C):
                    for i_s6,k_s6 in T.Parallel(R,C):
                        down_s6[i_s6,k_s6] = W2[expert_s6,block_s3*R+i_s6,j_s6*C+k_s6]
                    for h_s6 in T.unroll(2):
                        for t_s6,k_s6 in T.Parallel(32,C):
                            acts_s6[t_s6,k_s6] = A[h_s6,panel_s3*16+t_s6,j_s6*C+k_s6]
                        T.gemm(acts_s6,down_s6,acc_s6,transpose_B=True)
                for t_s6,i_s6 in T.Parallel(32,R):
                    raw_s6 = Order[panel_s3*16+t_s6]
                    if raw_s6 >= 0:
                        Y[panel_s3*16+t_s6,block_s3*R+i_s6] = acc_s6[t_s6,i_s6]*Weight[raw_s6//D,raw_s6%D]

        with T.Kernel(K//256,M,threads=256) as (block_s4,m_s4):
            tid_s4 = T.get_thread_binding()
            total_s4 = T.alloc_local((1,), "float32")
            total_s4[0] = 0.0
            for j_s4 in T.unroll(D):
                total_s4[0] += Y[Inverse[m_s4*D+j_s4],block_s4*256+tid_s4]
            Out[m_s4,block_s4*256+tid_s4] = T.cast(total_s4[0],dtype)

    compiled = tilelang.compile(main, execution_backend="tvm_ffi")
    kernel = compiled.adapter.get_exportable_executable()["main"]
    _compiled[signature] = kernel
    return kernel


def run_kernel(x, w1, w2, router_logits, routing_bias, out,
               topk: int, n_groups: int, topk_groups: int, routed_scaling_factor: float):
    m,k = x.shape
    e,_,n = w2.shape
    dtype = "float16" if x.dtype == torch.float16 else "bfloat16"
    p = m*topk
    grouped = p*2 >= e and e <= 256 and p % 16 == 0 and k % 256 == 0 and n % 256 == 0
    if grouped and m <= 16 and (dtype == "bfloat16" or k >= n):
        q = e*16 if m == 16 else ((p+15*e+15)//16)*16
        if dtype == "float16":
            fn = _scaled(m,e,k,n,topk,dtype,n_groups,topk_groups,routed_scaling_factor)
        else:
            fn = _panels(m,e,k,n,topk,dtype,n_groups,topk_groups,routed_scaling_factor)
        meta = x.new_empty((p+q+q//16,),dtype=torch.int32)
        values = x.new_empty((2*p+p*k,),dtype=torch.float32)
        packed = x.new_empty((2,p,n),dtype=x.dtype)
        fn(x,w1,w2,router_logits,routing_bias,out,meta,values,packed)
        return out
    ids = x.new_empty((m,topk), dtype=torch.int32)
    weights = x.new_empty((m,topk), dtype=torch.float32)
    _router(m,e,topk,n_groups,topk_groups,routed_scaling_factor)(router_logits,routing_bias,ids,weights)
    if grouped:
        if dtype == "bfloat16":
            q = ((p+15*e+15)//16)*16
            order = x.new_empty((q+q//16,),dtype=torch.int32)
            a = x.new_empty((2,q,n),dtype=x.dtype)
            inverse = x.new_empty((p,),dtype=torch.int32)
            y = x.new_empty((q,k),dtype=torch.float32)
            _padded(m,e,k,n,topk,dtype)(x,w1,w2,ids,weights,inverse,order,a,y,out)
            return out
        order = x.new_empty((p,),dtype=torch.int32)
        a = x.new_empty((p,n),dtype=torch.float32)
        y = x.new_empty((p,k),dtype=torch.float32)
        _clustered(m,e,k,n,topk,dtype)(x,w1,w2,ids,weights,order,a,y,out)
        return out
    activation = x.new_empty((m,topk,n), dtype=torch.float32)
    _gate(m,e,k,n,topk,dtype)(x,w1,ids,activation)
    _down(m,e,k,n,topk,dtype)(activation,w2,ids,weights,out)
    return out
