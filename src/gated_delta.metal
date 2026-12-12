// Adapted from Steelman-Labs/dexter dexter_mlx/config.py, Apache-2.0.
// This fixed source is compiled by MLX; model files cannot replace it.
auto n = thread_position_in_grid.z;
auto b_idx = n / Hv;
auto hv_idx = n % Hv;
auto hk_idx = hv_idx / (Hv / Hk);
auto lane = thread_position_in_threadgroup.x;
auto dv_idx = thread_position_in_grid.y;

auto q_ = q + (b_idx * T * Hk + hk_idx) * Dk;
auto k_ = k + (b_idx * T * Hk + hk_idx) * Dk;
auto v_ = v + (b_idx * T * Hv + hv_idx) * Dv + dv_idx;
auto decay_ = decay + b_idx * T * Hv + hv_idx;
auto beta_ = beta + b_idx * T * Hv + hv_idx;
auto y_ = y + (b_idx * T * Hv + hv_idx) * Dv + dv_idx;
auto row_in = state_in + (n * Dv + dv_idx) * Dk;
auto row_out = state_out + (n * Dv + dv_idx) * Dk;

float state[PER_LANE];
for (int i = 0; i < PER_LANE; ++i) {
    int d = PER_LANE * lane + i;
    state[i] = (FILLS_LANES || d < Dk) ? static_cast<float>(row_in[d]) : 0.0f;
}
for (int t = 0; t < T; ++t) {
    float gate = static_cast<float>(decay_[t * Hv]);
    float memory = 0.0f;
    for (int i = 0; i < PER_LANE; ++i) {
        int d = PER_LANE * lane + i;
        state[i] *= gate;
        if (FILLS_LANES || d < Dk) {
            memory += state[i] * static_cast<float>(k_[t * Hk * Dk + d]);
        }
    }
    memory = simd_sum(memory);
    float delta = (static_cast<float>(v_[t * Hv * Dv]) - memory) * static_cast<float>(beta_[t * Hv]);
    float out = 0.0f;
    for (int i = 0; i < PER_LANE; ++i) {
        int d = PER_LANE * lane + i;
        if (FILLS_LANES || d < Dk) {
            state[i] += static_cast<float>(k_[t * Hk * Dk + d]) * delta;
            out += state[i] * static_cast<float>(q_[t * Hk * Dk + d]);
        }
    }
    out = simd_sum(out);
    if (lane == 0) {
        y_[t * Hv * Dv] = out;
    }
}
for (int i = 0; i < PER_LANE; ++i) {
    int d = PER_LANE * lane + i;
    if (FILLS_LANES || d < Dk) {
        row_out[d] = state[i];
    }
}
