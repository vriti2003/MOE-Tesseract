// src/lstm/moe.cpp
// Mixture-of-Experts layer against the Tesseract 5.3.4 API. See moe.h for the
// equations and the sign convention.

#include "moe.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "helpers.h"
#include "tprintf.h"

namespace tesseract {

namespace {

// Stored first in every serialized layer, so that models written by the earlier
// single-layer implementation are rejected instead of being misread.
constexpr int32_t kFormatMarker = -2;

float EnvFloat(const char *key, float fallback) {
  const char *raw = std::getenv(key);
  if (raw == nullptr || *raw == '\0') {
    return fallback;
  }
  char *end = nullptr;
  float value = std::strtof(raw, &end);
  return end == raw ? fallback : value;
}

// Softmax of the entries of z for which use[i] is non-zero (all if use is null).
void Softmax(const TFloat *z, const char *use, int n, TFloat *out) {
  TFloat max_val = -1e30;
  for (int i = 0; i < n; ++i) {
    if (use == nullptr || use[i]) {
      max_val = std::max(max_val, z[i]);
    }
  }
  TFloat sum = 0;
  for (int i = 0; i < n; ++i) {
    out[i] = (use == nullptr || use[i]) ? std::exp(z[i] - max_val) : 0;
    sum += out[i];
  }
  for (int i = 0; i < n; ++i) {
    out[i] /= sum;
  }
}

// Standard normal sample (Box-Muller) from Tesseract's seeded generator.
TFloat Gaussian(TRand *randomizer) {
  double u1 = std::max(randomizer->UnsignedRand(1.0), 1e-12);
  double u2 = randomizer->UnsignedRand(1.0);
  return static_cast<TFloat>(std::sqrt(-2.0 * std::log(u1)) *
                             std::cos(2.0 * 3.14159265358979323846 * u2));
}

TFloat Softplus(TFloat x) {
  return x > 30 ? x : std::log1p(std::exp(x));
}

TFloat Sigmoid(TFloat x) {
  return static_cast<TFloat>(1) / (static_cast<TFloat>(1) + std::exp(-x));
}

float XavierRange(int fan_in, int fan_out) {
  return std::sqrt(6.0f / (fan_in + fan_out));
}

}  // namespace

MixtureOfExperts::MixtureOfExperts(const std::string &name, int ni,
                                   int num_experts, int hidden_dim, int top_k)
    : Network(NT_MIXTURE_OF_EXPERTS, name, ni, ni),
      num_experts_(num_experts),
      input_dim_(ni),
      hidden_dim_(hidden_dim),
      top_k_(std::max(1, std::min(top_k, num_experts))),
      balance_alpha_(EnvFloat("MOE_BALANCE_ALPHA", 0.01f)),
      dropout_(std::max(0.0f, std::min(0.9f, EnvFloat("MOE_DROPOUT", 0.1f)))),
      log_every_(static_cast<int>(EnvFloat("MOE_LOG_EVERY", 1000))),
      last_aux_loss_(0.0f),
      window_steps_(0),
      window_lines_(0) {
  expert_in_.resize(num_experts_);
  expert_out_.resize(num_experts_);
  window_count_.assign(num_experts_, 0);
}

std::string MixtureOfExperts::spec() const {
  return "Xe" + std::to_string(num_experts_) + "," + std::to_string(input_dim_) +
         "," + std::to_string(hidden_dim_) + "," + std::to_string(top_k_);
}

int MixtureOfExperts::InitWeights([[maybe_unused]] float range,
                                  TRand *randomizer) {
  Network::SetRandomizer(randomizer);
  const bool use_adam = TestFlag(NF_ADAM);

  // Router and noise weights start at zero: every expert is equally likely.
  num_weights_ = gate_weights_.InitWeightsFloat(num_experts_, input_dim_ + 1,
                                                use_adam, 0.0f, randomizer);
  num_weights_ += noise_weights_.InitWeightsFloat(num_experts_, input_dim_ + 1,
                                                  use_adam, 0.0f, randomizer);
  // Experts use Xavier uniform initialisation.
  for (int e = 0; e < num_experts_; ++e) {
    num_weights_ += expert_in_[e].InitWeightsFloat(
        hidden_dim_, input_dim_ + 1, use_adam,
        XavierRange(input_dim_, hidden_dim_), randomizer);
    num_weights_ += expert_out_[e].InitWeightsFloat(
        input_dim_, hidden_dim_ + 1, use_adam,
        XavierRange(hidden_dim_, input_dim_), randomizer);
  }
  return num_weights_;
}

void MixtureOfExperts::SetEnableTraining(TrainingState state) {
  auto init_backward = [this]() {
    gate_weights_.InitBackward();
    noise_weights_.InitBackward();
    for (auto &w : expert_in_) {
      w.InitBackward();
    }
    for (auto &w : expert_out_) {
      w.InitBackward();
    }
  };
  if (state == TS_RE_ENABLE) {
    if (training_ == TS_DISABLED) {
      init_backward();
    }
    training_ = TS_ENABLED;
  } else {
    if (state == TS_ENABLED && training_ != TS_ENABLED) {
      init_backward();
    }
    training_ = state;
  }
}

void MixtureOfExperts::Forward([[maybe_unused]] bool debug,
                               const NetworkIO &input,
                               [[maybe_unused]] const TransposedArray *input_transpose,
                               [[maybe_unused]] NetworkScratch *scratch,
                               NetworkIO *output) {
  const int width = input.Width();
  const int K = num_experts_;
  const int d = input_dim_;
  output->ResizeFloat(input, d);

  const bool training = IsTraining();
  if (training) {
    const size_t steps = static_cast<size_t>(width);
    source_t_.Resize(d, width, 0);
    hidden_t_.resize(K);
    for (int e = 0; e < K; ++e) {
      hidden_t_[e].Resize(hidden_dim_, width, 0);
    }
    drop_scale_.assign(steps * d, 1);
    probs_.assign(steps * K, 0);
    weights_.assign(steps * K, 0);
    noise_.assign(steps * K, 0);
    noise_raw_.assign(steps * K, 0);
    expert_out_cache_.assign(steps * K * d, 0);
    selected_.assign(steps * K, 0);
    fraction_.assign(K, 0.0f);
  }

  std::vector<TFloat> x(d), y(d), z(K), raw(K), q(K), g(K);
  std::vector<TFloat> hidden(hidden_dim_), out(d);
  std::vector<TFloat> prob_sum(K, 0);
  std::vector<int> order(K);
  std::vector<char> use(K);

  for (int t = 0; t < width; ++t) {
    input.ReadTimeStep(t, x.data());

    if (training && dropout_ > 0.0f) {
      const TFloat keep = static_cast<TFloat>(1.0f - dropout_);
      for (int i = 0; i < d; ++i) {
        TFloat scale = randomizer_->UnsignedRand(1.0) < dropout_ ? 0 : 1 / keep;
        drop_scale_[static_cast<size_t>(t) * d + i] = scale;
        x[i] *= scale;
      }
    }

    gate_weights_.MatrixDotVector(x.data(), z.data());
    if (training) {
      source_t_.WriteStrided(t, x.data());
      noise_weights_.MatrixDotVector(x.data(), raw.data());
      for (int e = 0; e < K; ++e) {
        const size_t at = static_cast<size_t>(t) * K + e;
        noise_raw_[at] = raw[e];
        noise_[at] = Gaussian(randomizer_);
        z[e] += noise_[at] * Softplus(raw[e]);
      }
    }

    // Top-k; ties go to the lower index.
    for (int e = 0; e < K; ++e) {
      order[e] = e;
    }
    std::stable_sort(order.begin(), order.end(),
                     [&z](int a, int b) { return z[a] > z[b]; });
    std::fill(use.begin(), use.end(), 0);
    for (int n = 0; n < top_k_; ++n) {
      use[order[n]] = 1;
    }
    Softmax(z.data(), nullptr, K, q.data());
    if (top_k_ == 1) {
      for (int e = 0; e < K; ++e) {
        g[e] = use[e] ? q[e] : 0;
      }
    } else {
      Softmax(z.data(), use.data(), K, g.data());
    }

    std::fill(y.begin(), y.end(), 0);
    for (int e = 0; e < K; ++e) {
      if (!use[e]) {
        continue;
      }
      expert_in_[e].MatrixDotVector(x.data(), hidden.data());
      for (int j = 0; j < hidden_dim_; ++j) {
        hidden[j] = std::max(hidden[j], static_cast<TFloat>(0));
      }
      expert_out_[e].MatrixDotVector(hidden.data(), out.data());
      for (int i = 0; i < d; ++i) {
        y[i] += g[e] * out[i];
      }
      if (training) {
        hidden_t_[e].WriteStrided(t, hidden.data());
        std::copy(out.begin(), out.end(),
                  expert_out_cache_.begin() +
                      (static_cast<size_t>(t) * K + e) * d);
      }
    }
    output->WriteTimeStep(t, y.data());

    if (training) {
      for (int e = 0; e < K; ++e) {
        const size_t at = static_cast<size_t>(t) * K + e;
        probs_[at] = q[e];
        weights_[at] = g[e];
        selected_[at] = use[e];
        prob_sum[e] += q[e];
        if (use[e]) {
          fraction_[e] += 1.0f;
          ++window_count_[e];
        }
      }
    }
  }
  output->ZeroInvalidElements();

  if (training && width > 0) {
    float loss = 0.0f;
    for (int e = 0; e < K; ++e) {
      fraction_[e] /= width;
      loss += fraction_[e] * static_cast<float>(prob_sum[e] / width);
    }
    last_aux_loss_ = balance_alpha_ * K * loss;
    window_steps_ += width;
    if (++window_lines_ >= log_every_ && log_every_ > 0) {
      LogUtilization();
    }
  }
}

bool MixtureOfExperts::Backward([[maybe_unused]] bool debug,
                                const NetworkIO &fwd_deltas,
                                [[maybe_unused]] NetworkScratch *scratch,
                                NetworkIO *back_deltas) {
  const int width = fwd_deltas.Width();
  const int K = num_experts_;
  const int d = input_dim_;
  back_deltas->ResizeFloat(fwd_deltas, d);

  TransposedArray gate_delta_t, noise_delta_t;
  gate_delta_t.Resize(K, width, 0);
  noise_delta_t.Resize(K, width, 0);
  std::vector<TransposedArray> in_delta_t(K), out_delta_t(K);
  for (int e = 0; e < K; ++e) {
    in_delta_t[e].Resize(hidden_dim_, width, 0);
    out_delta_t[e].Resize(d, width, 0);
  }

  std::vector<TFloat> dy(d), dy_e(d), dx(d), tmp(d);
  std::vector<TFloat> dh(hidden_dim_), dz(K), dn(K), score(K);

  for (int t = 0; t < width; ++t) {
    fwd_deltas.ReadTimeStep(t, dy.data());
    const size_t row = static_cast<size_t>(t) * K;
    std::fill(dx.begin(), dx.end(), 0);
    std::fill(dz.begin(), dz.end(), 0);
    std::fill(score.begin(), score.end(), 0);

    for (int e = 0; e < K; ++e) {
      if (!selected_[row + e]) {
        continue;
      }
      const TFloat *out = &expert_out_cache_[(row + e) * d];
      const TFloat gate = weights_[row + e];
      for (int i = 0; i < d; ++i) {
        score[e] += dy[i] * out[i];
        dy_e[i] = gate * dy[i];
      }
      out_delta_t[e].WriteStrided(t, dy_e.data());

      expert_out_[e].VectorDotMatrix(dy_e.data(), dh.data());
      for (int j = 0; j < hidden_dim_; ++j) {
        if (hidden_t_[e][j][t] <= 0) {
          dh[j] = 0;
        }
      }
      in_delta_t[e].WriteStrided(t, dh.data());

      expert_in_[e].VectorDotMatrix(dh.data(), tmp.data());
      for (int i = 0; i < d; ++i) {
        dx[i] += tmp[i];
      }
    }

    // Recognition loss, through the softmax to the noisy logits.
    if (top_k_ == 1) {
      for (int e = 0; e < K; ++e) {
        if (selected_[row + e]) {
          const TFloat qs = probs_[row + e];
          for (int j = 0; j < K; ++j) {
            dz[j] += score[e] * qs * ((j == e ? 1 : 0) - probs_[row + j]);
          }
        }
      }
    } else {
      TFloat mean = 0;
      for (int e = 0; e < K; ++e) {
        mean += weights_[row + e] * score[e];
      }
      for (int e = 0; e < K; ++e) {
        if (selected_[row + e]) {
          dz[e] = weights_[row + e] * (score[e] - mean);
        }
      }
    }

    // Load-balancing loss. It is being minimised, so its gradient is
    // subtracted from the delta.
    if (balance_alpha_ > 0.0f) {
      TFloat mean = 0;
      for (int e = 0; e < K; ++e) {
        mean += probs_[row + e] * fraction_[e];
      }
      const TFloat coef = balance_alpha_ * K / width;
      for (int e = 0; e < K; ++e) {
        dz[e] -= coef * probs_[row + e] * (fraction_[e] - mean);
      }
    }

    for (int e = 0; e < K; ++e) {
      dn[e] = dz[e] * noise_[row + e] * Sigmoid(noise_raw_[row + e]);
    }
    gate_delta_t.WriteStrided(t, dz.data());
    noise_delta_t.WriteStrided(t, dn.data());

    gate_weights_.VectorDotMatrix(dz.data(), tmp.data());
    for (int i = 0; i < d; ++i) {
      dx[i] += tmp[i];
    }
    noise_weights_.VectorDotMatrix(dn.data(), tmp.data());
    for (int i = 0; i < d; ++i) {
      dx[i] = (dx[i] + tmp[i]) * drop_scale_[static_cast<size_t>(t) * d + i];
    }
    back_deltas->WriteTimeStep(t, dx.data());
  }

  // SumOuterTransposed assigns dw_, so it is called once per matrix.
  gate_weights_.SumOuterTransposed(gate_delta_t, source_t_, true);
  noise_weights_.SumOuterTransposed(noise_delta_t, source_t_, true);
  for (int e = 0; e < K; ++e) {
    expert_in_[e].SumOuterTransposed(in_delta_t[e], source_t_, true);
    expert_out_[e].SumOuterTransposed(out_delta_t[e], hidden_t_[e], true);
  }

  back_deltas->ZeroInvalidElements();
  return needs_to_backprop_;
}

void MixtureOfExperts::Update(float learning_rate, float momentum,
                              float adam_beta, int num_samples) {
  gate_weights_.Update(learning_rate, momentum, adam_beta, num_samples);
  noise_weights_.Update(learning_rate, momentum, adam_beta, num_samples);
  for (int e = 0; e < num_experts_; ++e) {
    expert_in_[e].Update(learning_rate, momentum, adam_beta, num_samples);
    expert_out_[e].Update(learning_rate, momentum, adam_beta, num_samples);
  }
}

// Share of time steps that selected each expert since the previous line.
// With k experts per step the shares add up to k * 100%.
void MixtureOfExperts::LogUtilization() {
  if (window_steps_ > 0) {
    std::string line = "MoE utilization:";
    for (int e = 0; e < num_experts_; ++e) {
      char item[48];
      snprintf(item, sizeof(item), " e%d=%.2f%%", e,
               100.0 * window_count_[e] / window_steps_);
      line += item;
    }
    tprintf("%s aux_loss=%.6f\n", line.c_str(), last_aux_loss_);
  }
  window_count_.assign(num_experts_, 0);
  window_steps_ = 0;
  window_lines_ = 0;
}

void MixtureOfExperts::DebugWeights() {
  tprintf("MoE layer '%s': %s, num_weights=%d, alpha=%g, dropout=%g\n",
          name_.c_str(), spec().c_str(), num_weights_, balance_alpha_,
          dropout_);
}

bool MixtureOfExperts::Serialize(TFile *fp) const {
  if (!Network::Serialize(fp)) {
    return false;
  }
  const int32_t header[5] = {kFormatMarker, num_experts_, input_dim_,
                             hidden_dim_, top_k_};
  if (fp->FWrite(header, sizeof(header[0]), 5) != 5) {
    return false;
  }
  const float settings[2] = {balance_alpha_, dropout_};
  if (fp->FWrite(settings, sizeof(settings[0]), 2) != 2) {
    return false;
  }
  if (!gate_weights_.Serialize(IsTraining(), fp) ||
      !noise_weights_.Serialize(IsTraining(), fp)) {
    return false;
  }
  for (int e = 0; e < num_experts_; ++e) {
    if (!expert_in_[e].Serialize(IsTraining(), fp) ||
        !expert_out_[e].Serialize(IsTraining(), fp)) {
      return false;
    }
  }
  return true;
}

bool MixtureOfExperts::DeSerialize(TFile *fp) {
  int32_t header[5];
  if (fp->FReadEndian(header, sizeof(header[0]), 5) != 5) {
    return false;
  }
  if (header[0] != kFormatMarker) {
    tprintf("MoE: this model was written by an older, incompatible MoE layer\n");
    return false;
  }
  num_experts_ = header[1];
  input_dim_ = header[2];
  hidden_dim_ = header[3];
  top_k_ = header[4];
  if (num_experts_ <= 0 || num_experts_ > 1024 || input_dim_ <= 0 ||
      input_dim_ > 65536 || hidden_dim_ <= 0 || hidden_dim_ > 65536 ||
      top_k_ <= 0 || top_k_ > num_experts_) {
    return false;
  }
  float settings[2];
  if (fp->FReadEndian(settings, sizeof(settings[0]), 2) != 2) {
    return false;
  }
  balance_alpha_ = settings[0];
  dropout_ = settings[1];
  ni_ = input_dim_;
  no_ = input_dim_;
  window_count_.assign(num_experts_, 0);
  window_steps_ = 0;
  window_lines_ = 0;

  if (!gate_weights_.DeSerialize(IsTraining(), fp) ||
      !noise_weights_.DeSerialize(IsTraining(), fp)) {
    return false;
  }
  expert_in_.resize(num_experts_);
  expert_out_.resize(num_experts_);
  for (int e = 0; e < num_experts_; ++e) {
    if (!expert_in_[e].DeSerialize(IsTraining(), fp) ||
        !expert_out_[e].DeSerialize(IsTraining(), fp)) {
      return false;
    }
  }
  return true;
}

}  // namespace tesseract
