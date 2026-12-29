// Compares the analytic gradients of the MoE layer with central differences.
// Run with tests/run_gradcheck.sh after build_moe_tesseract.sh.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "helpers.h"
#define private public  // test only: read and perturb the weights
#include "weightmatrix.h"
#include "moe.h"
#undef private

using namespace tesseract;

namespace {

constexpr int kWidth = 12, kD = 6, kHidden = 5, kExperts = 4;

struct Case {
  MixtureOfExperts layer;
  TRand random;
  NetworkIO input, delta;
  std::vector<std::vector<TFloat>> coef;

  explicit Case(int top_k)
      : layer("moe", kD, kExperts, kHidden, top_k),
        coef(kWidth, std::vector<TFloat>(kD)) {
    TRand init;
    init.set_seed(7);
    layer.InitWeights(0.1f, &random);
    layer.balance_alpha_ = 2.0f;  // large, so the auxiliary loss is visible
    layer.dropout_ = 0.2f;
    layer.log_every_ = 0;
    for (WeightMatrix *m : {&layer.gate_weights_, &layer.noise_weights_}) {
      for (int i = 0; i < m->wf_.dim1(); ++i) {
        for (int j = 0; j < m->wf_.dim2(); ++j) {
          m->wf_[i][j] = init.SignedRand(0.3);
        }
      }
      m->InitBackward();
    }
    StrideMap map;  // one line, one row of kWidth time steps
    map.SetStride({{1, kWidth}});
    input.ResizeToMap(false, map, kD);
    delta.ResizeToMap(false, map, kD);
    std::vector<TFloat> x(kD);
    for (int t = 0; t < kWidth; ++t) {
      for (int i = 0; i < kD; ++i) {
        x[i] = init.SignedRand(1.0);
        coef[t][i] = init.SignedRand(1.0);
      }
      input.WriteTimeStep(t, x.data());
      delta.WriteTimeStep(t, coef[t].data());
    }
  }

  // L = -sum(coef * y) + aux, so the delta (-dL/dy) is coef. The same seed
  // gives the same dropout mask and router noise on every call.
  double Loss() {
    random.set_seed(1234);
    NetworkIO output;
    layer.Forward(false, input, nullptr, nullptr, &output);
    double loss = layer.last_aux_loss_;
    std::vector<TFloat> y(kD);
    for (int t = 0; t < kWidth; ++t) {
      output.ReadTimeStep(t, y.data());
      for (int i = 0; i < kD; ++i) {
        loss -= coef[t][i] * y[i];
      }
    }
    return loss;
  }
};

bool Report(const char *name, double worst, double largest) {
  const bool ok = largest > 1e-4 && worst < 0.01 * largest + 2e-3;
  std::printf("  %-10s max|analytic-numeric|=%.2e  max|gradient|=%.2e  %s\n",
              name, worst, largest, ok ? "ok" : "FAIL");
  return ok;
}

bool Check(int top_k) {
  std::printf("top_k=%d\n", top_k);
  Case c(top_k);
  NetworkIO back;
  c.Loss();
  c.layer.Backward(false, c.delta, nullptr, &back);

  std::vector<std::pair<std::string, WeightMatrix *>> matrices = {
      {"router", &c.layer.gate_weights_}, {"noise", &c.layer.noise_weights_}};
  for (int e = 0; e < kExperts; ++e) {
    matrices.push_back({"expert" + std::to_string(e) + ".w1", &c.layer.expert_in_[e]});
    matrices.push_back({"expert" + std::to_string(e) + ".w2", &c.layer.expert_out_[e]});
  }
  // Small enough not to step across a ReLU kink.
  const double h = 1e-4;
  bool ok = true;
  for (auto &item : matrices) {
    WeightMatrix *m = item.second;
    double worst = 0, largest = 0;
    for (int i = 0; i < m->wf_.dim1(); ++i) {
      for (int j = 0; j < m->wf_.dim2(); ++j) {
        const TFloat analytic = m->dw_[i][j];  // minus the gradient
        const TFloat w = m->wf_[i][j];
        m->wf_[i][j] = w + h;
        const double up = c.Loss();
        m->wf_[i][j] = w - h;
        const double down = c.Loss();
        m->wf_[i][j] = w;
        const double numeric = -(up - down) / (2 * h);
        worst = std::max(worst, std::fabs(analytic - numeric));
        largest = std::max(largest, std::fabs(numeric));
      }
    }
    // An expert that no time step selected has a zero gradient.
    if (largest == 0 && worst == 0) {
      std::printf("  %-10s not selected\n", item.first.c_str());
      continue;
    }
    ok &= Report(item.first.c_str(), worst, largest);
  }

  double worst = 0, largest = 0;
  std::vector<TFloat> x(kD), dx(kD);
  for (int t = 0; t < kWidth; ++t) {
    back.ReadTimeStep(t, dx.data());
    c.input.ReadTimeStep(t, x.data());
    for (int i = 0; i < kD; ++i) {
      const TFloat value = x[i];
      x[i] = value + h;
      c.input.WriteTimeStep(t, x.data());
      const double up = c.Loss();
      x[i] = value - h;
      c.input.WriteTimeStep(t, x.data());
      const double down = c.Loss();
      x[i] = value;
      c.input.WriteTimeStep(t, x.data());
      const double numeric = -(up - down) / (2 * h);
      worst = std::max(worst, std::fabs(dx[i] - numeric));
      largest = std::max(largest, std::fabs(numeric));
    }
  }
  return Report("input", worst, largest) && ok;
}

}  // namespace

int main() {
  bool ok = Check(1);
  ok &= Check(2);
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
