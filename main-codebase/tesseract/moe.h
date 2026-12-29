// src/lstm/moe.h
// Mixture-of-Experts layer for the Tesseract 5 LSTM stack.
//
// VGSL: Xe<K>,<d>,<dff>[,<k>]
//   K    number of experts
//   d    input depth, which is also the output depth
//   dff  hidden width of each expert ("neurons per expert")
//   k    experts used per time step (default 1)
//
// For every time step t, with h = dropout(h_t):
//   clean = W_g h                         router logits
//   z     = clean + eps * softplus(W_n h) eps ~ N(0,1), training only
//   T     = indices of the k largest z
//   q     = softmax(z) over all K experts
//   g_i   = softmax of z restricted to T  (k >= 2)
//   g_i   = q_i                           (k == 1)
//   y     = sum_{i in T} g_i * ( W2_i relu(W1_i h) )
//
// With k == 1 a softmax over the selected expert alone is always 1, so the
// recognition loss could not train the router. The selected expert is instead
// weighted by its probability among all K (as in Switch Transformer).
//
// Auxiliary load-balancing loss, per text line:
//   L_aux = alpha * K * sum_i f_i * p_i
//   f_i = fraction of time steps that selected expert i
//   p_i = mean of q_i over the time steps
//
// Sign convention: Tesseract passes (target - output) to Backward(), and
// WeightMatrix::Update() ADDS the accumulated product. Everything called
// "delta" here is therefore minus the gradient of the loss.

#ifndef TESSERACT_LSTM_MOE_H_
#define TESSERACT_LSTM_MOE_H_

#include "network.h"
#include "networkio.h"
#include "tesstypes.h"
#include "weightmatrix.h"

#include <string>
#include <vector>

namespace tesseract {

class MixtureOfExperts : public Network {
 public:
  MixtureOfExperts(const std::string &name, int ni, int num_experts,
                   int hidden_dim, int top_k);
  ~MixtureOfExperts() override = default;

  std::string spec() const override;

  int InitWeights(float range, TRand *randomizer) override;
  void SetEnableTraining(TrainingState state) override;

  void Forward(bool debug, const NetworkIO &input,
               const TransposedArray *input_transpose,
               NetworkScratch *scratch, NetworkIO *output) override;

  bool Backward(bool debug, const NetworkIO &fwd_deltas,
                NetworkScratch *scratch, NetworkIO *back_deltas) override;

  void Update(float learning_rate, float momentum, float adam_beta,
              int num_samples) override;

  void DebugWeights() override;

  bool Serialize(TFile *fp) const override;
  bool DeSerialize(TFile *fp) override;

 private:
  void LogUtilization();

  int num_experts_;
  int input_dim_;
  int hidden_dim_;
  int top_k_;

  float balance_alpha_;  // MOE_BALANCE_ALPHA, stored in the model.
  float dropout_;        // MOE_DROPOUT, stored in the model.
  int log_every_;        // MOE_LOG_EVERY, in training lines.

  // Each matrix is [outputs, inputs + 1]; the last column is the bias.
  WeightMatrix gate_weights_;
  WeightMatrix noise_weights_;
  std::vector<WeightMatrix> expert_in_;   // d -> dff
  std::vector<WeightMatrix> expert_out_;  // dff -> d

  // Cached by a training Forward() for Backward().
  TransposedArray source_t_;                   // [d, width], after dropout
  std::vector<TransposedArray> hidden_t_;      // per expert [dff, width]
  std::vector<TFloat> drop_scale_;             // [width * d]
  std::vector<TFloat> probs_;                  // q   [width * K]
  std::vector<TFloat> weights_;                // g   [width * K], 0 if unused
  std::vector<TFloat> noise_;                  // eps [width * K]
  std::vector<TFloat> noise_raw_;              // W_n h [width * K]
  std::vector<TFloat> expert_out_cache_;       // [width * K * d]
  std::vector<char> selected_;                 // [width * K]
  std::vector<float> fraction_;                // f_i

  float last_aux_loss_;

  // Utilization since the last log line. Not stored in the model.
  std::vector<int64_t> window_count_;
  int64_t window_steps_;
  int window_lines_;
};

}  // namespace tesseract

#endif  // TESSERACT_LSTM_MOE_H_
