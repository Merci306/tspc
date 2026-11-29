// MoE FFN:8 个专家取 top-2,batch 2(每个 token 独立路由)
//   logits = x·Wg -> top-2 -> g = softmax(logits_sel·scale_gate)
//   y = requant(Σ_j g_j · (relu(requant(x·W1[e_j])) · W2[e_j]), scale2)
func.func @moe(%x: tensor<2x640xi8>, %wg: tensor<640x8xi8>, %w1: tensor<8x640x960xi8>, %w2: tensor<8x960x640xi8>) -> tensor<2x640xi8> {
  %y = "tsp.moe_ffn"(%x, %wg, %w1, %w2) <{k = 2 : i64, scale_gate = 1.0e-05 : f64, scale1 = 6.0e-04 : f64, scale2 = 1.0e-03 : f64, relu}> : (tensor<2x640xi8>, tensor<640x8xi8>, tensor<8x640x960xi8>, tensor<8x960x640xi8>) -> tensor<2x640xi8>
  func.return %y : tensor<2x640xi8>
}
