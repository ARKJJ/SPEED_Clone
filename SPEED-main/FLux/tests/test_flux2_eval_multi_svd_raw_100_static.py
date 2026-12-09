import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "Flux2" / "scripts" / "eval_multi_svd_raw_100.sh"
RETAIN_DIAG = ROOT / "Flux2" / "scripts" / "diagnose_retain_token_mse.sh"
MSE = ROOT / "Flux2" / "token_mse_after_edit.py"
FACE = ROOT / "Flux2" / "compare_face_similarity.py"


class Flux2EvalMultiSvdRaw100StaticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.script = SCRIPT.read_text()
        cls.retain_diag = RETAIN_DIAG.read_text()
        cls.mse = MSE.read_text()
        cls.face = FACE.read_text()

    def test_entry_script_is_restricted_to_the_100_celebrity_split(self):
        self.assertIn('ERASE_TYPE="${ERASE_TYPE:-100_celebrity}"', self.script)
        self.assertNotIn("10_celebrity", self.script)
        self.assertNotIn("50_celebrity", self.script)

    def test_editing_uses_mlp_svd_with_bare_name_targets(self):
        self.assertIn('"${PYTHON_BIN}" mlp_svd.py', self.script)
        self.assertIn('--target_concepts "${TARGETS}"', self.script)
        self.assertIn("writer.writerow([next_id, \"erase\", concept, concept, seed + sample_index])", self.script)

    def test_sampling_pairs_original_and_edit_for_insightface(self):
        self.assertIn('"${PYTHON_BIN}" sample2.py', self.script)
        self.assertIn('--mode "${MODE}"', self.script)
        self.assertIn('--dataset_path "${DATASET_CSV}"', self.script)
        self.assertIn('"${PYTHON_BIN}" compare_face_similarity.py', self.script)
        self.assertIn('--original_dir "${ORIGINAL_DIR}"', self.script)
        self.assertIn('--edit_dir "${EDIT_DIR}"', self.script)

    def test_token_mse_targets_first_step_and_first_five_layers(self):
        self.assertIn('MSE_LAYERS="${MSE_LAYERS:-0-4}"', self.script)
        self.assertIn('--total_timesteps "${TOTAL_TIMESTEPS}"', self.script)
        self.assertIn("num_inference_steps=args.total_timesteps", self.mse)
        self.assertIn("if step == 1:", self.mse)
        self.assertIn("trace_linear_outputs(pipeline, targets, positions, layers, args)", self.mse)
        self.assertIn('"measured_feature": "transformer_blocks.i.ff_context.linear_out output y_i(k_i)"', self.mse)
        self.assertIn('"num_layers": len(layers)', self.mse)
        self.assertIn("linear.register_forward_hook(capture_output)", self.mse)
        self.assertIn("delta = after.float() - before.float()", self.mse)
        self.assertIn('"mse": mse,', self.mse)

    def test_retain_diagnostic_uses_30_people_with_five_templates(self):
        self.assertIn('MSE_NUM_NAMES="${MSE_NUM_NAMES:-30}"', self.retain_diag)
        self.assertIn('MSE_LAYERS="${MSE_LAYERS:-0-4}"', self.retain_diag)
        self.assertIn('TOKEN_SCOPE="${TOKEN_SCOPE:-content_last}"', self.retain_diag)
        self.assertIn('--prompt_csv "${EVAL_PROMPTS_CSV}"', self.retain_diag)
        self.assertIn('--token_scope "${TOKEN_SCOPE}"', self.retain_diag)
        self.assertIn("--population retain", self.retain_diag)
        self.assertIn('--retain_path "${RETAIN_HEADER_CSV}"', self.retain_diag)
        self.assertIn('--heads "concept"', self.retain_diag)
        self.assertIn("--total_timesteps \"${TOTAL_TIMESTEPS}\"", self.retain_diag)
        self.assertIn("selected = [row for row in rows if row[3].strip() in set(names)]", self.retain_diag)
        self.assertIn('writer.writerow(["id", "type", "text", "concept", "seed"])', self.retain_diag)
        self.assertNotIn('writer.writerow([next_id, "retain", name, name, seed + sample_index])', self.retain_diag)
        self.assertIn('--contents "retain"', self.retain_diag)
        self.assertIn('"${PYTHON_BIN}" sample2.py', self.retain_diag)
        self.assertIn('--dataset_path "${EVAL_PROMPTS_CSV}"', self.retain_diag)
        self.assertIn('"${PYTHON_BIN}" compare_face_similarity.py', self.retain_diag)
        self.assertIn('--original_dir "${ORIGINAL_DIR}"', self.retain_diag)
        self.assertIn('--edit_dir "${EDIT_DIR}"', self.retain_diag)
        self.assertIn('RUN_DIR="${SAVE_ROOT}/${RUN_NAME}_retain${MSE_NUM_NAMES}_${TOKEN_SCOPE}"', self.retain_diag)
        self.assertIn('CHECKPOINT_DIR="${RUN_DIR}/checkpoints"', self.retain_diag)
        self.assertIn('METRICS_DIR="${RUN_DIR}/metrics"', self.retain_diag)
        self.assertIn('SAMPLE_ROOT="${RUN_DIR}/images"', self.retain_diag)
        self.assertIn('--save_root "${SAMPLE_ROOT}"', self.retain_diag)
        self.assertIn('SAMPLE_ARGS+=(--overwrite)', self.retain_diag)
        self.assertNotIn('RETRAIN_EDIT', self.retain_diag)
        self.assertNotIn('EDIT_CKPT="${EDIT_CKPT:-', self.retain_diag)

    def test_token_mse_supports_full_prompts_and_p2_scope(self):
        self.assertIn('parser.add_argument("--prompt_csv")', self.mse)
        self.assertIn('"--token_scope", choices=["content_last", "sequence_last"]', self.mse)
        self.assertIn("positions[text] = [int(total) - 1]", self.mse)
        self.assertIn('"per_prompt": per_prompt', self.mse)
        self.assertIn('"num_prompts": len(records)', self.mse)

    def test_face_metric_uses_paired_normed_embeddings(self):
        self.assertIn("original_face.normed_embedding", self.face)
        self.assertIn("edit_face.normed_embedding", self.face)
        self.assertIn("np.dot(original_embedding, edit_embedding)", self.face)


if __name__ == "__main__":
    unittest.main()
