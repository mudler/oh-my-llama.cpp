#pragma once

// LocalAI: what the CUDA and HIP patches of LocalAI do on each device of this process.
//
// ggml_backend_cuda_localai_patch_report() returns a JSON object that the backend registry hands out under the name
// "ggml_backend_localai_patch_report" (ggml_backend_reg_get_proc_address). LocalAI's grpc-server reads it after a
// model load and shows, per switch, whether its patch runs on this GPU. Each answer comes from the patch's own code
// (its switch reader and its GPU test), so the report cannot drift from what the patch does. Changes no decision.
//
//   {"devices":[{"index":0,"name":"...","arch":"sm_121","integrated":true,
//                "switches":{"localai_pdl_stage":{"state":"on"}, ...}}]}
//
// state: "on" (the patch runs here), "off" (switched off, or its automatic choice is off for this GPU),
// "not_used" (this GPU has nothing the patch changes). detail: the weight types it is limited to, when it is.

const char * ggml_backend_cuda_localai_patch_report(void);

// 0016: the types MUL_MAT_ID groups small token windows for on a GPU, as a comma list (lowercase ggml type names);
// defined in mmvq.cu next to the patch's own test. Returns the switch mode (-1 auto, 0 off, 1 on).
int localai_moe_group_small_types(int cc, char * buf, size_t size);
