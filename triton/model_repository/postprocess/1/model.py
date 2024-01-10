"""Triton Python backend: argmax + cast to uint8 mask."""
import json
import numpy as np
import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    def initialize(self, args):
        self.model_config = json.loads(args["model_config"])

    def execute(self, requests):
        responses = []
        for request in requests:
            logits_t = pb_utils.get_input_tensor_by_name(request, "logits")
            logits = logits_t.as_numpy()
            mask = np.argmax(logits, axis=1).astype(np.uint8)
            out = pb_utils.Tensor("mask", mask)
            responses.append(pb_utils.InferenceResponse(output_tensors=[out]))
        return responses

    def finalize(self):
        pass
